"""Phase-2 checkpoint retention, HF export, and consecutive-collapse early-stop control.

Enforces the Phase-2 dispatch retention & safety rules:
1. Retain verified HF merged checkpoints at steps {100, 150, 200, 250, 300} (no rolling
   deletion of those HF exports).
2. Prune bulky FSDP optimizer/model .pt shards for non-latest retained steps once HF
   export is verified (and prune non-retained steps like step 50 once superseded), keeping
   disk usage to ~85 GB per completed arm instead of ~500 GB.
3. Early-stop ONLY if overall validation format_survival < 0.05 for two consecutive
   validation dumps at step >= 100 (never abort on a dip at step 50).
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

TRACKER = "latest_checkpointed_iteration.txt"
VAL_HISTORY = "validation_history.json"
EARLY_STOP_FILE = "early_stopped.json"
STEP_DIR = re.compile(r"global_step_([1-9][0-9]*)")
STAGING_DIR = re.compile(r"\.saving_step_([1-9][0-9]*)")

DEFAULT_RETAIN_STEPS: tuple[int, ...] = (100, 150, 200, 250, 300)
T4_MATH_VAL_COUNT = 320
T4_COMP_VAL_COUNT = 280


def _parse_retain_steps(retain_steps: set[int] | None = None) -> set[int]:
    if retain_steps is not None:
        return {int(s) for s in retain_steps}
    raw = os.environ.get("PDP_RETAIN_HF_STEPS", "100,150,200,250,300")
    return {int(x.strip()) for x in raw.split(",") if x.strip()}


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_tree(root: Path) -> None:
    for directory, _, filenames in os.walk(root, topdown=False):
        dpath = Path(directory)
        for filename in filenames:
            with (dpath / filename).open("rb") as stream:
                os.fsync(stream.fileno())
        _sync_directory(dpath)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    _sync_directory(path.parent)


def write_json(path: Path, record: Any) -> None:
    _write_atomic(path, json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def save_rank_archive(state: Any, filename: str | Path) -> None:
    """Serialize FSDP rank writes with a file lock to prevent GPFS write storms."""
    import torch

    path = Path(filename)
    with (path.parent / ".rank-write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with path.open("wb", buffering=16 * 1024**2) as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())


def latest_step(root: Path) -> int | None:
    path = root / TRACKER
    if path.is_file():
        step = int(path.read_text(encoding="utf-8").strip())
        if step <= 0:
            raise ValueError(f"Invalid checkpoint step in {path}: {step}")
        return step
    return None


def begin_checkpoint(root: Path, step: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stage = root / f".saving_step_{step}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    return stage


def _hf_export_dir(folder: Path) -> Path:
    actor = folder / "actor"
    merged = actor / "huggingface_merged"
    return merged if merged.is_dir() else actor / "huggingface"


def _has_hf_weights(directory: Path) -> bool:
    return (directory / "model.safetensors").is_file() or (directory / "model.safetensors.index.json").is_file()


def export_hf_checkpoint(folder: Path) -> Path:
    """Merge FSDP shards into a standalone HF directory (`actor/huggingface_merged`)."""
    from dual_track_opd.training.t4_launch import checkpoint_record

    existing = _hf_export_dir(folder)
    if _has_hf_weights(existing):
        checkpoint_record(existing, verify_tensors=True)
        return existing

    actor = folder / "actor"
    stage = actor / ".exporting_hf"
    destination = actor / "huggingface_merged"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.model_merger",
                "merge",
                "--backend",
                "fsdp",
                "--local_dir",
                str(actor),
                "--target_dir",
                str(stage),
            ],
            check=True,
        )
        checkpoint_record(stage, verify_tensors=True)
        _sync_tree(stage)
        stage.rename(destination)
        _sync_directory(actor)
    finally:
        if stage.is_dir():
            shutil.rmtree(stage)
    return destination


def prune_fsdp_shards_only(folder: Path) -> None:
    """Delete FSDP .pt training archives while keeping verified HF merged weights intact."""
    from dual_track_opd.training.t4_launch import checkpoint_record

    export_dir = _hf_export_dir(folder)
    if not _has_hf_weights(export_dir):
        raise ValueError(f"Refusing to prune FSDP shards without verified HF weights in {folder}")
    checkpoint_record(export_dir, verify_tensors=True)
    actor = folder / "actor"
    for archive in actor.glob("*.pt"):
        archive.unlink(missing_ok=True)
    (folder / "data.pt").unlink(missing_ok=True)


def prune_checkpoints(root: Path, *, retain_steps: set[int] | None = None, prune_latest_fsdp: bool = False) -> None:
    """Keep latest FSDP state for resume + verified HF weights for all retained steps."""
    keep_hf = _parse_retain_steps(retain_steps)
    latest = latest_step(root)
    for path in sorted(root.iterdir()):
        match = STEP_DIR.fullmatch(path.name)
        if not match:
            continue
        step = int(match.group(1))
        if step == latest and not prune_latest_fsdp:
            continue
        if step in keep_hf:
            if _has_hf_weights(_hf_export_dir(path)):
                prune_fsdp_shards_only(path)
        else:
            shutil.rmtree(path)


def prepare_resume(root: Path, ranks: int, *, retain_steps: set[int] | None = None) -> int | None:
    """Clean interrupted saves, verify latest training state, and enforce retention policy."""
    from dual_track_opd.training.t4_checkpoints import verify_training_state

    root.mkdir(parents=True, exist_ok=True)
    latest = latest_step(root)
    if latest is not None:
        verify_training_state(root / f"global_step_{latest}", ranks)

    published: list[tuple[int, Path]] = []
    for path in root.iterdir():
        if match := STEP_DIR.fullmatch(path.name):
            published.append((int(match.group(1)), path))
            stage = path / "actor" / ".exporting_hf"
            if stage.is_dir():
                shutil.rmtree(stage)
        elif STAGING_DIR.fullmatch(path.name):
            shutil.rmtree(path)

    for step, path in sorted(published):
        if latest is None or step > latest:
            verify_training_state(path, ranks)
            _write_atomic(root / TRACKER, f"{step}\n")
            latest = step

    prune_checkpoints(root, retain_steps=retain_steps)
    return latest


def publish_checkpoint(
    root: Path,
    stage: Path,
    step: int,
    ranks: int,
    *,
    retain_steps: set[int] | None = None,
) -> Path:
    """Atomically publish a checkpoint, export HF weights if retained, and prune old FSDP shards."""
    from dual_track_opd.training.t4_checkpoints import verify_training_state

    keep_hf = _parse_retain_steps(retain_steps)
    verify_training_state(stage, ranks)
    _sync_tree(stage)
    final = root / f"global_step_{step}"
    if final.exists():
        raise FileExistsError(final)
    stage.rename(final)
    _sync_directory(root)
    _write_atomic(root / TRACKER, f"{step}\n")

    if step in keep_hf:
        hf_dir = export_hf_checkpoint(final)
        print(f"[Phase2] Exported retained HF checkpoint step={step} path={hf_dir}", flush=True)

    prune_checkpoints(root, retain_steps=keep_hf)
    print(f"[Phase2] Published checkpoint step={step} path={final} (retained_hf={sorted(keep_hf)})", flush=True)
    return final


def compute_weighted_format_survival(metrics: dict[str, Any]) -> float | None:
    """Compute overall T4 validation format_survival across 320 math + 280 comp prompts."""
    m_key = "val-aux/t4_math/format_ok/mean@1"
    c_key = "val-aux/t4_comprehensive/format_ok/mean@1"
    if m_key not in metrics or c_key not in metrics:
        return None
    fmt_math = float(metrics[m_key])
    fmt_comp = float(metrics[c_key])
    if not (math.isfinite(fmt_math) and math.isfinite(fmt_comp)):
        return None
    return (T4_MATH_VAL_COUNT * fmt_math + T4_COMP_VAL_COUNT * fmt_comp) / float(T4_MATH_VAL_COUNT + T4_COMP_VAL_COUNT)


def compute_weighted_accuracy(metrics: dict[str, Any]) -> float | None:
    m_key = "val-core/t4_math/acc/mean@1"
    c_key = "val-core/t4_comprehensive/acc/mean@1"
    if m_key not in metrics or c_key not in metrics:
        return None
    acc_math = float(metrics[m_key])
    acc_comp = float(metrics[c_key])
    if not (math.isfinite(acc_math) and math.isfinite(acc_comp)):
        return None
    return (T4_MATH_VAL_COUNT * acc_math + T4_COMP_VAL_COUNT * acc_comp) / float(T4_MATH_VAL_COUNT + T4_COMP_VAL_COUNT)


def record_validation_and_check_early_stop(
    root: Path,
    step: int,
    metrics: dict[str, Any],
    *,
    format_threshold: float | None = None,
    consecutive_limit: int | None = None,
    min_step: int | None = None,
) -> bool:
    """Record validation step metrics and return True iff early-stop safety rule triggers."""
    thresh = float(format_threshold if format_threshold is not None else os.environ.get("PDP_EARLY_STOP_FORMAT_THRESHOLD", "0.05"))
    consec = int(consecutive_limit if consecutive_limit is not None else os.environ.get("PDP_EARLY_STOP_CONSECUTIVE", "2"))
    min_s = int(min_step if min_step is not None else os.environ.get("PDP_EARLY_STOP_MIN_STEP", "100"))

    fmt = compute_weighted_format_survival(metrics)
    acc = compute_weighted_accuracy(metrics)
    if fmt is None:
        return False

    hist_path = root / VAL_HISTORY
    history: list[dict[str, Any]] = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else []
    history = [row for row in history if int(row["step"]) != int(step)]
    entry = {
        "step": int(step),
        "format_survival": fmt,
        "accuracy": acc,
        "math_acc": float(metrics.get("val-core/t4_math/acc/mean@1", 0.0)),
        "comp_acc": float(metrics.get("val-core/t4_comprehensive/acc/mean@1", 0.0)),
        "math_format": float(metrics.get("val-aux/t4_math/format_ok/mean@1", 0.0)),
        "comp_format": float(metrics.get("val-aux/t4_comprehensive/format_ok/mean@1", 0.0)),
    }
    history.append(entry)
    history.sort(key=lambda r: int(r["step"]))
    write_json(hist_path, history)

    eligible = [r for r in history if int(r["step"]) >= min_s]
    if len(eligible) >= consec and all(float(r["format_survival"]) < thresh for r in eligible[-consec:]):
        trigger_rows = eligible[-consec:]
        stop_record = {
            "early_stopped": True,
            "stop_step": int(step),
            "threshold": thresh,
            "consecutive_limit": consec,
            "min_step": min_s,
            "trigger_validations": trigger_rows,
        }
        write_json(root / EARLY_STOP_FILE, stop_record)
        print(
            f"[Phase2][EARLY-STOP] Triggered at step={step}: "
            f"{consec} consecutive validations with format_survival < {thresh}: {trigger_rows}",
            flush=True,
        )
        return True
    return False
