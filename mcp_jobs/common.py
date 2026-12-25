#!/usr/bin/env python3
"""Shared utilities for MCP GPU probe jobs (dataset loading, verifier, schema I/O)."""

from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
import re
import signal
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINTS_YAML = REPO_ROOT / "configs" / "checkpoints.yaml"
DEFAULT_PROFILES_YAML = REPO_ROOT / "configs" / "mcp_gpu_profiles.yaml"
DEFAULT_MANIFEST_SCHEMA = REPO_ROOT / "mcp_jobs" / "submit_manifest.schema.json"

ALLOWED_DOMAINS = {"math", "comp", "perception", "table", "if", "ood_sci"}

DOMAIN_ALIASES = {
    "math": "math",
    "t4_math": "math",
    "comp": "comp",
    "comprehensive": "comp",
    "t4_comprehensive": "comp",
    "perception": "perception",
    "table": "table",
    "if": "if",
    "ood_sci": "ood_sci",
}

# Default T4 Qwen3-VL image pixel budget (matches configs/training/t4_targeted_rl.yaml)
DEFAULT_MIN_PIXELS = 262144
DEFAULT_MAX_PIXELS = 1048576


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_sample_id(dataset_name: str, prompt_id: str) -> str:
    """Deterministic sample_id: first 16 hex chars of SHA256(dataset_name + '::' + prompt_id)."""
    payload = f"{dataset_name}::{prompt_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def normalize_domain(raw_domain: str) -> str:
    key = str(raw_domain or "").strip().lower()
    normalized = DOMAIN_ALIASES.get(key, key)
    if normalized not in ALLOWED_DOMAINS:
        raise ValueError(
            f"Unsupported domain {raw_domain!r} (normalized={normalized!r}); "
            f"expected one of {sorted(ALLOWED_DOMAINS)}"
        )
    return normalized


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def resolve_checkpoint_path(
    checkpoint_id: str,
    *,  
    checkpoint_path: Path | None = None,
    registry_path: Path = DEFAULT_CHECKPOINTS_YAML,
) -> Path:
    if checkpoint_path is not None:
        resolved = checkpoint_path.resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {resolved}")
        return resolved
    registry = load_yaml(registry_path)
    ckpts = registry.get("checkpoints", {})
    if checkpoint_id not in ckpts:
        raise KeyError(
            f"Unknown checkpoint_id {checkpoint_id!r} in {registry_path}. "
            f"Available: {sorted(ckpts.keys())}"
        )
    raw_path = ckpts[checkpoint_id].get("path", "")
    resolved = Path(raw_path).resolve()
    if not resolved.is_dir():
        status = ckpts[checkpoint_id].get("status", "unknown")
        raise FileNotFoundError(
            f"Checkpoint {checkpoint_id!r} (status={status}) path does not exist: {raw_path}"
        )
    return resolved


def resolve_hw_eval_src(
    hw_eval_src: Path | None = None,
    registry_path: Path = DEFAULT_CHECKPOINTS_YAML,
) -> Path:
    candidates: list[Path] = []
    if hw_eval_src is not None:
        candidates.append(hw_eval_src)
    if env_src := os.environ.get("HW_SFT_RL_EVAL_SRC"):
        candidates.append(Path(env_src))
    if registry_path.is_file():
        reg = load_yaml(registry_path)
        if cfg_src := reg.get("assets", {}).get("hw_eval_src"):
            candidates.append(Path(cfg_src))
    projects_dir = REPO_ROOT.parent
    for name in (
        "HW-SFT-RL-Eval",
        "HW-SFT-RL-Eval-t4-targeted-rl",
        "HW-SFT-RL-Eval-t4-report-20261222",
    ):
        candidates.append(projects_dir / name / "src")

    for cand in candidates:
        reward_file = cand / "dual_track_opd" / "training" / "t4_reward.py"
        if reward_file.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate dual_track_opd/training/t4_reward.py. "
        "Pass --hw-eval-src or set HW_SFT_RL_EVAL_SRC."
    )


def load_t4_compute_score(
    hw_eval_src: Path | None = None,
    registry_path: Path = DEFAULT_CHECKPOINTS_YAML,
) -> Callable[..., dict[str, float]]:
    """Load the exact T4 binary reward scorer from HW-SFT-RL-Eval (never reimplement)."""
    src_dir = resolve_hw_eval_src(hw_eval_src=hw_eval_src, registry_path=registry_path)
    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    from dual_track_opd.training.t4_reward import compute_score

    return compute_score


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    data_source = str(row.get("data_source") or "t4")
    prompt_id = str(
        row.get("sample_uid")
        or (row.get("extra_info") or {}).get("sample_uid")
        or row.get("prompt_id")
        or ""
    )
    if not prompt_id:
        raise ValueError(f"Row missing sample_uid/prompt_id: keys={sorted(row.keys())}")

    sample_id = str(row.get("sample_id") or compute_sample_id(data_source, prompt_id))
    raw_domain = row.get("domain") or row.get("ability") or data_source
    domain = normalize_domain(str(raw_domain))

    out = dict(row)
    out["sample_id"] = sample_id
    out["domain"] = domain
    out["data_source"] = data_source
    out["sample_uid"] = prompt_id
    return out


def load_prompt_dataset(
    dataset_path: Path,
    *,  
    split: str = "validation",
    verify_checksums: bool = True,
) -> list[dict[str, Any]]:
    """Load T4 validation rows from either a T4 dataset directory or a single parquet file."""
    import pyarrow.parquet as pq

    dataset_path = dataset_path.resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    parquet_files: list[Path] = []
    if dataset_path.is_dir():
        manifest_path = dataset_path / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if split not in manifest:
                raise KeyError(f"Split {split!r} not in {manifest_path}")
            for entry in manifest[split]["files"]:
                shard_path = (dataset_path / entry["path"]).resolve()
                if verify_checksums and "sha256" in entry:
                    actual = file_sha256(shard_path)
                    if actual != entry["sha256"]:
                        raise ValueError(
                            f"SHA-256 mismatch for {shard_path}: expected {entry['sha256']}, got {actual}"
                        )
                parquet_files.append(shard_path)
        else:
            parquet_files = sorted(dataset_path.glob(f"{split}-*.parquet"))
            if not parquet_files:
                parquet_files = sorted(dataset_path.glob("*.parquet"))
    elif dataset_path.suffix == ".parquet":
        parquet_files = [dataset_path]
    else:
        raise ValueError(f"Unsupported dataset path: {dataset_path} (expected directory or .parquet)")

    if not parquet_files:
        raise FileNotFoundError(f"No parquet shards found under {dataset_path}")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for pf in parquet_files:
        for raw_row in pq.read_table(pf).to_pylist():
            norm = _normalize_row(raw_row)
            sid = norm["sample_id"]
            if sid in seen_ids:
                raise ValueError(f"Duplicate sample_id detected in {dataset_path}: {sid}")
            seen_ids.add(sid)
            rows.append(norm)
    return rows


def decode_pil_images(image_entries: list[Any] | None) -> list[Any]:
    """Decode parquet image entries ({'bytes': ..., 'path': ...} or PIL.Image) to RGB PIL images."""
    from PIL import Image

    images = []
    for entry in image_entries or []:
        if isinstance(entry, Image.Image):
            images.append(entry.convert("RGB"))
        elif isinstance(entry, dict):
            if entry.get("bytes") is not None:
                img = Image.open(io.BytesIO(entry["bytes"]))
                images.append(img.convert("RGB"))
            elif entry.get("path"):
                img = Image.open(entry["path"])
                images.append(img.convert("RGB"))
            else:
                raise ValueError(f"Image dict missing both bytes and path: {entry.keys()}")
        elif isinstance(entry, (str, Path)):
            images.append(Image.open(entry).convert("RGB"))
        else:
            raise TypeError(f"Unsupported image entry type: {type(entry)}")
    return images


def build_qwen_vl_messages(prompt_messages: list[dict[str, Any]], num_images: int) -> list[dict[str, Any]]:
    """Convert veRL/T4 '<image>' placeholders into structured HF chat_template content lists."""
    messages: list[dict[str, Any]] = []
    image_offset = 0
    for msg in prompt_messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str) and "<image>" in content:
            segments = [seg for seg in re.split(r"(<image>)", content) if seg != ""]
            content_list: list[dict[str, Any]] = []
            for seg in segments:
                if seg == "<image>":
                    if image_offset >= num_images:
                        raise ValueError(
                            f"More <image> markers than provided images ({num_images})."
                        )
                    content_list.append({"type": "image"})
                    image_offset += 1
                else:
                    content_list.append({"type": "text", "text": seg})
            messages.append({"role": role, "content": content_list})
        else:
            messages.append({"role": role, "content": content})

    if image_offset != num_images:
        raise ValueError(
            f"Image placeholder count ({image_offset}) != number of images ({num_images})."
        )
    return messages


def compute_group_advantages(rollout_records: list[dict[str, Any]]) -> dict[tuple[str, int], float]:
    """Compute group-normalized binary advantage per prompt: (r_i - mean(r)) / (std(r) + 1e-8)."""
    by_sample: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in rollout_records:
        sid = str(row["sample_id"])
        ridx = int(row["rollout_idx"])
        reward = 1.0 if bool(row["correct"]) else 0.0
        by_sample[sid].append((ridx, reward))

    advantages: dict[tuple[str, int], float] = {}
    for sid, items in by_sample.items():
        rewards = [r for _, r in items]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        denom = std_r + 1e-8
        for ridx, r in items:
            advantages[(sid, ridx)] = (r - mean_r) / denom
    return advantages


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_parquet(path: Path, records: list[dict[str, Any]], schema: Any = None) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    table = pa.Table.from_pylist(records, schema=schema)
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def validate_submit_manifest(
    manifest: dict[str, Any],
    schema_path: Path = DEFAULT_MANIFEST_SCHEMA,
) -> list[str]:
    """Validate a job submit manifest against mcp_jobs/submit_manifest.schema.json."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    for req in schema.get("required", []):
        if req not in manifest:
            errors.append(f"Missing required field: {req}")

    props = schema.get("properties", {})
    for key, spec in props.items():
        if key not in manifest:
            continue
        val = manifest[key]
        expected_type = spec.get("type")
        if expected_type == "string":
            if not isinstance(val, str):
                errors.append(f"Field {key!r} must be string, got {type(val).__name__}")
                continue
            if "minLength" in spec and len(val) < spec["minLength"]:
                errors.append(f"Field {key!r} shorter than minLength={spec['minLength']}")
        elif expected_type == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                errors.append(f"Field {key!r} must be integer, got {type(val).__name__}")
                continue
            if "minimum" in spec and val < spec["minimum"]:
                errors.append(f"Field {key!r} < minimum={spec['minimum']}")
        elif expected_type == "boolean":
            if not isinstance(val, bool):
                errors.append(f"Field {key!r} must be boolean, got {type(val).__name__}")
                continue
        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"Field {key!r}={val!r} not in allowed enum {spec['enum']}")
    return errors


def collect_descendant_pids(root_pid: int) -> list[int]:
    """Return all live descendant PIDs of `root_pid` on Linux via /proc (children before parents)."""
    children_map: dict[int, list[int]] = defaultdict(list)
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                rparen = stat_txt.rfind(")")
                if rparen < 0:
                    continue
                fields = stat_txt[rparen + 2 :].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
                    children_map[ppid].append(pid)
            except OSError:
                continue

    ordered: list[int] = []
    visited: set[int] = {root_pid}

    def _dfs(curr: int) -> None:
        for child in children_map.get(curr, []):
            if child not in visited:
                visited.add(child)
                _dfs(child)
                ordered.append(child)

    _dfs(root_pid)
    return ordered


def terminate_descendants(root_pid: int, *, grace_seconds: float = 3.0) -> list[int]:
    """Terminate any surviving descendant processes (SIGTERM then SIGKILL) to free GPU VRAM."""
    pids = collect_descendant_pids(root_pid)
    if not pids:
        return []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + max(0.0, float(grace_seconds))
    while time.monotonic() < deadline:
        alive = []
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except OSError:
                pass
        if not alive:
            return pids
        time.sleep(0.2)
    for pid in collect_descendant_pids(root_pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return pids


def shutdown_vllm_and_exit(
    llm: Any,
    *,
    grace_seconds: float = 20.0,
    exit_process: bool = True,
    exit_code: int = 0,
) -> dict[str, Any]:
    """Bounded vLLM teardown so stuck EngineCore/atexit hooks never hang after outputs are written."""
    sys.stdout.flush()
    sys.stderr.flush()
    holder = [llm]
    finished = threading.Event()

    def _graceful() -> None:
        try:
            obj = holder[0]
            holder[0] = None
            if obj is not None:
                engine = getattr(obj, "llm_engine", None)
                core = getattr(engine, "engine_core", None)
                if core is not None and hasattr(core, "shutdown"):
                    try:
                        core.shutdown()
                    except Exception:
                        pass
                del obj
            gc.collect()
        finally:
            finished.set()

    worker = threading.Thread(target=_graceful, name="vllm-shutdown", daemon=True)
    worker.start()
    completed_gracefully = finished.wait(timeout=max(0.1, float(grace_seconds)))
    killed_pids = terminate_descendants(os.getpid(), grace_seconds=3.0)
    if not completed_gracefully:
        print(
            f"[WARN] vLLM teardown exceeded {grace_seconds}s; cleaned up descendants {killed_pids} "
            "after atomic output write.",
            file=sys.stderr,
            flush=True,
        )
    sys.stdout.flush()
    sys.stderr.flush()
    if exit_process:
        os._exit(int(exit_code))
    return {
        "completed_gracefully": bool(completed_gracefully),
        "cleaned_descendant_pids": killed_pids,
    }
