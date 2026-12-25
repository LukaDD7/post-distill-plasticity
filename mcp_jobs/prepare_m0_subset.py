#!/usr/bin/env python3
"""Materialize deterministic M0 16-prompt dry-run subset (8 math + 8 comp) from T4 validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import (
    DEFAULT_CHECKPOINTS_YAML,
    atomic_write_json,
    atomic_write_parquet,
    file_sha256,
    load_prompt_dataset,
    load_yaml,
)


def _deterministic_rank(seed: int, sample_id: str) -> bytes:
    return hashlib.sha256(f"{seed}::{sample_id}".encode("utf-8")).digest()


def select_stratified_subset(
    rows: list[dict[str, Any]],
    *,  
    n_math: int = 8,
    n_comp: int = 8,
    seed: int = 42,
) -> list[dict[str, Any]]:
    by_domain: dict[str, list[dict[str, Any]]] = {"math": [], "comp": []}
    for row in rows:
        dom = row["domain"]
        if dom in by_domain:
            by_domain[dom].append(row)

    if len(by_domain["math"]) < n_math:
        raise ValueError(f"Need {n_math} math prompts, found only {len(by_domain['math'])}")
    if len(by_domain["comp"]) < n_comp:
        raise ValueError(f"Need {n_comp} comp prompts, found only {len(by_domain['comp'])}")

    math_selected = sorted(
        by_domain["math"], key=lambda r: _deterministic_rank(seed, r["sample_id"])
    )[:n_math]
    comp_selected = sorted(
        by_domain["comp"], key=lambda r: _deterministic_rank(seed, r["sample_id"])
    )[:n_comp]
    return math_selected + comp_selected


def build_m0_subset(
    t4_data_dir: Path,
    out_parquet: Path,
    *,  
    n_math: int = 8,
    n_comp: int = 8,
    seed: int = 42,
    full: bool = False,
) -> dict[str, Any]:
    rows = load_prompt_dataset(t4_data_dir, split="validation", verify_checksums=True)
    selected = rows if full else select_stratified_subset(rows, n_math=n_math, n_comp=n_comp, seed=seed)

    atomic_write_parquet(out_parquet, selected)
    manifest = {
        "kind": "t4_val_full" if full else "t4_val_m0_dry_run",
        "source_data_dir": str(t4_data_dir.resolve()),
        "source_manifest_sha256": file_sha256(t4_data_dir / "manifest.json")
        if (t4_data_dir / "manifest.json").is_file()
        else None,
        "seed": seed,
        "num_prompts": len(selected),
        "domains": dict(Counter(r["domain"] for r in selected)),
        "reward_types": dict(Counter((r.get("extra_info") or {}).get("reward_type", "unknown") for r in selected)),
        "sources": dict(Counter((r.get("extra_info") or {}).get("source", "unknown") for r in selected)),
        "output_parquet": str(out_parquet.resolve()),
        "output_sha256": file_sha256(out_parquet),
        "samples": [
            {
                "sample_id": r["sample_id"],
                "domain": r["domain"],
                "data_source": r["data_source"],
                "sample_uid": r["sample_uid"],
                "reward_type": (r.get("extra_info") or {}).get("reward_type"),
                "num_images": len(r.get("images") or []),
            }
            for r in selected
        ],
    }
    manifest_path = out_parquet.with_name(out_parquet.stem + "_manifest.json")
    atomic_write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    default_t4_dir = load_yaml(DEFAULT_CHECKPOINTS_YAML).get("assets", {}).get("t4_data_dir", "")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t4-data-dir", type=Path, default=Path(default_t4_dir))
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "artifacts" / "m0" / "t4_val_m0_16.parquet",
    )
    parser.add_argument("--n-math", type=int, default=8)
    parser.add_argument("--n-comp", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true", help="Export all 600 validation prompts instead of 16")
    args = parser.parse_args()

    manifest = build_m0_subset(
        args.t4_data_dir,
        args.out,
        n_math=args.n_math,
        n_comp=args.n_comp,
        seed=args.seed,
        full=args.full,
    )
    print(
        json.dumps(
            {
                "output_parquet": manifest["output_parquet"],
                "num_prompts": manifest["num_prompts"],
                "domains": manifest["domains"],
                "reward_types": manifest["reward_types"],
                "output_sha256": manifest["output_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
