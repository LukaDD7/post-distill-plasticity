#!/usr/bin/env python3
"""Probe D: Cross-Domain Gradient Alignment & Layer-Wise Basin Sharpness."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def compute_normalized_alignment(
    grad_stats: dict[str, Any],
    *,
    modules_key: str = "modules",
) -> dict[str, Any]:
    modules_out = {}
    for mod_name, mod_data in grad_stats.get(modules_key, {}).items():
        self_cos = mod_data.get("self_cosine", {})
        cross_cos = mod_data.get("cross_cosine", {})
        tok_counts = mod_data.get("token_counts", {})
        total_toks = sum(tok_counts.values()) or 1
        token_share = {d: c / total_toks for d, c in tok_counts.items()}

        norm_cross = {}
        for pair_key, raw_val in cross_cos.items():
            if "__" not in pair_key:
                continue
            d1, d2 = pair_key.split("__", 1)
            s1 = float(self_cos.get(d1, 0.0))
            s2 = float(self_cos.get(d2, 0.0))
            denom = math.sqrt(max(0.0, s1) * max(0.0, s2))
            norm_cross[pair_key] = {
                "raw_cosine": float(raw_val),
                "self_cosine_d1": s1,
                "self_cosine_d2": s2,
                "normalized_alignment": (float(raw_val) / denom) if denom > 1e-8 else None,
            }

        entry: dict[str, Any] = {
            "token_share": token_share,
            "alignments": norm_cross,
        }
        if "grad_mode" in mod_data:
            entry["grad_mode"] = mod_data["grad_mode"]
        modules_out[mod_name] = entry
    return modules_out


def compute_sharpness_summary(sharpness_data: dict[str, Any]) -> dict[str, Any]:
    base_loss = float(sharpness_data["base_loss"])
    rows = []
    for entry in sharpness_data.get("perturbations", []):
        rho = float(entry["rho"])
        losses = [float(x) for x in entry["losses"]]
        if not losses:
            continue
        deltas = [x - base_loss for x in losses]
        mean_delta = sum(deltas) / len(deltas)
        rows.append(
            {
                "rho": rho,
                "num_draws": len(losses),
                "mean_delta_loss": mean_delta,
                "sharpness_slope": mean_delta / max(1e-12, rho),
            }
        )
    return {"base_loss": base_loss, "by_rho": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe D: Cross-Domain Geometry & Sharpness.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    report = {
        "probe": "D_domain_geometry",
        "checkpoint_id": payload.get("checkpoint_id", "unknown"),
        "module_alignments": compute_normalized_alignment(payload, modules_key="modules"),
        "basin_sharpness": compute_sharpness_summary(payload["sharpness"])
        if "sharpness" in payload
        else None,
    }
    if payload.get("modules_pg"):
        report["module_alignments_pg"] = compute_normalized_alignment(payload, modules_key="modules_pg")
    if payload.get("pg_skipped_reason"):
        report["pg_skipped_reason"] = payload["pg_skipped_reason"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Probe D written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
