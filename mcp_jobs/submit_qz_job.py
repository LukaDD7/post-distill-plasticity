#!/usr/bin/env python3
"""Validated, idempotent QZ cluster job submitter for post-distill-plasticity.

Resolves live canonical GPU specs (e.g. NVIDIA_H200_SXM_141G) from qzcli API,
checks project voucher/budget balances in priority order (public project first,
then other funded member projects, then low-priority fallback), submits via
v2 CreateJobConsole, verifies job details, and writes a submission receipt.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_jobs.common import atomic_write_json

PUBLIC_PROJECT_ID = "project-4493c9f7-2fbf-459a-ad90-749a5a420b91"
FALLBACK_PUBLIC_PROJECT_ID = "project-b417980f-f51d-4250-a0cc-47591cbfef3e"
TERMINAL_STATUSES = {
    "job_failed",
    "job_stopped",
    "job_succeeded",
    "job_success",
    "job_cancelled",
}


def _parse_budget(raw_val: Any) -> float | None:
    if raw_val is None:
        return None
    try:
        return float(str(raw_val).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def select_funded_project(api: Any, preferred_project_id: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the highest-priority member project with positive remaining budget."""
    projs = [p for p in (api.list_projects_raw() or []) if p.get("is_member")]
    checked: list[dict[str, Any]] = []
    for p in projs:
        pid = str(p.get("id") or "")
        name = str(p.get("name") or "")
        remain = None
        try:
            b = api._request_v2(
                "project",
                "GetProjectBudgetUsageOverview",
                {"project_id": pid},
                referer_path="/operations/projects",
            )
            remain = _parse_budget(b.get("remain"))
        except Exception as exc:
            b = {"error": str(exc)}
        checked.append({"id": pid, "name": name, "remain": remain, "raw_budget": b})

    def _rank(item: dict[str, Any]) -> tuple[int, float]:
        pid = item["id"]
        rem = item["remain"] if item["remain"] is not None else -1e9
        if preferred_project_id and pid == preferred_project_id:
            return (0, -rem)
        if pid == PUBLIC_PROJECT_ID:
            return (1, -rem)
        if pid != FALLBACK_PUBLIC_PROJECT_ID:
            return (2, -rem)
        return (3, -rem)

    funded = [c for c in checked if c["remain"] is not None and c["remain"] > 0]
    if not funded:
        raise RuntimeError(f"No member project with positive remaining budget: {checked}")
    funded.sort(key=_rank)
    return funded[0], checked


def resolve_live_spec(api: Any, workspace_id: str, compute_group_id: str, spec_id: str, gpu_count: int) -> dict[str, Any]:
    specs = api.list_specs(compute_group_id, workspace_id) or []
    for s in specs:
        if s.get("id") == spec_id or s.get("quota_id") == spec_id:
            return s
    for s in specs:
        if int(s.get("gpu_count") or 0) == int(gpu_count):
            return s
    raise RuntimeError(
        f"No matching spec (spec_id={spec_id}, gpu_count={gpu_count}) found for "
        f"compute_group={compute_group_id} in workspace={workspace_id}. "
        f"Available: {[(s.get('id'), s.get('gpu_count'), s.get('gpu_type')) for s in specs]}"
    )


def find_existing_job(api: Any, workspace_id: str, name: str, command: str) -> str | None:
    rows = api._request_v2(
        "train",
        "ListJobs",
        {
            "workspace_id": workspace_id,
            "scope": "TASK_LIST_SCOPE_MINE",
            "keyword": name,
            "page_num": 1,
            "page_size": 50,
        },
    ).get("jobs", [])
    for row in rows:
        if row.get("name") != name:
            continue
        status = str(row.get("status_raw") or row.get("status") or "")
        if status in TERMINAL_STATUSES:
            continue
        jid = str(row["job_id"])
        detail = api.get_job_detail(jid)
        if detail.get("command") == command:
            return jid
    return None


def build_v2_payload(
    args_dict: dict[str, Any],
    *,  
    project_id: str,
    spec: dict[str, Any],
    priority: int,
    description: str,
    reserve_on_fail_ms: str,
) -> dict[str, Any]:
    from qzcli.api import build_resource_spec_price

    cg_id = str(args_dict["compute_group"])
    cpu = int(spec.get("cpu_count") or args_dict.get("cpu") or 0)
    gpu = int(spec.get("gpu_count") or args_dict.get("gpu_count") or 0)
    mem = int(spec.get("memory_size_gib") or spec.get("memory_gb") or args_dict.get("mem_gi") or 0)
    gpu_type = str(
        spec.get("gpu_type")
        or (spec.get("gpu_info") or {}).get("gpu_type")
        or ""
    )
    spec_id = str(spec.get("id") or spec.get("quota_id") or args_dict.get("spec") or "")

    spec_price = build_resource_spec_price(
        {
            "id": spec_id,
            "cpu_count": cpu,
            "gpu_count": gpu,
            "memory_gb": mem,
            "gpu_type": gpu_type,
        },
        cg_id,
    )
    return {
        "name": str(args_dict["name"]),
        "logic_compute_group_id": cg_id,
        "project_id": project_id,
        "workspace_id": str(args_dict["workspace"]),
        "framework": str(args_dict.get("framework") or "pytorch"),
        "command": str(args_dict["command"]),
        "task_priority": int(priority),
        "auto_fault_tolerance": False,
        "reserve_on_fail_ms": str(reserve_on_fail_ms),
        "description": description,
        "framework_config": [
            {
                "cpu": cpu,
                "gpu_count": gpu,
                "mem_gi": mem,
                "resource_spec_price": spec_price,
                "image": str(args_dict["image"]),
                "image_type": str(args_dict.get("image_type") or "SOURCE_PRIVATE"),
                "instance_count": int(args_dict.get("instances") or 1),
                "shm_gi": int(args_dict.get("shm") or 64),
            }
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit-json", required=True, type=Path, help="Path to qz_submit_*.json")
    parser.add_argument("--description", default="post-distill-plasticity GPU probe job")
    parser.add_argument("--project-id", default=None, help="Override preferred project_id")
    parser.add_argument("--priority", type=int, default=None, help="Override task_priority")
    parser.add_argument("--fallback-low-priority", action="store_true", default=True)
    parser.add_argument("--reserve-on-fail-ms", default="7200000")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    submit_cfg = json.loads(args.submit_json.read_text(encoding="utf-8"))
    out_dir = args.submit_json.resolve().parent
    lock_path = out_dir / ".qz_submit.lock"

    from qzcli.api import QzAPIError, get_api
    from qzcli.priority import is_priority_rejection
    from qzcli.store import JobRecord, get_store

    with lock_path.open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        api = get_api()
        api.ensure_authenticated(probe=False)

        selected_proj, all_budgets = select_funded_project(
            api, preferred_project_id=args.project_id or submit_cfg.get("project")
        )
        project_id = selected_proj["id"]
        workspace_id = str(submit_cfg["workspace"])
        cg_id = str(submit_cfg["compute_group"])
        spec = resolve_live_spec(
            api,
            workspace_id,
            cg_id,
            str(submit_cfg.get("spec") or ""),
            int(submit_cfg.get("gpu_count") or 1),
        )
        priority = int(args.priority if args.priority is not None else submit_cfg.get("priority", 4))

        payload = build_v2_payload(
            submit_cfg,
            project_id=project_id,
            spec=spec,
            priority=priority,
            description=args.description,
            reserve_on_fail_ms=args.reserve_on_fail_ms,
        )
        atomic_write_json(out_dir / "qz_payload_resolved.json", payload)

        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "selected_project": selected_proj,
                        "payload": payload,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0

        existing_id = find_existing_job(api, workspace_id, payload["name"], payload["command"])
        reused = False
        if existing_id:
            job_id = existing_id
            reused = True
        else:
            try:
                created = api.create_job_v2("", payload)
            except QzAPIError as exc:
                if args.fallback_low_priority and is_priority_rejection(str(exc)) and priority > 1:
                    print(
                        f"[WARN] Priority {priority} rejected by spec; retrying with low priority=1...",
                        file=sys.stderr,
                        flush=True,
                    )
                    priority = 1
                    payload["task_priority"] = 1
                    atomic_write_json(out_dir / "qz_payload_resolved.json", payload)
                    created = api.create_job_v2("", payload)
                else:
                    raise
            job_id = str(created.get("job_id") or "")
            if not job_id:
                raise RuntimeError(f"CreateJobConsole returned no job_id: {created}")

        detail = api.get_job_detail(job_id)
        job_url = f"{api.base_url}/jobs/distributedTrainingDetail/{job_id}?spaceId={workspace_id}"

        if not reused:
            get_store().add(
                JobRecord(
                    job_id=job_id,
                    name=payload["name"],
                    status=str(detail.get("status") or "job_pending"),
                    workspace_id=workspace_id,
                    project_id=project_id,
                    source="pdp_submit_qz_job",
                    command=payload["command"],
                    url=job_url,
                    instance_count=int(payload["framework_config"][0]["instance_count"]),
                    priority_level=str(detail.get("priority_level") or priority),
                    gpu_count=int(payload["framework_config"][0]["gpu_count"]),
                    gpu_type=str(spec.get("gpu_type") or ""),
                    compute_group_name=str(detail.get("logic_compute_group_name") or ""),
                    project_name=str(detail.get("project_name") or selected_proj["name"]),
                )
            )

        receipt = {
            "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
            "reused_existing": reused,
            "job_id": job_id,
            "url": job_url,
            "name": detail.get("name") or payload["name"],
            "workspace_id": workspace_id,
            "project_id": detail.get("project_id") or project_id,
            "project_name": detail.get("project_name") or selected_proj["name"],
            "project_remain_budget": selected_proj["remain"],
            "compute_group_id": detail.get("logic_compute_group_id") or cg_id,
            "compute_group_name": detail.get("logic_compute_group_name"),
            "gpu_count": detail.get("gpu_count") or payload["framework_config"][0]["gpu_count"],
            "gpu_type": spec.get("gpu_type"),
            "requested_priority": priority,
            "priority_level": detail.get("priority_level"),
            "priority_name": detail.get("priority_name"),
            "status_raw": detail.get("status_raw") or detail.get("status"),
            "node_count": detail.get("node_count"),
            "reserve_on_fail_ms": detail.get("reserve_on_fail_ms"),
            "all_project_budgets": [
                {"id": b["id"], "name": b["name"], "remain": b["remain"]}
                for b in all_budgets
            ],
        }
        atomic_write_json(out_dir / "qz_job_receipt.json", receipt)
        print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
