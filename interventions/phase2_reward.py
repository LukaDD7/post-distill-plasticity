"""Run the T4 symbolic verifier where its signal-based timeouts are available."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from dual_track_opd.training import t4_reward


# The reward manager invokes this callback from a thread pool. The spawned
# worker runs the original verifier on its own main thread.
_math_workers = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if (extra_info or {}).get("reward_type") != "math":
        return t4_reward.compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs)

    return _math_workers.submit(
        t4_reward.compute_score,
        data_source,
        solution_str,
        ground_truth,
        {"reward_type": "math"},
    ).result()
