"""Log user feedback from the UI as Opik feedback scores on the trace that produced it."""
from __future__ import annotations

from functools import lru_cache

import opik

from retail import config


@lru_cache(maxsize=1)
def _client() -> opik.Opik:
    return opik.Opik(project_name=config.OPIK_PROJECT)


def log_score(trace_id: str | None, name: str, value: float, reason: str | None = None) -> bool:
    if not trace_id:
        return False
    score = {"id": trace_id, "name": name, "value": float(value)}
    if reason:
        score["reason"] = reason
    try:
        _client().log_traces_feedback_scores(scores=[score], project_name=config.OPIK_PROJECT)
        return True
    except Exception as exc:  # never break the UI over telemetry
        print(f"[feedback] failed to log {name} on {trace_id}: {exc}")
        return False
