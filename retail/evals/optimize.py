"""Opik Agent Optimizer run for the catalog Q&A agent (query-parsing + answer prompts).

  .venv/bin/python -m retail.evals.optimize split            # create retail-qa-train (60) / retail-qa-test (40)
  .venv/bin/python -m retail.evals.optimize run [--max-trials 8] [--n-samples 30]

The optimizer rewrites only the *guide* text of the two prompts (retail/qa.py: PARSE_GUIDE_V1,
ANSWER_GUIDE_V1); the filter vocabulary and JSON output format stay fixed in code. Candidates are scored
on retail-qa-train with a composite of the retail metrics; the winner is saved to prompts/qa-optimized.json
and to the Opik prompt library. Test it on the held-out questions with:

  .venv/bin/python -m retail.evals.run --suite qa --dataset retail-qa-test --guides v1 --name test-v1
  .venv/bin/python -m retail.evals.run --suite qa --dataset retail-qa-test --guides prompts/qa-optimized.json --name test-optimized
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import opik
from opik.evaluation.metrics import score_result
from opik_optimizer import ChatPrompt, HierarchicalReflectiveOptimizer, OptimizableAgent

from retail import config, variants
from retail.evals import metrics as M
from retail.evals.build_datasets import QA_DATASET
from retail.qa import ANSWER_GUIDE_V1, PARSE_GUIDE_V1, answer_question
from retail.search import get_catalog

TRAIN, TEST = "retail-qa-train", "retail-qa-test"
QA_FIXES = ["usd_prices", "kw_filter_aware", "name_lookup", "stock_honesty"]
OPTIMIZER_MODEL = os.getenv("OPTIMIZER_MODEL", "openai/gpt-5")
PROMPTS_DIR = config.ROOT / "prompts"


# ------------------------------------------------------------------ split
def split() -> None:
    items = json.load(open(config.DATA_DIR / "evals" / f"{QA_DATASET}.json"))
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    rng = random.Random(7)
    train, test = [], []
    for cat, its in sorted(by_cat.items()):
        rng.shuffle(its)
        k = round(len(its) * 0.6)
        train += its[:k]
        test += its[k:]
    client = opik.Opik(project_name=config.OPIK_PROJECT)
    for name, rows, desc in [(TRAIN, train, "60 of retail-qa-v1, stratified by category: optimizer train split"),
                             (TEST, test, "40 of retail-qa-v1, stratified by category: held-out test split")]:
        ds = client.get_or_create_dataset(name, description=desc)
        ds.insert(rows)
        print(f"{name}: {len(rows)} items")


# ------------------------------------------------------------------ agent + objective
def guides_from(prompts: dict[str, ChatPrompt]) -> dict[str, str]:
    out = {}
    for key, p in prompts.items():
        msgs = p.get_messages() if hasattr(p, "get_messages") else [{"role": "system", "content": p.system}]
        out[key] = next(m["content"] for m in msgs if m["role"] == "system")
    return out


def run_with_guides(item: dict, guides: dict[str, str]) -> dict[str, Any]:
    r = answer_question(item["question"], history=item.get("history") or [], guides=guides)
    by_id = {p["article_id"]: p for p in r["context"]}
    return {"output": r["answer"], "cited": [by_id[a] for a in r["cited_ids"]], "context_products": r["context"],
            "invalid_citations": r["invalid_citations"], "relaxed_filters": r["relaxed_filters"]}


class RetailQAAgent(OptimizableAgent):
    def __init__(self, project_name: str | None = None):
        super().__init__(project_name=project_name)

    def invoke_agent(self, prompts: dict[str, ChatPrompt], dataset_item: dict[str, Any],
                     allow_tool_use: bool = False, seed: int | None = None) -> str:
        return json.dumps(run_with_guides(dataset_item, guides_from(prompts)), default=str)


_METRICS = [M.ConstraintCompliance(track=False), M.MatchFound(track=False), M.TargetFound(track=False),
            M.CatalogGrounding(track=False), M.NoMatchHonesty(track=False)]


def qa_objective(dataset_item: dict[str, Any], llm_output: str) -> score_result.ScoreResult:
    """Mean of the retail metrics that apply to this item; reasons are what the optimizer reflects on."""
    try:
        out = json.loads(llm_output)
    except (TypeError, json.JSONDecodeError):
        return score_result.ScoreResult(name="retail_qa_score", value=0.0, reason="agent output was not JSON")
    kwargs = {**dataset_item, **out}
    parts = []
    for m in _METRICS:
        res = m.score(**kwargs)
        if isinstance(res, score_result.ScoreResult):
            parts.append(res)
    if not parts:
        return score_result.ScoreResult(name="retail_qa_score", value=1.0, reason="no metric applies")
    value = sum(p.value for p in parts) / len(parts)
    reason = (f"[{dataset_item.get('category')}] Q: {dataset_item.get('question')} | "
              + " | ".join(f"{p.name}={p.value:.2f}: {p.reason}" for p in parts)
              + f" | full answer: {out.get('output', '')}")  # never truncate: run 1 misread clipping as a bug
    return score_result.ScoreResult(name="retail_qa_score", value=value, reason=reason)


# ------------------------------------------------------------------ run
def best_trial_guides(client: opik.Opik, optimization_id: str) -> dict[str, str] | None:
    """The highest-scoring trial's prompts, read from the optimization record in Opik (result.prompt can
    come back as the starting prompts)."""
    exps = client.rest_client.experiments.find_experiments(optimization_id=optimization_id, page=1, size=100).content
    scored = [(max((f.value for f in (e.feedback_scores or [])), default=-1), e) for e in exps]
    if not scored:
        return None
    _, best = max(scored, key=lambda x: x[0])
    prompt = ((best.metadata or {}).get("configuration") or {}).get("prompt") or {}
    return {k: next(m["content"] for m in v if m["role"] == "system") for k, v in prompt.items()} or None


def start_prompts() -> dict[str, ChatPrompt]:
    return {"parse": ChatPrompt(name="parse", system=PARSE_GUIDE_V1, user="{question}", model=config.AGENT_MODEL),
            "answer": ChatPrompt(name="answer", system=ANSWER_GUIDE_V1, user="{question}", model=config.AGENT_MODEL)}


def run(max_trials: int, n_samples: int | None) -> None:
    variants.set_fixes(QA_FIXES)
    get_catalog().embed_query("warm up")
    client = opik.Opik(project_name=config.OPIK_PROJECT)
    prompts = start_prompts()
    # skip_perfect_score=False: run 1 stopped after one trial because the default perfect_score is 0.95
    optimizer = HierarchicalReflectiveOptimizer(model=OPTIMIZER_MODEL, n_threads=6, batch_size=10,
                                                max_parallel_batches=3, seed=7, skip_perfect_score=False)
    result = optimizer.optimize_prompt(
        prompt=prompts, agent=RetailQAAgent(project_name=config.OPIK_PROJECT),
        dataset=client.get_dataset(TRAIN), metric=qa_objective, n_samples=n_samples,
        project_name=config.OPIK_PROJECT, max_trials=max_trials,
        experiment_config={"run": "qa-hrpo", "start": "v1 (qa-fix4-stock prompts)", "fixes": QA_FIXES,
                           "optimizer_model": OPTIMIZER_MODEL, "agent_model": config.AGENT_MODEL},
    )
    guides = best_trial_guides(client, result.optimization_id) or guides_from(prompts)
    PROMPTS_DIR.mkdir(exist_ok=True)
    (PROMPTS_DIR / "qa-v1.json").write_text(json.dumps(guides_from(prompts), indent=1))
    path = PROMPTS_DIR / "qa-optimized.json"
    path.write_text(json.dumps({**guides, "_meta": {
        "optimization_id": result.optimization_id, "initial_score": result.initial_score, "score": result.score,
        "llm_cost_total": getattr(result, "llm_cost_total", None), "optimizer_model": OPTIMIZER_MODEL}}, indent=1))
    for key, text in guides.items():  # prompt library: v1 then optimized, so the diff shows in Opik
        client.create_prompt(name=f"retail-qa-{key}", prompt=guides_from(prompts)[key], metadata={"version": "v1"})
        client.create_prompt(name=f"retail-qa-{key}", prompt=text,
                             metadata={"version": "optimized", "optimization_id": result.optimization_id})
    print(f"\nqa-hrpo: {result.initial_score:.3f} -> {result.score:.3f}   saved {path}")
    print(f"optimization id: {result.optimization_id}   LLM cost: ${getattr(result, 'llm_cost_total', 0) or 0:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "run"])
    ap.add_argument("--max-trials", type=int, default=8)
    ap.add_argument("--n-samples", type=int, default=None)
    a = ap.parse_args()
    split() if a.cmd == "split" else run(a.max_trials, a.n_samples)
    opik.flush_tracker()


if __name__ == "__main__":
    main()
