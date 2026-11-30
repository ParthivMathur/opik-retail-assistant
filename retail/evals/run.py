"""Run an Opik experiment on the Q&A or recs dataset.

  .venv/bin/python -m retail.evals.run --suite qa   --name baseline [--n 5]
  .venv/bin/python -m retail.evals.run --suite recs --name baseline [--n 5]

--n runs the first N items only (a smoke test); the experiment name then gets a "-smoke" suffix.
"""
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache

import pandas as pd

import opik
from opik.evaluation.metrics import AnswerRelevance, Hallucination

from retail import config, variants
from retail.evals import metrics as M
from retail.evals.build_datasets import CUTOFF, QA_DATASET, RECS_DATASET, TX
from retail.qa import answer_question
from retail.recs import recommend
from retail.search import get_catalog

GUIDES: dict | None = None  # set by --guides: run the optimizable Q&A prompts

CTX_FIELDS = ("article_id", "name", "type", "colour", "index_group", "description", "price", "in_stock")


def qa_task(item: dict) -> dict:
    r = answer_question(item["question"], history=item.get("history") or [], guides=GUIDES)
    by_id = {p["article_id"]: p for p in r["context"]}
    hist = "".join(f"{t['role']}: {t['content']}\n" for t in item.get("history") or [])
    return {
        "input": (f"CONVERSATION:\n{hist}" if hist else "") + f"SHOPPER: {item['question']}",
        "output": r["answer"],
        "context": [json.dumps({k: p[k] for k in CTX_FIELDS}) for p in r["context"]],
        "context_products": r["context"],
        "cited": [by_id[a] for a in r["cited_ids"]],
        "invalid_citations": r["invalid_citations"],
        "filters": r["filters"], "relaxed_filters": r["relaxed_filters"],
    }


def recs_task(item: dict) -> dict:
    now = time.time()
    events = [{"article_id": e["article_id"], "type": e["type"], "ts": now - e["age_hours"] * 3600}
              for e in item["events"]]
    r = recommend(events, shopper_id=item["shopper"])
    return {
        "input": "\n".join(item["history_summary"]),
        "output": "\n".join(f"{p['name']} ({p['type']}, {p['colour']}): {p['reason']}" for p in r["picks"]),
        "picks": [{k: p[k] for k in ("article_id", "product_code", "name", "type", "colour", "index_group",
                                     "price", "reason", "based_on", "source")} for p in r["picks"]],
        "invalid_picks": r.get("invalid_picks") or [],
        "profile": r.get("profile"),
    }


@lru_cache(maxsize=1)
def _bestsellers() -> pd.DataFrame:
    """Units sold per product in the week before the cutoff, best first (one row per article)."""
    cat = get_catalog()
    t = pd.read_parquet(TX, columns=["t_dat", "article_id"])
    t["t_dat"] = pd.to_datetime(t.t_dat)
    t = t[(t.t_dat >= CUTOFF - pd.Timedelta(days=7)) & (t.t_dat < CUTOFF)]
    t["article_id"] = t.article_id.astype(str).str.zfill(10)
    counts = t.article_id.value_counts()
    counts = counts[counts.index.isin(cat.row_of)]
    df = pd.DataFrame({"article_id": counts.index, "units": counts.values})
    rows = df.article_id.map(cat.row_of)
    df["product_code"] = cat._code[rows]
    df["index_group"] = cat.df.index_group_name.to_numpy()[rows]
    df["in_stock"] = cat._stock[rows]
    return df[df.in_stock]


@opik.track(name="bestsellers_reference", type="tool")
def bestsellers_task(item: dict) -> dict:
    """Non-LLM reference: last week's top sellers in the shopper's departments, minus what they own."""
    cat = get_catalog()
    owned = [cat.product(e["article_id"]) for e in item["events"]]
    depts, codes = {p["index_group"] for p in owned}, {p["product_code"] for p in owned}
    best = _bestsellers()
    best = best[best.index_group.isin(depts) & ~best.product_code.isin(codes)].drop_duplicates("product_code")
    picks = [dict(cat.product(a), reason="Bestseller last week") for a in best.article_id.head(5)]
    return {"input": "\n".join(item["history_summary"]),
            "output": "\n".join(f"{p['name']} ({p['type']}, {p['colour']})" for p in picks),
            "picks": [{k: p[k] for k in ("article_id", "product_code", "name", "type", "colour", "index_group",
                                         "price", "reason")} for p in picks],
            "invalid_picks": []}


SUITES = {
    "qa": (QA_DATASET, qa_task, lambda: [
        M.ConstraintCompliance(), M.MatchFound(), M.TargetFound(), M.CatalogGrounding(), M.NoMatchHonesty(),
        Hallucination(model=M.JUDGE_MODEL), AnswerRelevance(model=M.JUDGE_MODEL, require_context=False)]),
    "recs": (RECS_DATASET, recs_task, lambda: [
        M.HitAt5(), M.HitAt5(name="hit_at_5_exact", exact=True), M.Novelty(), M.Diversity(),
        M.DepartmentConsistency(), M.PickValidity(), M.ReasonFaithfulness()]),
    "recs-bestsellers": (RECS_DATASET, bestsellers_task, lambda: [
        M.HitAt5(), M.HitAt5(name="hit_at_5_exact", exact=True), M.Novelty(), M.Diversity(),
        M.DepartmentConsistency(), M.PickValidity()]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=SUITES, required=True)
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fixes", default="", help="comma-separated retail.variants fixes; empty = baseline")
    ap.add_argument("--trials", type=int, default=1, help="runs per item (averages out LLM noise)")
    ap.add_argument("--dataset", help="override the suite's dataset, e.g. retail-qa-test")
    ap.add_argument("--guides", help="qa only: 'v1' or a prompts/*.json from the optimizer (turns on all Q&A fixes)")
    a = ap.parse_args()
    variants.set_fixes([f for f in a.fixes.split(",") if f])
    global GUIDES
    if a.guides:
        from retail.evals.optimize import QA_FIXES
        from retail.qa import ANSWER_GUIDE_V1, PARSE_GUIDE_V1
        GUIDES = ({"parse": PARSE_GUIDE_V1, "answer": ANSWER_GUIDE_V1} if a.guides == "v1" else
                  {k: v for k, v in json.load(open(a.guides)).items() if not k.startswith("_")})
        variants.set_fixes(QA_FIXES)

    get_catalog().embed_query("warm up")  # load the embedder once before threads start
    ds_name, task, metric_fn = SUITES[a.suite]
    ds_name = a.dataset or ds_name
    client = opik.Opik(project_name=config.OPIK_PROJECT)
    dataset = client.get_dataset(ds_name)
    name = f"{a.suite.split('-')[0]}-{a.name}" + ("-smoke" if a.n else "")
    res = opik.evaluate(
        dataset=dataset, task=task, scoring_metrics=metric_fn(), experiment_name=name,
        project_name=config.OPIK_PROJECT, nb_samples=a.n, task_threads=a.threads, trial_count=a.trials,
        experiment_config={"variant": a.name, "suite": a.suite, "agent_model": config.AGENT_MODEL,
                           "reasoning_effort": config.REASONING_EFFORT, "judge_model": M.JUDGE_MODEL,
                           "fixes": sorted(variants.FIXES), "guides": a.guides, "trials": a.trials,
                           "dataset": ds_name},
    )
    print(f"\nexperiment: {name}  id={res.experiment_id}  url={res.experiment_url}")
    opik.flush_tracker()


if __name__ == "__main__":
    main()
