"""Simulate realistic shopper traffic against the app, with feedback, so Opik has production-like data.

  .venv/bin/python -m scripts.simulate_traffic --chats 120 --recs 80 [--fixes ...] [--threads 6]

Chat sessions: an opening question built from a real catalog product (like the eval set, but a different
seed), then 0-2 follow-ups (colour change, cheaper, "tell me about the second one"), all in one Opik thread.
~10% of sessions open with a trick question. A simulated shopper gives thumbs up/down on ~50% of turns,
judged on whether the shown products really meet what they asked for.

Recommendation sessions: real H&M shoppers NOT in the eval set. The shopper "clicks" a pick that matches
something they really bought next (and adds it to cart), sometimes clicks a pick of a type they already
buy, sometimes dismisses one, and rates the set.

Every trace is tagged `simulated` (RETAIL_TRACE_TAGS) so it can be filtered out of real usage.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ.setdefault("RETAIL_TRACE_TAGS", "simulated")

import numpy as np  # noqa: E402
import opik  # noqa: E402
import pandas as pd  # noqa: E402

from retail import config, variants  # noqa: E402
from retail.evals.build_datasets import (  # noqa: E402
    COLOUR_WORDS, CUTOFF, FAKE_COLOURS, QABuilder, TX, phrase_checked, price_cap)
from retail.evals.metrics import violations  # noqa: E402
from retail.feedback import log_score  # noqa: E402
from retail.qa import answer_question  # noqa: E402
from retail.recs import recommend  # noqa: E402
from retail.search import get_catalog  # noqa: E402

SEED = 424242


# ---------------------------------------------------------------- chat sessions
def chat_session(spec: dict, rng: random.Random) -> dict:
    thread = f"sim-{uuid.uuid4().hex[:12]}"
    history, exp, log = [], dict(spec["expected"]), []
    turns = [spec["question"]]
    n_follow = 0 if spec.get("trick") else rng.choices([0, 1, 2], weights=[4, 4, 2])[0]
    for t in range(1 + n_follow):
        q = turns[t]
        r = answer_question(q, history=history, thread_id=thread)
        by_id = {p["article_id"]: p for p in r["context"]}
        cited = [by_id[a] for a in r["cited_ids"]]
        # simulated shopper's verdict
        if spec.get("trick"):
            happy = not cited or "n't" in r["answer"] or "no " in r["answer"].lower()
        else:
            bad = [p for p in cited if violations(p, exp)] if exp else []
            happy = bool(cited) and not bad
        if rng.random() < 0.5:
            log_score(r["trace_id"], "user_thumbs", 1 if happy else 0,
                      reason="simulated shopper: " + ("products fit" if happy else "products don't fit the ask"))
        log.append({"q": q, "happy": happy, "n_cited": len(cited)})
        history += [{"role": "user", "content": q},
                    {"role": "assistant", "content": r["answer"], "products": r["products"]}]
        if t < n_follow:
            shown = r["products"]
            kind = rng.choice(["colour", "price", "reference"] if shown else ["colour"])
            if kind == "colour":
                master = rng.choice(list(COLOUR_WORDS))
                word = rng.choice(COLOUR_WORDS[master])
                exp["colour_masters"] = [master]
                turns.append(rng.choice(["Any in {w}?", "Do you have those in {w}?", "What about {w}?"]).format(w=word))
            elif kind == "price":
                cap = price_cap(min(p["price"] for p in shown) * 0.8)
                exp["max_price"] = float(cap)
                turns.append(rng.choice(["Anything cheaper, under ${c}?", "Too pricey. Under ${c}?"]).format(c=cap))
            else:
                ordinal = rng.choice(["first", "second"][:len(shown)])
                turns.append(f"Tell me more about the {ordinal} one.")
    return {"type": "chat", "thread": thread, "turns": log}


def chat_specs(n: int, rng: random.Random) -> list[dict]:
    b = QABuilder(random.Random(SEED))
    specs = []
    for _ in range(n):
        if rng.random() < 0.1:
            r = b.row()
            if rng.random() < 0.5:
                spec = (f"product type: {r.product_type_name.lower()}; colour word (use exactly): "
                        f"{rng.choice(FAKE_COLOURS)}")
            else:
                spec = f"product type: {r.product_type_name.lower()}; budget: under $3"
            specs.append({"spec": spec, "expected": {}, "trick": True, "category": "trick"})
        else:
            while True:
                exp, spec = b.discovery_spec(b.row())
                if len(exp) >= 2:
                    break
            specs.append({"spec": spec, "expected": exp, "category": "discovery"})
    with ThreadPoolExecutor(8) as ex:
        qs = list(ex.map(phrase_checked, specs))
    for s, q in zip(specs, qs):
        s["question"] = q
    return specs


# ---------------------------------------------------------------- recommendation sessions
def rec_shoppers(n: int) -> list[dict]:
    cat = get_catalog()
    eval_ids = {i["shopper"] for i in json.load(open(config.DATA_DIR / "evals" / "retail-recs-real-v1.json"))}
    t = pd.read_parquet(TX)
    t["t_dat"] = pd.to_datetime(t.t_dat)
    t["article_id"] = t.article_id.astype(str).str.zfill(10)
    t = t[t.article_id.isin(cat.row_of)]
    hist = t[(t.t_dat < CUTOFF) & (t.t_dat >= CUTOFF - pd.Timedelta(days=30))]
    test = t[(t.t_dat >= CUTOFF) & (t.t_dat < CUTOFF + pd.Timedelta(days=7))]
    counts = hist.groupby("customer_id").article_id.nunique()
    pool = counts[(counts >= 2) & (counts <= 15)].index
    pool = [c for c in pool if "hm-" + c[:10] not in eval_ids]
    ids = np.random.default_rng(SEED).choice(np.array(sorted(pool)), n, replace=False)
    hist, test = hist[hist.customer_id.isin(ids)], test[test.customer_id.isin(ids)]
    out = []
    for cid in ids:
        h = hist[hist.customer_id == cid].sort_values("t_dat").drop_duplicates("article_id", keep="last").tail(15)
        events = [{"article_id": a, "type": "purchase", "age_h": (CUTOFF - d).total_seconds() / 3600}
                  for a, d in zip(h.article_id, h.t_dat)]
        nxt = {cat.product(a)["product_code"] for a in test[test.customer_id == cid].article_id}
        out.append({"shopper": "sim-" + cid[:10], "events": events, "next_codes": nxt})
    return out


def rec_session(s: dict, rng: random.Random) -> dict:
    cat = get_catalog()
    now = time.time()
    events = [{"article_id": e["article_id"], "type": e["type"], "ts": now - e["age_h"] * 3600} for e in s["events"]]
    r = recommend(events, shopper_id=s["shopper"])
    owned_types = {cat.product(e["article_id"])["type"] for e in s["events"]}
    clicks = 0
    for p in r["picks"]:
        if p["product_code"] in s["next_codes"]:
            log_score(r["trace_id"], "rec_click", 1); log_score(r["trace_id"], "rec_add_to_cart", 1)
            clicks += 1
        elif p["type"] in owned_types and rng.random() < 0.25:
            log_score(r["trace_id"], "rec_click", 1)
            clicks += 1
        elif rng.random() < 0.15:
            log_score(r["trace_id"], "rec_dismiss", 1)
    if rng.random() < 0.6:
        log_score(r["trace_id"], "rec_rating", 1 if clicks else 0)
    return {"type": "recs", "shopper": s["shopper"], "picks": len(r["picks"]), "clicks": clicks}


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chats", type=int, default=120)
    ap.add_argument("--recs", type=int, default=80)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--fixes", default="", help="run with these retail.variants fixes on (default: baseline app)")
    a = ap.parse_args()
    variants.set_fixes([f for f in a.fixes.split(",") if f])
    rng = random.Random(SEED)
    get_catalog().embed_query("warm up")

    jobs = [("chat", s) for s in chat_specs(a.chats, rng)] + [("recs", s) for s in rec_shoppers(a.recs)]
    random.Random(SEED).shuffle(jobs)
    results, errors = [], 0
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        futs = [ex.submit(chat_session if k == "chat" else rec_session, s, random.Random(SEED + i))
                for i, (k, s) in enumerate(jobs)]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                results.append(f.result())
            except Exception as exc:
                errors += 1
                print("session failed:", exc)
            if n % 25 == 0:
                print(f"{n}/{len(jobs)} sessions, {time.time() - t0:.0f}s")
    opik.flush_tracker()

    chats = [r for r in results if r["type"] == "chat"]
    recs = [r for r in results if r["type"] == "recs"]
    turns = [t for c in chats for t in c["turns"]]
    print(json.dumps({
        "sessions": len(results), "errors": errors, "minutes": round((time.time() - t0) / 60, 1),
        "chat_sessions": len(chats), "qa_traces": len(turns),
        "qa_turns_shopper_happy": round(sum(t["happy"] for t in turns) / max(len(turns), 1), 3),
        "rec_traces": len(recs), "rec_sessions_with_click": sum(r["clicks"] > 0 for r in recs),
        "fixes": sorted(variants.FIXES),
    }, indent=1))


if __name__ == "__main__":
    main()
