"""Small verification run before the full experiments: 5 Q&A questions + 5 real H&M shoppers.

Real-purchase recs: a shopper's purchases in the 30 days before CUTOFF become their activity
(as `purchase` events, timestamps shifted so CUTOFF = now); what they bought in the 7 days after
CUTOFF is held out. Hit = a pick matches a held-out purchase (exact article, or same product_code).

Run: .venv/bin/python -m scripts.sample_run
"""
from __future__ import annotations

import time

import numpy as np
import opik
import pandas as pd

from retail import config
from retail.qa import answer_question
from retail.recs import recommend
from retail.search import get_catalog

TX = config.CATALOG_PARQUET.parent / "hm_tx" / "tx6.parquet"
CUTOFF = pd.Timestamp("2020-09-15")
HISTORY_DAYS, TEST_DAYS = 30, 7
N_SHOPPERS, SEED = 5, 7

QA = [
    {"q": "black slim jeans for men under $30", "max_price": 30, "group": "Menswear"},
    {"q": "navy linen shirt for men under $35", "max_price": 35, "group": "Menswear"},
    {"q": "a red dress for a party under $50", "max_price": 50, "group": None},
    {"q": "do you have purple raincoats for kids?", "max_price": None, "group": "Baby/Children"},
    {"q": "warm wool jumper for women under $40", "max_price": 40, "group": None},
]


def run_qa() -> None:
    print("\n=== Q&A sample ===")
    for case in QA:
        r = answer_question(case["q"], history=[], thread_id=f"sample-{abs(hash(case['q'])) % 10**8}")
        shown = r["products"]
        price_ok = all(case["max_price"] is None or p["price"] <= case["max_price"] for p in shown)
        group_ok = all(case["group"] is None or p["index_group"] == case["group"] for p in shown)
        print(f"\nQ: {case['q']}\n  filters={r['filters']} relaxed={r['relaxed_filters']} "
              f"invalid_citations={r['invalid_citations']}")
        for p in shown:
            print(f"  - {p['name']} | {p['type']} | {p['colour']} | ${p['price']:.2f} | {p['index_group']}")
        print(f"  price_ok={price_ok} group_ok={group_ok} trace={r['trace_id']}")


def sample_shoppers(cat) -> list[dict]:
    t = pd.read_parquet(TX)
    t["t_dat"] = pd.to_datetime(t.t_dat)
    t["article_id"] = t.article_id.astype(str).str.zfill(10)
    t = t[t.article_id.isin(cat.row_of)]
    hist = t[(t.t_dat < CUTOFF) & (t.t_dat >= CUTOFF - pd.Timedelta(days=HISTORY_DAYS))]
    test = t[(t.t_dat >= CUTOFF) & (t.t_dat < CUTOFF + pd.Timedelta(days=TEST_DAYS))]
    n_hist = hist.groupby("customer_id").article_id.nunique()
    eligible = n_hist[(n_hist >= 3) & (n_hist <= 15)].index.intersection(test.customer_id.unique())
    print(f"eligible shoppers: {len(eligible):,} (3-15 distinct purchases in {HISTORY_DAYS}d, >=1 in test week)")
    rng = np.random.default_rng(SEED)
    picks = rng.choice(np.array(sorted(eligible)), size=N_SHOPPERS, replace=False)
    now = time.time()
    out = []
    for cid in picks:
        h = hist[hist.customer_id == cid].sort_values("t_dat").drop_duplicates("article_id")
        events = [{"article_id": a, "type": "purchase",
                   "ts": now - (CUTOFF - d).total_seconds()} for a, d in zip(h.article_id, h.t_dat)]
        held = sorted(set(test[test.customer_id == cid].article_id))
        out.append({"shopper": "hm-" + cid[:8], "events": events, "held_out": held})
    return out


def run_recs() -> None:
    print("\n=== Recs sample (real H&M purchases) ===")
    cat = get_catalog()
    for s in sample_shoppers(cat):
        r = recommend(s["events"], shopper_id=s["shopper"])
        held_codes = {cat.product(a)["product_code"] for a in s["held_out"]}
        hist_codes = {cat.product(e["article_id"])["product_code"] for e in s["events"]}
        picks = r["picks"]
        exact = any(p["article_id"] in s["held_out"] for p in picks)
        code = any(p["product_code"] in held_codes for p in picks)
        repeat = sum(p["product_code"] in hist_codes for p in picks)
        print(f"\n{s['shopper']}: {len(s['events'])} past purchases, {len(s['held_out'])} held out")
        for e in s["events"][-5:]:
            p = cat.product(e["article_id"]); print(f"  bought: {p['name']} ({p['type']}, {p['colour']})")
        for a in s["held_out"][:5]:
            p = cat.product(a); print(f"  next:   {p['name']} ({p['type']}, {p['colour']})")
        for p in picks:
            print(f"  pick:   {p['name']} ({p['type']}, {p['colour']}) <- {p['reason']}")
        print(f"  hit_exact={exact} hit_product={code} repeats={repeat} invalid={r.get('invalid_picks')} "
              f"trace={r['trace_id']}")


if __name__ == "__main__":
    run_qa()
    run_recs()
    opik.flush_tracker()
