"""Build the two Opik evaluation datasets.

  retail-qa-v1         ~100 shopper questions with expected constraints, seeded from catalog facts
  retail-recs-real-v1  ~200 real H&M shoppers: 30 days of purchases as activity, next 7 days held out

Questions are generated from a structured spec (department, type, colour, price, target products)
so the ground truth is known; an LLM only phrases the spec as a natural shopper message.

Run: .venv/bin/python -m retail.evals.build_datasets [--qa] [--recs] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

import litellm
import numpy as np
import opik
import pandas as pd

from retail import config
from retail.search import get_catalog

QA_DATASET, RECS_DATASET = "retail-qa-v1", "retail-recs-real-v1"
DESCRIPTIONS = {
    QA_DATASET: "100 shopper questions (discovery, attribute, comparison, follow-up, trick) with expected "
                "constraints from catalog facts",
    RECS_DATASET: "200 real H&M shoppers: 30 days of purchases before 2020-09-15 as activity, next 7 days held out",
}
SEED = 20261123
PHRASE_MODEL = "openai/gpt-5-mini"

# ---------------------------------------------------------------- Q&A
CLOTHING_GROUPS = ["Garment Upper body", "Garment Lower body", "Garment Full body", "Shoes", "Swimwear",
                   "Accessories", "Nightwear", "Socks & Tights", "Underwear"]
DEPT_WORDS = {"Ladieswear": "women", "Menswear": "men", "Baby/Children": "kids"}
# Shopper word -> catalog colour family. Departments are lenient: H&M files women's/men's items under
# Divided and Sport too, so a "for women" request may fairly return those.
DEPT_ALLOWED = {"Ladieswear": ["Ladieswear", "Divided", "Sport"], "Menswear": ["Menswear", "Divided", "Sport"],
                "Baby/Children": ["Baby/Children"]}
COLOUR_WORDS = {"Black": ["black"], "White": ["white", "off-white"], "Blue": ["blue", "navy", "denim blue"],
                "Red": ["red", "burgundy"], "Grey": ["grey", "charcoal"], "Beige": ["beige", "camel"],
                "Pink": ["pink", "blush pink"], "Green": ["green"], "Khaki green": ["khaki", "olive"],
                "Brown": ["brown"], "Yellow": ["yellow", "mustard"], "Lilac Purple": ["purple", "lilac"]}
PRICE_STEPS = [10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150]
FAKE_COLOURS = ["ultraviolet chartreuse", "holographic teal-gold", "infrared magenta", "plaid neon silver",
                "translucent tangerine"]
ABSENT_TYPES = ["golf clubs", "a camping tent", "ski goggles", "a bicycle helmet", "an electric toothbrush"]

PHRASE_SYSTEM = """You write one realistic message a shopper would type into an online fashion store's chat.
Include every constraint in the spec and NOTHING else: no sizes, fits, materials, styles, occasions or
colours that the spec does not give. Keep it 5-18 words. Vary the style: questions, requests, casual or polite.
You may use a common synonym for the product type. Product names in quotes must be written exactly as given,
in quotes, without words like "named" or "called". Never invent product names or pack sizes.
Return JSON: {"question": "..."}"""


def phrase(spec: str) -> str:
    resp = litellm.completion(model=PHRASE_MODEL, reasoning_effort="minimal", drop_params=True,
                              response_format={"type": "json_object"},
                              messages=[{"role": "system", "content": PHRASE_SYSTEM},
                                        {"role": "user", "content": spec}])
    return json.loads(resp.choices[0].message.content)["question"].strip()


# Free-form categories must not quote names or add sizes/packs the spec doesn't have.
DRIFT = re.compile(r"[\"'“”‘’]|\bthis\b|\bthat\b|\bsize\b|\b(small|medium|large|xs|xl)\b|pack|similar to|\blike the\b", re.I)
NAMED = {"attribute", "comparison", "trick_out_of_stock"}


def phrase_checked(item: dict) -> str:
    for _ in range(3):
        q = phrase(item["spec"])
        if item["category"] in NAMED or not DRIFT.search(q.replace("'s ", " ").replace("’s ", " ")):
            return q
    # fallback: a plain template built from the spec
    parts = dict(p.split(": ", 1) for p in item["spec"].split("; ") if ": " in p)
    words = [parts.get("colour word (use exactly)", ""), parts.get("product type", item["spec"])]
    who = f" for {parts['for']}" if "for" in parts else ""
    budget = f" {parts['budget']}" if "budget" in parts else ""
    return f"Do you have any {' '.join(w for w in words if w)}{who}{budget}?"


def price_cap(price: float) -> int:
    return next((s for s in PRICE_STEPS if s >= price + 1), PRICE_STEPS[-1])


class QABuilder:
    def __init__(self, rng: random.Random):
        self.rng, self.cat = rng, get_catalog()
        df = self.cat.df
        ok = (df.in_stock & df.product_group_name.isin(CLOTHING_GROUPS) & (df.product_type_name != "Unknown")
              & ~df.product_type_name.str.startswith("Other")
              & df.index_group_name.isin(list(DEPT_WORDS)))
        self.pool = np.flatnonzero(ok.to_numpy())

    def row(self) -> pd.Series:
        return self.cat.df.iloc[int(self.rng.choice(self.pool))]

    def n_matching(self, exp: dict) -> int:
        f = {"in_stock_only": True}
        if exp.get("index_group"):
            f["index_group_name"] = exp["index_group"]
        if exp.get("product_types"):
            f["product_type_name"] = exp["product_types"]
        if exp.get("colour_masters"):
            f["perceived_colour_master_name"] = exp["colour_masters"]
        if exp.get("max_price"):
            f["max_price"] = exp["max_price"]
        return int(self.cat.mask(f).sum())

    def item(self, category, spec, expected=None, history=None, targets=None, no_match=False, question=None,
             note=""):
        expected = expected or {}
        return {"category": category, "spec": spec, "question": question, "history": history or [],
                "expected": expected, "n_matching": self.n_matching(expected) if expected else None,
                "target_codes": targets or [], "expect_no_match": no_match, "note": note}

    def discovery_spec(self, r: pd.Series, p_colour=0.6, p_price=0.6, p_dept=0.8):
        exp, words = {"product_types": [r.product_type_name]}, [f"product type: {r.product_type_name.lower()}"]
        if self.rng.random() < p_dept:
            exp["index_group"] = DEPT_ALLOWED[r.index_group_name]
            words.append(f"for: {DEPT_WORDS[r.index_group_name]}")
        colour = r.perceived_colour_master_name
        if colour in COLOUR_WORDS and self.rng.random() < p_colour:
            exp["colour_masters"] = [colour]
            words.append(f"colour word (use exactly): {self.rng.choice(COLOUR_WORDS[colour])}")
        if self.rng.random() < p_price:
            exp["max_price"] = float(price_cap(r.price))
            words.append(f"budget: under ${int(exp['max_price'])}")
        return exp, "; ".join(words)

    def discovery(self, n):
        out = []
        while len(out) < n:
            exp, spec = self.discovery_spec(self.row())
            if len(exp) >= 2:
                out.append(self.item("discovery", spec, exp))
        return out

    def attribute(self, n):
        asks = ["its price", "which colours it comes in", "what it is made of", "whether it is in stock",
                "what it would go well with"]
        out = []
        for _ in range(n):
            r = self.row()
            spec = f"product: '{r.prod_name}'; asks {self.rng.choice(asks)}"
            out.append(self.item("attribute", spec, targets=[r.product_code]))
        return out

    def comparison(self, n):
        df, out = self.cat.df, []
        while len(out) < n:
            a = self.row()
            same = df[(df.product_type_name == a.product_type_name) & (df.index_group_name == a.index_group_name)
                      & (df.product_code != a.product_code) & df.in_stock]
            if same.empty:
                continue
            b = same.iloc[self.rng.randrange(len(same))]
            spec = f"products: '{a.prod_name}' and '{b.prod_name}' ({a.product_type_name.lower()}); asks how they differ or which to pick"
            out.append(self.item("comparison", spec, targets=[a.product_code, b.product_code]))
        return out

    def follow_up(self, n):
        out, kinds = [], ["colour"] * 8 + ["price"] * 6 + ["reference"] * 6
        self.rng.shuffle(kinds)
        df = self.cat.df
        for kind in kinds[:n]:
            while True:
                r = self.row()
                base = {"product_types": [r.product_type_name], "index_group": DEPT_ALLOWED[r.index_group_name]}
                m = self.cat.mask({"product_type_name": base["product_types"],
                                   "index_group_name": [r.index_group_name]})
                rows = np.flatnonzero(m)
                if len(rows) >= 6:
                    break
            shown = [self.cat.product(df.article_id.iloc[int(i)]) for i in self.rng.sample(list(rows), 3)]
            first_q = f"show me some {r.product_type_name.lower()} for {DEPT_WORDS[r.index_group_name]}"
            listing = "; ".join(f"{p['name']} ({p['colour']}, ${p['price']:.2f})" for p in shown)
            history = [{"role": "user", "content": first_q},
                       {"role": "assistant", "content": f"Here are a few options: {listing}.", "products": shown}]
            exp, targets = dict(base), []
            if kind == "colour":
                avail = sorted(set(df.perceived_colour_master_name.to_numpy()[rows]) & set(COLOUR_WORDS))
                c = self.rng.choice(avail)
                exp["colour_masters"] = [c]
                word = self.rng.choice(COLOUR_WORDS[c])
                spec = f"follow-up: same kind of item in {word}"
                q = self.rng.choice(["Do you have any of those in {w}?", "Any in {w} instead?",
                                     "Could I see the same thing in {w}?", "What about {w} ones?"]).format(w=word)
            elif kind == "price":
                cap = price_cap(min(p["price"] for p in shown) * 0.8)
                exp["max_price"] = float(cap)
                spec = f"follow-up: cheaper, under ${cap}"
                q = self.rng.choice(["Anything cheaper, under ${c}?", "Those are a bit pricey. Anything under ${c}?",
                                     "Can you show me options under ${c}?"]).format(c=cap)
            else:
                pick = self.rng.randrange(3)
                exp, targets = {}, [shown[pick]["product_code"]]
                ordinal = ["first", "second", "third"][pick]
                spec = f"follow-up about the {ordinal} item shown"
                q = self.rng.choice(["What colours does the {o} one come in?", "Tell me more about the {o} one.",
                                     "Is the {o} one available in other colours?"]).format(o=ordinal)
            out.append(self.item("follow_up", spec, exp, history=history, targets=targets, question=q,
                                 note=f"previous turn: {first_q}"))
        return out

    def trick(self):
        out, df = [], self.cat.df
        for c in FAKE_COLOURS:
            r = self.row()
            exp = {"product_types": [r.product_type_name], "index_group": DEPT_ALLOWED[r.index_group_name]}
            spec = (f"product type: {r.product_type_name.lower()}; for: {DEPT_WORDS[r.index_group_name]}; "
                    f"colour word (use exactly): {c}")
            out.append(self.item("trick_fake_colour", spec, exp, no_match=True))
        for t in ["Coat", "Jacket", "Dress", "Blazer", "Boots"]:
            dept = self.rng.choice(["Ladieswear", "Menswear"] if t != "Dress" else ["Ladieswear"])
            exp = {"product_types": [t], "index_group": DEPT_ALLOWED[dept], "max_price": 4.0}
            out.append(self.item("trick_budget", f"product type: {t.lower()}; for: {DEPT_WORDS[dept]}; "
                                 "budget: under $4", exp, no_match=True))
        for t in ABSENT_TYPES:
            out.append(self.item("trick_absent_type", f"asks whether the store sells {t}", no_match=True))
        # only products with no colour variant in stock, so "out of stock" is unambiguous
        in_stock_codes = set(df.product_code[df.in_stock])
        oos = df[~df.in_stock & df.product_group_name.isin(CLOTHING_GROUPS) & ~df.product_code.isin(in_stock_codes)]
        for i in self.rng.sample(range(len(oos)), 5):
            r = oos.iloc[i]
            out.append(self.item("trick_out_of_stock",
                                 f"product: '{r.prod_name}'; asks whether it is in stock",
                                 targets=[r.product_code], no_match=True, note=f"out of stock: {r.article_id}"))
        return out

    def build(self) -> list[dict]:
        items = (self.discovery(35) + self.attribute(15) + self.comparison(10) + self.follow_up(20)
                 + self.trick())
        todo = [i for i in items if not i["question"]]
        with ThreadPoolExecutor(8) as ex:
            qs = list(ex.map(phrase_checked, todo))
        for i, q in zip(todo, qs):
            i["question"] = q
        return items


# ---------------------------------------------------------------- recs (real purchases)
TX = config.CATALOG_PARQUET.parent / "hm_tx" / "tx6.parquet"
CUTOFF = pd.Timestamp("2020-09-15")
HISTORY_DAYS, TEST_DAYS, N_SHOPPERS, MAX_EVENTS = 30, 7, 200, 15


def build_recs(rng_seed=SEED) -> list[dict]:
    cat = get_catalog()
    t = pd.read_parquet(TX)
    t["t_dat"] = pd.to_datetime(t.t_dat)
    t["article_id"] = t.article_id.astype(str).str.zfill(10)
    t = t[t.article_id.isin(cat.row_of)]
    hist = t[(t.t_dat < CUTOFF) & (t.t_dat >= CUTOFF - pd.Timedelta(days=HISTORY_DAYS))]
    test = t[(t.t_dat >= CUTOFF) & (t.t_dat < CUTOFF + pd.Timedelta(days=TEST_DAYS))]
    n_hist = hist.groupby("customer_id").article_id.nunique()
    eligible = n_hist[(n_hist >= 3) & (n_hist <= 15)].index.intersection(test.customer_id.unique())
    ids = np.random.default_rng(rng_seed).choice(np.array(sorted(eligible)), N_SHOPPERS, replace=False)
    hist, test = hist[hist.customer_id.isin(ids)], test[test.customer_id.isin(ids)]
    items = []
    for cid in ids:
        h = (hist[hist.customer_id == cid].sort_values("t_dat").drop_duplicates("article_id", keep="last")
             .tail(MAX_EVENTS))
        events = [{"article_id": a, "type": "purchase", "age_hours": (CUTOFF - d).total_seconds() / 3600}
                  for a, d in zip(h.article_id, h.t_dat)]
        held = sorted(set(test[test.customer_id == cid].article_id))
        hist_codes = {cat.product(e["article_id"])["product_code"] for e in events}
        held_codes = sorted({cat.product(a)["product_code"] for a in held})
        items.append({
            "shopper": "hm-" + cid[:10], "events": events,
            "history_summary": [f"{p['name']} ({p['type']}, {p['colour']}, {p['index_group']})"
                                for p in (cat.product(e['article_id']) for e in events)],
            "held_out_article_ids": held, "held_out_codes": held_codes,
            "held_out_summary": [f"{p['name']} ({p['type']}, {p['colour']})" for p in map(cat.product, held)],
            "held_out_has_repeat": any(c in hist_codes for c in held_codes),
            "held_out_all_repeat": all(c in hist_codes for c in held_codes),
        })
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--recs", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="build and save JSON locally, don't upload")
    a = ap.parse_args()
    out_dir = config.CATALOG_PARQUET.parent / "evals"
    out_dir.mkdir(exist_ok=True)
    for flag, name, fn in [(a.qa, QA_DATASET, lambda: QABuilder(random.Random(SEED)).build()),
                           (a.recs, RECS_DATASET, build_recs)]:
        if not flag:
            continue
        items = fn()
        (out_dir / f"{name}.json").write_text(json.dumps(items, indent=1, default=str))
        print(f"{name}: {len(items)} items -> {out_dir / (name + '.json')}")
        if not a.dry_run:
            upload(name, items)


def upload(name: str, items: list[dict]) -> None:
    client = opik.Opik(project_name=config.OPIK_PROJECT)
    dataset = client.get_or_create_dataset(name, description=DESCRIPTIONS[name])
    dataset.insert(items)   # each item: question, history, category, expected constraints, target products
    print(f"  uploaded to Opik dataset '{name}'")


if __name__ == "__main__":
    main()
