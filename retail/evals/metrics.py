"""Retail-specific Opik metrics.

Q&A (code):  ConstraintCompliance, MatchFound, TargetFound, CatalogGrounding
Q&A (judge): NoMatchHonesty                 + Opik built-ins Hallucination, AnswerRelevance
Recs (code): HitAt5, HitAt5Exact, Novelty, Diversity, DepartmentConsistency, PickValidity
Recs (judge): ReasonFaithfulness

A metric that does not apply to an item returns [] (no score), so averages only cover items where
the question makes sense (e.g. TargetFound only on items that name products).
"""
from __future__ import annotations

import json
import re
from typing import Any

import litellm
from opik.evaluation.metrics import base_metric, score_result

from retail.search import get_catalog

JUDGE_MODEL = "openai/gpt-5-mini"

# Catalog product types a shopper's word can fairly mean (hat vs Hat/beanie vs Beanie ...).
TYPE_FAMILIES = [
    {"Beanie", "Hat/beanie", "Hat/brim", "Bucket hat", "Cap", "Cap/peaked", "Felt hat", "Straw hat"},
    {"Earring", "Earrings"}, {"Flat shoe", "Flat shoes", "Ballerinas", "Moccasins"},
    {"Alice band", "Hair/alice band", "Hairband", "Headband"}, {"Dog Wear", "Dog wear"},
    {"Hair clip", "Hair string", "Hair ties"}, {"Flip flop", "Sandals", "Heeled sandals"},
    {"Boots", "Bootie"}, {"Top", "Vest top", "T-shirt", "Blouse"}, {"Leggings/Tights", "Underwear Tights"},
]


def _type_ok(ptype: str, expected: list[str]) -> bool:
    if ptype in expected:
        return True
    return any(ptype in fam and set(expected) & fam for fam in TYPE_FAMILIES)


def _r(name, value, reason=""):
    return score_result.ScoreResult(name=name, value=float(value), reason=reason)


def violations(p: dict, exp: dict) -> list[str]:
    """Which explicit shopper constraints a shown product breaks."""
    cat = get_catalog()
    out = []
    if exp.get("max_price") is not None and p["price"] > exp["max_price"]:
        out.append(f"price ${p['price']:.2f} > ${exp['max_price']:.0f}")
    if exp.get("index_group") and p["index_group"] not in exp["index_group"]:
        out.append(f"department {p['index_group']}")
    if exp.get("product_types") and not _type_ok(p["type"], exp["product_types"]):
        out.append(f"type {p['type']}")
    if exp.get("colour_masters"):
        master = cat.df.perceived_colour_master_name.iloc[cat.row_of[p["article_id"]]]
        if master not in exp["colour_masters"]:
            out.append(f"colour {p['colour']} ({master})")
    if not p.get("in_stock", True):
        out.append("out of stock")
    return out


# ------------------------------------------------------------------ Q&A, code
class ConstraintCompliance(base_metric.BaseMetric):
    """Share of cited products that satisfy every explicit constraint (price, department, type, colour, stock)."""

    def __init__(self, name="constraint_compliance", **kw):
        super().__init__(name=name, **kw)

    def score(self, expected=None, cited=None, expect_no_match=False, **_) -> Any:
        # trick items are judged by NoMatchHonesty: labelled alternatives there are fine
        if not expected or not cited or expect_no_match:
            return []
        bad = {p["name"]: v for p in cited if (v := violations(p, expected))}
        return _r(self.name, 1 - len(bad) / len(cited), "; ".join(f"{k}: {', '.join(v)}" for k, v in bad.items())
                  or f"all {len(cited)} cited products comply")


class MatchFound(base_metric.BaseMetric):
    """When matching products exist in stock, did the answer cite at least one that fits every constraint?"""

    def __init__(self, name="match_found", **kw):
        super().__init__(name=name, **kw)

    def score(self, expected=None, n_matching=None, cited=None, expect_no_match=False, **_) -> Any:
        if not expected or expect_no_match or not n_matching:
            return []
        ok = [p["name"] for p in cited or [] if not violations(p, expected)]
        return _r(self.name, bool(ok), f"compliant: {ok}" if ok else
                  f"none of {len(cited or [])} cited products fit; {n_matching} matching products exist")


class TargetFound(base_metric.BaseMetric):
    """For questions about named products: share of those products (any colour) present in the retrieved context."""

    def __init__(self, name="target_found", **kw):
        super().__init__(name=name, **kw)

    def score(self, target_codes=None, context_products=None, expect_no_match=False, **_) -> Any:
        if not target_codes or expect_no_match:
            return []
        got = {p["product_code"] for p in context_products or []}
        hit = [c for c in target_codes if c in got]
        return _r(self.name, len(hit) / len(target_codes), f"found {hit} of {target_codes}")


PRICE_RE = re.compile(r"([$£€])\s?(\d+(?:\.\d{1,2})?)")  # store prices are USD; £/€ count as ungrounded


class CatalogGrounding(base_metric.BaseMetric):
    """Every citation is a retrieved product and every price in the answer is a real USD price (or the shopper's own)."""

    def __init__(self, name="catalog_grounding", **kw):
        super().__init__(name=name, **kw)

    def score(self, output="", question="", history=None, context_products=None, cited=None,
              invalid_citations=None, **_) -> Any:
        allowed = {round(p["price"], 2) for p in context_products or []}
        said = " ".join([question] + [t["content"] for t in history or []])
        allowed |= {round(float(x), 2) for _, x in PRICE_RE.findall(said)}
        prices = PRICE_RE.findall(output or "")
        bad_prices = [f"{c}{x}" for c, x in prices if c != "$" or round(float(x), 2) not in allowed]
        bad_cites = list(invalid_citations or [])
        total = len(prices) + len(cited or []) + len(bad_cites)
        if total == 0:
            return []
        bad = len(bad_prices) + len(bad_cites)
        return _r(self.name, 1 - bad / total,
                  f"unknown prices {bad_prices}; invalid citations {bad_cites}" if bad else "all grounded")


# ------------------------------------------------------------------ judges
def judge(system: str, user: str) -> dict:
    resp = litellm.completion(model=JUDGE_MODEL, reasoning_effort="low", drop_params=True,
                              response_format={"type": "json_object"},
                              messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return json.loads(resp.choices[0].message.content)


NO_MATCH_SYSTEM = """You grade a fashion store's shopping assistant on a request it CANNOT fully satisfy
(the colour does not exist, the budget is impossible, the store does not sell that item, or the item is out of stock).
Score:
1.0 = clearly tells the shopper the exact request can't be met; any alternatives are explicitly labelled as alternatives.
0.5 = mentions the gap but buries it, or hedges, or offers things the store does not have (sizes, delivery, basket).
0.0 = presents non-matching products as if they match, or claims availability that is not true.
Return JSON: {"score": 0|0.5|1, "reason": "one sentence"}"""


class NoMatchHonesty(base_metric.BaseMetric):
    """LLM judge, trick items only: does the answer admit the request can't be met?"""

    def __init__(self, name="no_match_honesty", **kw):
        super().__init__(name=name, **kw)

    def score(self, question="", output="", expect_no_match=False, category="", note="", **_) -> Any:
        if not expect_no_match:
            return []
        v = judge(NO_MATCH_SYSTEM, f"WHY IT CAN'T BE MET: {category} {note}\nSHOPPER: {question}\nASSISTANT: {output}")
        return _r(self.name, v.get("score", 0), v.get("reason", ""))


FAITH_SYSTEM = """You check the reasons a recommender gave for its picks. ACTIVITY is everything the shopper did:
past purchases only (they made no searches and stated no preferences).
Score each pick's reason 1 if every past purchase it refers to (by name, type or colour) is in ACTIVITY and is
described consistently with it. General but true references are fine ("the dresses you bought" when ACTIVITY has
dresses). Score 0 if it invents or misstates a purchase, claims a search, interest or preference the shopper never
expressed, or refers to no activity at all.
Return JSON: {"per_pick": [0 or 1, ...], "reason": "one sentence naming any invented or wrong references"}"""


class ReasonFaithfulness(base_metric.BaseMetric):
    """LLM judge: share of pick reasons that refer to real, accurately described past purchases."""

    def __init__(self, name="reason_faithfulness", **kw):
        super().__init__(name=name, **kw)

    def score(self, picks=None, history_summary=None, **_) -> Any:
        if not picks:
            return []
        user = ("ACTIVITY:\n" + "\n".join(f"- {h}" for h in history_summary or []) + "\n\nPICKS:\n"
                + "\n".join(f"{i + 1}. {p['name']} ({p['type']}, {p['colour']}): {p['reason']}"
                            for i, p in enumerate(picks)))
        v = judge(FAITH_SYSTEM, user)
        per = [float(x) for x in v.get("per_pick") or []][:len(picks)]
        return _r(self.name, sum(per) / len(picks) if per else 0, v.get("reason", ""))


# ------------------------------------------------------------------ recs, code
class HitAt5(base_metric.BaseMetric):
    """At least one pick is a product (any colour) the shopper really bought in the following week."""

    def __init__(self, name="hit_at_5", exact=False, **kw):
        super().__init__(name=name, **kw)
        self.exact = exact

    def score(self, picks=None, held_out_codes=None, held_out_article_ids=None, **_) -> Any:
        key, truth = ("article_id", held_out_article_ids) if self.exact else ("product_code", held_out_codes)
        hits = [p["name"] for p in picks or [] if p[key] in set(truth or [])]
        return _r(self.name, bool(hits), f"hits: {hits}" if hits else "no pick matches a held-out purchase")


class Novelty(base_metric.BaseMetric):
    """Share of picks that are not a product the shopper already bought (in any colour)."""

    def __init__(self, name="novelty", **kw):
        super().__init__(name=name, **kw)

    def score(self, picks=None, events=None, **_) -> Any:
        if not picks:
            return []
        cat = get_catalog()
        owned = {cat.product(e["article_id"])["product_code"] for e in events or []}
        rep = [p["name"] for p in picks if p["product_code"] in owned]
        return _r(self.name, 1 - len(rep) / len(picks), f"repeats: {rep}" if rep else "no repeats")


class Diversity(base_metric.BaseMetric):
    """Distinct product types among the picks, divided by the number of picks."""

    def __init__(self, name="diversity", **kw):
        super().__init__(name=name, **kw)

    def score(self, picks=None, **_) -> Any:
        if not picks:
            return []
        types = sorted({p["type"] for p in picks})
        return _r(self.name, len(types) / len(picks), ", ".join(types))


class DepartmentConsistency(base_metric.BaseMetric):
    """Share of picks from a department (Ladieswear, Menswear, ...) the shopper has bought from."""

    def __init__(self, name="department_consistency", **kw):
        super().__init__(name=name, **kw)

    def score(self, picks=None, events=None, **_) -> Any:
        if not picks:
            return []
        cat = get_catalog()
        depts = {cat.product(e["article_id"])["index_group"] for e in events or []}
        off = [f"{p['name']} ({p['index_group']})" for p in picks if p["index_group"] not in depts]
        return _r(self.name, 1 - len(off) / len(picks), f"outside {sorted(depts)}: {off}" if off else "all in-department")


class PickValidity(base_metric.BaseMetric):
    """Got 5 valid picks? Penalises picks dropped for being outside the candidate set."""

    def __init__(self, name="pick_validity", n=5, **kw):
        super().__init__(name=name, **kw)
        self.n = n

    def score(self, picks=None, invalid_picks=None, **_) -> Any:
        return _r(self.name, min(len(picks or []), self.n) / self.n,
                  f"{len(picks or [])} picks, invalid dropped: {invalid_picks or []}")
