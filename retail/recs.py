"""Use case 2: "Recommend for me" from the shopper's session behaviour.

Trace `recommend_for_me`:
  load_events (general)        session events -> products, weights
  build_profile (llm)          LLM summary: interests, groups, colours, price band, search ideas
  generate_candidates (tool)   behaviour-vector neighbours + profile searches; excludes seen items
  rank_and_explain (llm)       top 5 with a reason grounded in the shopper's events
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import opik
from opik import opik_context

from retail import config, variants
from retail.llm import chat_json
from retail.retrieval import retrieve_products, vector_search
from retail.search import get_catalog

EVENT_WEIGHT = {"purchase": 3.0, "cart": 2.0, "like": 2.0, "view": 1.0}
N_PICKS = 5
MAX_CANDIDATES = 40
MAX_PER_TYPE = 4

PROFILE_SYSTEM = """You summarise an online fashion shopper's recent behaviour into a short profile.
Return JSON:
{"summary": "one sentence", "interests": ["..."], "index_groups": ["values from: %s"],
 "colours": ["..."], "price_band": "e.g. $10-30", "search_ideas": ["2-3 short product searches for things they'd likely want next"]}
Weigh purchases and carts above views. Search ideas should complement what they have, not duplicate it."""

RANK_SYSTEM = """You pick personalised recommendations for an online fashion shopper.
Choose exactly %d products from CANDIDATES (use their article_id exactly). Rules:
- Fit the shopper's profile and recent activity; prefer variety (not 5 of the same type).
- Each reason is one short sentence that points to their actual activity, e.g. "Goes with the black jeans you bought".
- based_on lists the article_ids from ACTIVITY that the reason refers to.
Return JSON: {"picks": [{"article_id": "...", "reason": "...", "based_on": ["..."]}]}"""

# fix rank_faithful: no profile in the prompt (its "search ideas" leaked into reasons as fake searches)
RANK_FAITHFUL_SYSTEM = """You pick personalised recommendations for an online fashion shopper.
Choose exactly %d products from CANDIDATES (use their article_id exactly). Rules:
- Fit the shopper's ACTIVITY; prefer variety (not 5 of the same type).
- Each reason is one short sentence naming a specific item in ACTIVITY and what the shopper did with it
  (bought, viewed, liked, added to cart), e.g. "Goes with the black Slim jeans you bought".
- Only mention items in ACTIVITY. Never mention searches, interests, preferences, styles or price bands:
  the shopper did not state any.
- based_on lists the article_ids from ACTIVITY that the reason refers to.%s
Return JSON: {"picks": [{"article_id": "...", "reason": "...", "based_on": ["..."]}]}"""
COLOUR_VARIANT_RULE = """
- A candidate marked colour_variant_of is another colour of something they bought; shoppers often re-buy
  favourites, so one such pick is welcome when it fits."""


@opik.track(name="load_events", type="general")
def load_events(events: list[dict]) -> list[dict]:
    cat = get_catalog()
    now = time.time()
    out = []
    for e in events[-50:]:
        p = cat.product(e["article_id"])
        if not p:
            continue
        age_h = max(0.0, (now - e.get("ts", now)) / 3600)
        out.append({"event": e["type"], "weight": EVENT_WEIGHT.get(e["type"], 1.0) * 0.98 ** age_h,
                    "article_id": p["article_id"], "product_code": p["product_code"], "name": p["name"],
                    "type": p["type"], "colour": p["colour"], "index_group": p["index_group"],
                    "section": p["section"], "price": p["price"]})
    return out


@opik.track(name="build_profile", type="general")
def build_profile(activity: list[dict]) -> dict[str, Any]:
    groups = get_catalog().meta["index_group_name"]
    slim = [{k: a[k] for k in ("event", "name", "type", "colour", "index_group", "section", "price")} for a in activity]
    return chat_json([{"role": "system", "content": PROFILE_SYSTEM % groups},
                      {"role": "user", "content": "ACTIVITY (oldest first):\n" + json.dumps(slim, indent=1)}],
                     name="build_profile_llm")


@opik.track(name="generate_candidates", type="tool", capture_output=False)
def generate_candidates(activity: list[dict], profile: dict) -> list[dict]:
    cat = get_catalog()
    seen_codes = {a["product_code"] for a in activity}
    groups, _ = cat.normalise_filters({"index_group_name": profile.get("index_groups") or []})

    # (a) neighbours of the weighted behaviour vector
    vecs = [(cat.vector_of(a["article_id"]), a["weight"]) for a in activity]
    centroid = np.sum([v * w for v, w in vecs if v is not None], axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
    neighbour_rows = vector_search(centroid, cat.mask(groups), 400)
    pools = {"behaviour_neighbours": cat._fuse([neighbour_rows], 30, seen_codes, 1)}
    # (b) the profile's "what next" searches, each a traced retrieve_products span
    for q in (profile.get("search_ideas") or [])[:3]:
        pools[f"search:{q}"] = retrieve_products(q, groups, k=12, exclude_codes=seen_codes)

    # fix allow_colour_variants: other in-stock colours of products they bought (most recent first)
    if variants.on("allow_colour_variants"):
        owned_ids = {a["article_id"] for a in activity}
        var, done = [], set()
        for a in reversed(activity):
            code = a["product_code"]
            if code in done:
                continue
            done.add(code)
            rows = [i for i in np.flatnonzero(cat._code == code)
                    if cat._stock[i] and cat.df.article_id.iloc[i] not in owned_ids]
            if rows:
                var.append(cat._row(int(rows[0]), colour_variant_of=a["article_id"]))
        pools["colour_variants"] = var[:8]

    # round-robin merge for a mix of sources, cap per product type for diversity
    merged, codes, per_type = [], set(), {}
    lists = [[dict(p, source=src) for p in lst] for src, lst in pools.items()]
    for rank in range(max(map(len, lists), default=0)):
        for lst in lists:
            if rank >= len(lst):
                continue
            p = lst[rank]
            if p["product_code"] in codes or per_type.get(p["type"], 0) >= MAX_PER_TYPE:
                continue
            codes.add(p["product_code"])
            per_type[p["type"]] = per_type.get(p["type"], 0) + 1
            merged.append(p)
    merged = merged[:MAX_CANDIDATES]
    opik_context.update_current_span(
        output={"candidates": [{"article_id": c["article_id"], "name": c["name"], "type": c["type"],
                                "source": c["source"]} for c in merged]},
        metadata={"pool_sizes": {k: len(v) for k, v in pools.items()}, "n_candidates": len(merged)})
    return merged


@opik.track(name="rank_and_explain", type="general")
def rank_and_explain(activity: list[dict], profile: dict, candidates: list[dict]) -> dict[str, Any]:
    act = [{k: a[k] for k in ("article_id", "event", "name", "type", "colour", "price")} for a in activity]
    cand = [{k: c[k] for k in ("article_id", "name", "type", "colour", "pattern", "index_group", "price")}
            | ({"colour_variant_of": c["colour_variant_of"]} if c.get("colour_variant_of") else {})
            for c in candidates]
    if variants.on("rank_faithful"):
        rule = COLOUR_VARIANT_RULE if variants.on("allow_colour_variants") else ""
        system = RANK_FAITHFUL_SYSTEM % (N_PICKS, rule)
        user = f"ACTIVITY:\n{json.dumps(act, indent=1)}\n\nCANDIDATES:\n{json.dumps(cand, indent=1)}"
    else:
        system = RANK_SYSTEM % N_PICKS
        user = (f"PROFILE:\n{json.dumps(profile)}\n\nACTIVITY:\n{json.dumps(act, indent=1)}\n\n"
                f"CANDIDATES:\n{json.dumps(cand, indent=1)}")
    return chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}],
                     name="rank_and_explain_llm")


@opik.track(name="recommend_for_me")
def recommend(events: list[dict], shopper_id: str = "anonymous") -> dict[str, Any]:
    """Entry point used by the UI and by evaluation scripts. `events`: [{article_id, type, ts}]."""
    opik_context.update_current_trace(tags=["recommend_for_me", *config.EXTRA_TAGS], metadata={"shopper_id": shopper_id,
                                                                           "n_events": len(events),
                                                                           "fixes": sorted(variants.FIXES)})
    activity = load_events(events)
    if not activity:
        trace = opik_context.get_current_trace_data()
        return {"picks": [], "profile": None, "cold_start": True, "trace_id": trace.id if trace else None}

    profile = build_profile(activity)
    candidates = generate_candidates(activity, profile)
    ranked = rank_and_explain(activity, profile, candidates)

    by_id = {c["article_id"]: c for c in candidates}
    activity_ids = {a["article_id"] for a in activity}
    picks, invalid = [], []
    for pk in ranked.get("picks") or []:
        aid = str(pk.get("article_id"))
        if aid not in by_id or any(p["article_id"] == aid for p in picks):
            invalid.append(aid)
            continue
        based_on = [b for b in pk.get("based_on") or [] if b in activity_ids]
        picks.append(dict(by_id[aid], reason=pk.get("reason", ""), based_on=based_on))
    picks = picks[:N_PICKS]

    opik_context.update_current_trace(metadata={"invalid_picks": invalid, "n_picks": len(picks),
                                                "fixes": sorted(variants.FIXES),
                                                "profile_summary": profile.get("summary")})
    trace = opik_context.get_current_trace_data()
    return {"picks": picks, "profile": profile, "cold_start": False, "invalid_picks": invalid,
            "trace_id": trace.id if trace else None}
