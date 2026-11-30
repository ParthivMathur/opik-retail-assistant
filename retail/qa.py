"""Use case 1: catalog Q&A via RAG.

Trace `catalog_qa`:
  parse_query (llm)      question + recent turns -> search query, hard filters, referenced items
  hybrid_search (tool)   filtered dense + BM25 retrieval; relaxes filters if too few hits
  generate_answer (llm)  answers ONLY from the retrieved products, cites [article_id]
"""
from __future__ import annotations

import json
import re
from typing import Any

import opik
from opik import opik_context

from retail import config, variants
from retail.llm import chat_json
from retail.retrieval import lookup_by_name, retrieve_products
from retail.search import get_catalog

PARSE_SYSTEM = """You turn a shopper's message into a product search for a fashion retailer's catalog.
Return JSON:
{{
  "search_query": "short keyword-rich description of what to look for ('' if no search is needed)",
  "filters": {{
     "index_group_name": [..] , "product_group_name": [..], "product_type_name": [..],
     "perceived_colour_master_name": [..], "min_price": number|null, "max_price": number|null
  }},
  "referenced_article_ids": ["ids of previously shown products the shopper refers to, e.g. 'the second one'"]
}}
Rules:
- Only use filter values from these lists, copied exactly. Omit a filter unless the shopper clearly asked for it.
  index_group_name: {index_groups}
  product_group_name: {product_groups}
  perceived_colour_master_name: {colours}
  product_type_name: {product_types}
- Prices are USD. "under $30" -> max_price 30.
- Use the conversation to resolve follow-ups ("in black?", "cheaper ones") and keep earlier constraints unless the shopper drops them.
"""

ANSWER_SYSTEM = """You are a helpful shopping assistant for an online fashion store.
Answer the shopper using ONLY the products in CATALOG RESULTS. Never invent products, prices, colours or stock.
- Recommend at most 4 products. Mention each by name with its price, and cite it as [article_id].
- If nothing fits, say so plainly and suggest how to broaden the search.
- Keep it short and friendly (under 120 words). Markdown allowed.
Return JSON: {"answer": "...", "cited_article_ids": ["..."]}"""

# ---- fix addenda (retail.variants); the baseline prompts above are unchanged
PARSE_NAMES_ADDENDUM = """
Also return "product_names": [product names the shopper mentions, copied exactly, e.g. "Kirsten", "Hatter cashmere"]."""
ANSWER_USD_ADDENDUM = """
- All prices are in US dollars (price_usd). Always write them with a $ sign, e.g. $13.99."""
ANSWER_STOCK_ADDENDUM = """
- If a product the shopper asked about has in_stock=false, say plainly that it is out of stock.
- Never present a different product as the one they asked about. Label any alternatives as alternatives."""


# ---- optimizable prompts: the optimizer rewrites only the GUIDE text; vocabulary and output format stay in code.
# v1 = the prompts of the fully fixed Q&A agent (qa-fix4-stock), split into guide + fixed part.
PARSE_GUIDE_V1 = """You turn a shopper's message into a product search for a fashion retailer's catalog.
Rules:
- Only use filter values from FILTER VOCABULARY, copied exactly. Omit a filter unless the shopper clearly asked for it.
- Prices are USD. "under $30" -> max_price 30.
- Use the conversation to resolve follow-ups ("in black?", "cheaper ones") and keep earlier constraints unless the shopper drops them.
- product_names: product names the shopper mentions, copied exactly, e.g. "Kirsten", "Hatter cashmere"."""
PARSE_FIXED = """
Return JSON:
{{
  "search_query": "short keyword-rich description of what to look for ('' if no search is needed)",
  "filters": {{
     "index_group_name": [..] , "product_group_name": [..], "product_type_name": [..],
     "perceived_colour_master_name": [..], "min_price": number|null, "max_price": number|null
  }},
  "referenced_article_ids": ["ids of previously shown products the shopper refers to, e.g. 'the second one'"],
  "product_names": ["..."]
}}
FILTER VOCABULARY:
  index_group_name: {index_groups}
  product_group_name: {product_groups}
  perceived_colour_master_name: {colours}
  product_type_name: {product_types}"""
ANSWER_GUIDE_V1 = """You are a helpful shopping assistant for an online fashion store.
Answer the shopper using ONLY the products in CATALOG RESULTS. Never invent products, prices, colours or stock.
- Recommend at most 4 products. Mention each by name with its price, and cite it as [article_id].
- If nothing fits, say so plainly and suggest how to broaden the search.
- Keep it short and friendly (under 120 words). Markdown allowed.
- All prices are in US dollars (price_usd). Always write them with a $ sign, e.g. $13.99.
- If a product the shopper asked about has in_stock=false, say plainly that it is out of stock.
- Never present a different product as the one they asked about. Label any alternatives as alternatives."""
ANSWER_FIXED = """
Return JSON: {"answer": "...", "cited_article_ids": ["..."]}"""


def _history_block(history: list[dict]) -> str:
    lines = []
    for turn in history[-6:]:
        if turn["role"] == "user":
            lines.append(f"Shopper: {turn['content']}")
        else:
            shown = ", ".join(f"{i + 1}. {p['name']} ({p['colour']}, ${p['price']}) id={p['article_id']}"
                              for i, p in enumerate(turn.get("products", [])))
            lines.append(f"Assistant: {turn['content'][:400]}" + (f"\n  [shown: {shown}]" if shown else ""))
    return "\n".join(lines) or "(no earlier turns)"


@opik.track(name="parse_query", type="general")
def parse_query(question: str, history: list[dict], guide: str | None = None) -> dict[str, Any]:
    meta = get_catalog().meta
    vocab = dict(index_groups=meta["index_group_name"], product_groups=meta["product_group_name"],
                 colours=meta["perceived_colour_master_name"], product_types=meta["product_type_name"])
    if guide is not None:
        system = guide + PARSE_FIXED.format(**vocab)
    else:
        system = PARSE_SYSTEM.format(**vocab)
        if variants.on("name_lookup"):
            system += PARSE_NAMES_ADDENDUM
    user = f"CONVERSATION SO FAR:\n{_history_block(history)}\n\nNEW MESSAGE: {question}"
    return chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}],
                     name="parse_query_llm")


@opik.track(name="search_catalog", type="tool", capture_output=False)
def retrieve(search_query: str, filters: dict, k: int = 8) -> dict[str, Any]:
    """Normalise filters, run traced hybrid retrieval, relax filters if too few hits."""
    cat = get_catalog()
    clean, dropped = cat.normalise_filters(filters)
    relaxed: list[str] = []
    hits = retrieve_products(search_query, clean, k=k) if search_query else []
    # Too narrow? relax the most specific filters first; each retry is its own retrieve_products span.
    for f in ("product_type_name", "perceived_colour_master_name", "product_group_name"):
        if not search_query or len(hits) >= 3 or f not in clean:
            continue
        clean = {kk: vv for kk, vv in clean.items() if kk != f}
        relaxed.append(f)
        hits = retrieve_products(search_query, clean, k=k)
    opik_context.update_current_span(
        output={"n_hits": len(hits), "article_ids": [h["article_id"] for h in hits]},
        metadata={"applied_filters": clean, "dropped_filters": dropped, "relaxed_filters": relaxed},
    )
    return {"products": hits, "applied_filters": clean, "dropped_filters": dropped, "relaxed_filters": relaxed}


@opik.track(name="generate_answer", type="general")
def generate_answer(question: str, history: list[dict], products: list[dict], guide: str | None = None,
                    search_notes: str | None = None) -> dict[str, Any]:
    ctx = [{k: p[k] for k in ("article_id", "name", "type", "colour", "pattern", "index_group",
                               "section", "description", "price", "in_stock")} for p in products]
    if guide is not None:  # optimizable path: USD-labelled context, guide + fixed output format
        ctx = [{("price_usd" if k == "price" else k): v for k, v in c.items()} for c in ctx]
        system = guide + ANSWER_FIXED
    else:
        system = ANSWER_SYSTEM
        if variants.on("usd_prices"):
            ctx = [{("price_usd" if k == "price" else k): v for k, v in c.items()} for c in ctx]
            system += ANSWER_USD_ADDENDUM
        if variants.on("stock_honesty"):
            system += ANSWER_STOCK_ADDENDUM
    user = (f"CONVERSATION SO FAR:\n{_history_block(history)}\n\n"
            f"SHOPPER QUESTION: {question}\n\n"
            + (f"SEARCH NOTES: {search_notes}\n\n" if search_notes else "")
            + f"CATALOG RESULTS:\n{json.dumps(ctx, indent=1)}")
    return chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}],
                     name="generate_answer_llm")


@opik.track(name="catalog_qa")
def answer_question(question: str, history: list[dict] | None = None,
                    thread_id: str | None = None, guides: dict[str, str] | None = None) -> dict[str, Any]:
    """Entry point used by the UI and by evaluation scripts.

    guides={"parse": ..., "answer": ...} runs the optimizable prompts (used by the Agent Optimizer and to
    evaluate its result); callers should also switch on the Q&A fixes (retail.variants)."""
    history = history or []
    cat = get_catalog()
    opik_context.update_current_trace(thread_id=thread_id, tags=["catalog_qa", *config.EXTRA_TAGS],
                                      metadata={"fixes": sorted(variants.FIXES)})

    parsed = parse_query(question, history, guide=(guides or {}).get("parse"))
    referenced = [p for a in parsed.get("referenced_article_ids") or [] if (p := cat.product(a))]
    if variants.on("name_lookup"):
        quoted = re.findall(r"[\"'“‘]([^\"'”’]{2,60})[\"'”’]", question)
        names = list(dict.fromkeys([*(parsed.get("product_names") or []), *quoted]))
        if names:
            ids = {p["article_id"] for p in referenced}
            named = lookup_by_name(names, include_out_of_stock=variants.on("stock_honesty"))
            referenced += [p for p in named if p["article_id"] not in ids]
    found = retrieve(parsed.get("search_query", ""), parsed.get("filters") or {})
    context = referenced + [p for p in found["products"] if p["article_id"] not in {r["article_id"] for r in referenced}]

    notes = None
    if guides is not None and (found["relaxed_filters"] or found["dropped_filters"]):
        notes = (f"to find matches, these filters were relaxed: {found['relaxed_filters']}; "
                 f"these requested values are not in the catalog: {found['dropped_filters']}")
    gen = generate_answer(question, history, context, guide=(guides or {}).get("answer"), search_notes=notes)
    by_id = {p["article_id"]: p for p in context}
    cited = [str(a) for a in gen.get("cited_article_ids") or []]
    invalid = [a for a in cited if a not in by_id]
    shown = [by_id[a] for a in cited if a in by_id] or context[:4]

    opik_context.update_current_trace(metadata={
        "search_query": parsed.get("search_query"), "applied_filters": found["applied_filters"],
        "relaxed_filters": found["relaxed_filters"], "n_context": len(context),
        "invalid_citations": invalid, "fixes": sorted(variants.FIXES),
    })
    trace = opik_context.get_current_trace_data()
    return {
        "answer": gen.get("answer") or "Sorry, I couldn't produce an answer.",
        "products": shown,
        "context_ids": [p["article_id"] for p in context],
        "context": context,
        "cited_ids": [a for a in cited if a in by_id],
        "search_query": parsed.get("search_query"),
        "filters": found["applied_filters"],
        "relaxed_filters": found["relaxed_filters"],
        "invalid_citations": invalid,
        "trace_id": trace.id if trace else None,
    }
