"""Traced hybrid retrieval: the same algorithm as Catalog.hybrid_search, with each stage as its own
Opik span so a bad answer can be traced to the stage that caused it.

  retrieve_products (tool)
  ├─ embed_query    (general)  BGE-small query vector (output: dims + model, not the raw vector)
  ├─ vector_search  (tool)     cosine top-N over the rows that pass the hard filters
  ├─ keyword_search (tool)     SQLite FTS5 BM25 top-N, filtered to the same rows
  └─ rrf_fuse       (general)  reciprocal rank fusion + one-per-product-code dedupe

Catalog.hybrid_search (untraced) stays for the Browse tab and presets, so they don't create traces.
"""
from __future__ import annotations

import re
from typing import Any

import opik
from opik import opik_context

from retail import config, variants
from retail.search import get_catalog

TOP_N_PREVIEW = 10  # how many hits each stage shows in its span output
KW_FILTER_AWARE_POOL = 20000


def _preview(rows: list[int]) -> list[dict]:
    cat = get_catalog()
    out = []
    for rank, i in enumerate(rows[:TOP_N_PREVIEW]):
        r = cat.df.iloc[i]
        out.append({"rank": rank + 1, "article_id": r.article_id, "name": r.prod_name,
                    "type": r.product_type_name, "colour": r.colour_group_name, "price": float(r.price)})
    return out


@opik.track(name="embed_query", capture_output=False)
def embed_query(query: str):
    vec = get_catalog().embed_query(query)
    opik_context.update_current_span(
        output={"model": config.EMBED_MODEL, "dims": int(vec.shape[0]),
                "query_with_prefix": config.BGE_QUERY_PREFIX + query},
    )
    return vec


@opik.track(name="vector_search", type="tool", capture_input=False, capture_output=False)
def vector_search(qvec, mask, limit: int = 300) -> list[int]:
    cat = get_catalog()
    rows = cat._dense(qvec, mask, limit)
    opik_context.update_current_span(
        input={"rows_after_filters": int(mask.sum()), "limit": limit},
        output={"n_hits": len(rows), "top": _preview(rows)},
    )
    return rows


@opik.track(name="keyword_search", type="tool", capture_input=False, capture_output=False)
def keyword_search(query: str, mask, limit: int = 300) -> list[int]:
    cat = get_catalog()
    if variants.on("kw_filter_aware"):
        # fix: rank enough BM25 matches that the filters still leave `limit` of them
        raw = cat._keyword(query, KW_FILTER_AWARE_POOL)
        rows = [i for i in raw if mask[i]][:limit]
    else:
        raw = cat._keyword(query, limit)
        rows = [i for i in raw if mask[i]]
    opik_context.update_current_span(
        input={"query": query, "limit": limit, "filter_aware": variants.on("kw_filter_aware")},
        output={"n_matched": len(raw), "n_after_filters": len(rows), "top": _preview(rows)},
    )
    return rows


@opik.track(name="rrf_fuse", capture_input=False, capture_output=False)
def rrf_fuse(dense: list[int], keyword: list[int], k: int, exclude_codes=None, per_code: int = 1) -> list[dict]:
    cat = get_catalog()
    hits = cat._fuse([dense, keyword], k, exclude_codes, per_code)
    dpos = {i: n + 1 for n, i in enumerate(dense)}
    kpos = {i: n + 1 for n, i in enumerate(keyword)}
    row_of = cat.row_of
    opik_context.update_current_span(
        input={"n_dense": len(dense), "n_keyword": len(keyword), "k": k, "rrf_k": 60,
               "excluded_product_codes": len(exclude_codes or ())},
        output={"results": [{"article_id": h["article_id"], "name": h["name"], "rrf_score": h["score"],
                             "vector_rank": dpos.get(row_of[h["article_id"]]),
                             "keyword_rank": kpos.get(row_of[h["article_id"]])} for h in hits]},
    )
    return hits


@opik.track(name="retrieve_products", type="tool", capture_output=False, ignore_arguments=["exclude_codes"])
def retrieve_products(query: str, filters: dict | None = None, k: int = 8,
                      exclude_codes: set[str] | None = None) -> list[dict[str, Any]]:
    """Traced hybrid search. `filters` must already be normalised (Catalog.normalise_filters)."""
    cat = get_catalog()
    filters = filters or {}
    mask = cat.mask(filters)
    dense = vector_search(embed_query(query), mask)
    kw = keyword_search(query, mask)
    hits = rrf_fuse(dense, kw, k, exclude_codes)
    opik_context.update_current_span(output={"products": [
        {"article_id": h["article_id"], "name": h["name"], "type": h["type"], "colour": h["colour"],
         "price": h["price"], "in_stock": h["in_stock"]} for h in hits]})
    return hits


# ---------------------------------------------------------------- name lookup (fix: name_lookup)
def _name_rows(name: str) -> list[int]:
    """Rows whose product name matches `name`: exact (case-insensitive) first, else all name words via FTS."""
    cat = get_catalog()
    if not hasattr(cat, "_name_index"):
        idx: dict[str, list[int]] = {}
        for i, n in enumerate(cat.df.prod_name.str.lower().str.strip()):
            idx.setdefault(n, []).append(i)
        cat._name_index = idx
    rows = cat._name_index.get(name.lower().strip(), [])
    if rows:
        return rows
    words = re.findall(r"[a-z0-9]+", name.lower())
    if not words:
        return []
    match = "name : (" + " AND ".join(f'"{w}"' for w in words) + ")"
    with cat._db_lock:
        found = cat._db.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT 20",
                                (match,)).fetchall()
    return [r[0] - 1 for r in found]


@opik.track(name="lookup_by_name", type="tool", capture_output=False)
def lookup_by_name(names: list[str], include_out_of_stock: bool = False, per_name: int = 3) -> list[dict]:
    """Products the shopper named. One product (code) per name, up to `per_name` colours, in-stock first."""
    cat = get_catalog()
    out, seen = [], set()
    for name in names[:4]:
        rows = _name_rows(name)
        if not include_out_of_stock:
            rows = [i for i in rows if cat._stock[i]]
        if not rows:
            continue
        rows = sorted(rows, key=lambda i: (not cat._stock[i], i))
        code = cat._code[rows[0]]
        for i in [i for i in rows if cat._code[i] == code][:per_name]:
            aid = cat.df.article_id.iloc[i]
            if aid not in seen:
                seen.add(aid)
                out.append(cat._row(i, matched_name=name))
    opik_context.update_current_span(output={"products": [
        {"article_id": p["article_id"], "name": p["name"], "matched_name": p["matched_name"],
         "colour": p["colour"], "in_stock": p["in_stock"]} for p in out]})
    return out
