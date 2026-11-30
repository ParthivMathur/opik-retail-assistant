"""Hybrid product search: dense (BGE, numpy) + keyword (SQLite FTS5 BM25), fused with RRF.

Hard filters (index group, product group/type, colour, price, stock) are applied before
ranking, so a filtered query never returns an out-of-filter product.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from retail import config

FILTER_FIELDS = ("index_group_name", "product_group_name", "product_type_name",
                 "perceived_colour_master_name")
RRF_K = 60
STOPWORDS = set("a an and are for i in is it me of on or show the to with want need looking some any".split())


class Catalog:
    def __init__(self) -> None:
        for p in (config.CATALOG_PARQUET, config.EMBEDDINGS, config.FTS_DB, config.META_JSON):
            if not p.exists():
                raise FileNotFoundError(f"{p} missing. Run `make ingest` first.")
        self.df = pd.read_parquet(config.CATALOG_PARQUET)
        self.emb = np.load(config.EMBEDDINGS)
        self.meta = json.loads(config.META_JSON.read_text())
        self.row_of = {a: i for i, a in enumerate(self.df.article_id)}
        self._db = sqlite3.connect(config.FTS_DB, check_same_thread=False)
        self._db_lock = threading.Lock()
        self._embedder = None
        # lower-case lookup for normalising LLM-produced filter values
        self._vocab = {f: {v.lower(): v for v in self.meta[f]} for f in FILTER_FIELDS}
        self._cols = {f: self.df[f].to_numpy() for f in FILTER_FIELDS}
        self._price = self.df.price.to_numpy()
        self._stock = self.df.in_stock.to_numpy()
        self._code = self.df.product_code.to_numpy()

    # ---------- products ----------
    def product(self, article_id: str) -> dict[str, Any] | None:
        i = self.row_of.get(str(article_id))
        return None if i is None else self._row(i)

    def _row(self, i: int, **extra) -> dict[str, Any]:
        r = self.df.iloc[i]
        return {
            "article_id": r.article_id,
            "product_code": r.product_code,
            "name": r.prod_name,
            "type": r.product_type_name,
            "group": r.product_group_name,
            "colour": r.colour_group_name,
            "pattern": r.graphical_appearance_name,
            "index_group": r.index_group_name,
            "section": r.section_name,
            "description": r.detail_desc,
            "price": float(r.price),
            "in_stock": bool(r.in_stock),
            # image_url omitted: the dataset's S3 image bucket no longer exists (all URLs 404)
            **extra,
        }

    # ---------- embeddings ----------
    def embed_query(self, text: str) -> np.ndarray:
        if self._embedder is None:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(config.EMBED_MODEL)
        v = next(iter(self._embedder.embed([config.BGE_QUERY_PREFIX + text]))).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-12)

    # ---------- filters ----------
    def normalise_filters(self, filters: dict | None) -> tuple[dict, list[str]]:
        """Map LLM filter values onto the real vocabulary; return (clean, dropped)."""
        clean, dropped = {}, []
        for k, v in (filters or {}).items():
            if v in (None, "", [], "any"):
                continue
            if k in FILTER_FIELDS:
                vals = v if isinstance(v, list) else [v]
                ok = [self._vocab[k][str(x).lower()] for x in vals if str(x).lower() in self._vocab[k]]
                bad = [x for x in vals if str(x).lower() not in self._vocab[k]]
                dropped += [f"{k}={x}" for x in bad]
                if ok:
                    clean[k] = ok
            elif k in ("min_price", "max_price"):
                try:
                    clean[k] = float(v)
                except (TypeError, ValueError):
                    dropped.append(f"{k}={v}")
            elif k == "in_stock_only":
                clean[k] = bool(v)
            else:
                dropped.append(f"{k}={v}")
        return clean, dropped

    def mask(self, filters: dict) -> np.ndarray:
        m = np.ones(len(self.df), dtype=bool)
        for f in FILTER_FIELDS:
            if f in filters:
                m &= np.isin(self._cols[f], filters[f])
        if "min_price" in filters:
            m &= self._price >= filters["min_price"]
        if "max_price" in filters:
            m &= self._price <= filters["max_price"]
        if filters.get("in_stock_only", True):
            m &= self._stock
        return m

    # ---------- retrieval ----------
    def _keyword(self, query: str, limit: int = 300) -> list[int]:
        words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOPWORDS]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        with self._db_lock:
            rows = self._db.execute(
                "SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, 5.0, 2.0, 1.0) LIMIT ?",
                (match, limit),
            ).fetchall()
        return [r[0] - 1 for r in rows]

    def _dense(self, qvec: np.ndarray, m: np.ndarray, limit: int = 300) -> list[int]:
        idx = np.flatnonzero(m)
        if idx.size == 0:
            return []
        scores = self.emb[idx] @ qvec
        k = min(limit, idx.size)
        top = np.argpartition(-scores, k - 1)[:k]
        return idx[top[np.argsort(-scores[top])]].tolist()

    def hybrid_search(self, query: str, filters: dict | None = None, k: int = 8,
                      exclude_codes: set[str] | None = None, per_code: int = 1) -> list[dict]:
        filters = filters or {}
        m = self.mask(filters)
        dense = self._dense(self.embed_query(query), m)
        kw = [i for i in self._keyword(query) if m[i]]
        return self._fuse([dense, kw], k, exclude_codes, per_code)

    def similar_to(self, vec: np.ndarray, filters: dict | None = None, k: int = 50,
                   exclude_codes: set[str] | None = None) -> list[dict]:
        vec = vec / (np.linalg.norm(vec) + 1e-12)
        return self._fuse([self._dense(vec, self.mask(filters or {}), 400)], k, exclude_codes, 1)

    def _fuse(self, ranked_lists, k, exclude_codes, per_code) -> list[dict]:
        score: dict[int, float] = {}
        for lst in ranked_lists:
            for rank, i in enumerate(lst):
                score[i] = score.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        out, seen = [], {}
        for i in sorted(score, key=score.get, reverse=True):
            code = self._code[i]
            if exclude_codes and code in exclude_codes:
                continue
            if seen.get(code, 0) >= per_code:
                continue
            seen[code] = seen.get(code, 0) + 1
            out.append(self._row(i, score=round(score[i], 5)))
            if len(out) >= k:
                break
        return out

    def vector_of(self, article_id: str) -> np.ndarray | None:
        i = self.row_of.get(str(article_id))
        return None if i is None else self.emb[i]


_lock = threading.Lock()


@lru_cache(maxsize=1)
def _catalog() -> Catalog:
    return Catalog()


def get_catalog() -> Catalog:
    with _lock:
        return _catalog()
