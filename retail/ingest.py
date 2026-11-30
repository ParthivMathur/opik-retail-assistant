"""Build the local catalog from the Qdrant/hm_ecommerce_products parquet.

Outputs (all under data/):
  catalog.parquet  product metadata + synthetic price/stock, row order == embeddings.npy
  embeddings.npy   float32 [n, 384] L2-normalised BGE-small vectors (precomputed in the dataset)
  catalog.db       SQLite FTS5 index for BM25 keyword search
  meta.json        filter vocabularies the query parser is allowed to use

The dataset has no price or stock, so both are synthesised deterministically:
price from the product's group (same price for every colour of a product),
stock ~90% in stock. The UI labels them as synthetic.
"""
import hashlib
import json
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from retail import config

KEEP = [
    "article_id", "product_code", "prod_name", "product_type_name", "product_group_name",
    "graphical_appearance_name", "colour_group_name", "perceived_colour_master_name",
    "department_name", "index_name", "index_group_name", "section_name",
    "garment_group_name", "detail_desc", "image_url",
]

# USD price bands per product group (synthetic).
PRICE_BANDS = {
    "Garment Upper body": (9.99, 49.99),
    "Garment Lower body": (14.99, 59.99),
    "Garment Full body": (19.99, 79.99),
    "Shoes": (19.99, 89.99),
    "Accessories": (4.99, 34.99),
    "Bags": (14.99, 59.99),
    "Underwear": (4.99, 29.99),
    "Underwear/nightwear": (9.99, 29.99),
    "Nightwear": (9.99, 34.99),
    "Swimwear": (9.99, 39.99),
    "Socks & Tights": (2.99, 14.99),
    "Cosmetic": (3.99, 19.99),
    "Items": (4.99, 24.99),
    "Furniture": (19.99, 79.99),
    "Garment and Shoe care": (2.99, 9.99),
    "Stationery": (1.99, 7.99),
    "Interior textile": (9.99, 39.99),
    "Fun": (2.99, 14.99),
}
DEFAULT_BAND = (9.99, 39.99)


def _h(s: str) -> float:
    """Stable 0..1 hash."""
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def synth_price(product_code: str, group: str) -> float:
    lo, hi = PRICE_BANDS.get(group, DEFAULT_BAND)
    raw = lo + _h(product_code) * (hi - lo)
    return round(np.floor(raw) + 0.99, 2)


def main() -> None:
    t0 = time.time()
    if not config.RAW_PARQUET.exists():
        sys.exit(f"Missing {config.RAW_PARQUET}. Run `make download` first.")

    print("Reading parquet ...")
    table = pq.read_table(config.RAW_PARQUET, columns=KEEP + ["dense_embedding"])
    emb = (
        table.column("dense_embedding").combine_chunks().flatten().to_numpy(zero_copy_only=False)
        .astype(np.float32).reshape(table.num_rows, -1)
    )
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    df = table.drop(["dense_embedding"]).to_pandas()
    df = df.reset_index(drop=True)
    print(f"  {len(df):,} products, embeddings {emb.shape}")

    df["price"] = [synth_price(c, g) for c, g in zip(df.product_code, df.product_group_name)]
    df["in_stock"] = [_h("stock" + a) > 0.10 for a in df.article_id]

    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(config.CATALOG_PARQUET, index=False)
    np.save(config.EMBEDDINGS, emb)

    print("Building FTS5 keyword index ...")
    if config.FTS_DB.exists():
        config.FTS_DB.unlink()
    con = sqlite3.connect(config.FTS_DB)
    con.execute(
        "CREATE VIRTUAL TABLE fts USING fts5(name, attrs, descr, tokenize='porter unicode61')"
    )
    rows = (
        (
            i + 1,  # rowid = row index + 1
            r.prod_name,
            " ".join([r.product_type_name, r.product_group_name, r.colour_group_name,
                      r.graphical_appearance_name, r.department_name, r.index_group_name,
                      r.section_name, r.garment_group_name]),
            r.detail_desc,
        )
        for i, r in enumerate(df.itertuples(index=False))
    )
    con.executemany("INSERT INTO fts(rowid, name, attrs, descr) VALUES (?,?,?,?)", rows)
    con.commit()
    con.close()

    meta = {
        "index_group_name": sorted(df.index_group_name.unique().tolist()),
        "product_group_name": sorted(df.product_group_name.unique().tolist()),
        "product_type_name": sorted(df.product_type_name.unique().tolist()),
        "perceived_colour_master_name": sorted(df.perceived_colour_master_name.unique().tolist()),
        "n_products": int(len(df)),
        "price_min": float(df.price.min()),
        "price_max": float(df.price.max()),
    }
    config.META_JSON.write_text(json.dumps(meta, indent=1))
    print(f"Done in {time.time() - t0:.0f}s -> {config.DATA_DIR}")


if __name__ == "__main__":
    main()
