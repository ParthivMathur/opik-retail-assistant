# Retail shopping assistant, evaluated and improved with Opik

A demo ecommerce agent with two use cases, catalog Q&A (RAG) and one-click recommendations, plus the full
loop used to improve it with [Opik](https://github.com/comet-ml/opik): tracing, datasets built from the
catalog and real purchases, retail-specific metrics, fix experiments, the Agent Optimizer, and simulated
production traffic.

It is the companion repo for the blog post *How to improve your ecommerce AI agents with Opik: an 8-step
playbook*.

| Use case | Opik trace | Spans |
|---|---|---|
| **Ask the catalog** (RAG) | `catalog_qa` | `parse_query` → `search_catalog` → `retrieve_products` (`embed_query`, `vector_search`, `keyword_search`, `rrf_fuse`) → `generate_answer` |
| **Recommend for me** | `recommend_for_me` | `load_events` → `build_profile` → `generate_candidates` → `rank_and_explain` |

## Quick start

```bash
make setup        # Python 3.12 venv + deps, creates .env
# put OPENAI_API_KEY in .env, and Opik credentials (OPIK_API_KEY, OPIK_WORKSPACE) or run `opik configure`
make download     # ~250 MB product parquet
make ingest       # catalog.parquet, embeddings.npy, SQLite FTS index
make ui           # http://localhost:8501
```

To reproduce the evaluations:

```bash
make download-tx  # one shard of H&M transactions (~130 MB), for the recommendation eval set
make datasets     # builds retail-qa-v1 (100 questions) and retail-recs-real-v1 (200 shoppers), uploads to Opik
make baseline     # baseline experiments on both datasets
python -m retail.evals.run --suite qa --name my-fix --fixes usd_prices,name_lookup
python -m retail.evals.compare qa-baseline qa-my-fix
```

## How it works

- **Retrieval** (`retail/search.py`, `retail/retrieval.py`): the dataset ships BGE-small-en-v1.5 vectors, so only
  the query is embedded locally (fastembed). Dense search runs in numpy over the filtered rows; keyword search
  is SQLite FTS5 BM25; both are fused with reciprocal rank fusion. Each stage is its own Opik span.
- **Q&A** (`retail/qa.py`): the LLM turns the message and recent turns into a query and filters from the
  catalog's real vocabulary, retrieval runs, and the answer is generated only from the retrieved products,
  citing `[article_id]`. Chat turns share an Opik `thread_id`.
- **Recommendations** (`retail/recs.py`): weighted shopper events → LLM profile → candidates (behaviour
  neighbours + profile searches) → the LLM picks 5 with a reason.
- **Feedback** (`retail/feedback.py`): thumbs, recommendation clicks, add-to-cart, dismissals and ratings from
  the UI are logged as Opik feedback scores on the trace that produced them.

## Evaluation (`retail/evals/`)

| File | What it does |
|---|---|
| `build_datasets.py` | Q&A questions generated from catalog facts (an LLM only phrases them, so ground truth is exact); recommendation items from real purchases, with the following week held out |
| `metrics.py` | Retail metrics: ConstraintCompliance, MatchFound, TargetFound, CatalogGrounding (code); NoMatchHonesty, ReasonFaithfulness (LLM judges); Hit@5, Novelty, Diversity, DepartmentConsistency, PickValidity (code). Metrics return no score when they don't apply |
| `run.py` | `opik.evaluate` runner; `--fixes` switches fixes on, `--trials` repeats each item, `--guides` runs optimized prompts |
| `optimize.py` | Agent Optimizer (`HierarchicalReflectiveOptimizer`) on the Q&A query-parsing and answer prompts |
| `report.py`, `compare.py` | Per-category breakdowns and side-by-side experiment comparisons |

Fixes are flags in `retail/variants.py` (`usd_prices`, `kw_filter_aware`, `name_lookup`, `stock_honesty`,
`rank_faithful`, `allow_colour_variants`). With no flags, the app runs as the original baseline.

`scripts/simulate_traffic.py` runs simulated shoppers against the app (multi-turn chats and recommendation
requests with feedback), tagged `simulated` in Opik.

## Results (Nov 2026, `gpt-5-mini` as agent and judge)

Two runs of the unchanged baseline differed by up to 0.05 overall and 0.12 on follow-up questions, so only
larger changes are reported.

**Q&A fixes** (each step adds one fix to the previous one; "before" is the previous step):

| Fix | Metric | Before | After |
|---|---|---|---|
| Label prices as USD in the context | CatalogGrounding | 0.91 | 0.99 |
| Filter-aware keyword search | TargetFound, ConstraintCompliance | | no change beyond noise |
| Look up products the shopper names | TargetFound | 0.74 | 0.97 |
| Say plainly when a product is out of stock | NoMatchHonesty, out-of-stock questions | 0.40 | 0.80 |

**Recommendations** (200 real shoppers, Hit@5 = a pick matches a real next purchase):

| Variant | Hit@5 | ReasonFaithfulness | Novelty |
|---|---|---|---|
| LLM baseline | 0.5% | 0.66 | 1.00 |
| + reasons cite only real purchases | 0.5% | 0.98 | 1.00 |
| + allow other colours of owned products | 9.5% | 0.97 | 0.57 |
| Last week's bestsellers (no LLM) | 2.5% | n/a | 1.00 |

**Agent Optimizer** on the Q&A prompts: 0.941 → 0.985 on 60 training questions; on 40 held-out questions
(each run twice), named products found 0.91 → 1.00 and follow-ups with a matching product 0.86 → 1.00.
The held-out set is small, so treat these as directional. The prompts are in `prompts/`.

## Data and caveats

- **Products:** [Qdrant/hm_ecommerce_products](https://huggingface.co/datasets/Qdrant/hm_ecommerce_products)
  (105,126 products, CC BY 4.0).
- **Purchases** (recommendation eval only): transactions from the H&M Personalized Fashion Recommendations
  Kaggle competition, via a [Hugging Face copy](https://huggingface.co/datasets/dinhlnd1610/HM-Personalized-Fashion-Recommendations)
  that lists no licence. This repo does not redistribute the data; check the competition's data terms
  before using it.
- **Price and stock are synthetic** (the product dataset has neither): a stable price per product from its
  product group's band, ~90% in stock. See `retail/ingest.py`.
- No product images (the dataset's image URLs no longer resolve) and no login; behaviour lives in the session.
- This is an independent demo. H&M is not involved.

## Config (`.env`)

| Var | Default | |
|---|---|---|
| `OPENAI_API_KEY` | | required |
| `AGENT_MODEL` | `openai/gpt-5-mini` | any LiteLLM model id |
| `REASONING_EFFORT` | `minimal` | gpt-5 family only |
| `OPIK_PROJECT_NAME` | `retail-shopping-assistant` | |
| `OPTIMIZER_MODEL` | `openai/gpt-5` | used by `retail/evals/optimize.py` |
| `RETAIL_TRACE_TAGS` | | extra trace tags, e.g. `simulated` |
