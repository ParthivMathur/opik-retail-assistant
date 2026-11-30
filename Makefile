PY := .venv/bin/python
DATA_URL := https://huggingface.co/datasets/Qdrant/hm_ecommerce_products/resolve/main/hm_ecommerce_products_enriched.parquet
# H&M transactions (last shard: Jun 15 - Sep 22, 2020), used only for the recommendation eval set
TX_URL := https://huggingface.co/datasets/dinhlnd1610/HM-Personalized-Fashion-Recommendations/resolve/main/transactions/train-00006-of-00007.parquet

.PHONY: setup download download-tx ingest ui smoke datasets baseline simulate all

setup:            ## venv + deps (Python 3.12)
	python3.12 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt
	@test -f .env || cp .env.example .env

download:         ## fetch the H&M products parquet (~250 MB)
	mkdir -p data
	curl -L -o data/hm_products.parquet $(DATA_URL)

download-tx:      ## fetch one shard of H&M transactions (~130 MB), for the recommendation eval set
	mkdir -p data/hm_tx
	curl -L -o data/hm_tx/tx6.parquet $(TX_URL)

ingest:           ## build catalog.parquet, embeddings.npy, FTS index (~15 s)
	$(PY) -m retail.ingest

ui:               ## launch the Streamlit app on http://localhost:8501
	.venv/bin/streamlit run app.py --server.address localhost

smoke:            ## one Q&A turn + follow-up + one recommendation, traced to Opik
	$(PY) -m scripts.smoke

all: setup download ingest ui

datasets:         ## build retail-qa-v1 + retail-recs-real-v1 and upload them to Opik (needs download-tx)
	$(PY) -m retail.evals.build_datasets --qa --recs

baseline:         ## baseline experiments on both datasets
	$(PY) -m retail.evals.run --suite qa --name baseline
	$(PY) -m retail.evals.run --suite recs --name baseline

simulate:         ## ~350 simulated shopper interactions with feedback, tagged `simulated`
	$(PY) -m scripts.simulate_traffic --chats 150 --recs 100
