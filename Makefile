PY ?= python3
PORT ?= 8000
export AFR_DB ?= data/flight_recorder.db

.PHONY: install install-ml dev demo serve live analyze gate test lint docker clean

install:            ## core install (no heavy ML deps)
	$(PY) -m pip install -e ".[dev]"

install-ml:         ## add sentence-transformers, UMAP and HDBSCAN
	$(PY) -m pip install -e ".[dev,ml]"

demo:               ## record ~720 runs, label, analyze, gate, then open the live dashboard
	afr demo --port $(PORT)

serve:              ## dashboard + collector only
	afr serve --port $(PORT)

live:               ## stream synthetic production traffic into a running server
	afr simulate --live --versions v1.1:3,v1.2-rc:1 --rate 2

analyze:
	afr analyze

gate:               ## fails (exit 1) when the candidate drops more than 7 points
	afr gate --baseline v1.1 --candidate v1.2-rc --markdown reports/gate.md

test:
	$(PY) -m pytest

docker:
	docker compose up --build

clean:
	rm -rf data reports/*.md reports/*.json .pytest_cache
