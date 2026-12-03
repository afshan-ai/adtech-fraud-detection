.PHONY: install simulate train-sim train-real test api dashboard

install:
	pip install -e ".[dev]"

simulate:
	python -m adfraud.data.simulator --out data/interim/sim_clicks.csv

train-sim:
	python -m adfraud.models.train --simulate

train-real:
	python -m adfraud.models.train --data data/raw/train.csv --nrows 5000000

test:
	pytest -q

api:
	uvicorn adfraud.serving.api:app --reload

dashboard:
	streamlit run src/adfraud/dashboard/app.py

