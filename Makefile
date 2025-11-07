.PHONY: install train test run-api run-streamlit docker-build docker-up clean

install:
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm

train:
	jupyter nbconvert --to notebook --execute notebooks/01_train_baseline.ipynb --output executed.ipynb

test:
	pytest tests/ -v

run-api:
	uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

run-streamlit:
	streamlit run streamlit_app.py

docker-build:
	docker build -t resume-scorer:latest .

docker-up:
	docker-compose up --build

clean:
	find . -type d -name __pycache__ -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete

lint:
	flake8 src tests --max-line-length=127
	black --check src tests

format:
	black src tests

mlflow-ui:
	mlflow ui --backend-store-uri file:///./mlruns

