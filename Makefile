
.PHONY: help install-llm install-adapter install test test-backend test-mlops lint run-backend run-frontend up ct-smoke tf-fmt
help:
	@grep -E '^[a-z-]+:' Makefile | cut -d: -f1 | tr '\n' ' '; echo

install:
	pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1" && pip install -r backend/requirements.txt -r mlops/requirements.txt
	cd frontend && npm ci

install-llm:  ## packages for running the interpreter model inside the API
	pip install -r backend/requirements-llm.txt
install-adapter:  ## make install-adapter ZIP=adapter.zip
	cd backend && python -m models.llms.drift_interpreter --install-adapter $(ZIP)


test: test-backend test-mlops
test-backend:
	cd backend && python -m pytest -q
test-mlops:
	cd mlops && python -m pytest -q
lint:
	ruff check backend mlops scripts
run-backend:
	cd backend && uvicorn main:app --reload --port 8000
run-frontend:
	cd frontend && npm run dev
up:
	docker compose up --build
ct-smoke:  ## whole CT flow on synthetic data, no AWS
	cd mlops && python -m driftguard_mlops.make_sample_data --out /tmp/data.jsonl --n 500 && python -m driftguard_mlops.local_pipeline --data /tmp/data.jsonl --workdir /tmp/ct-smoke
tf-fmt:
	tofu fmt -recursive infra || terraform fmt -recursive infra
