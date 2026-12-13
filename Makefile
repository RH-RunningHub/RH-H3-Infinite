.PHONY: kernels kernels-h3 kernels-realita test check-hygiene lint serve live cinema generate web doctor clean-build

CUDA_HOME ?= /usr/local/cuda-13.0
CUDA_ARCH ?= sm_120
ENGINE ?= h3
GPUS ?= 8
HOST ?= chloe_neon_en_female
PROFILE ?= 768p_9x16_rt
PORT ?= 8000
SERVER_PORT ?= 7870
TIER ?= 3+3

kernels:
	CUDA_HOME=$(CUDA_HOME) CUDA_ARCH=$(CUDA_ARCH) bash kernels/build.sh --all

kernels-h3:
	CUDA_HOME=$(CUDA_HOME) CUDA_ARCH=$(CUDA_ARCH) bash kernels/build.sh --h3

kernels-realita:
	CUDA_HOME=$(CUDA_HOME) CUDA_ARCH=$(CUDA_ARCH) bash kernels/build.sh --realita

test:
	pytest tests/ -v

check-hygiene:
	pytest tests/test_opensource_hygiene.py -v

lint:
	ruff check rh_infinite kernels tests

serve:
	rh-infinite serve --engine $(ENGINE) --gpus $(GPUS) --port $(SERVER_PORT)

live:
	rh-infinite live --engine $(ENGINE) --gpus $(GPUS) --host-id $(HOST) --profile $(PROFILE)

cinema:
	rh-infinite cinema --backend 1gpu --tier $(TIER) --storyboard examples/prompts/cinema_tiger.json --no-vlm-guard

generate:
	rh-infinite generate --engine realita --gpus 1 --duration 15 --res 768x1344 --mode ref2va

web:
	rh-infinite web --engine $(ENGINE) --host 0.0.0.0 --port $(PORT)

doctor:
	rh-infinite doctor

clean-build:
	rm -rf build/
