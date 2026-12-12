# Common commands. Override any variable, e.g.  make all MODELS="ours1 vgnae" DATASET=cora
PYTHON   ?= python3
LINKPRED  = $(PYTHON) -m linkpred
MODEL    ?= vgnae
MODELS   ?= ours1 vgnae
DATASET  ?= cora
PROP     ?= 30-40-30-0
N_FOLDS  ?= 5
N_PERMS  ?= 20
SHARD    ?= 0
N_SHARDS ?= 1
ARGS      = --dataset $(DATASET) --prop $(PROP) --n-folds $(N_FOLDS) --n-perms $(N_PERMS)

.PHONY: install test demo splits cv select main all clean-demo

install:            ## editable install with test tools
	$(PYTHON) -m pip install -e ".[dev]"

test:               ## all tests, seconds, CPU, synthetic data
	$(PYTHON) -m pytest

demo:               ## cv -> select -> run for two models on synthetic data (CPU, about a minute)
	$(LINKPRED) demo --fresh

splits:             ## cross-validation split file for DATASET and PROP
	$(LINKPRED) splits --dataset $(DATASET) --prop $(PROP) --n-folds $(N_FOLDS)

cv:                 ## train and save every validation curve for MODEL (SHARD of N_SHARDS)
	$(LINKPRED) cv --model $(MODEL) $(ARGS) --shard $(SHARD) --n-shards $(N_SHARDS)

select:             ## choose hyperparameters for MODEL from the saved curves (no training)
	$(LINKPRED) select --model $(MODEL) $(ARGS)

main:               ## final experiment for MODEL
	$(LINKPRED) run --model $(MODEL) $(ARGS)

all:                ## cv, select and run for every model in MODELS, in order (put llp_teacher before llp)
	@for m in $(MODELS); do \
	  $(LINKPRED) cv --model $$m $(ARGS) && \
	  $(LINKPRED) select --model $$m $(ARGS) && \
	  $(LINKPRED) run --model $$m $(ARGS) || exit 1; \
	done

clean-demo:         ## delete the demo outputs
	rm -rf demo
