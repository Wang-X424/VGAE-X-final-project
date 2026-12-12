# Cold-Start Link Prediction

Predict the links of feature-only nodes, with **one reusable
hyperparameter-selection pipeline** shared across our model and every baseline.

Each node is observed in one of three ways:

| type | links (A) | features (X) |
|------|:---:|:---:|
| **onlyA** | ✓ | ✗ (imputed) |
| **both**  | ✓ | ✓ |
| **onlyX** | ✗ | ✓ |

Target: predict **`onlyX → A`** links. An onlyX node's links never enter
training, so this is genuinely held out.

The point of the repo: adding a model = writing one class; the
selection/main pipeline never changes, and each model trains for its own number
of iterations (`Ours.N_ITER = 1500`, `VGNAE.N_ITER = 300`, …).

## Structure

```
VGAE-X/
│
├── linkpred/                      # ── library code (tracked) ──
│   ├── __init__.py
│   ├── base.py                    # contract: Setup + LinkPredModel
│   ├── models/                    # one file per model
│   │   ├── __init__.py            # aggregates MODELS
│   │   ├── _common.py             # shared helpers 
│   │   ├── ours.py                # OurVGAE-X  
│   │   └── vgnae.py               # VGNAE  
│   ├── preprocess.py              # data loading + build_setup -> Setup
│   ├── metrics.py                 # AUC / AP / per-edge Hits@K
│   ├── train.py                   # model-agnostic train + checkpoint
│   ├── select_hparams.py          # 5-fold CV
│   └── run_main.py                # main experiment
│
├── scripts/
│   └── make_cvsplits.py           # build the CV split file
│
├── run.sh                         # 
├── requirements.txt               # torch, numpy
├── README.md
├── LICENSE                        # MIT (edit <YOUR NAME>)
├── .gitignore                     # keeps data/ and processed/ out of git
│
├── data/                          # ── your data (gitignored) ──
│   └── raw/
│       ├── covariates_<ds>.csv    #   <- put here
│       └── network_<ds>.csv       #   <- put here
│
├── processed/                     # ── (gitignored) ──
│   ├── permutations_30_<ds>.csv   #   <- put your permutation matrix here
│   └── cvsplits_<ds>_5folds_….txt #   produced by make_cvsplits.py
│
└── results/                       # ── outputs (small; tracked) ──
    ├── hparams/                   #   chosen hparams
    └── tables/                    #   final result tables
```

Dependency direction — `base.py` is the foundation everything builds on:

```
            base.py   (defines Setup + LinkPredModel; depends on nothing)
            ▲     ▲
   inherits │     │ imports Setup / LinkPredModel
            │     │
     models/*.py   preprocess.py · train.py · select_hparams.py · run_main.py
            │            (work only against the contract — never name a model)
   aggregated into
       MODELS  ──────►  looked up by the pipeline via --model
```

Add a model = add a file under `models/`; the pipeline never changes.

## Install

```bash
pip install -r requirements.txt   # torch, numpy
export PYTHONPATH=.               # so `python -m linkpred.*` finds the package
```

## Data layout

```
data/raw/covariates_{dataset}.csv          # N x p binary features (header row)
data/raw/network_{dataset}.csv             # N x N adjacency (header row)
processed/permutations_30_{dataset}.csv    # N x 20 permutation columns
```

## Quick start

```bash
pip install -r requirements.txt
# put data in data/raw/ and processed/ (see "Data layout"), then:
./run.sh                       # citeseer, all models, defaults
DATASET=cora MODELS="ours" ./run.sh   # override via env vars
```

`run.sh` runs the three steps below for every model in `$MODELS`. The manual
calls are spelled out next.

## Reproduce

```bash
# 1. split (once per dataset x proportion); both is split into 5 folds
python scripts/make_cvsplits.py data/raw/network_citeseer.csv 30 40 30 0 5

# 2. select hyperparameters + per-metric early-stop iters (5-fold CV)
python -m linkpred.select_hparams --model ours  --dataset citeseer --prop 30-40-30-0 --n-folds 5
python -m linkpred.select_hparams --model vgnae --dataset citeseer --prop 30-40-30-0 --n-folds 5

# 3. main experiment (trains on full both; reports onlyX->A at each metric's iter)
python -m linkpred.run_main --model ours  --dataset citeseer --prop 30-40-30-0 --n-folds 5
python -m linkpred.run_main --model vgnae --dataset citeseer --prop 30-40-30-0 --n-folds 5
```

Steps 2–3 are identical for every model — only `--model` changes. `n_iter`,
`primary`, `patience`, `ks`, `filtered` are read from the model class, so the
two steps always agree (override with `--n-iter` / `--patience` if needed).

Outputs: `results/hparams/*.json` (chosen hparams + early-stop iters) and
`results/tables/*.json` (mean ± std over permutations).

## How it works

- **Validation / early stopping.** `onlyA` and `onlyX` are fixed; `both` is
  split into folds. In each fold `num_both_val` keeps its features but hides its
  links (treated as feature-only); `num_both_val → A` is the validation signal.
  Curves are averaged over folds; each metric (AUC, AP, Hits@K, MRR) takes its
  own early-stop iteration (patience-based). The reported model is trained on
  the full `both` set; the stop iteration comes only from validation.
- **Metrics.** `node_*` per-node averaged, `overall_*` over all pairs. Hits@K
  and MRR are per-edge (per-query) ranks (raw; `FILTERED=True` for filtered).

## Add a baseline

1. Create `linkpred/models/<name>.py` with a `LinkPredModel` subclass:
   - set `N_ITER` (and `PRIMARY`/`PATIENCE`/`KS`/`FILTERED` if they differ),
   - implement `hparam_grid()` (one dict if fixed), `train_step()`, `predict_A()`.
2. In `linkpred/models/__init__.py`, import it and add one entry to `MODELS`.
3. Run steps 2–3 with `--model <name>`. No pipeline changes.
