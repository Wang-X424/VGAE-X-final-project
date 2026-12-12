# Cold-Start Link Prediction: a reproducible, rerunnable selection pipeline

Predict the links of **feature-only nodes**, with one hyperparameter-selection
pipeline shared by our model, its ablation variants and 7 baselines (VGAE,
VGNAE, GraphMLP, DEAL, LLP, NRCL, JLSM).

| node type | links (A) | features (X) | role |
|-----------|:---:|:---:|------|
| **onlyA** | ✓ | ✗ (filled in from neighbours) | in the observed network |
| **both**  | ✓ | ✓ | in the observed network |
| **onlyX** | ✗ | ✓ | target: predict its links |

Adding a model means writing one class; the pipeline never changes.

---

## Quick check (no data, CPU, about a minute)

```bash
git clone <this repository> && cd VGAE-X
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test     # all tests, about 20 seconds
make demo     # cv -> select -> run for vgnae and ours1 on a synthetic network
```

`make demo` writes a 150-node synthetic network (3 groups, 30 binary
features) to `demo/`, runs the three steps for two models, prints each model's
results table, and then changes the selection rule (pick configurations by
Hits@10 instead of average precision) without any training. Outputs:
`demo/results/studies/` (saved curves and `metadata.json`), `demo/results/hparams/`,
`demo/results/tables/`.

## Install

```bash
pip install -e .              # core: torch, numpy
pip install -e ".[nrcl,deal]" # baselines that need scipy / scikit-learn
pip install -e ".[llp]"       # LLP needs torch_geometric and torch_cluster
pip install -e ".[dev]"       # pytest
```

This also installs the `linkpred` command (`python -m linkpred` is the same).
`requirements-tested.txt` lists the exact versions the tests passed with.

## Data layout

```
data/raw/covariates_{dataset}.csv          # N x p binary features (header row)
data/raw/network_{dataset}.csv             # N x N adjacency (header row)
processed/permutations_30_{dataset}.csv    # N x (at least n_perms) columns, 0-based node orders
processed/cvsplits_{dataset}_{k}folds_prop{a}-{b}-{x}-{t}.txt   # written by `linkpred splits`
```

## Reproduce the experiments

The same three steps for every model; only `--model` changes.

```bash
linkpred splits --dataset cora --prop 30-40-30-0 --n-folds 5      # once per dataset and ratio

linkpred cv     --model ours1 --dataset cora --prop 30-40-30-0    # train, save every validation curve
linkpred select --model ours1 --dataset cora --prop 30-40-30-0    # choose hyperparameters, no training
linkpred run    --model ours1 --dataset cora --prop 30-40-30-0    # final onlyX -> A results
```

`linkpred splits` sets onlyA and onlyX to round(N x percentage) and gives
`both` the rest, as the original `scripts/make_cvsplits.py` did; this
reproduces the 5-fold files and the 10-fold 60-10-30 files. The 10-fold
30-40-30 files were made with hand-set sizes; reproduce them with
`--n-onlya` and `--n-onlyx` (for Cora: `--n-onlya 813 --n-onlyx 812`).

Or `make all MODELS="ours1 vgnae" DATASET=cora`, or `./run.sh`.
`linkpred list` prints every registered model with its grid size.
For LLP, run all three steps for `llp_teacher` before `llp`.

**Already have selection files?** `results/hparams/*.json` from the original
code have the same format; `linkpred run` reads them directly.

### Parallel jobs and resuming

```bash
# job i of N on a cluster, e.g. a SLURM array: i = $SLURM_ARRAY_TASK_ID
linkpred cv --model ours1 --dataset cora --prop 30-40-30-0 --shard $i --n-shards 40
```

Each job takes one contiguous slice of all trainings. Every training is saved
the moment it finishes, so a job that crashes or hits a time limit can be
resubmitted with the same command: it skips what is already saved and loses at
most the training that was running. Because each seed depends only on the
training's identity, the number of jobs never changes the results.

### Changing the selection rule

```bash
linkpred select --model ours1 --dataset cora --prop 30-40-30-0 --primary hits20 --patience 3
```

Only the selection step reruns. Changing the grid, `--n-iter`, `--step` or the
model code needs new training (it defines a new study, see below).
`cv` and `select` must be given the same `--n-folds`, `--n-iter`, `--step`,
`--max-configs` and `--seed`: together they name the study folder.

## What is saved, and why it is reproducible

```
results/studies/{dataset}_{prop}_{model}_{fingerprint}/
├── metadata.json           settings, grid, seed rule, source and data hashes, library versions, device
├── tasks/p003_f01_c0017.npz  one file per training while a fold is in progress
└── folds/p003_f01.npz        all configurations of a fold, merged once the fold is complete
```

* **Fixed seed per training.** Before each training, Python's `random`, NumPy
  and PyTorch are seeded with `derive_seed(master_seed, dataset, prop, split, fold, 'cv')`
  (SHA-256 of the identity, fed to NumPy's `SeedSequence`). The configuration
  is not part of the key, so all configurations of a fold see the same random
  stream and are compared in pairs. The final run uses
  `derive_seed(master_seed, dataset, prop, split, 'report')`.
  Results are identical to the last digit on CPU; some GPU operations are not
  deterministic.
* **Fingerprint.** The folder name ends with a hash of everything that
  determines training results: model, grid, iterations, checkpoints, master
  seed, the source of `base.py`, `preprocess.py`, `train.py`, `metrics.py`,
  `engine.py`, `provenance.py` and the model's own file, and the data files. Same settings, same
  folder (so a rerun resumes); any change, a new folder (nothing is
  overwritten). Library versions are recorded in `metadata.json` but are not
  part of the fingerprint. The number of splits is not part of it either:
  running 30 splits later reuses the first 20.
* **Safe writes.** Every file is written to a temporary file and renamed, so
  it is either complete or absent.
* **Saved curves.** `linkpred select` reads all curves as one array
  `S[split, fold, configuration, metric, checkpoint]`, about 2 million numbers
  (17 MB in double precision) for our model on Cora; selecting from it takes
  well under a second.

## Tests

`make test` (pytest, synthetic network, CPU):

| test | checks |
|------|--------|
| `test_models.py` | every registered model builds, trains 2 steps and predicts finite scores |
| `test_engine.py` | same training twice gives identical curves; 1 job and 3 jobs give the identical array; a run stopped after 5 trainings resumes and retrains only the rest; merging keeps the numbers; the fingerprint changes with the settings |
| `test_select.py` | the new selection gives exactly the original `select_hparams.py` output (copied in `tests/reference_select_hparams.py`) on random and on real curves, for several rules |
| `test_pipeline.py` | `cv`, `select`, `run` from the command line; `run` is reproducible; split files partition the nodes and reproduce the real 5-fold files when `processed/` is present |

## Repository structure

```
data/raw/           input CSVs (not in git; empty folder kept)
processed/          permutation and split files (not in git; empty folder kept)
results/            studies, hparams, tables (not in git; empty folder kept)
log/                job logs (not in git; empty folder kept)
remote/             cluster files (not in git; empty folder kept)
linkpred/
├── base.py         contract: Setup + model base classes
├── models/         one file per model; registry in __init__.py
├── preprocess.py   data loading, Setup construction
├── train.py        model-agnostic training loop and checkpoint evaluation
├── metrics.py      AUC, average precision, Hits@K
├── provenance.py   seeds, fingerprints, safe writes
├── engine.py       `linkpred cv`: trainings, saving, resuming, merging, sharding
├── selection.py    `linkpred select`: hyperparameter choice from saved curves
├── run.py          `linkpred run`: final experiment
├── splits.py       `linkpred splits`: cross-validation split files
├── synthetic.py    synthetic network for tests and the demo
└── cli.py          the `linkpred` command
tests/              pytest suite
scripts/make_cvsplits.py   wrapper with the original call signature
Makefile, run.sh, pyproject.toml, requirements-tested.txt
```

`data/`, `processed/`, `results/`, `log/` and `remote/` are kept in the
repository as empty folders (each holds a `.gitkeep`), so a fresh clone has the
working layout; anything put inside them is ignored by git.

## Add a baseline

1. Create `linkpred/models/<name>.py` with a `NeuralLinkPredModel` or
   `ClassicalLinkPredModel` subclass: set `N_ITER` (and `PRIMARY`, `PATIENCE`,
   `KS`, `FILTERED` if they differ), implement `hparam_grid()`, `train_step()` or
   `fit()`, and `predict_A()`.
2. Add one entry to `_REGISTRY` in `linkpred/models/__init__.py`.
3. `make test` runs the interface test on it; then use `--model <name>`.
