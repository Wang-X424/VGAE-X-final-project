"""End to end through the command line: splits -> cv -> select -> run."""

from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pytest

from linkpred.cli import main
from linkpred.splits import make_cvsplits

from conftest import DATASET, N_FOLDS, N_PERMS, PROP


def test_cv_select_run_from_the_command_line(synth, tmp_path, capsys):
    res = tmp_path / 'results'
    common = ['--model', 'vgnae', '--dataset', DATASET, '--prop', PROP,
              '--n-folds', str(N_FOLDS), '--n-perms', str(N_PERMS), '--n-iter', '20',
              '--step', '10', '--max-configs', '2', '--raw-dir', synth['raw_dir'],
              '--processed-dir', synth['processed_dir'], '--results-dir', str(res)]
    hp = ['--hparams-dir', str(res / 'hparams')]
    main(['cv', *common])
    main(['select', *common, *hp])
    main(['select', *common, *hp, '--primary', 'hits10'])          # new rule, no training
    main(['run', *common, *hp, '--tables-dir', str(res / 'tables')])
    table = json.loads((res / 'tables' / f'{DATASET}_prop{PROP}_vgnae_{N_FOLDS}fold.json').read_text())
    assert len(table['per_perm']) == N_PERMS
    assert {'node_auc', 'overall_auc', 'node_ap', 'overall_ap', 'hits10', 'hits20'} == set(table['summary'])
    assert all(np.isfinite(v['mean']) for v in table['summary'].values())


def test_run_is_reproducible(synth, tmp_path):
    common = ['--model', 'vgnae', '--dataset', DATASET, '--prop', PROP,
              '--n-folds', str(N_FOLDS), '--n-perms', str(N_PERMS), '--n-iter', '20',
              '--step', '10', '--max-configs', '2', '--raw-dir', synth['raw_dir'],
              '--processed-dir', synth['processed_dir'], '--results-dir', str(tmp_path)]
    main(['cv', *common])
    main(['select', *common, '--hparams-dir', str(tmp_path / 'hp')])
    tables = []
    for i in range(2):
        main(['run', *common, '--hparams-dir', str(tmp_path / 'hp'),
              '--tables-dir', str(tmp_path / f't{i}')])
        tables.append((tmp_path / f't{i}' / f'{DATASET}_prop{PROP}_vgnae_{N_FOLDS}fold.json').read_text())
    assert tables[0] == tables[1]


def test_list_runs(capsys):
    main(['list'])
    out = capsys.readouterr().out
    assert 'ours1' in out and 'vgnae' in out


def test_splits_partition_the_nodes():
    folds = make_cvsplits(101, '30-40-30-0', 4)
    both = folds[0]['num_both']
    assert len(folds[0]['num_onlyA']) + len(both) + len(folds[0]['num_onlyX']) == 101
    vals = np.concatenate([f['num_both_val'] for f in folds])
    assert np.array_equal(np.sort(vals), both)                     # every both node validated once
    for f in folds:
        assert not set(f['num_both_val']) & set(f['num_both_train'])
        assert np.array_equal(np.sort(np.concatenate([f['num_both_val'], f['num_both_train']])), both)


REAL_SPLITS = [(ds, k, prop) for ds in ('cora', 'citeseer', 'flickr')
               for k in (5, 10) for prop in ('30-40-30-0', '60-10-30-0')]


@pytest.mark.skipif(not os.path.isdir('processed'), reason='no processed/ folder with real split files')
@pytest.mark.parametrize('dataset,k,prop', REAL_SPLITS)
def test_splits_reproduce_the_real_files(dataset, k, prop):
    path = f'processed/cvsplits_{dataset}_{k}folds_prop{prop}.txt'
    if not os.path.exists(path):
        pytest.skip(f'{path} not present')
    with open(path, 'rb') as f:
        old = pickle.load(f)
    n = sum(len(old[0][key]) for key in ('num_onlyA', 'num_both', 'num_onlyX'))
    sizes = {}
    if k == 10 and prop == '30-40-30-0':     # made with hand-set sizes: both = round(0.4 N)
        n_x = round(n * 0.3)
        sizes = dict(n_onlyA=n - round(n * 0.4) - n_x, n_onlyX=n_x)
    new = make_cvsplits(n, prop, k, **sizes)
    assert len(old) == len(new)
    for o, m in zip(old, new):
        assert set(o) == set(m)
        for key in o:
            assert np.array_equal(o[key], m[key])
