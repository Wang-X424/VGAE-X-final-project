"""Compatibility wrapper with the original call signature:

    python scripts/make_cvsplits.py data/raw/network_cora.csv 30 40 30 0 5
    python scripts/make_cvsplits.py data/raw/network_cora.csv 30 40 30 0 10 --n-onlya 813 --n-onlyx 812

writes processed/cvsplits_{dataset}_{k}folds_prop{a}-{b}-{x}-{t}.txt. The
optional sizes replace the N_ONLYA / N_ONLYX overrides that were edited by hand
in the original script. Equivalent to `linkpred splits`.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # works without installing
from linkpred.splits import count_nodes, write_cvsplits

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('network')
    p.add_argument('a', type=int); p.add_argument('b', type=int)
    p.add_argument('x', type=int); p.add_argument('t', type=int)
    p.add_argument('n_folds', type=int, nargs='?', default=5)
    p.add_argument('--n-onlya', type=int, default=None)
    p.add_argument('--n-onlyx', type=int, default=None)
    a = p.parse_args()
    stem = os.path.basename(a.network)
    stem = stem[:-4] if stem.lower().endswith('.csv') else stem
    dataset = stem[len('network_'):] if stem.startswith('network_') else stem
    path = write_cvsplits(dataset, count_nodes(a.network), f'{a.a}-{a.b}-{a.x}-{a.t}', a.n_folds,
                          n_onlyA=a.n_onlya, n_onlyX=a.n_onlyx)
    print(f'saved {path}')
