"""Compatibility wrapper with the original call signature:

    python scripts/make_cvsplits.py data/raw/network_cora.csv 30 40 30 0 5

writes processed/cvsplits_cora_5folds_prop30-40-30-0.txt. Equivalent to
`linkpred splits --dataset cora --prop 30-40-30-0 --n-folds 5`.
"""

import os
import re
import sys

from linkpred.splits import count_nodes, write_cvsplits

if __name__ == '__main__':
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    network, pa, pb, px, pt, k = sys.argv[1:]
    m = re.match(r'network_(.+)\.csv$', os.path.basename(network))
    if not m:
        sys.exit('expected a file named network_<dataset>.csv')
    path = write_cvsplits(m.group(1), count_nodes(network), f'{pa}-{pb}-{px}-{pt}', int(k))
    print(f'saved {path}')
