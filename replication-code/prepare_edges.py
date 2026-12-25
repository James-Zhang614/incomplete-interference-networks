"""Converts the combined ego-network file of the Stanford Network Analysis Project into the edge list used here.
Usage: python prepare_edges.py path/to/facebook_combined.txt[.gz]
Vertices keep their numbers 0..4038.  Each undirected edge is stored once as u v with u < v, sorted.
"""

import os, sys, numpy as np

E = np.loadtxt(sys.argv[1], dtype=np.int64)
E = np.unique(np.sort(E, axis=1), axis=0)
assert (
    E.shape == (88234, 2) and E.min() == 0 and E.max() == 4038 and (E[:, 0] < E[:, 1]).all()
), "not the expected network"
os.makedirs("data", exist_ok=True)
np.savetxt("data/facebook_edges.txt", E, fmt="%d")
print("wrote data/facebook_edges.txt", E.shape)
