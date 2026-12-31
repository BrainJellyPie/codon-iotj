"""Executed instructions for collecting the interleaved cells from eight parts of the memory. usage: python cost/gather.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from count import *
g = np.random.default_rng(0); n = 4096; c = g.integers(0, 256, n, dtype=np.uint8); b = np.unpackbits(c[:, None], axis=1, bitorder='little'); q = n // 8; j = np.arange(n); bits = np.zeros((8, q, 8), np.uint8)      # b[j, k]: cell k of codeword byte j
for k in range(8): bits[k, j // 8, (j + k) % 8] = b[j, k]
r0, k, a = call('rd_gather_rot', np.packbits(bits.reshape(-1, 8), axis=1, bitorder='little').ravel(), q, np.zeros(n, np.uint8)); assert (a[1] == c).all(); print('instructions per byte', k / n); json.dump({'gather': k / n}, open(paths.OUT + '/cost_gather.json', 'w'))
