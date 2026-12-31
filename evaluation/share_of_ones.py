"""Share of ones that each format stores (seed 0). usage: python evaluation/share_of_ones.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from interleaved import network
res = {}
for t in ('har', 'motor', 'kws', 'cifar'):
    for n in ('rquant', 'triple', 'hamming', 'golay', 'bch', 'ldpc', 'cosq', 'two'): m, f = network('golay' if n == 'ldpc' else n, t, 0); f = R.make('ldpc') if n == 'ldpc' else f; ws = E.layers(m); f.fit(ws); res.setdefault(n, []).append(float(np.unpackbits(f.enc(ws)).mean()))
for n, v in res.items(): print(n, [round(100 * x, 1) for x in v], round(100 * np.mean(v), 1))
json.dump(res, open(OUT + '/share_of_ones.json', 'w'))
