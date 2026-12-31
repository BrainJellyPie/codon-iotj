"""Design rates beyond 10 % for the formats with uniform levels, on validation data and virtual devices (seed 0). usage: python evaluation/design_beyond.py har|motor"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(1); t = sys.argv[1]; d = nets.data(t); X, y = d[2][:1500], d[3][:1500]; base = torch.load(f'{R.CACHE}/base_{t}_0.pt'); grid = [('fleet', p, 100 + i) for p in (.01, .02, .05, .08, .12, .2) for i in range(4)]; masks = {}; res = {}
for n in ('rquant', 'triple', 'hamming'):
    for p in (.05, .1, .15, .2):
        m = R.tune(t, 0, n, base, fmt=R.make(n, p=p)); res[f'{n}/{p}'] = float(R.score(m, t, R.make(n, p=p), grid, X, y, masks).mean()); print(t, n, p, 'validation %.2f' % res[f'{n}/{p}'], flush=True); json.dump(res, open(f'{OUT}/design_beyond_{t}.json', 'w'))
