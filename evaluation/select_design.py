"""Validation accuracy of the two-byte codewords and of COSQ for different design rates (seed 0, virtual devices). usage: python evaluation/select_design.py har|motor"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(1); t = sys.argv[1]; d = nets.data(t); X, y = d[2][:1500], d[3][:1500]; base = torch.load(f'{R.CACHE}/base_{t}_0.pt'); grid = [('fleet', p, 100 + i) for p in (.01, .02, .05, .08, .12, .2) for i in range(4)]; masks = {}; path = f'{OUT}/select_design_{t}.json'; res = json.load(open(path)) if os.path.exists(path) else {}
for n in ('two', 'cosq'):
    for p in (.025, .05, .08, .12, .16, .2):
        if f'{n}/{p}' in res: continue
        mk = (lambda: Two(p)) if n == 'two' else (lambda: C.Scalar(p)); m = R.tune(t, 0, 'cosq', base, hi=.2 if n == 'two' else None, fmt=mk()); res[f'{n}/{p}'] = float(R.score(m, t, mk(), grid, X, y, masks).mean()); print(t, n, p, 'validation %.2f' % res[f'{n}/{p}'], flush=True); json.dump(res, open(path, 'w'))
