"""Largest error rate of the virtual devices in the training (5 % or 20 %) for each compared format, chosen on validation data with seed 0. usage: python core/select_hi.py TASK"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets, robust as R
torch.set_num_threads(1); t = sys.argv[1]; d = nets.data(t); X, y = d[2][:1500], d[3][:1500]; base = torch.load(f'{R.CACHE}/base_{t}_0.pt'); grid = [('fleet', p, 100 + i) for p in (.01, .02, .05, .08, .12, .2) for i in range(4)]; masks = {}; path = f'{R.CONFIG}/selected_{t}.json'
for n in ('rquant', 'triple', 'hamming', 'golay', 'bch', 'cosq'):
    r, best = {}, None; c = f'{R.CACHE}/tuned_{t}_0_{n}.pt'
    for hi in (.05, .2):
        m = R.tune(t, 0, n, base, hi=hi)
        r[hi] = R.score(m, t, R.make(n, t, True), grid, X, y, masks).mean()
        if r[hi] == max(r.values()): torch.save(m.state_dict(), c); open(c + '.hi', 'w').write(str(hi))
    sel = json.load(open(path)); sel[f'{t}/{n}+hi'] = max(r, key=r.get); json.dump(sel, open(path, 'w')); print(t, n, {k: round(float(v), 1) for k, v in r.items()}, '->', sel[f'{t}/{n}+hi'], flush=True)
