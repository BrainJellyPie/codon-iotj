"""Choice between the original and the fine-tuned network for each compared format, on validation data and virtual devices. Writes out/keep.json.
usage: python core/run_keep.py"""
import sys, os, json, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets, paths, robust as R
torch.set_num_threads(1); out = paths.OUT; path = out + '/keep.json'; res = json.load(open(path)) if os.path.exists(path) else {}
for p in sorted(glob.glob(out + '/main_*.json')):
    d = json.load(open(p)); t, s = d['task'], d['seed']; v = nets.data(t); X, y = v[2][:1500], v[3][:1500]; grid = [('fleet', q, 100 + i) for q in (.01, .02, .05, .08, .12, .2) for i in range(4)]; masks = {}; r = res.setdefault(f'{t}/{s}', {}); base = torch.load(f'{R.CACHE}/base_{t}_{s}.pt')
    if t in ('kws', 'cifar'): X, y, grid = X[:1000], y[:1000], [g for g in grid if g[2] < 102]
    for n in ('rquant', 'triple', 'hamming', 'golay', 'bch', 'cosq'):
        c = f'{R.CACHE}/tuned_{t}_{s}_{n}.pt'
        if n in r or n + '+' not in d['acc'] or not os.path.exists(c): continue
        m = nets.net(t); m.load_state_dict(base); m.eval(); a = R.score(m, t, R.make(n, t), grid, X, y, masks).mean(); m.load_state_dict(torch.load(c)); b = R.score(m, t, R.make(n, t, True), grid, X, y, masks).mean(); r[n] = [round(float(a), 3), round(float(b), 3)]; print(t, s, n, 'original', r[n][0], 'fine-tuned', r[n][1], '' if b >= a else '   <- original is kept', flush=True)
        json.dump(res, open(path, 'w'))
