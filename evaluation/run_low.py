"""Formats that are prepared for error rates of up to 5 %.  usage: python evaluation/run_low.py har|motor 0 select      or      python evaluation/run_low.py TASK SEED NAME ...
select: design rates of the formats with uniform levels on validation data; names: two bch golay ldpc rquant triple hamming cosq vote (interleaved cells of the others: interleaved.py)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from binary import *
from interleaved import LOW
torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); d = nets.data(t); base = torch.load(f'{R.CACHE}/base_{t}_{s}.pt'); RT = (.01, .02, .03, .05)
mk = lambda n, p: Two(p) if n == 'two' else C.Scalar(p) if n == 'cosq' else R.make(n, p=p or None)
def trained(n, p):
    n = 'golay' if n == 'ldpc' else n; c = f'low_{t}_{s}_{n}_{p}'
    if os.path.exists(f'{R.CACHE}/{c}.pt'): return load(t, c)
    m = R.tune(t, s, 'two', base, hi=.05, fmt=Low('fixed'), epochs=3 * nets.TUNE[t], lr=2e-3) if n == 'vote' else R.tune(t, s, 'two', base, hi=.05, fmt=mk(n, p)); torch.save(m.state_dict(), f'{R.CACHE}/{c}.pt'); return m
if sys.argv[3] == 'select':
    X, y = d[2][:1500], d[3][:1500]; grid = [('fleet', p, 100 + i) for p in RT for i in range(6)]; masks = {}; res = {}
    for n in ('rquant', 'triple', 'hamming'):
        for p in (.0005, .005, .02, .05, .1): res[f'{n}/{p}'] = float(R.score(trained(n, p), t, mk(n, p), grid, X, y, masks).mean()); print(t, n, p, 'validation %.2f' % res[f'{n}/{p}'], flush=True)
    json.dump(res, open(f'{OUT}/select_low_{t}.json', 'w')); sys.exit()
grid = grid_of(t, s, RT); X, y = test_data(t); masks = {}; path = f'{OUT}/low_{t}_{s}.json'; res = json.load(open(path)) if os.path.exists(path) else {}
for n in sys.argv[3:]:
    p = LOW.get(n, 0.); p = 0 if n == 'vote' else p; q = R.score(trained(n, p), t, Spread(balanced=True) if n == 'vote' else mk(n, p), grid, X, y, masks); res[n] = q.round(3).tolist(); json.dump(res, open(path, 'w')); print(t, s, n, p, 'intact %.1f' % q[0], 'rate', q[1:].reshape(5, 4, -1).mean((0, 2)).round(1), 'mean %.2f' % q[1:].mean(), flush=True)
