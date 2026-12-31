"""COSQ whose table follows the true mean flip rates of both directions, and the fixed reading of two-byte codewords with its own fine-tuning, both with interleaved cells.
usage: python evaluation/run_adaptive_cosq.py TASK SEED"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *


class Known(C.Scalar):
    """The device is given the mean rates at which its zeros and ones flip and uses the posterior means for them; scale: with the scale correction of the proposed format."""
    def __init__(s, p=.08, scale=False): super().__init__(p); s.scale = scale
    def enc(s, ws): s.im = super().enc(ws); return s.im
    def dec(s, r):
        a, b = np.unpackbits(s.im), np.unpackbits(r); e0, e1 = (float(np.clip((b[a == v] != v).mean(), 1e-5, .5)) for v in (0, 1)); P = C.rows(np.tile([e0, e1], (8, 1)), np.arange(256)); out = []
        for q, m, t_ in zip(np.split(r, np.cumsum(s.n)[:-1]), s.m, s.t):
            h, mu = t_['h'], t_['mu']; w = h @ P; y = np.where(w > 1e-12, ((h * mu) @ P) / np.maximum(w, 1e-12), 0.); g = min(max(float((h * mu * (P @ y)).sum()), .05), 1.) if s.scale else 1.; out.append((y[q] * m / g).astype(np.float32))
        return out


torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); grid = grid_of(t, s); X, y = test_data(t); masks = {}; res = {}; base = torch.load(f'{R.CACHE}/base_{t}_{s}.pt')
for n, mk in (('rates known', lambda: Known()), ('rates known, scaled', lambda: Known(scale=True))) + ((('two fixed, own training', lambda: C.Codeword(book(.12), 'fixed')),) if t in ('har', 'motor') else ()):
    m = R.tune(t, s, 'two', base, hi=.2, fmt=mk()); q = R.score(m, t, Mix(mk()), grid, X, y, masks); res[n] = q.round(3).tolist(); json.dump(res, open(f'{OUT}/adaptive_cosq_{t}_{s}.json', 'w')); a = q[1:].reshape(5, 7, -1); print(t, s, n, 'intact %.1f' % q[0], 'memory', a.mean((1, 2)).round(1), 'rate', a.mean((0, 2)).round(1), 'mean %.2f' % q[1:].mean(), flush=True)
