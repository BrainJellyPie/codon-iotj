"""Cells of a byte in eight separate parts of the memory, the arrangement for which the cost of reading is counted.  usage: python evaluation/run_eight_parts.py TASK SEED two golay vote cosq"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from binary import *
from interleaved import network


def spread(n):
    """Cell b of byte j lies in part b, at byte j // 8 (shifted by four bytes in alternate parts) and at bit position j + b."""
    q = n // 8; j = np.repeat(np.arange(n), 8); b = np.tile(np.arange(8), n); pos = 8 * (b * q + (j // 8 + 4 * (b % 2)) % q) + (j + b) % 8; pm = np.empty(8 * n, int); pm[pos] = np.arange(8 * n); return pm
class Planes(Mix):
    def enc(s, ws): c = s.f.enc(ws); s.n = len(c); c = np.r_[c, np.zeros(-len(c) % 8, np.uint8)]; s.pm = spread(len(c)); return np.packbits(np.unpackbits(c)[s.pm])
    def dec(s, r): a = np.empty(8 * len(r), np.uint8); a[s.pm] = np.unpackbits(r); return s.f.dec(np.packbits(a)[:s.n])
class Vote(Spread):
    def enc(s, ws): im = super().enc(ws); a = np.empty(8 * len(im), np.uint8); a[s.pm] = np.unpackbits(im); s.pm = spread(len(im)); return np.packbits(a[s.pm])


torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); grid = grid_of(t, s); X, y = test_data(t); masks = {}; res = {}
for n in sys.argv[3:]:
    if n == 'vote': m, f = load(t, f'bin_{t}_{s}'), Vote(balanced=True)
    else: m, f = network(n, t, s); f = Planes(f)
    q = R.score(m, t, f, grid, X, y, masks); res[n] = q.round(3).tolist(); json.dump(res, open(f'{OUT}/eight_parts_{t}_{s}.json', 'w')); a = q[1:].reshape(5, 7, -1); print(t, s, '%-8s' % n, 'intact %.1f' % q[0], 'memory', a.mean((1, 2)).round(1), 'rate', a.mean((0, 2)).round(1), 'mean %.2f' % q[1:].mean(), flush=True)
