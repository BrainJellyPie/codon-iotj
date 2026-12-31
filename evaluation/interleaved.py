"""Formats whose cells are interleaved across the whole memory, for the same networks and the same devices.
usage: python evaluation/interleaved.py TASK SEED main|low NAME ...      (names: rquant triple hamming golay cosq two, and twofixed for main)
low: formats that are prepared for error rates of up to 5 %"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
LOW = dict(rquant=.1, triple=.1, hamming=.1, cosq=.05, two=.05)       # design rates for error rates of up to 5 %


def network(n, t, s, part='main'):
    """The trained network and the format n."""
    if part == 'low': return load(t, f'low_{t}_{s}_golay_0.0' if n == 'golay' else f'low_{t}_{s}_{n}_{LOW[n]}'), Two(.05) if n == 'two' else R.make('golay') if n == 'golay' else C.Scalar(.05) if n == 'cosq' else R.make(n, p=LOW[n])
    if n in ('two', 'twofixed'): return load(t, f'one_{t}_{s}_0.12'), Two(.12) if n == 'two' else C.Codeword(book(.12), 'fixed')
    k = json.load(open(OUT + '/keep.json'))[f'{t}/{s}'][n]; tuned = k[1] >= k[0]; return load(t, f'tuned_{t}_{s}_{n}' if tuned else f'base_{t}_{s}'), R.make(n, t, tuned)


if __name__ == '__main__':
    torch.set_num_threads(1); t, s, part = sys.argv[1], int(sys.argv[2]), sys.argv[3]; rates = (.01, .02, .03, .05) if part == 'low' else RATE; grid = grid_of(t, s, rates); X, y = test_data(t); masks = {}; path = f'{OUT}/interleaved_{part}_{t}_{s}.json'; res = json.load(open(path)) if os.path.exists(path) else {}
    for n in sys.argv[4:]:
        m, f = network(n, t, s, part); q = R.score(m, t, Mix(f), grid, X, y, masks); res[n] = q.round(3).tolist(); json.dump(res, open(path, 'w')); a = q[1:].reshape(5, len(rates), -1); print(part, t, s, '%-8s' % n, 'intact %.1f' % q[0], 'memory', a.mean((1, 2)).round(1), 'rate', a.mean((0, 2)).round(1), 'mean %.2f' % q[1:].mean(), flush=True)
