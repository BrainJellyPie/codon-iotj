"""Two-byte codewords in place: fine-tuning for the adaptive reading, then adaptive reading, fixed reading and a single damage class for the same stored bytes.
usage: python evaluation/run_codewords.py TASK SEED"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(1); t, s, p = sys.argv[1], int(sys.argv[2]), .12; grid = grid_of(t, s); X, y = test_data(t); masks = {}; res = {}; c = f'{R.CACHE}/one_{t}_{s}_{p}.pt'
if os.path.exists(c): m = load(t, f'one_{t}_{s}_{p}')
else: m = R.tune(t, s, 'two', torch.load(f'{R.CACHE}/base_{t}_{s}.pt'), hi=.2, fmt=Two(p)); torch.save(m.state_dict(), c)
for n, f in (('adaptive', Two(p)), ('fixed', C.Codeword(book(p), 'fixed')), ('one class', Two(p, 1))):
    a = R.score(m, t, f, grid, X, y, masks); q = a[1:].reshape(5, 7, -1); res[n] = a.round(3).tolist(); json.dump(res, open(f'{OUT}/codewords_{t}_{s}.json', 'w')); print(t, s, n, 'intact %.1f' % a[0], 'memory', q.mean((1, 2)).round(1), 'rate', q.mean((0, 2)).round(1), 'mean %.2f' % a[1:].mean(), flush=True)
