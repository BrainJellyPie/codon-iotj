"""Binary weights: training with a majority vote and all evaluations.  usage: python evaluation/run_binary.py main|chips|faults|full TASK [SEED]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from binary import *
torch.set_num_threads(1); part, t = sys.argv[1:3]; s = int(sys.argv[3]) if len(sys.argv) > 3 else 0; masks = {}; c = f'{R.CACHE}/bin_{t}_{s}.pt'
if os.path.exists(c): m = load(t, f'bin_{t}_{s}')
else: m = R.tune(t, s, 'two', torch.load(f'{R.CACHE}/base_{t}_{s}.pt'), hi=.2, fmt=Low('fixed'), epochs=3 * nets.TUNE[t], lr=2e-3); torch.save(m.state_dict(), c)
path = f'{OUT}/binary_{part}_{t}_{s}.json'; res = json.load(open(path)) if os.path.exists(path) else {}
# equal: eight equal cells, complemented: four cells store the complement; two bytes: four cells in each of two bytes, interleaved: cells spread across the memory
FORMATS = {'equal, two bytes, vote': lambda: Halves('fixed'), 'equal, two bytes, adaptive': lambda: Halves('adaptive'), 'complemented, two bytes, vote': lambda: Halves('fixed', balanced=True), 'complemented, two bytes, adaptive': lambda: Halves('adaptive', balanced=True), 'equal, interleaved, vote': Spread, 'complemented, interleaved, vote': lambda: Spread(balanced=True), 'BCH (255,37)': Strong}
def ev(n, grid, X, y, shape): a = R.score(m, t, FORMATS[n](), grid, X, y, masks); res[n] = a.round(3).tolist(); json.dump(res, open(path, 'w')); q = a[-int(np.prod(shape)):].reshape(shape); print(part, t, s, n, 'first %.1f' % a[0], q.reshape(shape[0], -1).mean(1).round(1), q.mean((0, 2)).round(1), 'mean %.2f worst %.1f' % (q.mean(), q.min()), flush=True)
BEST = ('complemented, interleaved, vote', 'BCH (255,37)')
if part == 'main':
    for n in FORMATS: ev(n, grid_of(t, s), *test_data(t), (5, 7, DEVICES[t]))
if part == 'chips':
    for n in BEST: ev(n, [('mcu', p, d) for p in (.12, .2) for d in range(84)], *test_data(t, 2400), (1, 2, 84))
if part == 'faults':
    add_faults()
    for n in BEST: ev(n, [(k, p, 1000 * s + d) for k in ('columns', 'rows') for p in (.05, .08, .12, .2) for d in range(5)], *test_data(t, 2947), (2, 4, 5))
if part == 'full':                                                      # 5000 test examples
    for n in BEST: ev(n, grid_of(t, s, devices=1), *test_data(t, 5000), (5, 7, 1))
