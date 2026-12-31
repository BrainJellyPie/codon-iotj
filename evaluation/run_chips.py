"""Accuracy with the preferred cell values of each of the 84 measured chips. usage: python evaluation/run_chips.py har|motor"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(1); t = sys.argv[1]; X, y = test_data(t, 2400); masks = {}; res = {}; grid = [('mcu', p, d) for p in (.12, .2) for d in range(84)]; one = load(t, f'one_{t}_0_0.12')
for n, m, f in [('bch', load(t, f'tuned_{t}_0_bch'), R.make('bch')), ('two fixed', one, C.Codeword(book(.12), 'fixed')), ('two adaptive', one, Two(.12)), ('cosq', load(t, f'tuned_{t}_0_cosq'), Mix(R.make('cosq', t, True))), ('two interleaved fixed', one, Mix(C.Codeword(book(.12), 'fixed'))), ('two interleaved adaptive', one, Mix(Two(.12)))]:
    a = R.score(m, t, f, grid, X, y, masks).reshape(2, 84); res[n] = a.round(3).tolist(); print(t, n, 'median', np.median(a, 1).round(1), 'worst', a.min(1).round(1), flush=True)
json.dump(res, open(f'{OUT}/chips_{t}.json', 'w'))
