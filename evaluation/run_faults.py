"""Failed bit lines (columns) and word lines (rows). 'two adaptive, first division' uses only the address groups of the first division of the memory.
All compared formats use their fine-tuned networks, also where core/run_keep.py prefers the original network.
usage: python evaluation/run_faults.py har|motor SEED"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
add_faults(); torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); X, y = test_data(t, 2947); res = {}; masks = {}; grid = [(k, p, 1000 * s + d) for k in ('columns', 'rows') for p in (.05, .08, .12, .2) for d in range(5)]; one = load(t, f'one_{t}_{s}_0.12')
for n, m, f in [('two adaptive', one, Two(.12)), ('two fixed', one, C.Codeword(book(.12), 'fixed')), ('bch', load(t, f'tuned_{t}_{s}_bch'), R.make('bch', t, True)), ('cosq', load(t, f'tuned_{t}_{s}_cosq'), Mix(R.make('cosq', t, True))), ('two interleaved fixed', one, Mix(C.Codeword(book(.12), 'fixed'))), ('two interleaved adaptive', one, Mix(Two(.12))), ('two adaptive, first division', one, Two(.12))]:
    C.DIVISIONS = 1 if 'first' in n else 2; a = R.score(m, t, f, grid, X, y, masks); res[n] = a.round(3).tolist(); print(t, s, n, a.reshape(2, 4, 5).mean(2).round(1).tolist(), 'mean', a.reshape(2, -1).mean(1).round(2), flush=True)
json.dump(res, open(f'{OUT}/faults_{t}_{s}.json', 'w'))
