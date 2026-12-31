"""Writes the tables of the article and its supplement as CSV files to out/tables/, and the other numbers of the text to out/tables/other_numbers.txt.
usage: python evaluation/summary.py"""
import os, sys, csv; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from results import *
import torch, nets, codeword_format as C
from paths import CONFIG, TABLES
D = OUT + '/tables'; os.makedirs(D, exist_ok=True); A, I = accuracies(); NAME = dict(har='Activity', motor='Motor', kws='Speech', cifar='Image'); MEM = ['Even', 'Leaky', 'Weak-bit', 'Chip', 'Block']; f = lambda x, n=1: '' if x is None else f'{x:.{n}f}'; three = {t: range(3) if t in ('har', 'motor') else (0,) for t in TASKS}


def save(name, head, rows):
    with open(f'{D}/{name}.csv', 'w', newline='') as h: w = csv.writer(h); w.writerow(head); w.writerows(rows)
    print(f'{name}.csv: {len(rows)} rows')


# article
W = {t: sum(p.numel() for p in nets.weights(nets.net(t))) for t in TASKS}; cost = reading_cost(); mean = {k: np.mean([A[k][t].mean() for t in TASKS]) for k in FORMATS}
save('table_II_networks', ['Task', 'Weights', 'Accuracy'], [[NAME[t], W[t], f(np.mean([J(f'main_{t}_{s}')['float'] for s in range(SEEDS[t])]))] for t in TASKS])
save('table_III_accuracy', ['Format'] + [f'{100 * p:g}%' for p in RATE] + ['Mean', 'Instructions per weight'], [[n] + [f(np.mean([A[k][t].mean((0, 1))[i] for t in TASKS])) for i in range(7)] + [f(mean[k]), f(cost[k])] for k, n in FORMATS.items()])
# supplement
P = ('0.025', '0.05', '0.08', '0.12', '0.16', '0.2'); Z = {p: np.load(f'{TABLES}/normal_{p}.npz') for p in P}
save('table_S01_lists', ['Design rate (%)', 'Codewords', 'Byte values 1', 'Byte values 2', 'Storage error'], [[f'{100 * float(p):g}', len(Z[p]['V']), *[len(np.unique(Z[p]['V'][:, b])) for b in (0, 1)], f(float(Z[p]['d']), 3)] for p in P])
e = J('estimation'); N = sorted({a['n'] for a in e['samples']}); m = lambda k, n: 100 * np.mean([a[k] for a in e['samples'] if a['n'] == n])
def stored(n): v = [100 * np.mean([q['estimated'] for q in e['stored/' + t]['errors'] if q['n'] == n]) for t in TASKS if any(q['n'] == n for q in e['stored/' + t]['errors'])]; return np.mean(v)
save('table_S02_flip_rate_error', ['Bytes', 'Estimated', 'Bound, single bytes', 'Bound, pairs', 'Reference copy', 'Stored networks'], [[n] + [f(m(k, n), 2) for k in ('estimated', 'bound', 'pair_bound', 'reference')] + [f(stored(n), 2)] for n in N])
E_ = {t: [J(f'rates_{t}_{s}') for s in range(SEEDS[t])] for t in TASKS}; g = lambda t, fn: np.array([cube([fn(c) for c in R]) for R in E_[t]]); rms = lambda t, k: 100 * g(t, lambda c: c[k][1])
rows = [[n] + [f(np.sqrt((rms(t, k)[:, j] ** 2).mean())) for k in ('place', 'inter') for t in TASKS] for j, n in enumerate(MEM)]; rows += [[n] + [f(np.sqrt((rms(t, k + x) ** 2).mean())) for k in ('place', 'inter') for t in TASKS] for n, x in (('All', ''), ('All, one class', ' one'))]
save('table_S03_main_flip_rate_error', ['Memory'] + [f'{NAME[t]}, {a}' for a in ('in place', 'interleaved') for t in TASKS], rows)
b = J('test_bytes'); save('table_S04_test_bytes', ['Memory', 'Errors', '1', '2', '4', '8', '16', 'Stored bytes', 'Fixed reading'], [[n, f'{100 * p:g}%'] + [f(b[f'{k}/{p}'][x], 3) for x in [f'{i} test bytes' for i in (1, 2, 4, 8, 16)] + ['stored codewords', 'design']] for k, n in (('mcu', 'Chip'), ('banks', 'Block')) for p in (.05, .12, .2)])
v = J('voltage'); save('table_S07_voltage', ['Board and voltage', 'Failed cells (%)', 'Blocks without failure (%)', 'Worst tenth now (%)', 'Worst tenth at lowest (%)'], [[k, f(100 * x['rate'], 4)] + [f(100 * x[c], 0) for c in ('intact', 'worst', 'same')] for k, x in v.items() if x['failed'] >= 30])      # voltages with fewer failed cells are omitted
s = json.load(open(CONFIG + '/selected.json')); save('table_S09_settings', ['Format', 'Setting (%)'] + [NAME[t] for t in TASKS], [[FORMATS[k], 'design rate'] + [f'{100 * s[f"{t}/{k}+"]:g}' for t in TASKS] for k in ('rquant', 'triple', 'hamming', 'cosq')] + [[FORMATS[k], 'largest error rate in the training'] + [f'{100 * s[f"{t}/{k}+hi"]:g}' for t in TASKS] for k in ('rquant', 'triple', 'hamming', 'golay', 'bch', 'cosq')])
save('table_S10_design_rates', ['Format', 'Task', '2.5%', '5%', '8%', '12%', '16%', '20%'], [[n, NAME[t]] + [f(J(f'select_design_{t}')[f'{k}/{p}']) for p in (.025, .05, .08, .12, .16, .2)] for k, n in (('cosq', 'COSQ'), ('two', 'Two-byte')) for t in ('har', 'motor')])
save('table_S11_tasks_and_memories', ['Format'] + [f'{NAME[t]}, {x}' for t in TASKS for x in ('mean', 's.d.')] + ['Mean'] + MEM, [[n] + [f(y) for t in TASKS for x in (A[k][t].mean((1, 2)),) for y in (x.mean(), x.std(ddof=1))] + [f(mean[k])] + [f(np.mean([A[k][t].mean((0, 2))[j] for t in TASKS])) for j in range(5)] for k, n in FORMATS.items()])
def low(k):
    o = []
    for t in TASKS:
        x = [J(f'{"interleaved_low" if k[1] else "low"}_{t}_{q}').get(k[0]) for q in range(3) if has(f'low_{t}_{q}')]; x = np.array([np.r_[z[0], cube(z[1:], 4).mean((0, 2))] for z in x if z]); o.append(x.mean(0))
    return np.mean(o, 0)
rows = []
for k, n in ((('rquant', 1), 'RandBET'), (('triple', 1), 'MSET'), (('hamming', 1), 'Hamming (8,4)'), (('golay', 1), 'Golay (24,12)'), (('bch', 0), 'BCH (127,50)'), (('ldpc', 0), 'LDPC (2048)'), (('cosq', 1), 'COSQ'), (('vote', 0), 'Vote, binary weights'), (('two', 0), 'Two-byte in place'), (('two', 1), 'Two-byte interleaved')): x = low(k); rows.append([n] + [f(y) for y in x] + [f(x[1:].mean())] + [f(cost[{'two': 'twoi adaptive' if k[1] else 'two adaptive'}.get(k[0], k[0])])])
save('table_S12_up_to_5_percent', ['Format', 'Intact memory', '1%', '2%', '3%', '5%', 'Mean', 'Instructions per weight'], rows)
ch = {t: {**J(f'chips_{t}'), **J(f'binary_chips_{t}_0')} for t in ('har', 'motor')}; L = (('bch', 'BCH (127,50)'), ('cosq', 'COSQ'), ('BCH (255,37)', 'BCH (255,37), binary'), ('complemented, interleaved, vote', 'Vote, binary weights'), ('two fixed', 'In place, fixed'), ('two adaptive', 'In place, adaptive'), ('two interleaved fixed', 'Interleaved, fixed'), ('two interleaved adaptive', 'Interleaved, adaptive'))
save('table_S13_chips', ['Format'] + [f'{NAME[t]}, {p}%, {x}' for t in ch for p in (12, 20) for x in ('median', 'worst')], [[n] + [f(y) for t in ch for i in (0, 1) for z in (np.reshape(ch[t][k], (2, 84))[i],) for y in (np.median(z), z.min())] for k, n in L])
rows = []; mv = np.linspace(-5, 30, 35001)
for k, n in FORMATS.items(): a = np.mean([curve(A, I, k, t, SETVOLT * 10 ** (mv / DECADE)).mean(0) for t in TASKS], 0); i0 = np.mean([np.mean(I[k, t]) for t in TASKS]); ok = a >= i0 - 5; rows.append([n, f(i0), f(mv[ok][-1]) if ok.any() else 'below -5'])
save('table_S14_voltage_tolerance', ['Format', 'Accuracy in intact memory', 'Tolerated reduction (mV)'], rows)
ft = {t: [{**J(f'faults_{t}_{s}'), **J(f'binary_faults_{t}_{s}')} for s in range(3)] for t in ('har', 'motor')}
save('table_S15_columns_and_rows', ['Format', 'Activity, columns', 'Activity, rows', 'Motor, columns', 'Motor, rows'], [[n] + [f(np.mean([np.reshape(d[k], (2, 4, 5))[i] for d in ft[t]])) for t in ft for i in (0, 1)] for k, n in L + (('two adaptive, first division', 'In place, adaptive, only the first division'),)])
pt = {t: [J(f'parts_{t}_{s}') for s in range(3)] for t in ('har', 'motor')}; V = (('true rates', 'True flip rates known'), ('full', 'Full method'), ('no scale correction', 'No scale correction'), ('one class', 'One class'), ('fixed reading, own training', 'Fixed reading, own training'), ('fixed reading, scaled', 'Fixed reading, scaled'), ('fixed reading', 'Fixed reading'), ('no fine-tuning', 'No fine-tuning'))
rows = []
for k, n in V: x = {t: np.mean([cube(d[k], 6).mean((1, 2)) for d in pt[t]], 0) for t in pt}; rows.append([n] + [f(y) for t in pt for y in (*x[t], x[t].mean())])
save('table_S16_parts', ['Variant'] + [f'{NAME[t]}, {x}' for t in pt for x in MEM + ['Mean']], rows)
save('table_S17_settings_of_the_estimation', ['Setting', 'Value', 'Block memory', 'Chip memory'], [[n, x, *[f(np.mean([np.reshape(d[f'{k}={x}'], (2, -1))[j] for d in pt['har']])) for j in (0, 1)]] for k, n, X in (('K', 'Classes', range(1, 7)), ('block', 'Region (bytes)', (128, 256, 512, 1024, 2048, 4096)), ('stride', 'Remainders', (1, 2, 4, 8, 16, 32))) for x in X])
rows = [[NAME[t], A['one class'][t].mean()] + [g(t, lambda c: c[k]).mean() for k in ('acc place', 'acc place true', 'acc inter one', 'acc inter', 'acc inter true')] for t in TASKS]; rows.append(['Mean'] + list(np.mean([r[1:] for r in rows], 0)))
save('table_S18_true_rates', ['Network'] + [f'{a}, {x}' for a in ('In place', 'Interleaved') for x in ('one class', 'adaptive', 'true rates')], [[r[0]] + [f(x) for x in r[1:]] for r in rows])
q = lambda name, k: [np.mean([np.mean(J(f'{name}_{t}_{s}')[k][1:]) for s in three[t]]) if k in J(f'{name}_{t}_0') else None for t in TASKS]; rows = [[n] + q(a, k) for n, a, k in (('Two-byte, fixed', 'interleaved_main', 'twofixed'), ('Two-byte, fixed, own training', 'adaptive_cosq', 'two fixed, own training'), ('Two-byte, adaptive', 'interleaved_main', 'two'), ('COSQ, fixed', 'interleaved_main', 'cosq'), ('COSQ, rates known', 'adaptive_cosq', 'rates known'), ('COSQ, rates known, scaled', 'adaptive_cosq', 'rates known, scaled'))]
save('table_S19_adaptive_readings', ['Reading'] + [NAME[t] for t in TASKS] + ['Mean'], [[r[0]] + [f(x) for x in r[1:]] + [f(np.mean(r[1:])) if None not in r else ''] for r in rows])
c = J('cost_read'); mac = {}
for t in TASKS:                                                       # multiply-accumulate operations of one classification
    net = nets.net(t).eval(); n = [0]; [l.register_forward_hook(lambda l, i, o: n.__setitem__(0, n[0] + (o.numel() * l.weight[0].numel() if l.weight.dim() > 2 else l.weight.numel()))) for l in net.modules() if hasattr(l, 'weight') and l.weight.dim() > 1]
    with torch.no_grad(): net(torch.zeros({'har': (1, 9, 128), 'motor': (1, 48), 'kws': (1, 49, 10), 'cifar': (1, 3, 32, 32)}[t]))
    mac[t] = n[0]
MAC, INT8 = round(c['multiply-accumulate']), round(c['INT8'])             # instructions of one multiply-accumulate operation and of reading an 8-bit integer
add = lambda k, t: 100 * W[t] * (cost[k] - INT8) / (mac[t] * MAC + W[t] * INT8)
save('table_S20_reading_cost', ['Format', 'Instructions per weight'] + [f'{NAME[t]}, additional (%)' for t in TASKS], [[n, f(cost[k])] + [f(add(k, t)) for t in TASKS] for k, n in (('rquant', 'RandBET'), ('cosq', 'One table'), ('two adaptive', 'Two-byte in place'), ('twoi adaptive', 'Two-byte interleaved'), ('golay', 'Golay (24,12)'), ('bch', 'BCH (127,50)'), ('strong', 'BCH (255,37)'), ('ldpc', 'LDPC (2048)'))] + [['Multiply-accumulate operations', ''] + [mac[t] for t in TASKS]])
upd = sum(x for k, x in c.items() if k.startswith('EM update, plane'))       # one update of one class with both planes; the largest numbers of iterations are counted: 40 for one class, 25 for four classes in each of two divisions, 12 rounds for the dictionaries
est = {t: W[t] * c['group histogram'] * 2 + 40 * upd + 2 * 25 * 4 * upd + 2 * 25 * 4 * W[t] / 64 * c['class score per group'] + 12 * 2 * 4 * c['dictionary half round'] for t in TASKS}; one = {t: mac[t] * MAC for t in TASKS}
save('table_S21_estimation_cost', ['Instructions (millions)'] + [NAME[t] for t in TASKS], [['Estimation of the damage'] + [f(est[t] / 1e6, 0) for t in TASKS], ['One classification'] + [f(one[t] / 1e6, 2) for t in TASKS], ['Ratio'] + [f(est[t] / one[t], 0) for t in TASKS]])
r = protected(); save('table_S22_protected_memory', ['Network', 'Reliable bits, fixed', 'Reliable bits, adaptive', 'Two-byte, adaptive'], [[NAME.get(k, 'ResNet-20')] + [f(x) for x in r[k]] for k in ('motor', 'kws', 'har', 'cifar', 'resnet20')])
rows = []
for k in ('equal, two bytes, vote', 'equal, two bytes, adaptive', 'complemented, two bytes, vote', 'complemented, two bytes, adaptive', 'equal, interleaved, vote', 'complemented, interleaved, vote'): x = np.mean([np.mean([cube(J(f'binary_main_{t}_{s}')[k][1:]).mean((1, 2)) for s in range(SEEDS[t])], 0) for t in TASKS], 0); rows.append([k] + [f(y) for y in x] + [f(x.mean())])
save('table_S23_binary_weights', ['Arrangement and reading'] + MEM + ['Mean'], rows)
rows = []
for k, a, n in (('bch', 'bch', 'BCH (127,50)'), ('rel', 'rel', 'Reliable bits, fixed'), ('relinf', 'relinf', 'Reliable bits, adaptive'), ('two', 'two fixed', 'Two-byte, fixed'), ('two', 'two adaptive', 'Two-byte, adaptive')): x = J(f'resnet20_{k}')[a]; y = cube(x[1:], 5).mean((0, 2)); rows.append([n, f(x[0])] + [f(z) for z in y] + [f(y.mean())])
save('table_S24_resnet20', ['Format', 'Intact memory', '1%', '2%', '5%', '8%', '12%', 'Mean'], rows)
z = Z['0.12']; save('table_S25_codeword_list', ['c1', 'c2', 'h (%)', 'mu1', 'mu2'], [[int(a), int(b), f(100 * h, 2), f(m1, 2), f(m2, 2)] for (a, b), h, (m1, m2) in zip(z['V'], z['h'], z['mu'])])
# other numbers
with open(D + '/other_numbers.txt', 'w') as h:
    say = lambda *a: print(*a, file=h)
    say('Validation accuracy of formats with uniform levels for design rates of 5, 10, 15, and 20 %'); [say('  ', t, k, [round(J(f'design_beyond_{t}')[f'{k}/{p}'], 1) for p in (.05, .1, .15, .2)]) for t in ('har', 'motor') for k in ('rquant', 'triple', 'hamming')]
    say('Two-byte codewords (seed 0, one device): first test examples, up to 5000 examples, dictionaries with 8-bit entries'); [say('  ', t, np.mean([x[0] for x in d['two']]).round(2), np.mean([x[1] for x in d['two']]).round(2), np.mean([x[1] for x in d['two8']]).round(2)) for t in TASKS for d in (J(f'larger_test_{t}'),)]
    say('Binary weights (seed 0, one device) with 5000 examples'); [say('  ', t, {k: round(float(np.mean(x[1:])), 2) for k, x in J(f'binary_full_{t}_0').items()}) for t in ('kws', 'cifar')]
    say('Cells in eight parts of the memory, and the same networks with cells interleaved at random')
    for k, n, a in (('two', 'interleaved_main', 'two'), ('golay', 'interleaved_main', 'golay'), ('cosq', 'interleaved_main', 'cosq'), ('vote', 'binary_main', 'complemented, interleaved, vote')): x, y = [np.mean([np.mean([np.mean(J(f'{b}_{t}_{s}')[j][1:]) for s in three[t]]) for t in TASKS]) for b, j in (('eight_parts', k), (n, a))]; say('  ', k, round(x, 2), round(y, 2))
    say('Votes of binary weights and reading with the true flip rates (seed 0)'); [say('  ', t, {k: round(float(np.mean(x)), 2) for k, x in J(f'binary_true_{t}_0').items()}) for t in TASKS]
    say('Motor network with failed rows and 12 % errors: only the first division, both divisions'); say('  ', *[round(float(np.mean([np.reshape(d[k], (2, 4, 5))[1, 2] for d in ft['motor']])), 1) for k in ('two adaptive, first division', 'two adaptive')])
    say('Share of ones (%)'); [say('  ', k, round(100 * np.mean(x), 1)) for k, x in J('share_of_ones').items()]
    say('Classes kept for the image network and for random weights, even damage of 0, 2, 8, and 20 %, five devices each'); [say('  ', k, x) for k, x in J('image_classes').items()]
print(f'other_numbers.txt\nall files are in {os.path.relpath(D)}')
