"""Collects the plotted values in figures/figdata.npz.  usage: python figures/collect.py"""
import os, sys, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'evaluation')); from results import *
import codeword_lib as L, codeword_format as C, paths
D = {}
# Fig. 1: measured memories
z = np.load(paths.DATA + '/sram_pref.npz')['cnt'][:, 14 * 512:156 * 512]; D['f1_map'] = z[7][64 * 40:64 * 96].reshape(56, 512); D['f1_offset'] = (z.reshape(84, -1, 8, 8) / 9).mean((1, 3)); g = np.random.default_rng(0); g.random(8 * 84); maj = (z >= 5)[:, ::8].reshape(84, -1)
D['f1_within'] = np.minimum(z, 9 - z).mean((1, 2)) / 9; i = g.integers(0, 84, (900, 2)); i = i[i[:, 0] != i[:, 1]]; D['f1_between'] = np.array([(maj[a] != maj[b]).mean() for a, b in i]); del z, maj
def failed(p): return np.unpackbits(np.frombuffer(bytes.fromhex(open(p, 'rb').read().decode()), np.uint8)[::2].reshape(-1, 1024, 1), axis=2, bitorder='little') == 0
R = paths.FPGA + '/Fault Characterization/'; D['f1_blocks'] = failed(R + 'VC707/RawData/VC707-0.54.bin').sum((1, 2))
for n, p in (('VC707', 'VC707/RawData/VC707-%.2f.bin'), ('KC705', 'KC705-B/RowData/KC705B-%.2f.bin')): V = [i / 100 for i in range(53, 61) if os.path.exists(R + p % (i / 100))]; D['f1_volt_' + n] = np.array([V, [failed(R + p % v).mean() * 100 for v in V]])
# Fig. 2: drawing of the method with example flip rates
b = C.CodewordList(paths.TABLES + '/normal_0.05.npz'); S = [L.spec_even(.01), np.stack([np.full(8, .12), np.full(8, .01)], 1), np.stack([np.full(8, .02), np.full(8, .35)], 1), L.spec_lanes(.06, (6, 2))]; x, y, _ = b.tables(np.stack([S[1], S[3]]), np.array([[0., 1.], [0., 0.]]))
D['f2_rates'] = np.stack(S); D['f2_A'], D['f2_B'] = x[0][::8], y[1][::8]; D['f2_hist'] = np.stack([(b.H[0] @ L.pmat(s)).reshape(64, 4).sum(1) for s in S])
# Figs. 4 and 5: accuracy
A, I = accuracies(); D['rates'] = 100 * RATE; D['float'] = np.array([np.mean([J(f'main_{t}_{s}')['float'] for s in range(SEEDS[t])]) for t in TASKS])
for k in FORMATS:
    for t in TASKS: D[f'acc/{k}/{t}'] = A[k][t]
# Fig. 3: codeword list
for k, v in np.load(OUT + '/codeword_list.npz').items(): D['f3_' + k] = v
c = J('codeword_list'); D['f3_rates'] = 100 * np.array(c['curves']['rates']); D['f3_reading'] = np.array([c['reading'][m][3] for m in MEMORY])
for k, v in c['curves']['curves'].items(): D['f3_curve_' + k] = np.array(v)
# Fig. 6: estimation
b = J('estimation'); D['f6_n'] = np.array(sorted({a['n'] for a in b['samples']})); T3 = ('even', 'leaky', 'lanes')
for k in ('estimated', 'reference', 'bound'): D['f6_err_' + k] = np.array([[100 * a[k] for a in b['samples'] if a['table'] == s] for s in T3])
for t in TASKS: D['f6_net/' + t] = np.array([[q['n'], 100 * q['estimated'], T3.index(q['table'])] for q in b['stored/' + t]['errors']])
p = J('test_bytes')
for k in ('mcu', 'banks'):
    q = [r for r in b['groups'] if r['kind'] == k]; D['f6_group_' + k] = 100 * np.array([np.concatenate([r[a] for r in q]) for a in ('true', 'est')]); m = b['maps'][k]
    for s in ('true', 'est'): D[f'f6_map_{k}_{s}'] = 100 * (np.array(m[s + '1']) - (np.array(m[s + '0']) if k == 'mcu' else 0))
    D['f6_test/' + k] = np.array([[p[f'{k}/{r}'][f'{i} test bytes'] for i in (1, 2, 4, 8, 16)] + [p[f'{k}/{r}'][a] for a in ('stored codewords', 'design')] for r in (.05, .12, .2)])
# Fig. 7: chips, supply voltage, failed columns and rows
VOTE, STRONG = 'complemented, interleaved, vote', 'BCH (255,37)'
for t in ('har', 'motor'):
    d = {**J(f'chips_{t}'), **J(f'binary_chips_{t}_0')}; F = [{**J(f'faults_{t}_{s}'), **J(f'binary_faults_{t}_{s}')} for s in range(3)]
    for i, r in enumerate((12, 20)): D[f'f7_chips/{t}/{r}'] = np.array([np.reshape(d[k], (2, 84))[i] for k in ('bch', 'cosq', STRONG, VOTE, 'two fixed', 'two adaptive')])
    for n, k in (('two fixed',) * 2, ('two adaptive',) * 2, ('twoi fixed', 'two interleaved fixed'), ('twoi adaptive', 'two interleaved adaptive'), ('bch',) * 2, ('cosq',) * 2, ('vote', VOTE), ('strong', STRONG)): D[f'f7_fault/{t}/{n}'] = np.mean([np.reshape(x[k], (2, 4, 5)).mean(2) for x in F], 0)
mv, sig = np.linspace(-18, 18, 73), np.linspace(0, 10.5, 22); D['f7_mv'], D['f7_sig'] = mv, sig
for k in FORMATS:
    D['f7_off/' + k] = np.mean([curve(A, I, k, t, SETVOLT * 10 ** (-mv / DECADE)).mean(0) for t in TASKS], 0); D['f7_low/' + k] = np.array([np.mean([curve(A, I, k, t, np.array([SETVOLT * 10 ** (1.645 * x / DECADE)])).mean() for t in TASKS]) for x in sig])      # device at the 5th percentile
# Fig. 8: parts, settings, cost, protected memory
for t in ('har', 'motor'):
    F = [J(f'parts_{t}_{s}') for s in range(3)]; D['f8_parts/' + t] = np.array([[np.mean(d[k]) for d in F] for k in ('true rates', 'full', 'no scale correction', 'one class', 'fixed reading, own training', 'fixed reading, scaled', 'fixed reading', 'no fine-tuning')])
    if t == 'har':
        for k, v in (('K', (1, 2, 3, 4, 5, 6)), ('block', (128, 256, 512, 1024, 2048, 4096))): D['f8_sweep/' + k] = np.array([[np.reshape(d[f'{k}={i}'], (2, -1)).mean(1) for i in v] for d in F])
c = {k: v for k, v in reading_cost().items() if k not in ('two fixed', 'twoi fixed')}; D['cost_keys'], D['cost'] = np.array(list(c)), np.array(list(c.values())); r = protected(); D['f8_real'] = np.array([r[k] for k in ('motor', 'kws', 'har', 'cifar', 'resnet20')])
np.savez(HERE + '/figdata.npz', **D); print(len(D), 'arrays')
