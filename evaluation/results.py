"""Collects the stored accuracies of all formats. The memories are listed in the order of the article: even, leaky, weak-bit, chip, block."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core')); from paths import OUT
SEEDS = dict(har=5, motor=5, kws=3, cifar=3); TASKS = list(SEEDS); RATE = np.array((.01, .02, .05, .08, .12, .16, .2)); STORED = ('even', 'leaky', 'lanes', 'banks', 'mcu'); MEMORY = ('even', 'leaky', 'lanes', 'mcu', 'banks'); ORDER = [STORED.index(m) for m in MEMORY]
FORMATS = dict(rquant='RandBET', golay='Golay (24,12)', ldpc='LDPC (2048)', hamming='Hamming (8,4)', triple='MSET', bch='BCH (127,50)', cosq='COSQ', strong='BCH (255,37), binary weights', vote='Vote, binary weights')
FORMATS.update({'two fixed': 'Two-byte in place, fixed', 'two adaptive': 'Two-byte in place, adaptive', 'twoi fixed': 'Two-byte interleaved, fixed', 'twoi adaptive': 'Two-byte interleaved, adaptive'})
SETVOLT, DECADE = .02, 18.                                             # error rate at the set voltage; millivolts for a tenfold failure rate (mean of the two boards)


def J(name): return json.load(open(f'{OUT}/{name}.json'))
def has(name): return os.path.exists(f'{OUT}/{name}.json')
def cube(v, rates=7): return np.array(v, float).reshape(5, rates, -1)[ORDER]      # memories x rates x devices


def accuracies():
    """A: format -> task -> seeds x memories x rates (mean of the devices). I: (format, task) -> accuracy in intact memory for each seed."""
    A, I, keep = {}, {}, J('keep')
    def add(k, t, v): A.setdefault(k, {}).setdefault(t, []).append(cube(v[1:]).mean(2)); I.setdefault((k, t), []).append(v[0])
    for t, n in SEEDS.items():
        for s in range(n):
            d = J(f'main_{t}_{s}')['acc']; q = keep[f'{t}/{s}']; add('bch', t, d['bch' if q['bch'][0] > q['bch'][1] else 'bch+']); add('ldpc', t, d['ldpc+'])      # both codes are interleaved by definition
            d = J(f'codewords_{t}_{s}'); [add(k, t, d[m]) for k, m in (('two adaptive', 'adaptive'), ('two fixed', 'fixed'), ('one class', 'one class'))]
            d = J(f'binary_main_{t}_{s}'); add('vote', t, d['complemented, interleaved, vote']); add('strong', t, d['BCH (255,37)'])
            d = J(f'interleaved_main_{t}_{s}'); [add({'two': 'twoi adaptive', 'twofixed': 'twoi fixed'}.get(k, k), t, v) for k, v in d.items()]
    return {k: {t: np.array(v) for t, v in x.items()} for k, x in A.items()}, I


def curve(A, I, k, t, p):
    """Mean accuracy of a format in each memory at the error rates p (memories x rates), interpolated over the logarithm of the rate; rates above 20 % count as 20 %."""
    a = A[k][t].mean(0); q = np.log10(np.clip(p, 1e-9, .2)); hi = np.array([np.interp(q, np.log10(RATE), a[m]) for m in range(5)]); w = np.clip(p / .01, 0, 1); return np.where(p < .01, np.mean(I[k, t]) * (1 - w) + a[:, :1] * w, hi)


def reading_cost():
    """Instructions per weight. All formats except the two-byte codewords in place collect their cells from eight parts of the memory."""
    c, g = J('cost_read'), J('cost_gather')['gather']; one = c['one-byte table'] + g
    return {'rquant': c['INT8'] + g, 'golay': c['Golay (24,12)'] + g, 'ldpc': c['LDPC, 2048 bits'] + g, 'hamming': one, 'triple': one, 'bch': c['BCH (127,50), t = 13'] + g, 'cosq': one, 'strong': J('cost_bch45')['BCH (255,37), t = 45, 0.05'] + g, 'vote': one,
            'two fixed': c['two-byte codeword'], 'two adaptive': c['two-byte codeword'], 'twoi fixed': c['two-byte codeword'] + g, 'twoi adaptive': c['two-byte codeword'] + g}


def protected():
    """Mean accuracy with 4 kB of protected memory: (reliable bits with fixed tables, reliable bits with adaptive reading, two-byte codewords). Fixed: the better one of common tables and one COSQ table for each layer."""
    R = {}
    for t in TASKS:
        S = range(3) if t in ('har', 'motor') else (0,); m = lambda f: np.mean([np.mean(f(s)[1:]) for s in S]); d = lambda s: J(f'protected_{t}_{s}'); n = 5 if t in ('har', 'motor') else 2
        R[t] = [max(m(lambda s: d(s)['reliable bits, fixed']), m(lambda s: J(f'reliable_cosq_{t}_{s}')['reliable-4'])), m(lambda s: d(s)['reliable bits, adaptive']), np.mean([cube(J(f'codewords_{t}_{s}')['adaptive'][1:])[:, :, :n].mean() for s in S])]
    R['resnet20'] = [np.mean(J(f'resnet20_{n}')[k][1:]) for n, k in (('rel', 'rel'), ('relinf', 'relinf'), ('two', 'two adaptive'))]; return R
