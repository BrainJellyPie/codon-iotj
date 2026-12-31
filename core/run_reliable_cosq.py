"""COSQ with reliable high bits in 4 kB of protected memory, whose tables are not charged to the protected memory.
usage: python core/run_reliable_cosq.py TASK SEED"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets, paths, robust as R, codeword_lib as L


def design(x, p, r, y=None):
    """Channel-optimised quantiser with 8 unreliable and r reliable bits: 2**r read tables of 256 entries."""
    M = 2 ** r; g = L.I ^ (L.I >> 1); n = 2
    if y is None: y = np.empty((M, 256)); y[:, g] = np.quantile(x, (np.arange(256 * M) + .5) / (256 * M)).reshape(M, 256); n = 48
    for e, k in ([(e, 12) for e in (.25, .2, .15, .1, .07, .05, .03) if e > p] if n > 2 else []) + [(p, n)]:
        P = L.pmat(L.spec_even(e))
        for _ in range(k):
            c = write(x, y, P); h = np.bincount(c, minlength=256 * M).reshape(M, 256); s = np.bincount(c, x, minlength=256 * M).reshape(M, 256); d = h @ P; y = np.where(d > 1e-300, (s @ P) / np.maximum(d, 1e-300), 0.)
    return y


def write(x, y, P):
    a, b = (y @ P.T).ravel(), ((y * y) @ P.T).ravel(); return np.concatenate([(b[None] - 2 * z[:, None] * a[None]).argmin(1) for z in np.array_split(x, len(x) // 4096 + 1)])


class Hybrid:
    """COSQ with reliable bits. The protected bytes give one more reliable bit per weight, layer by layer from the smallest layer, then a second round, and so on.
    The read tables of this format are not charged to its budget."""
    def __init__(s, p, budget): s.p, s.b, s.P, s.t = p, 8 * budget, L.pmat(L.spec_even(p)), {}
    def fit(s, ws):
        s.n = [len(w) for w in ws]; s.m = [float(w.std()) + 1e-12 for w in ws]; full, rest = divmod(s.b, sum(s.n)); s.part = []; o = {int(i): 0 for i in range(len(ws))}
        for i in np.argsort(s.n, kind='stable'): o[int(i)] = min(rest, s.n[i]); rest -= o[int(i)]
        for i, (w, m) in enumerate(zip(ws, s.m)):
            x = np.sort(w / m); x = x if len(x) < 2500 else x[np.linspace(0, len(x) - 1, 2500).astype(int)]; k = o[i]; s.part.append((k, full + 1, full))
            for r in ([full + 1] if k else []) + ([full] if k < len(w) else []): s.t[i, r] = design(x, s.p, r, s.t.get((i, r)))
        return s
    def pieces(s): return [(i, a, b, r) for i, (k, r1, r0) in enumerate(s.part) for a, b, r in ((0, k, r1), (k, s.n[i], r0)) if b > a]
    def enc(s, ws):
        s.rel = []; im = []
        for i, a, b, r in s.pieces(): c = write(ws[i][a:b] / s.m[i], s.t[i, r], s.P); s.rel.append(c >> 8); im.append((c & 255).astype(np.uint8))
        return np.concatenate(im)
    def dec(s, v):
        out = [np.empty(n, np.float32) for n in s.n]; j = 0
        for (i, a, b, r), q in zip(s.pieces(), s.rel): out[i][a:b] = s.t[i, r][q, v[j:j + b - a]] * s.m[i]; j += b - a
        return out


if __name__ == '__main__':
    torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); KIND = ('even', 'leaky', 'lanes', 'banks', 'mcu'); RATE = (.01, .02, .05, .08, .12, .16, .2); DEV = dict(motor=5, har=5, kws=2, cifar=2)[t]; NT = dict(motor=6000, har=2947, kws=1500, cifar=1000)[t]
    grid = [('even', 0, 0)] + [(k, p, 1000 * s + d) for k in KIND for p in RATE for d in range(DEV)]; X, y = nets.data(t)[4:6]; g = np.random.default_rng(1).permutation(len(X))[:NT]; X, y = X[g], y[g]; base = torch.load(f'{R.CACHE}/base_{t}_{s}.pt')
    f = Hybrid(R.SEL.get(f'{t}/cosq+', .05), 4096); m = R.tune(t, s, 'cosq', base, fmt=f); a = R.score(m, t, f, grid, X, y, {}); json.dump({'reliable-4': a.round(3).tolist()}, open(f'{paths.OUT}/reliable_cosq_{t}_{s}.json', 'w')); print(t, s, 'intact %.1f' % a[0], *['%s %.1f' % (k, v) for k, v in zip(KIND, a[1:].reshape(5, -1).mean(1))], 'mean %.2f' % a[1:].mean(), flush=True)
