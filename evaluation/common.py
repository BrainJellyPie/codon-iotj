"""Shared parts of the evaluation: test data, codeword lists, binary weights, formats with reliable bits, interleaved cells, and failed bit lines and word lines."""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core'))
import codeword_lib as L, codeword_format as C, formats as F, robust as R, nets, paths, eval_lib as E
from scipy.stats import norm
OUT = paths.OUT; KIND = ('even', 'leaky', 'lanes', 'banks', 'mcu'); RATE = (.01, .02, .05, .08, .12, .16, .2)      # even, leaky, weak-bit, block and chip memory; nominal bit error rates
DEVICES = dict(motor=5, har=5, kws=3, cifar=3); EXAMPLES = dict(motor=6000, har=2947, kws=1500, cifar=1000)


def test_data(t, n=None):
    """The first n examples of a fixed random order of the test data."""
    X, y = nets.data(t)[4:6]; g = np.random.default_rng(1).permutation(len(X))[:n or EXAMPLES[t]]; return X[g], y[g]


def grid_of(t, s, rates=RATE, devices=None): return [('even', 0, 0)] + [(k, p, 1000 * s + d) for k in KIND for p in rates for d in range(devices or DEVICES[t])]
def load(t, name): m = nets.net(t); m.load_state_dict(torch.load(f'{R.CACHE}/{name}.pt')); return m.eval()


def book(p):
    """The universal codeword list for the design rate p."""
    return [C.CodewordList(f'{paths.TABLES}/normal_{p}.npz')]


class Low(C.OneByteAdaptive):
    """Binary weights in eight cells. mode 'fixed': majority vote; 'adaptive': posterior mean from the estimated flip rates."""
    def __init__(s, mode='adaptive', K=4): s.mode, s.K = mode, K; s.cw = np.array([0, 255]); s.inf = C.Inference([np.bincount(s.cw, minlength=256) / len(s.cw)])
    def fit(s, ws):
        s.n = [len(w) for w in ws]; s.lv = [np.array([-1., 1.]) * np.abs(w).mean() for w in ws]
        s.gid = np.zeros(sum(s.n), int); s.addr = np.arange(sum(s.n)); return s
    def enc(s, ws): return np.concatenate([s.cw[np.abs(w[:, None] - v[None]).argmin(1)] for w, v in zip(ws, s.lv)]).astype(np.uint8)
    def dec(s, r, dev=None):
        c = np.cumsum(s.n)[:-1]
        if s.mode == 'fixed':
            d = L.POP[np.arange(256)[:, None] ^ s.cw[None]]; W = (d == d.min(1, keepdims=True)).astype(float); W /= W.sum(1, keepdims=True); return [(W @ v)[a].astype(np.float32) for a, v in zip(np.split(r, c), s.lv)]
        S, z, tb = dev or (*s.infer(r), {})
        for k in range(len(S)):
            if k not in tb: P = C.rows(S[k], s.cw); tb[k] = (P / np.maximum(P.sum(0), 1e-300)).T
        out = np.empty((len(r), len(s.cw)))
        for k in range(len(S)): i = z == k; out[i] = tb[k][r[i]]
        return [(a @ v).astype(np.float32) for a, v in zip(np.split(out, c), s.lv)]


def cells(r):
    """Constants of 2**r equally likely intervals of a standard normal weight: borders, means and standard deviations."""
    e = norm.ppf(np.linspace(0, 1, 2 ** r + 1)); f = norm.pdf(e); M = 2 ** r; a = (f[:-1] - f[1:]) * M; ef = np.where(np.isfinite(e), e, 0) * f; v = 1 + (ef[:-1] - ef[1:]) * M - a ** 2; return e[1:-1], a, np.sqrt(v)


class Lists:
    """One-byte universal lists for the normalized position u of a weight inside its interval. tables: groups of intervals (r, q) that share one list and one dictionary,
    with r reliable bits and q the interval counted from the outside; intervals of negative weights are mirrored."""
    def __init__(s, p, tables, n=100000):
        x = np.random.default_rng(3).standard_normal(n); P = L.pmat(L.spec_even(p)); s.h, s.mu, s.key, s.tab, s.y, s.wr = [], [], {}, [], [], []
        for t, G in enumerate(tables):
            U = []
            for r, q in G: e, a, sd = cells(r); m = np.searchsorted(e, x); i = np.minimum(m, 2 ** r - 1 - m) == q; f = np.where((m < 2 ** r // 2) & (r > 0), -1., 1.); U.append(((x - a[m]) / sd[m] * f)[i])
            v = np.sort(np.concatenate([u[:20000] for u in U])); d = L.design(v[np.linspace(0, len(v) - 1, 6000).astype(int)], p); c = np.nonzero(d['h'] > 0)[0]; s.y.append(d['y']); s.wr.append((c, (P @ d['y'])[c], (P @ d['y'] ** 2)[c]))
            for (r, q), u in zip(G, U): b = s.write(t, u); s.key[r, q] = len(s.h); s.tab.append(t); h = np.bincount(b, minlength=256); s.h.append(h / len(u)); s.mu.append(np.bincount(b, u, 256) / np.maximum(h, 1))
        s.tab = np.array(s.tab)
    def write(s, t, u): c, a, b = s.wr[t]; return c[np.concatenate([(b[None] - 2 * v[:, None] * a[None]).argmin(1) for v in np.array_split(u, len(u) // 8192 + 1)])] if len(u) else np.zeros(0, int)


_L = {}
def lists(p, levels, split):
    """split: the inner and outer intervals of the same number of reliable bits have their own tables."""
    k = (p, tuple(levels), split)
    if k not in _L: _L[k] = Lists(p, [g for r in levels for g in ([[(r, q)] for q in range(max(1, 2 ** r // 2))] if split else [[(r, q) for q in range(max(1, 2 ** r // 2))]])])
    return _L[k]


class ReliableBits(C.OneByteAdaptive):
    """Reliable high bits plus adaptive reading. budget: protected bytes for all tables that are read in each classification (256 bytes each), the class index of each group, and the reliable bits.
    A weight is a[m] + s[m] B(byte), with the interval m given by its reliable bits."""
    def __init__(s, budget, K=2, mode='adaptive', split=True, p=.08): s.Q, s.K, s.mode, s.split, s.p = budget, K, mode, split, p
    def fit(s, ws):
        N = sum(map(len, ws)); s.n = [len(w) for w in ws]; s.m = [float(w.std()) + 1e-12 for w in ws]; T = lambda lv: sum(max(1, 2 ** r // 2) if s.split else 1 for r in lv); s.ok, s.lv, s.rest = False, (0,), 0
        for lv in ((0,), (0, 1), (1,), (1, 2), (2,), (2, 3), (3,)):     # numbers of reliable bits that fit into the budget
            b = int(8 * (s.Q - 256 * s.K * T(lv) - N * np.log2(s.K) / 512)); lo = lv[0]
            if b >= lo * N: s.lv, s.rest, s.ok = lv, (min(b - lo * N, N) if len(lv) > 1 else 0), True
        rest = s.rest; o = {}
        for i in np.argsort(s.n, kind='stable'): o[int(i)] = min(rest, s.n[i]); rest -= o[int(i)]
        s.lev = np.concatenate([np.r_[np.full(o[i], s.lv[-1]), np.full(n - o[i], s.lv[0])] for i, n in enumerate(s.n)]); s.P = lists(s.p, s.lv, s.split); s.inf = C.Inference(s.P.h); s.addr = np.arange(N); s.d = [0]; return s
    def enc(s, ws):
        x = np.concatenate([w / m for w, m in zip(ws, s.m)]); N = len(x); s.a, s.sd, s.gid, out = np.zeros(N), np.ones(N), np.zeros(N, int), np.zeros(N, int)
        for r in np.unique(s.lev):
            i = np.nonzero(s.lev == r)[0]; e, a, sd = cells(r); m = np.searchsorted(e, x[i]); f = np.where((m < 2 ** r // 2) & (r > 0), -1., 1.); s.a[i] = a[m]; s.sd[i] = sd[m] * f; q = np.minimum(m, 2 ** r - 1 - m) if r else m * 0; s.gid[i] = np.array([s.P.key[r, j] for j in range(max(1, 2 ** r // 2))])[q]
        s.w = np.bincount(s.gid, s.sd ** 2, len(s.P.h)); u = (x - s.a) / s.sd; s.t = s.P.tab[s.gid]
        for t in range(len(s.P.y)): i = s.t == t; out[i] = s.P.write(t, u[i])
        return out.astype(np.uint8)
    def infer(s, r): S, z, sid = s.inf.classes(r, s.gid, s.addr, s.K); return S, z[sid]
    def dec(s, r, dev=None):
        cut = np.cumsum(s.n)[:-1]
        if s.mode == 'fixed': v = s.a + s.sd * np.stack(s.P.y)[s.t, r]; return [(p * np.float32(m)).astype(np.float32) for p, m in zip(np.split(v, cut), s.m)]
        S, z, tb = dev or (*s.infer(r), {}); K = len(S)
        if 'Y' not in tb:
            Y = np.zeros((K, len(s.P.y), 256)); G1, G0 = np.zeros((K, len(s.w))), np.zeros((K, len(s.w)))
            for k in range(K):
                M = C.rows(S[k], np.arange(256))
                for t in range(len(s.P.y)):
                    g = [j for j in range(len(s.w)) if s.P.tab[j] == t]; w = [max(s.w[j], 1e-9) for j in g]; num = sum(a * (s.P.h[j] * s.P.mu[j]) for a, j in zip(w, g)) @ M; den = sum(a * s.P.h[j] for a, j in zip(w, g)) @ M; Y[k, t] = num / np.maximum(den, 1e-300); e = M @ Y[k, t]
                    for j in g: G1[k, j] = (s.P.h[j] * s.P.mu[j] * e).sum(); G0[k, j] = (s.P.h[j] * e).sum()
            tb['Y'], tb['G1'], tb['G0'] = Y, G1, G0
        v = s.a + s.sd * tb['Y'][z, s.t, r]; gn = s.a ** 2 + s.a * s.sd * tb['G0'][z, s.gid] + s.sd ** 2 * tb['G1'][z, s.gid]
        return [(p * m / np.clip(g.mean(), .05, 1.05)).astype(np.float32) for p, g, m in zip(np.split(v, cut), np.split(gn, cut), s.m)]


class Two(C.Codeword):
    """Two-byte codewords with K damage classes and one list: K kB of dictionaries."""
    def __init__(s, p, K=4): super().__init__(book(p), 'one' if K == 1 else 'adaptive', K=K)


class Mix:
    """The cells of any format, interleaved at random across the memory."""
    def __init__(s, f): s.f = f
    def fit(s, ws): s.f.fit(ws); return s
    def enc(s, ws): c = s.f.enc(ws); s.pm = np.random.default_rng(11).permutation(8 * len(c)); return np.packbits(np.unpackbits(c)[s.pm])
    def dec(s, r): a = np.empty(8 * len(r), np.uint8); a[s.pm] = np.unpackbits(r); return s.f.dec(np.packbits(a))


def add_faults():
    """Adds the memories with failed bit lines ('columns') and word lines ('rows')."""
    old = F.Memory.rates
    def rates(m, n):
        if m.k not in ('columns', 'rows'): return old(m, n)
        g = np.random.default_rng(6007 * m.seed + 17); a = np.arange(n) + 512 * int(g.integers(0, 64)); q = 2 * m.p
        if m.k == 'rows': e = np.repeat((g.random(a.max() // 64 + 1) < q)[a // 64][:, None], 8, 1)                      # 64 consecutive bytes fail together
        else: e = (g.random((a.max() // 1024 + 1, 64, 8)) < q)[a // 1024, a % 64]                                       # one bit line of a block serves bytes at intervals of 64 addresses
        e = np.where(e, .5, 0.); return e, e
    F.Memory.rates = rates
