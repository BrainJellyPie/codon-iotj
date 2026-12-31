"""The proposed format: two-byte codewords from one universal list, estimation of the flip rates from the read bytes, dictionaries for the damage classes, and scale correction."""
import numpy as np, torch
import codeword_lib as L


DIVISIONS = 2                                                         # divisions of the memory that are compared; 1: only the first division
NB = L.BITS[:16, :4]; RH, RL = L.I >> 4, L.I & 15


def rows(S, c):
    """Rows P[c, :] of the byte transition matrix; the matrix is the product of two 16 x 16 nibble matrices."""
    N = []
    for o in (0, 4):
        M = np.ones((16, 16))
        for b in range(4): f = S[o + b][NB[:, b]][:, None]; M *= np.where(NB[:, b][:, None] != NB[:, b][None], f, 1 - f)
        N.append(M)
    return N[1][c >> 4][:, RH] * N[0][c & 15][:, RL]


class CodewordList:
    """Universal codeword list V (n x 2 bytes), reference frequencies h, mean weight pairs mu, dictionaries T of the design."""
    def __init__(s, path):
        z = np.load(path); s.T, s.V, s.h, s.mu, s.p = z['T'], z['V'], z['h'], z['mu'], float(z['p']); s.H = [np.bincount(s.V[:, b], s.h, 256) for b in (0, 1)]
        P = L.pmat(L.spec_even(s.p)); A = [s.T[:, b] @ P.T for b in (0, 1)]; A2 = [(s.T[:, b] ** 2) @ P.T for b in (0, 1)]; a, b = A[0][:, s.V[:, 0]], A[1][:, s.V[:, 1]]
        s.lin = torch.tensor(-2 * (a + b), dtype=torch.float32); s.cst = torch.tensor(A2[0].sum(0)[s.V[:, 0]] + A2[1].sum(0)[s.V[:, 1]] + 2 * (a * b).sum(0), dtype=torch.float32)

    def words(s, x):
        """Index of the best codeword for every weight pair x (N x 2, unit variance)."""
        x = torch.as_tensor(np.asarray(x), dtype=torch.float32); return torch.cat([(s.cst[None] + c @ s.lin).argmin(1) for c in x.split(8192)]).numpy()

    def expected(s, x):
        """Expected squared error per weight of a sample of pairs at the design error rate."""
        t = torch.as_tensor(np.asarray(x), dtype=torch.float32); return float(((s.cst[None] + t @ s.lin).min(1)[0] + (t * t).sum(1)).mean() / 2)

    def tables(s, S, pi, it=12):
        """Additive dictionaries for K damage classes. S: K x 8 x 2 flip-rate tables, pi[a, b]: share of codewords whose bytes lie in classes a and b.
        Backfitting between the two bytes gives the least-squares tables A[a] and B[b] that are shared by all partners. gain[a, b] = E[x xhat]."""
        K = len(S); M = [[rows(x, s.V[:, p]) for x in S] for p in (0, 1)]; G = [[(s.h[:, None] * m / np.maximum(s.h @ m, 1e-300)[None]).T for m in Mp] for Mp in M]; A, B = np.zeros((K, 256, 2)), np.zeros((K, 256, 2)); pi = np.asarray(pi, float) + 1e-9; pa, pb = pi / pi.sum(1, keepdims=True), pi / pi.sum(0, keepdims=True)
        for _ in range(it):
            e = np.stack([M[1][k] @ B[k] for k in range(K)]); e = np.tensordot(pa, e, (1, 0)); A = np.stack([G[0][k] @ (s.mu - e[k]) for k in range(K)])
            e = np.stack([M[0][k] @ A[k] for k in range(K)]); e = np.tensordot(pb, e, (0, 0)); B = np.stack([G[1][k] @ (s.mu - e[k]) for k in range(K)])
        c = s.h[:, None] * s.mu; u = np.array([(c * (M[0][k] @ A[k])).sum() / 2 for k in range(K)]); v = np.array([(c * (M[1][k] @ B[k])).sum() / 2 for k in range(K)])
        return A.astype(np.float32), B.astype(np.float32), np.clip(u[:, None] + v[None], .05, 1.).astype(np.float32)


class Inference:
    """Estimation of flip-rate tables. The inputs are the read bytes and the reference frequencies H[g] of the bytes of each plane. Only histograms with 256 bins are used."""
    def __init__(s, H): s.rows = [np.nonzero(h > 0)[0] for h in H]; s.h = [h[r] for h, r in zip(H, s.rows)]; s.B = [L.BITS[r] for r in s.rows]

    def stats(s, g, S):
        """log q(r), expected flips F[r, lane, v] and exposures W[r, lane, v] given the read byte r of group g."""
        J = s.h[g][:, None] * rows(S, s.rows[g]); q = np.maximum(J.sum(0), 1e-300); J = (J / q).T; W1 = J @ s.B[g]; W = np.stack([1 - W1, W1], 2); R = L.BITS
        F = np.stack([(1 - W1) * R, W1 * (1 - R)], 2); return np.log(q), F, W

    def update(s, Ch, st, prior):
        """New flip rates of one class. A failed cell can lose its value but not invert it, so the two rates of a bit position add up to one at most."""
        f = np.zeros((8, 2)); w = np.zeros((8, 2))
        for c, x in zip(Ch, st):
            if x is not None: f += np.tensordot(c, x[1], (0, 0)); w += np.tensordot(c, x[2], (0, 0))
        N = (f + prior * f.sum() / max(w.sum(), 1e-9)) / (w + prior); N = N / np.maximum(N.sum(1, keepdims=True), 1.); return np.clip(N, 1e-5, .98)

    def one(s, C, it=40, prior=16.):
        """One flip-rate table from the group histograms C[group, 256]."""
        S = np.full((8, 2), .03); use = C.sum(1) > 0
        for _ in range(it):
            st = [s.stats(g, S) if use[g] else None for g in range(len(C))]; ll = sum(float(c @ x[0]) for c, x in zip(C, st) if x is not None); N = s.update(C, st, prior)
            if np.abs(N - S).max() < 1e-5: break
            S = N
        return S, ll

    def mixture(s, img, gid, key, S1, l1, K, it, prior):
        """Mixture of K damage classes over the groups of bytes that share a key and a byte group."""
        _, first, sid = np.unique(key * len(s.h) + gid, return_index=True, return_inverse=True); G = len(first); grp = gid[first]; D = len(s.h); Cn = np.bincount(sid * 256 + img.astype(np.int64), minlength=256 * G).reshape(G, 256).astype(float)
        m = float(S1.mean()); up = np.stack([np.full(8, min(1.8 * m, .8)), np.full(8, m / 6)], 1); ini = [S1 * .25, S1 * 1.0, up, up[:, ::-1], np.full((8, 2), min(2.5 * m, .5)), np.stack([np.full(8, .01), np.full(8, min(4 * m, .95))], 1)][:K]
        S = np.clip(np.stack(ini), 1e-5, .98); pi = np.full(len(S), 1 / len(S)); old = -1e99; own = [np.nonzero(grp == g)[0] for g in range(D)]; Cg = [Cn[o] for o in own]
        for _ in range(it):
            st = [[s.stats(g, x) if len(own[g]) else None for g in range(D)] for x in S]; ll = np.empty((G, len(S)))
            for k in range(len(S)):
                for g in range(D):
                    if len(own[g]): ll[own[g], k] = Cg[g] @ st[k][g][0]
            ll += np.log(pi); z = ll.max(1, keepdims=True); Q = np.exp(ll - z); t = Q.sum(1, keepdims=True); Q /= t; tot = float((z + np.log(t)).sum()); pi = np.maximum(Q.mean(0), 1e-4); pi /= pi.sum(); S = np.stack([s.update([Q[o, k] @ c for o, c in zip(own, Cg)], st[k], prior) for k in range(len(S))])
            if tot - old < 1e-6 * abs(tot): break
            old = tot
        return tot, S, Q.argmax(1), sid

    def classes(s, img, gid, addr, K=4, block=512, stride=8, it=25, prior=16.):
        """Two divisions of the memory are compared: bytes of a region with the same remainder of the address, and consecutive lines. The more likely one is kept, and a single class if the criterion prefers it."""
        D = len(s.h); T = np.stack([np.bincount(img[gid == g], minlength=256).astype(float) for g in range(D)]); S1, l1 = s.one(T); a = (addr // block) * stride + addr % stride
        if K == 1: sid = np.unique(a * D + gid, return_inverse=True)[1]; return S1[None], np.zeros(sid.max() + 1, int), sid
        R_ = [s.mixture(img, gid, key, S1, l1, K, it, prior) for key in ((a, addr // (block // stride)) if DIVISIONS == 2 else (a,))]; j = int(np.argmax([r[0] for r in R_])); tot, S, z, sid = R_[j]; s.division = j
        if 2 * (tot - l1) < 17 * (len(S) - 1) * np.log(len(img)): return S1[None], np.zeros(sid.max() + 1, int), sid
        return S, z, sid


class Codeword:
    """books: one codeword list, or several from which each layer takes the one with the smallest expected error (the article uses one).
    mode: 'fixed' dictionaries of the design, 'adaptive' dictionaries for the damage classes estimated from the read bytes, 'one' a single class for the whole memory."""
    def __init__(s, books, mode='adaptive', K=4, block=512, stride=8, alpha=1.):
        s.B = books if isinstance(books, (list, tuple)) else [books]; s.mode, s.K, s.block, s.stride, s.alpha = mode, K, block, stride, alpha; s.inf = Inference([h for b in s.B for h in b.H]); s.cache = {}
    def fit(s, ws):
        s.n = [len(w) for w in ws]; s.m = [float(w.std()) + 1e-12 for w in ws]; s.d = []
        for w, m in zip(ws, s.m): x = (w / m)[:4096 if len(w) > 4096 else len(w) // 2 * 2].reshape(-1, 2); s.d.append(int(np.argmin([b.expected(x) for b in s.B])))
        s.np = [(n + 1) // 2 for n in s.n]; s.dd = np.repeat(s.d, s.np); N = sum(s.np); s.gid = np.r_[2 * s.dd, 2 * s.dd + 1]; s.addr = np.arange(2 * N); return s
    def enc(s, ws):
        o = []
        for w, m, d in zip(ws, s.m, s.d): x = w / m; x = np.r_[x, np.zeros(len(x) % 2)]; o.append(s.B[d].V[s.B[d].words(x.reshape(-1, 2))])
        V = np.concatenate(o); return np.concatenate([V[:, 0], V[:, 1]]).astype(np.uint8)
    def infer(s, r): s.S, s.z, s.sid = s.inf.classes(r, s.gid, s.addr, 1 if s.mode == 'one' else s.K, s.block, s.stride); return s.S, s.z[s.sid]
    def read(s, r, dev=None):
        """dev: (S, z, tables) of an earlier estimation in the same memory; the tables are filled on demand."""
        n = len(r) // 2; r0, r1 = r[:n], r[n:]; s.g = np.ones(n, np.float32); out = np.zeros((n, 2), np.float32)
        if s.mode == 'fixed':
            for d in set(s.d): m = s.dd == d; T = s.B[d].T; out[m] = T[:, 0].T[r0[m]] + T[:, 1].T[r1[m]]
            return out
        S, z, tb = dev or (*s.infer(r), {}); K = len(S); z0, z1 = z[:n], z[n:]
        for d in set(s.d):
            m = s.dd == d
            if d not in tb: tb[d] = s.B[d].tables(S, np.bincount(z0[m] * K + z1[m], minlength=K * K).reshape(K, K))
            A, B, g = tb[d]; a, b = z0[m], z1[m]; out[m] = A[a, r0[m]] + B[b, r1[m]]; s.g[m] = g[a, b]
        return out
    def out(s, v):
        """Undo the scales. The posterior mean shrinks weights by a known factor g; each layer is rescaled by its mean factor so that activations keep their size."""
        c = np.cumsum(s.np)[:-1]; return [(a.ravel()[:n] * np.float32(m * float(h.mean()) ** -s.alpha)).astype(np.float32) for a, h, m, n in zip(np.split(v, c), np.split(s.g, c), s.m, s.n)]
    def dec(s, r, dev=None): return s.out(s.read(r, dev))


class Scalar:
    """Channel-optimised scalar quantiser (Farvardin and Vaishampayan 1987): one table for each layer, designed by noisy channel relaxation."""
    def __init__(s, p=.05, base=None): s.p = p
    def fit(s, ws):
        s.n = [len(w) for w in ws]; s.m = [float(w.std()) + 1e-12 for w in ws]; s.t = []
        old = getattr(s, 'old', [None] * len(ws))                                                                     # later fits start from the previous table
        for w, m, o in zip(ws, s.m, old): x = w / m; x = x if len(x) < 2500 else np.sort(x)[np.linspace(0, len(x) - 1, 2500).astype(int)]; s.t.append(L.design(x, s.p) if o is None else L.design(x, s.p, sched=(), it=2, init=o['y']))
        s.old = s.t
        s.P = L.pmat(L.spec_even(s.p)); return s
    def enc(s, ws): return np.concatenate([np.concatenate([L.e_step(b, t['y'], s.P) for b in np.array_split(w / m, len(w) // 8192 + 1)]) for w, m, t in zip(ws, s.m, s.t)]).astype(np.uint8)
    def dec(s, r): return [(t['y'][a] * m).astype(np.float32) for a, m, t in zip(np.split(r, np.cumsum(s.n)[:-1]), s.m, s.t)]


class OneByteAdaptive:
    """One-byte formats that are read with the same estimation; base class of the binary weights and of the format with reliable bits."""
    def infer(s, r): S, z, sid = s.inf.classes(r, s.gid, s.addr, s.K); return S, z[sid]
