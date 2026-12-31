"""Compared formats that keep a weight in eight stored bits, and the simulated memories.

A format turns the list of weight arrays of a network into one byte image and back.
  enc(ws) -> uint8 image          dec(image) -> list of float32 arrays
Scales are kept outside the unreliable memory for every method. Clipping ranges of the one-byte formats are
chosen per layer to minimise the expected squared error at a design error rate p, which is selected per task on validation data."""
import numpy as np
import codeword_lib as L
from paths import DATA as D
P0 = 0.05                                                             # design error rate when none is given


class OneByte:
    """Any format with one codeword per weight: sorted levels u, codewords cw, read table y (all in units of the clip range)."""
    def __init__(s, u, cw, y, clip=True, ks=np.linspace(1.2, 6, 25), p=None):
        s.u, s.cw, s.y, s.clip, s.ks = np.asarray(u, float), np.asarray(cw, np.uint8), np.asarray(y, float), clip, ks; s.e = (s.u[1:] + s.u[:-1]) / 2; s.P = L.pmat(L.spec_even(p or P0)); s.Py, s.Py2 = s.P @ s.y, s.P @ s.y ** 2
    def scale(s, w):
        if not s.clip: return float(np.abs(w).max())
        x = w if len(w) < 3000 else np.sort(w)[np.linspace(0, len(w) - 1, 3000).astype(int)]; sd = x.std() + 1e-12; best = (1e99, 1)
        for k in s.ks:
            m = k * sd; c = s.cw[np.searchsorted(s.e, x / m)]; d = (x * x - 2 * x * m * s.Py[c] + m * m * s.Py2[c]).mean(); best = min(best, (d, m))
        return best[1]
    def fit(s, ws): s.n = [len(w) for w in ws]; s.m = [s.scale(w) for w in ws]; return s
    def enc(s, ws): return np.concatenate([s.cw[np.searchsorted(s.e, w / m)] for w, m in zip(ws, s.m)])
    def dec(s, r):
        v = s.y[r].astype(np.float32); return [a * np.float32(m) for a, m in zip(np.split(v, np.cumsum(s.n)[:-1]), s.m)]


Q = np.arange(256)
# RandBET (Stutz et al.)
def rquant(p=None): return OneByte(Q / 127.5 - 1, Q, Q / 127.5 - 1, p=p)
# MSET (Ahmadilivani et al.), adapted to 8-bit weights: the highest of six value bits is stored three times
def triple(p=None):
    q = np.arange(64); b = q >> 5; mj = (((Q >> 7) & 1) + ((Q >> 6) & 1) + ((Q >> 5) & 1)) >= 2; return OneByte(q / 31.5 - 1, (b << 7) | (b << 6) | q, ((mj << 5) | (Q & 31)) / 31.5 - 1, p=p)
# Hamming (8,4)
def hamming(p=None):
    G = np.array([[1, 0, 0, 0, 0, 1, 1, 1], [0, 1, 0, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1, 1, 0]]); k = np.arange(16); B = (k[:, None] >> np.array([3, 2, 1, 0])) & 1; cw = ((B @ G) % 2) @ (1 << np.arange(8)[::-1])
    d = L.POP[Q[:, None] ^ cw[None]]; return OneByte(k / 7.5 - 1, cw, np.where(d.min(1) <= 1, d.argmin(1) / 7.5 - 1, 0.), p=p)


class Blocks:
    """4-bit or 3-bit weights protected by a linear block code. levels: per-layer clip chosen on the design residual."""
    def __init__(s, bits): s.k = 2 ** bits; s.u = (np.arange(s.k) + .5) / s.k * 2 - 1; s.e = (s.u[1:] + s.u[:-1]) / 2
    def fit(s, ws):
        s.n = [len(w) for w in ws]; s.m = []
        for w in ws:
            x = w if len(w) < 3000 else np.sort(w)[np.linspace(0, len(w) - 1, 3000).astype(int)]; sd = x.std() + 1e-12; s.m.append(min((((x - k * sd * s.u[np.searchsorted(s.e, x / (k * sd))]) ** 2).mean(), k * sd) for k in np.linspace(1.2, 5, 25))[1])
        return s
    def q(s, ws): return np.concatenate([np.searchsorted(s.e, w / m) for w, m in zip(ws, s.m)])
    def out(s, v): return [(a * m).astype(np.float32) for a, m in zip(np.split(v[:sum(s.n)], np.cumsum(s.n)[:-1]), s.m)]


class Golay(Blocks):
    """Three 4-bit weights in one extended Golay word [24, 12, 8]; the three bytes sit in three separate memory planes."""
    ENC, FIX, SYN = L.golay_tables()
    def __init__(s): super().__init__(4)
    def enc(s, ws):
        q = s.q(ws); s.pad = -len(q) % 3; q = np.r_[q, np.full(s.pad, 8)].reshape(-1, 3); c = s.ENC[q[:, 0] | (q[:, 1] << 4) | (q[:, 2] << 8)]; return np.concatenate([(c >> (8 * j)) & 255 for j in range(3)]).astype(np.uint8)
    def dec(s, r):
        b = r.reshape(3, -1).astype(np.int64); sy = s.SYN[0][b[0]] ^ s.SYN[1][b[1]] ^ s.SYN[2][b[2]]; f = s.FIX[sy]; w = b[0] | (b[1] << 8) | (b[2] << 16); m = (w ^ np.where(f < 0, 0, f)) >> 12
        v = np.stack([s.u[(m >> (4 * j)) & 15] for j in range(3)], 1); v[f < 0] = 0.; return s.out(v.ravel())


class BCH(Blocks):
    """Embedded BCH in the manner of SANAI and E3-CODE: the three top bits of 16 weights with 77 check bits, BCH(127, 50, t = 13) shortened to 125 bits, bits interleaved."""
    def __init__(s, seed=11): super().__init__(3); s.seed = seed
    def enc(s, ws):
        q = s.q(ws); s.pad = -len(q) % 16; q = np.r_[q, np.full(s.pad, 4)]; G = len(q) // 16; s.G = G; s.N = 16 * G; s.b = ((q.reshape(G, 16)[:, :, None] >> np.arange(3)) & 1).reshape(G, 48).astype(np.uint8)
        rng = np.random.default_rng(s.seed); s.chk = rng.integers(0, 2, (G, 80), dtype=np.uint8); s.full = np.concatenate([s.b, s.chk], 1); s.pm = rng.permutation(128 * G); return np.packbits(s.full.ravel()[s.pm])   # check bits of a random linear code are uniform
    def dec(s, r):
        a = np.empty(128 * s.G, np.uint8); a[s.pm] = np.unpackbits(r); a = a.reshape(s.G, 128); ok = (a[:, :125] != s.full[:, :125]).sum(1) <= 13; d = np.where(ok[:, None], s.b, a[:, :48]).reshape(s.G, 16, 3).astype(int)
        return s.out(s.u[d @ (1 << np.arange(3))].ravel())


class LDPC(Blocks):
    """4-bit weights in a rate-1/2 regular (3, 6) LDPC code of 2048 bits, bits interleaved over the whole memory, 50 rounds of normalised min-sum.
    The decoder outcome of a linear code depends only on the error pattern, so the pattern itself is decoded (check bits are drawn uniformly)."""
    def __init__(s, seed=5, iters=50):
        super().__init__(4); g = np.random.default_rng(seed); n = 2048; s.nb, s.it, s.seed = n, iters, seed; x = np.concatenate([g.permutation(n) for _ in range(3)]).reshape(-1, 6)
        while True:                                                   # remove double edges
            bad = [i for i in range(len(x)) if len(set(x[i])) < 6]
            if not bad: break
            for i in bad: j, a, b = g.integers(len(x)), g.integers(6), g.integers(6); x[i, a], x[j, b] = x[j, b], x[i, a]
        s.x = x; o = np.argsort(x.ravel(), kind='stable'); s.back = o.reshape(n, 3)                                    # the three edges of every bit
    def enc(s, ws):
        q = s.q(ws); k = s.nb // 8; s.pad = -len(q) % k; q = np.r_[q, np.full(s.pad, 8)]; s.G = len(q) // k; s.b = ((q[:, None] >> np.arange(4)) & 1).reshape(s.G, -1).astype(np.uint8); g = np.random.default_rng(s.seed + 1)
        s.full = np.concatenate([s.b, g.integers(0, 2, s.b.shape, dtype=np.uint8)], 1); s.pm = g.permutation(s.full.size); return np.packbits(s.full.ravel()[s.pm])
    def dec(s, r):
        a = np.empty(s.full.size, np.uint8); a[s.pm] = np.unpackbits(r); e = (a.reshape(s.G, -1) != s.full); ch = np.where(e, -1., 1.).astype(np.float32); hard = e.copy(); live = np.nonzero(e.any(1))[0]; M = np.zeros((len(live), len(s.x), 6), np.float32); c = ch[live]
        for _ in range(s.it):
            if not len(live): break
            Q_ = c + M.reshape(len(live), -1)[:, s.back].sum(2); hard[live] = Q_ < 0; syn = (hard[live][:, s.x].sum(2) & 1).any(1)
            if not syn.all(): live, M, c, Q_ = live[syn], M[syn], c[syn], Q_[syn]
            if not len(live): break
            V = Q_[:, s.x] - M; A = np.abs(V); o = np.argsort(A, 2)[:, :, :2]; m1 = np.take_along_axis(A, o[:, :, :1], 2); m2 = np.take_along_axis(A, o[:, :, 1:2], 2); sg = np.where(V < 0, -1., 1.).astype(np.float32); mag = np.where(np.arange(6)[None, None] == o[:, :, :1], m2, m1); M = .75 * mag * sg * sg.prod(2, keepdims=True)
        d = np.where(hard[:, :s.nb // 2], 1 - s.b, s.b).reshape(-1, 4).astype(int); return s.out(s.u[d @ (1 << np.arange(4))])


# ------------------------------------------------------------------ memories
class Memory:
    """A corrupted memory. masks(n) gives, for n byte addresses, the bits that flip when they store 0 and when they store 1.
    The cell noise u is fixed by the device seed, so the cells that fail at a low error rate also fail at all higher rates.
      even    every cell flips with probability p
      leaky   1 -> 0 is ten times as likely as 0 -> 1
      lanes   two random bit positions of the device are ten times as fragile (weak-bit memory of the article)
      banks   (block memory) measured vulnerability of blocks and bit positions of a VC707 board at 0.54 V, 1 -> 0 only, scaled to the average rate p
      mcu     (chip memory) measured power-up preference of one of 84 STM32 chips; a failing cell returns its preferred value
      fleet   virtual devices for training: random severity of the regions, preferred direction of the address groups, and bit positions
    p is the average error rate for random data."""
    _c = {}
    def __init__(s, kind, p, seed): s.k, s.p, s.seed = kind, p, seed
    @classmethod
    def fpga(cls):
        if 'f' not in cls._c: z = np.load(D + '/fpga_profile.npz'); cls._c['f'] = (z['block'], z['lane'])
        return cls._c['f']
    @classmethod
    def mcu(cls):
        if 'm' not in cls._c: cls._c['m'] = np.load(D + '/sram_pref.npz')['cnt'][:, 14 * 512:156 * 512] >= 5       # regions 0-13 and 156-159 hold firmware data
        return cls._c['m']
    def rates(s, n):
        """Failure probability e0 (stored 0 flips) and e1 (stored 1 flips) of every cell, n x 8."""
        g = np.random.default_rng(7919 * s.seed + 13); a = np.arange(n) + 512 * int(g.integers(0, 64)); p = s.p
        if s.k == 'even': return np.full((n, 8), p), np.full((n, 8), p)
        if s.k == 'leaky': return np.full((n, 8), 2 * p / 11), np.full((n, 8), min(20 * p / 11, 1.))
        if s.k == 'lanes': e = np.full(8, 8 * p / 26); e[g.choice(8, 2, replace=False)] = min(80 * p / 26, .5); return np.tile(e, (n, 1)), np.tile(e, (n, 1))
        if s.k == 'mcu': q = s.mcu()[s.seed % 84]; q = q[a % len(q)]; return np.where(q, 2 * p, 0.), np.where(q, 0., 2 * p)
        def scaled(prof, w, target):                                  # cell failure 1 - exp(-t * vulnerability) with t set to the wanted average
            lo, hi = 0., 1e8
            for _ in range(60): t = (lo + hi) / 2; lo, hi = (t, hi) if (w * (1 - np.exp(-t * prof))).mean() < target else (lo, t)
            return lo
        if s.k == 'banks':
            blk, lane = s.fpga(); t = scaled(blk[:, None] * lane[None], 1., 2 * p); o = g.permutation(len(blk)); r = blk[o][(a // 1024) % len(blk)]; return np.zeros((n, 8)), 1 - np.exp(-t * r[:, None] * lane[None])
        sev = np.exp(g.normal(0, g.choice([0., .7, 1.5]), a.max() // 512 + 1)); lane = np.exp(g.normal(0, g.choice([0., .5, 1.]), 8)); d = np.array([0., .5, 1.])[g.integers(0, 3)]; sg = g.choice([-1., 1.], 8) if g.random() < .5 else np.ones(8) * g.choice([-1., 1.])
        pol = sg[a % 8] * d; v = sev[a // 512][:, None] * lane[None]; t = scaled(v, 1., p); e = np.minimum(1 - np.exp(-t * v), .5); return e * (1 + pol[:, None]), e * (1 - pol[:, None])
    def masks(s, n):
        e0, e1 = s.rates(n); u = np.random.default_rng(104729 * s.seed + 5).random((n, 8), dtype=np.float32); w = 1 << np.arange(8)
        return ((u < e0) @ w).astype(np.uint8), ((u < e1) @ w).astype(np.uint8)
    def __call__(s, img): return apply(img, *s.masks(len(img)))


def apply(c, m0, m1): return c ^ ((c & m1) | (~c & m0))
