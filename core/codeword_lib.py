"""Core library: transition probabilities of damaged bytes, design of one-byte quantizers, and tables of the Golay code.

Conventions
  codeword      one stored byte, 0..255, bit position b has value 2**b
  S          flip-rate table with 8 x 2 entries; S[b, v] = probability that bit position b flips when it stores the value v
  P(S)       256 x 256 matrix; P[c, r] = probability that the written codeword c is read as r
Every format stores exactly 8 bits per weight.
"""
import numpy as np

I = np.arange(256)
BITS = ((I[:, None] >> np.arange(8)) & 1).astype(np.int64)            # BITS[c, b]
POP = BITS.sum(1)


# ------------------------------------------------------------------ flip-rate tables
def spec_even(p):
    return np.full((8, 2), p)


def spec_leaky(p, ratio=10.0):                                        # 1 -> 0 is `ratio` times as likely as 0 -> 1
    s = np.empty((8, 2)); s[:, 0] = 2 * p / (1 + ratio); s[:, 1] = 2 * p * ratio / (1 + ratio)
    return np.minimum(s, 0.5)


def spec_lanes(p, weak=(7, 3), ratio=10.0):                           # two bit positions are `ratio` times as fragile
    lo = 8 * p / (6 + 2 * ratio); s = np.full((8, 2), lo); s[list(weak)] = min(lo * ratio, 0.5)
    return s


def pmat(S):
    S = np.asarray(S, float); P = np.ones((256, 256))
    for b in range(8):
        f = S[b][BITS[:, b]][:, None]
        P *= np.where(BITS[:, b][:, None] != BITS[:, b][None], f, 1 - f)
    return P


def flip(c, S, rng):
    """Flip the bits of the bytes c (uint8 array) independently with the flip-rate table S."""
    m = np.zeros(c.shape, np.uint8)
    for b in range(8):
        bit = (c >> b) & 1
        m |= ((rng.random(c.shape, dtype=np.float32) < np.where(bit, S[b, 1], S[b, 0])).astype(np.uint8) << b).astype(np.uint8)
    return c ^ m


# ------------------------------------------------------------------ codeword table design
def e_step(x, y, P):
    """Written codeword for every weight: argmin_c E_{r|c}[(x - y_r)^2]."""
    a, b = P @ y, P @ (y * y)
    return (b[None] - 2 * x[:, None] * a[None]).argmin(1)


def read_table(h, mu, S):
    """Posterior-mean dictionary E[w | r] for written-codeword frequencies h, written means mu, flip-rate table S."""
    P = pmat(S); q = h @ P
    return np.where(q > 0, (h * mu) @ P / np.maximum(q, 1e-300), 0.0), q


def distortion(x, y, P, c=None):
    c = e_step(x, y, P) if c is None else c
    a, b = P @ y, P @ (y * y)
    return float((x * x - 2 * x * a[c] + b[c]).mean())


def design(x, p, sched=(0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03), it=12, spec=spec_even, init=None, trace=None):
    """Anneal a codeword table: alternate the write rule and the centroid while the error rate is reduced to p.
    x: sample of unit-variance weights. Returns dict(y read values, h codeword use, mu written means)."""
    x = np.sort(np.asarray(x, float))
    if init is None:
        g = I ^ (I >> 1); y = np.empty(256); y[g] = np.quantile(x, (I + .5) / 256)
    else:
        y = init.copy()
    for q in [s for s in sched if s > p] + [p]:
        P = pmat(spec(q)); n = it if q > p else 4 * it
        for _ in range(n):
            c = e_step(x, y, P); h = np.bincount(c, minlength=256) / len(x); s = np.bincount(c, x, minlength=256) / len(x)
            den = h @ P; y = np.where(den > 1e-300, (s @ P) / np.maximum(den, 1e-300), 0.0)
            if trace is not None: trace.append((q, distortion(x, y, P), int((h > 0).sum()), y.copy()))
    P = pmat(spec(p)); c = e_step(x, y, P); h = np.bincount(c, minlength=256) / len(x)
    mu = np.where(h > 0, np.bincount(c, x, minlength=256) / len(x) / np.maximum(h, 1e-300), 0.0)
    return dict(y=y, h=h, mu=mu, p=p)


# ------------------------------------------------------------------ linear codes for the competing formats
def golay_tables():
    """Extended binary Golay code [24, 12, 8]: systematic encoder and complete syndrome table (corrects 3, detects 4)."""
    g = 0b101011100011                                                # generator of the [23, 12] code
    enc = np.zeros(4096, np.int64)
    for m in range(4096):
        r = m << 11
        for i in range(22, 10, -1):
            if (r >> i) & 1: r ^= g << (i - 11)
        w = (m << 11) | r; enc[m] = (w << 1) | (bin(w).count('1') & 1)
    H = np.zeros(24, np.int64)                                        # syndrome of each single-bit error
    def syn(v):
        w = v >> 1; r = w
        for i in range(22, 10, -1):
            if (r >> i) & 1: r ^= g << (i - 11)
        return (r << 1) | (bin(v).count('1') & 1)
    for i in range(24): H[i] = syn(1 << i)
    from itertools import combinations
    fix = np.full(4096, -1, np.int64); fix[0] = 0
    for t in (1, 2, 3):
        for cb in combinations(range(24), t):
            s = 0; e = 0
            for i in cb: s ^= H[i]; e |= 1 << i
            if fix[s] < 0: fix[s] = e
            else: assert False
    synt = [np.zeros(256, np.int64) for _ in range(3)]
    for j in range(3):
        for v in range(256):
            s = 0
            for b in range(8):
                if (v >> b) & 1: s ^= H[8 * j + b]
            synt[j][v] = s
    return enc, fix, synt
