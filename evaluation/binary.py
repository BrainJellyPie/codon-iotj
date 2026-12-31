"""Binary weights in eight cells per weight: interleaved vote, BCH (255,37) code, and four cells in each of two bytes."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *


class Spread(Low):
    def __init__(s, balanced=False): super().__init__('fixed'); s.x = 0xCC if balanced else 0
    def enc(s, ws): c = super().enc(ws); c = c ^ np.uint8(s.x); s.pm = np.random.default_rng(11).permutation(8 * len(c)); return np.packbits(np.unpackbits(c)[s.pm])
    def dec(s, r): a = np.empty(8 * len(r), np.uint8); a[s.pm] = np.unpackbits(r); a ^= np.tile(np.unpackbits(np.array([s.x], np.uint8)), len(r)); v = np.sign(a.reshape(-1, 8).sum(1) - 4.); return [(x * l[1]).astype(np.float32) for x, l in zip(np.split(v, np.cumsum(s.n)[:-1]), s.lv)]


class Strong(Low):
    """The decoder outcome follows from the number of errors in a block; check bits of a random linear code are uniform. Blocks with more than 45 errors keep their damaged bits."""
    def __init__(s): super().__init__('fixed')
    def enc(s, ws):
        c = super().enc(ws); b = (c > 0).astype(np.uint8); s.pad = -len(b) % 32; b = np.r_[b, np.zeros(s.pad, np.uint8)].reshape(-1, 32); g = np.random.default_rng(11); s.b = b; s.full = np.concatenate([b, g.integers(0, 2, (len(b), 224), dtype=np.uint8)], 1); s.pm = g.permutation(s.full.size); return np.packbits(s.full.ravel()[s.pm])
    def dec(s, r):
        a = np.empty(s.full.size, np.uint8); a[s.pm] = np.unpackbits(r); a = a.reshape(-1, 256); ok = (a[:, :250] != s.full[:, :250]).sum(1) <= 45; d = np.where(ok[:, None], s.b, a[:, :32]).ravel(); v = (2. * d - 1)[:sum(s.n)]; return [(x * l[1]).astype(np.float32) for x, l in zip(np.split(v, np.cumsum(s.n)[:-1]), s.lv)]


class Halves(Low):
    """Two weights share two bytes: each byte holds four cells of either weight, and the second half of the memory is written in reverse order.
    balanced: two of the four cells store the complement."""
    def __init__(s, mode, K=4, balanced=False): super().__init__(mode, K); s.x = 0xCC if balanced else 0; s.pol = np.where(L.BITS[s.x][:4] == 1, -1., 1.); s.code = np.array([0x00, 0x0F, 0xF0, 0xFF]) ^ s.x; s.inf = C.Inference([np.bincount(s.code, minlength=256) / 4])
    def fit(s, ws): super().fit(ws); s.N = sum(s.n); s.M = (s.N + 1) // 2; s.addr = np.arange(2 * s.M); s.gid = np.zeros(2 * s.M, int); return s
    def enc(s, ws): c = super().enc(ws) > 0; c = np.r_[c, np.zeros(2 * s.M - s.N, bool)].reshape(-1, 2); b = ((c[:, 0] * 0x0F + c[:, 1] * 0xF0) ^ s.x).astype(np.uint8); return np.r_[b, b[::-1]]
    def dec(s, r, dev=None):
        lo = L.BITS[np.arange(16)][:, :4].astype(float)                       # cells 0 to 3 of a half byte
        if s.mode == 'fixed': T = np.tile(((2 * lo - 1) @ s.pol / 2)[None, None], (1, 2, 1)); z = np.zeros(len(r), int)
        else:
            S, z, _ = dev or (*s.infer(r), {}); l1 = np.log(1 - S[:, :, 1]) - np.log(S[:, :, 0]); l0 = np.log(S[:, :, 1]) - np.log(1 - S[:, :, 0]); l1, l0 = l1 * np.tile(s.pol, 2), l0 * np.tile(s.pol, 2); T = np.stack([l1[:, h:h + 4] @ lo.T + l0[:, h:h + 4] @ (1 - lo.T) for h in (0, 4)], 1)
        a = np.stack([T[z, 0, r & 15], T[z, 1, r >> 4]], 1); y = a[:s.M] + a[s.M:][::-1]; v = np.sign(y) if s.mode == 'fixed' else np.tanh(np.clip(y, -60, 60) / 2); P = np.split(v.ravel()[:s.N], np.cumsum(s.n)[:-1])
        return [(x * l[1]).astype(np.float32) for x, l in zip(P, s.lv)]
