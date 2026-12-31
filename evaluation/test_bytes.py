"""Known test bytes against the stored codewords as the source of the flip rates. Storage error of 32,768 standard normal weights in the chip and block memories.
usage: python evaluation/test_bytes.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(1); x = np.random.default_rng(11).standard_normal(32768); bk = book(.12); f = C.Codeword(bk, 'adaptive', alpha=0.); f.fit([x]); f.m = [1.]; im = f.enc([x]); N = len(im); fx = C.Codeword(bk, 'fixed', alpha=0.); fx.fit([x]); fx.m = [1.]; res = {}
def joint(inf, img, gid, addr, K=4, it=25, prior=16.):
    """The mixture model for known written bytes; both written values of a group share its class."""
    key = (addr // 512) * 8 + addr % 8; sid = np.unique(key, return_inverse=True)[1]; G = sid.max() + 1; Cn = np.stack([np.bincount(sid[gid == g] * 256 + img[gid == g].astype(int), minlength=256 * G).reshape(G, 256).astype(float) for g in (0, 1)]); T = Cn.sum(1); S1, l1 = inf.one(T); m = float(S1.mean()); up = np.stack([np.full(8, min(1.8 * m, .9)), np.full(8, m / 6)], 1); S = np.clip(np.stack([S1 * .25, S1, up, up[:, ::-1]]), 1e-5, .98); pi = np.full(4, .25); old = -1e99
    for _ in range(it):
        st = [[inf.stats(g, a) for g in (0, 1)] for a in S]; ll = np.stack([sum(Cn[g] @ st[k][g][0] for g in (0, 1)) for k in range(4)], 1) + np.log(pi); z = ll.max(1, keepdims=True); Q = np.exp(ll - z); t = Q.sum(1, keepdims=True); Q /= t; tot = float((z + np.log(t)).sum()); pi = np.maximum(Q.mean(0), 1e-4); pi /= pi.sum(); S = np.stack([inf.update([Q[:, k] @ Cn[g] for g in (0, 1)], st[k], prior) for k in range(4)])
        if tot - old < 1e-6 * abs(tot): break
        old = tot
    if 2 * (tot - l1) < 17 * 3 * np.log(len(img)): return S1[None], np.zeros(G, int)
    return S, Q.argmax(1)


inf = C.Inference([np.eye(256)[255], np.eye(256)[0]]); group = np.unique(((f.addr // 512) * 8 + f.addr % 8), return_inverse=True)[1]
for kind in ('mcu', 'banks'):
    for p in (.05, .12, .2):
        r = {}
        for d in range(8):
            M = F.Memory(kind, p, 40 + d); e0, e1 = M.rates(N); m0, m1 = M.masks(N); rd = F.apply(im, m0, m1); err = lambda v: float(((v - x) ** 2).mean())
            r.setdefault('stored codewords', []).append(err(f.dec(rd)[0])); r.setdefault('design', []).append(err(fx.dec(rd)[0]))
            g = np.random.default_rng(900 + d); order = g.permutation(N); rank = np.empty(N, int); so = order[np.argsort(group[order], kind='stable')]; st = group[so]; first = np.r_[0, np.nonzero(np.diff(st))[0] + 1]; rank[so] = np.arange(N) - np.repeat(first, np.diff(np.r_[first, N]))
            for n in (1, 2, 4, 8, 16):                                # test bytes per group of 64 bytes: they see the same failure rates, but hold known values (ones and zeros in turn)
                i = np.nonzero(rank < n)[0]; w = np.where(rank[i] % 2 == 0, 255, 0).astype(np.uint8); u = np.random.default_rng(7000 + d).random((N, 8))[i]; e = np.where((w == 255)[:, None], e1[i], e0[i]); read = w ^ ((u < e) @ (1 << np.arange(8))).astype(np.uint8)
                S, z = joint(inf, read, (w == 0).astype(int), f.addr[i])
                r.setdefault(f'{n} test bytes', []).append(err(f.dec(rd, (S, z[group], {}))[0]))
        res[f'{kind}/{p}'] = {k: float(np.mean(v)) for k, v in r.items()}; print(kind, p, {k: round(v, 4) for k, v in res[f'{kind}/{p}'].items()}, flush=True)
json.dump(res, open(OUT + '/test_bytes.json', 'w'))
