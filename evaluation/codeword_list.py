"""Structure and storage error of the codeword list, and the three ways of reading in all memories. usage: python evaluation/codeword_list.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(1); bk = book(.12); B = bk[0]; g = np.random.default_rng(7); x = g.standard_normal(48000); res = {}; arr = {}
P = (.002, .005, .01, .02, .03, .05, .065, .08, .1, .12, .14, .16, .18, .2, .25); fm = dict(rquant=F.rquant(.05), hamming=F.hamming(.05), golay=F.Golay(), bch=F.BCH(), cosq=C.Scalar(.08), fixed=C.Codeword(bk, 'fixed'), two=C.Codeword(bk, 'one', alpha=0.)); cv = {}
for k, f in fm.items(): f.fit([x]); im = f.enc([x]); cv[k] = [float(np.mean([((f.dec(F.Memory('even', p, s)(im))[0] - x) ** 2).mean() for s in range(4)])) for p in P]; print(k, np.round(cv[k], 4), flush=True)
res['curves'] = dict(rates=P, curves=cv); f0, f1, f6 = C.Codeword(bk, 'fixed'), C.Codeword(bk, 'one', alpha=0.), C.Codeword(bk, 'adaptive', alpha=0.); r = {}
for k in KIND:
    r[k] = []
    for p in (.02, .05, .08, .12, .16, .2):
        e = np.zeros(3)
        for s in range(4):
            M = F.Memory(k, p, 40 + s)
            for i, f in enumerate((f0, f1, f6)): f.fit([x]); e[i] += ((f.dec(M(f.enc([x])))[0] - x) ** 2).mean() / 4
        r[k].append(e.round(5).tolist())
    print(k, r[k][3], flush=True)
res['reading'] = r
for i, p in enumerate((.12, .05, .025)):                              # mosaics of the lists for three design rates
    b = book(p)[0]; n = 900 if i == 0 else 300; lim = 2.75; a = np.linspace(-lim, lim, n); G = np.stack(np.meshgrid(a, a), 2).reshape(-1, 2); arr[f'words{i}'] = b.words(G).reshape(n, n).astype(np.int16); arr[f'mu{i}'] = b.mu; arr[f'n{i}'] = len(b.h)
S = L.spec_even(.08)
def read(c): return B.T[:, 0][:, c[..., 0]].T + B.T[:, 1][:, c[..., 1]].T
stars = []
for q in ((-1.2, 1.4), (1.45, -.9)):
    c = B.V[B.words(np.array([q]))[0]]; o = [read(c[None])[0]]
    for b in range(16): e = c.copy(); e[b // 8] ^= 1 << (b % 8); o.append(read(e[None])[0])
    stars.append(o)
arr['stars'] = np.array(stars); pair = np.array([1.35, -.85]); g = np.random.default_rng(2); n = 40000; E_ = np.linspace(-2.75, 2.75, 45); c = B.V[B.words(pair[None])[0]]; w = np.repeat(c[None], n, 0).astype(np.uint8); rd = np.stack([L.flip(w[:, i], S, g) for i in (0, 1)], 1); v = read(rd); arr['land_two'] = np.histogram2d(v[:, 0], v[:, 1], [E_, E_])[0]
f = F.rquant(.05); f.fit([x]); w = np.repeat(f.enc([pair])[None], n, 0); v = np.stack([f.y[L.flip(w[:, i], S, g)] * f.m[0] for i in (0, 1)], 1); arr['land_rquant'] = np.histogram2d(v[:, 0], v[:, 1], [E_, E_])[0]; arr['pair'] = pair
json.dump(res, open(OUT + '/codeword_list.json', 'w')); np.savez(OUT + '/codeword_list.npz', **arr); print({k: v.shape for k, v in arr.items() if hasattr(v, 'shape')})
