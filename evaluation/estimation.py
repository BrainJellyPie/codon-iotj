"""What the stored bytes reveal: error of the flip rates against the number of bytes with two bounds, stored networks, intact memory, address groups, and maps.
usage: python evaluation/estimation.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(1); p1 = .12; B = book(p1)[0]; inf = C.Inference(B.H); res = {}; im = {}
def stored(t): m = load(t, f'one_{t}_0_{p1}'); f = Two(p1); ws = E.layers(m); f.fit(ws); return f, f.enc(ws)
def crb(S, n):
    I = np.zeros((16, 16)); d = 1e-5
    for g in (0, 1):
        q0 = np.exp(inf.stats(g, S)[0]); J = np.zeros((16, 256))
        for i in range(16): T = S.copy(); T.flat[i] += d; J[i] = (np.exp(inf.stats(g, T)[0]) - q0) / d
        I += n / 2 * (J / q0) @ J.T
    v = np.linalg.eigvalsh(I); return float(np.sqrt(np.diag(np.linalg.inv(I)).mean())), float(v[0] / v[-1])
def pair_bound(S, n):
    """The same bound for the joint probabilities of the two bytes of a codeword."""
    d = 1e-5; Q = lambda S: (C.rows(S, B.V[:, 0]).T @ (B.h[:, None] * C.rows(S, B.V[:, 1]))).ravel(); q0 = Q(S); J = []
    for i in range(16): T = S.copy(); T.flat[i] += d; J.append((Q(T) - q0) / d)
    J = np.array(J); return float(np.sqrt(np.diag(np.linalg.inv((J / np.maximum(q0, 1e-300)) @ J.T * n / 2)).mean()))
SP = (('even', L.spec_even(.05)), ('leaky', L.spec_leaky(.05)), ('lanes', L.spec_lanes(.05))); rng = np.random.default_rng(0); A = []; rmse = lambda T, S: float(((inf.one(T, it=200, prior=2.)[0] - S) ** 2).mean())
for name, S in SP:
    for n in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
        e, r = [], []
        for _ in range(40):
            w = B.V[rng.choice(len(B.h), n // 2, p=B.h)].astype(np.uint8); q = np.stack([L.flip(w[:, b], S, rng) for b in (0, 1)]); e.append(rmse(np.stack([np.bincount(x, minlength=256) for x in q]).astype(float), S)); f = np.zeros((8, 2)); c = np.zeros((8, 2))
            for b in (0, 1):
                for l in range(8):
                    v = (w[:, b] >> l) & 1; fl = v != ((q[b] >> l) & 1)
                    for k in (0, 1): f[l, k] += fl[v == k].sum(); c[l, k] += (v == k).sum()
            r.append(((f / np.maximum(c, 1) - S) ** 2).mean())
        b = crb(S, n); A.append(dict(table=name, n=n, estimated=np.sqrt(np.mean(e)), reference=np.sqrt(np.mean(r)), bound=b[0], pair_bound=pair_bound(S, n), condition=b[1]))
res['samples'] = A
for t in ('har', 'motor', 'kws', 'cifar'):
    f, img = stored(t); h = len(img) // 2; P = img.reshape(2, h); Q = []
    for name, S in SP:
        for n in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
            if n > len(img): continue
            e = []
            for _ in range(40): i = rng.choice(h, n // 2, replace=False); q = np.stack([L.flip(P[b][i], S, rng) for b in (0, 1)]); e.append(rmse(np.stack([np.bincount(x, minlength=256) for x in q]).astype(float), S))
            Q.append(dict(table=name, n=n, estimated=np.sqrt(np.mean(e))))
    S0 = inf.one(np.stack([np.bincount(x, minlength=256) for x in P]).astype(float), it=200, prior=2.)[0]; res['stored/' + t] = dict(errors=Q, intact_mean=float(S0.mean()), intact_max=float(S0.max())); print(t, len(img), 'intact memory: mean estimated rate %.4f, largest %.4f' % (S0.mean(), S0.max()), [(q['table'], q['n'], round(q['estimated'], 4)) for q in Q if q['n'] in (2048, 8192)], flush=True)
print([(a['table'], a['n'], round(a['estimated'], 4), round(a['bound'], 4), round(a['reference'], 4), a['condition']) for a in A if a['n'] in (2048, 65536)], flush=True)
f, img = stored('har'); P = []; mp = {}; N = len(img)
for kind in ('banks', 'mcu', 'even', 'leaky', 'lanes'):
    for p in (.05, .12):
        for dev in range(4):
            Mm = F.Memory(kind, p, 100 + dev); e0, e1 = Mm.rates(N); S, z = f.infer(Mm(img)); sid = f.sid; k = np.bincount(sid); t0 = np.bincount(sid, e0.mean(1)) / k; t1 = np.bincount(sid, e1.mean(1)) / k; zz = f.z; s0, s1 = S[zz].mean(1).T; ok = k >= 32; x, y = np.r_[t0[ok], t1[ok]], np.r_[s0[ok], s1[ok]]
            P.append(dict(kind=kind, p=p, dev=dev, classes=len(S), true=x.round(5).tolist(), est=y.round(5).tolist(), corr=float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-9 and y.std() > 1e-9 else None, mae=float(np.abs(x - y).mean())))
            if dev == 0 and p == .12 and kind in ('mcu', 'banks'):
                a = f.addr; nb = a.max() // 512 + 1; ix = (a % 8) * nb + a // 512; kk = np.maximum(np.bincount(ix, minlength=8 * nb), 1); g = lambda v: (np.bincount(ix, v, 8 * nb) / kk).reshape(8, nb).round(4).tolist(); mp[kind] = dict(true0=g(e0.mean(1)), true1=g(e1.mean(1)), est0=g(S[z].mean(1)[:, 0]), est1=g(S[z].mean(1)[:, 1]))
        q = [r for r in P if r['kind'] == kind and r['p'] == p]; print(kind, p, 'classes', [r['classes'] for r in q], 'correlation', [r['corr'] and round(r['corr'], 3) for r in q], 'mean error', round(np.mean([r['mae'] for r in q]), 4), flush=True)
res['groups'], res['maps'] = P, mp; json.dump(res, open(OUT + '/estimation.json', 'w'))
