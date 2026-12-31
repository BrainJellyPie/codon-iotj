"""Contribution of the parts of the method and settings of the estimation. The variant without fine-tuning uses the list for 5 %, all others the list for 12 %.
usage: python evaluation/run_parts.py har|motor SEED"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from scipy.cluster.vq import kmeans2
torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); p1 = .12; bk = book(p1); RT = (.02, .05, .08, .12, .16, .2); grid = [(k, p, 1000 * s + 500 + d) for k in KIND for p in RT for d in range(4)]; X, y = test_data(t, 2947); base = torch.load(f'{R.CACHE}/base_{t}_{s}.pt'); masks = {}; res = {}
def ev(n, m, f, gr=grid): a = R.score(m, t, f, gr, X, y, masks); res[n] = a.round(3).tolist(); print(t, s, n, a.reshape(len(set(q[0] for q in gr)), -1).mean(1).round(1), 'mean %.2f' % a.mean(), flush=True)


class FixedScale(C.Codeword):
    """Reads with the dictionaries of the design and divides each layer by the regression slope that follows from the estimated flip rates."""
    def dec(f, r):
        S, z, _ = (*f.infer(r), {}); B = f.B[0]; n = len(r) // 2; K = len(S); z0, z1 = z[:n], z[n:]; T0, T1 = B.T[:, 0], B.T[:, 1]; G = np.zeros((K, K))
        e0 = [C.rows(S[a], B.V[:, 0]) @ T0.T for a in range(K)]; e1 = [C.rows(S[b], B.V[:, 1]) @ T1.T for b in range(K)]
        nrm = (B.h[:, None] * B.mu ** 2).sum()
        for a in range(K):
            for b in range(K): G[a, b] = (B.h[:, None] * B.mu * (e0[a] + e1[b])).sum() / nrm
        f.g = np.clip(G[z0, z1], .05, 1.5).astype(np.float32); return f.out((T0[:, r[:n]].T + T1[:, r[n:]].T).astype(np.float32))


class True_(C.Codeword):
    """Reads with the true flip rates of the device, averaged for each group and gathered into 12 classes."""
    def dec(s, r):
        n = len(r) // 2; e0, e1 = s.mem.rates(len(r)); key = ((s.addr // 512) * 8 + s.addr % 8) * 2 + (s.addr >= n); sid = np.unique(key, return_inverse=True)[1]; c = np.bincount(sid)[:, None]
        Z = np.concatenate([np.stack([np.bincount(sid, e[:, b]) for b in range(8)], 1) / c for e in (e0, e1)], 1); u = np.unique(Z.round(6), axis=0)
        if len(u) <= 12: cen = u; z = ((Z[:, None] - u[None]) ** 2).sum(2).argmin(1)
        else: cen, z = kmeans2(np.sqrt(Z), 12, seed=1, minit='++'); k = np.unique(z, return_inverse=True)[1]; cen = np.stack([Z[k == i].mean(0) for i in range(k.max() + 1)]); z = k
        return s.out(s.read(r, (np.clip(np.stack([cen[:, :8], cen[:, 8:]], 2), 1e-5, .98), z[sid], {})))


m = load(t, f'one_{t}_{s}_{p1}'); ev('full', m, C.Codeword(bk)); f = True_(bk); ws = E.layers(m); f.fit(ws); im = f.enc(ws); a = []
for k, p, d in grid: f.mem = F.Memory(k, p, d); E.put(m, f.dec(F.apply(im, *f.mem.masks(len(im))))); a.append(100 * nets.acc(m, X, y))
res['true rates'] = np.round(a, 3).tolist(); E.put(m, [w.astype(np.float32) for w in ws]); print(t, s, 'true rates', np.reshape(a, (5, -1)).mean(1).round(1), 'mean %.2f' % np.mean(a), flush=True)
ev('no scale correction', m, C.Codeword(bk, alpha=0.)); ev('one class', m, C.Codeword(bk, 'one')); ev('fixed reading', m, C.Codeword(bk, 'fixed')); ev('fixed reading, scaled', m, FixedScale(bk))
q = R.tune(t, s, 'two', base, hi=.2, fmt=C.Codeword(bk, 'fixed')); ev('fixed reading, own training', q, C.Codeword(bk, 'fixed')); ev('no fine-tuning', load(t, f'base_{t}_{s}'), C.Codeword(book(.05)))
if t == 'har':
    sub = [z for z in grid if z[0] in ('banks', 'mcu') and z[1] >= .08]
    for K in (1, 2, 3, 4, 5, 6): ev(f'K={K}', m, C.Codeword(bk, K=K), sub)
    for b in (128, 256, 512, 1024, 2048, 4096): ev(f'block={b}', m, C.Codeword(bk, block=b), sub)
    for st in (1, 2, 4, 8, 16, 32): ev(f'stride={st}', m, C.Codeword(bk, stride=st), sub)
json.dump(res, open(f'{OUT}/parts_{t}_{s}.json', 'w'))
