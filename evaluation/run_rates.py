"""Error of the 16 estimated flip rates of each address group in the memories of the main evaluation, and accuracy with the true flip rates or a single class.
usage: python evaluation/run_rates.py TASK SEED"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from scipy.cluster.vq import kmeans2
torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); X, y = test_data(t); m = load(t, f'one_{t}_{s}_0.12'); grid = grid_of(t, s)[1:]; ws = E.layers(m); f = Two(.12); f.fit(ws); im = f.enc(ws); n = len(im); h = n // 2; pm = np.random.default_rng(11).permutation(8 * n); q = np.packbits(np.unpackbits(im)[pm])
f1 = Two(.12, 1); f1.fit(ws); key = ((f.addr // 512) * 8 + f.addr % 8) * 2 + (f.addr >= h); sid = np.unique(key, return_inverse=True)[1]; cnt = np.bincount(sid)
def undo(r): a = np.empty(8 * n, np.uint8); a[pm] = np.unpackbits(r); return np.packbits(a)
def group(e, i): c = np.bincount(i)[:, None]; return np.stack([np.bincount(i, e[:, b]) for b in range(8)], 1) / c
def err(S, z, e0, e1):                                   # root-mean-square error of the 16 rates of the address groups of the first division, weighted by their bytes
    c = np.bincount(sid); T = np.stack([group(e0, sid), group(e1, sid)], 2); P = np.stack([np.stack([np.bincount(sid, S[z][:, b, v]) for b in range(8)], 1) / c[:, None] for v in (0, 1)], 2); w = c / c.sum()
    return float(np.sqrt((w[:, None, None] * (T - P) ** 2).sum() / 16)), float(np.sqrt((w[:, None, None] * (T - (w[:, None, None] * T).sum(0)) ** 2).sum() / 16)), float(np.corrcoef(T.ravel(), P.ravel())[0, 1]) if T.std() > 1e-9 and P.std() > 1e-9 else None
def true_classes(e0, e1):                                # true rates averaged over each address group and gathered into at most 12 classes
    Z = np.concatenate([group(e0, sid), group(e1, sid)], 1); u = np.unique(Z.round(6), axis=0)
    if len(u) <= 12: cen = u; z = ((Z[:, None] - u[None]) ** 2).sum(2).argmin(1)
    else: _, z = kmeans2(np.sqrt(Z), 12, seed=1, minit='++'); z = np.unique(z, return_inverse=True)[1]; cen = np.stack([Z[z == i].mean(0) for i in range(z.max() + 1)])
    return np.clip(np.stack([cen[:, :8], cen[:, 8:]], 2), 1e-5, .98), z[sid]
def acc(v): E.put(m, f.out(v)); a = 100 * nets.acc(m, X, y); return round(a, 3)
R_ = []; t0 = time.time()
for k, p, d in grid:
    M = F.Memory(k, p, d); m0, m1 = M.masks(n); e0, e1 = M.rates(n); e0 = np.broadcast_to(e0, (n, 8)); e1 = np.broadcast_to(e1, (n, 8)); r = F.apply(im, m0, m1); c = dict(kind=k, p=p, dev=d, flips=float(L.POP[r ^ im].mean() / 8))
    S, z = f.infer(r); c['place'] = [len(S), *err(S, z, e0, e1)]; Sa, za = f1.infer(r); c['place one'] = [1, *err(Sa, za, e0, e1)]
    c['acc place'] = acc(f.read(r, (S, z, {}))); Tt = true_classes(e0, e1); c['acc place true'] = acc(f.read(r, (*Tt, {})))
    # interleaved cells: rates of the cells that hold bit b of byte i. np.unpackbits lists the highest bit first
    x0, x1 = [np.empty(8 * n) for _ in (0, 1)]; x0[pm] = e0[:, ::-1].ravel(); x1[pm] = e1[:, ::-1].ravel(); x0, x1 = x0.reshape(n, 8)[:, ::-1], x1.reshape(n, 8)[:, ::-1]; ri = undo(F.apply(q, m0, m1))
    S, z = f.infer(ri); c['inter'] = [len(S), *err(S, z, x0, x1)]; Sa, za = f1.infer(ri); c['inter one'] = [1, *err(Sa, za, x0, x1)]; c['acc inter'] = acc(f.read(ri, (S, z, {}))); c['acc inter one'] = acc(f.read(ri, (Sa, za, {}))) if len(S) > 1 else c['acc inter']
    Tm = np.clip(np.stack([x0.mean(0), x1.mean(0)], 1), 1e-5, .98)[None]; c['acc inter true'] = acc(f.read(ri, (Tm, np.zeros(n, int), {}))); R_.append(c)
    if len(R_) in (5, 20): print(t, s, len(R_), '%.0f s' % (time.time() - t0), flush=True)
json.dump(R_, open(f'{OUT}/rates_{t}_{s}.json', 'w')); print(t, s, 'done %.0f s' % (time.time() - t0), {a: round(float(np.mean([c[a] for c in R_])), 2) for a in R_[0] if a[:3] == 'acc'}, flush=True)
