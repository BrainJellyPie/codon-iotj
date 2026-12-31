"""Complemented and interleaved cells of binary weights, read with the true mean flip rates of each address group.  usage: python evaluation/run_binary_true.py TASK SEED"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from binary import *
torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); DEV = dict(motor=5, har=5, kws=2, cifar=2)[t]; NT = dict(motor=6000, har=2947, kws=1500, cifar=1000)[t]; X, y = nets.data(t)[4:6]; g = np.random.default_rng(1).permutation(len(X))[:NT]; X, y = X[g], y[g]; m = load(t, f'bin_{t}_{s}')
class TrueRates(Spread):
    def dec(f, r):
        n = len(r); e0, e1 = f.mem.rates(n); k = np.arange(n); sid = (k // 512) * 8 + k % 8; c = np.bincount(sid)[:, None]; S0, S1 = [np.clip((np.stack([np.bincount(sid, e[:, b]) for b in range(8)], 1) / c)[sid], 1e-5, 1 - 1e-5) for e in (e0, e1)]      # mean rates of the address group, bit b of the byte
        b = L.BITS[r].astype(float); lam = np.where(b == 1, np.log(1 - S1) - np.log(S0), np.log(S1) - np.log(1 - S0))[:, ::-1].ravel()                                                         # np.unpackbits lists the highest bit first
        a = np.empty(8 * n); a[f.pm] = lam; a = a.reshape(-1, 8) * np.where(np.unpackbits(np.array([f.x], np.uint8)) == 1, -1., 1.); v = np.tanh(np.clip(a.sum(1), -60, 60) / 2); return [(x * l[1]).astype(np.float32) for x, l in zip(np.split(v, np.cumsum(f.n)[:-1]), f.lv)]
res = {}
for n, f in (('vote', Spread(balanced=True)), ('true rates', TrueRates(balanced=True))):
    ws = E.layers(m); f.fit(ws); im = f.enc(ws); o = []
    for k in KIND:
        for p in RATE:
            for d in range(DEV): f.mem = F.Memory(k, p, 1000 * s + d); E.put(m, f.dec(f.mem(im))); o.append(100 * nets.acc(m, X, y))
    E.put(m, [w.astype(np.float32) for w in ws]); q = np.array(o).reshape(5, 7, DEV); res[n] = q.round(3).tolist(); print(t, s, n, 'memory', q.mean((1, 2)).round(1), 'rate', q.mean((0, 2)).round(1), 'mean %.2f' % q.mean(), flush=True)
json.dump(res, open(f'{OUT}/binary_true_{t}_{s}.json', 'w'))
