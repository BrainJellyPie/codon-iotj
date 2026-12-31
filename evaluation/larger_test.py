"""Two-byte codewords with up to 5000 test examples and with dictionaries that are rounded to 8-bit integers. usage: python evaluation/larger_test.py TASK"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
torch.set_num_threads(1); t = sys.argv[1]; s = 0; p1 = .12; X, y = nets.data(t)[4:6]; g = np.random.default_rng(1).permutation(len(X)); X, y = X[g], y[g]; NT = dict(motor=6000, har=2947, kws=1500, cifar=1000)[t]; X, y = X[:5000], y[:5000]; res = {}
class Two8(Two):
    def read(f, r, dev=None):
        S, z, tb = dev or (*f.infer(r), {})
        K = len(S); n = len(r) // 2; z0, z1 = z[:n], z[n:]
        for d in set(f.d):
            m = f.dd == d
            if d not in tb: A, B, G = f.B[d].tables(S, np.bincount(z0[m] * K + z1[m], minlength=K * K).reshape(K, K)); q = max(np.abs(A).max(), np.abs(B).max()) / 127; tb[d] = (np.round(A / q) * q, np.round(B / q) * q, G)
        return super().read(r, (S, z, tb))
one = load(t, f'one_{t}_{s}_{p1}'); grid = [(k, p, 1000 * s) for k in KIND for p in RATE]
def score(m, f, sub):
    ws = E.layers(m); f.fit(ws); im = f.enc(ws); out = []
    for k, p, d in sub:
        E.put(m, f.dec(F.Memory(k, p, d)(im))); c = torch.cat([nets.fwd(m, b).argmax(1) for b in X.split(1000)]).eq(y).numpy(); out.append((100 * c[:NT].mean(), 100 * c.mean()))
    E.put(m, [w.astype(np.float32) for w in ws]); return np.array(out)
with torch.no_grad():
    for n, m, a, b in (('two', one, Two(p1), Two8(p1)),):
        q = score(m, a, grid); res[n] = q.tolist(); print(t, n, 'first %d examples %.2f, %d examples %.2f' % (NT, q[:, 0].mean(), len(X), q[:, 1].mean()), flush=True)
        q8 = score(m, b, grid); res[n + '8'] = q8.tolist(); print(t, n, 'one-byte entries %.2f' % q8[:, 1].mean(), flush=True)
json.dump(res, open(f'{OUT}/larger_test_{t}.json', 'w'))
