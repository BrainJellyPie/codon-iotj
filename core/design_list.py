"""Design of the universal codeword list with an exhaustive search over the 65,536 codewords of two bytes.
usage: python core/design_list.py P0 SEED      writes tables/normal_P0.npz"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import codeword_lib as L, additive as T, paths
torch.set_num_threads(int(os.environ.get('NT', 1)))


def search(X, Tb, P):
    """Best codeword for each pair. The cost of a codeword is separable except for one 256 x 256 cross term."""
    A, A2 = T.moments(Tb, P); K = torch.tensor(A2[:, 0].sum(0)[:, None] + A2[:, 1].sum(0)[None] + 2 * A[:, 0].T @ A[:, 1], dtype=torch.float32); x = torch.tensor(X, dtype=torch.float32)
    f = -2 * x @ torch.tensor(A[:, 0], dtype=torch.float32); g = -2 * x @ torch.tensor(A[:, 1], dtype=torch.float32); out = np.empty((len(X), 2), int)
    for i in range(0, len(X), 200):
        v, j = (K[None] + g[i:i + 200, None, :]).min(2); c1 = (v + f[i:i + 200]).argmin(1); out[i:i + 200, 0] = c1; out[i:i + 200, 1] = j[torch.arange(len(c1)), c1]
    return out


def design2(X, p, seed=0, sched=(.25, .2, .16, .13, .1, .08, .065, .05, .04, .03), it=8, spread=.6, log=None):
    rng = np.random.default_rng(seed); base = L.design(np.sort(X.ravel())[::max(1, X.size // 4000)], .2)['y']; th = rng.uniform(.3, .8); R = np.array([[np.cos(th), np.sin(th)], [np.sin(th), -np.cos(th)]])
    Tb = R[:, :, None] * np.stack([base, base[rng.permutation(256)] if seed % 2 else base])[None] + .05 * rng.standard_normal((2, 2, 256))
    for q in [s for s in sched if s > p] + [p]:
        P = L.pmat(L.spec_even(q)); old = 1e9
        for k in range(it if q > p else 5 * it):
            C = search(X, Tb, P); Tb = T.tables(X, C, P); d = T.distortion(X, C, Tb, P)
            if log is not None: log.append((q, d, len(np.unique(C[:, 0] * 256 + C[:, 1])), len(np.unique(C[:, 0])), len(np.unique(C[:, 1]))))
            if old - d < 2e-4 * old and k > 2: break
            old = d
    return Tb, C, d


def vocabulary(X, C):
    """Codeword list with frequency and mean weight pair."""
    k, inv = np.unique(C[:, 0] * 256 + C[:, 1], return_inverse=True); h = np.bincount(inv) / len(X); mu = np.stack([np.bincount(inv, X[:, i]) for i in range(2)], 1) / np.bincount(inv)[:, None]
    return np.stack([k // 256, k % 256], 1), h, mu


if __name__ == '__main__':
    p, s = float(sys.argv[1]), int(sys.argv[2]); g = np.random.default_rng(100 + s); X = g.standard_normal((6000, 2)); X = (X - X.mean(0)) / X.std(0); t = time.time(); log = []
    Tb, C, d = design2(X, p, s, log=log); V, h, mu = vocabulary(X, C)
    np.savez(f'{paths.TABLES}/normal_{p:g}.npz', T=Tb, V=V, h=h, mu=mu, p=p, d=d, log=np.array(log)); print('design rate', p, 'storage error %.4f' % d, 'codewords', len(V), '%.0f s' % (time.time() - t), flush=True)
