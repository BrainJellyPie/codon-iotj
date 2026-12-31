"""Independent checks of the building blocks. usage: python core/selftest.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import codeword_lib as L, codeword_format as C, formats as F, paths
g = np.random.default_rng(0); ok = lambda n, c, *a: print('PASS' if c else 'FAIL', n, *a)
# byte transition matrix: definition by enumeration of the eight cells
S = g.random((8, 2)) * .3; P = L.pmat(S); Q = np.array([[np.prod([(S[b, c >> b & 1] if (c ^ r) >> b & 1 else 1 - S[b, c >> b & 1]) for b in range(8)]) for r in range(256)] for c in range(0, 256, 37)]); ok('transition matrix', np.allclose(P[::37], Q)); ok('nibble factorisation', np.allclose(C.rows(S, np.arange(256)), P))
# expected storage error against simulation
B = C.CodewordList(paths.TABLES + '/normal_0.05.npz'); x = g.standard_normal((200000, 2)); w = B.words(x); V = B.V[w].astype(np.uint8); r = np.stack([L.flip(V[:, i], L.spec_even(.05), g) for i in (0, 1)], 1); y = B.T[:, 0].T[r[:, 0]] + B.T[:, 1].T[r[:, 1]]; ok('storage error of the codeword list', abs(((y - x) ** 2).mean() - B.expected(x)) < 3e-3, round(float(((y - x) ** 2).mean()), 4), round(B.expected(x), 4))
# word search: the table search equals the exhaustive search over the vocabulary with simulated errors
k = 5; e = [((x[k] - (B.T[:, 0].T[L.flip(np.full(20000, v[0], np.uint8), L.spec_even(.05), g)] + B.T[:, 1].T[L.flip(np.full(20000, v[1], np.uint8), L.spec_even(.05), g)])) ** 2).sum(1).mean() for v in B.V]; ok('word choice', e[w[k]] <= min(e) * 1.04, round(e[w[k]], 4), round(min(e), 4))
# additive dictionary against ordinary least squares on simulated bytes
S0, S1 = L.spec_leaky(.1), L.spec_lanes(.08); n = 600000; j = g.choice(len(B.h), n, p=B.h); r0, r1 = L.flip(B.V[j, 0].astype(np.uint8), S0, g), L.flip(B.V[j, 1].astype(np.uint8), S1, g); t = B.mu[j]; pi = np.array([[0., 1.], [0., 0.]]); A, D, _ = B.tables(np.stack([S0, S1]), pi, 40); e1 = ((A[0, r0] + D[1, r1] - t) ** 2).mean(); a = np.zeros((256, 2)); d = np.zeros((256, 2)); n0, n1 = np.bincount(r0, minlength=256), np.bincount(r1, minlength=256)
for _ in range(40):
    a = np.stack([np.bincount(r0, (t - d[r1])[:, i], 256) for i in (0, 1)], 1) / np.maximum(n0, 1)[:, None]; d = np.stack([np.bincount(r1, (t - a[r0])[:, i], 256) for i in (0, 1)], 1) / np.maximum(n1, 1)[:, None]
e2 = ((a[r0] + d[r1] - t) ** 2).mean(); ok('dictionary equals least squares', abs(e1 - e2) < 2e-3, round(float(e1), 4), round(float(e2), 4))
# Golay: every pattern of up to three errors is corrected, four errors are detected
f = F.Golay(); m = g.integers(0, 4096, 20000); c = f.ENC[m]; good = True
for q in range(5):
    er = np.array([sum(1 << int(b) for b in g.choice(24, q, replace=False)) for _ in m]); v = c ^ er; s = f.SYN[0][v & 255] ^ f.SYN[1][(v >> 8) & 255] ^ f.SYN[2][v >> 16]; fx = f.FIX[s]; good &= ((v ^ fx) == c).all() if q < 4 else (fx < 0).all()
ok('Golay decoder', good)
# LDPC and Hamming: clean and lightly corrupted images are restored exactly
z = g.standard_normal(4096); f = F.LDPC(); f.fit([z]); im = f.enc([z]); ok('LDPC decoder at 4 % errors', np.array_equal(f.dec(im)[0], f.dec(F.Memory('even', .04, 1)(im))[0]))
f = F.hamming(.05); f.fit([z]); im = f.enc([z]); one = im ^ (1 << g.integers(0, 8, len(im))).astype(np.uint8); ok('Hamming corrects one error', np.array_equal(f.dec(im)[0], f.dec(one)[0]))
# memories: average error rate on random data, and nesting of the failed cells over rates
for k in ('even', 'leaky', 'lanes', 'banks', 'mcu', 'fleet'):
    im = g.integers(0, 256, 60000).astype(np.uint8); e = {p: np.mean([L.POP[F.Memory(k, p, s)(im) ^ im].mean() / 8 for s in range(12)]) for p in (.02, .08, .2)}; a, b = F.Memory(k, .05, 3).masks(5000), F.Memory(k, .12, 3).masks(5000); nest = all(((u & ~v) == 0).all() for u, v in zip(a, b)); ok('memory ' + k, nest and all(abs(v / p - 1) < .2 for p, v in e.items()), {p: round(float(v), 4) for p, v in e.items()})
# the estimation recovers a known flip-rate table
S = np.clip(L.spec_lanes(.05) * np.array([[.6, 1.4]]), 0, .5); w = B.V[g.choice(len(B.h), 40000, p=B.h)].astype(np.uint8); T = np.stack([np.bincount(L.flip(w[:, i], S, g), minlength=256) for i in (0, 1)]).astype(float); E = C.Inference(B.H).one(T, prior=2.)[0]; ok('estimated flip rates', np.abs(E - S).max() < .02, 'largest error', round(float(np.abs(E - S).max()), 4))
