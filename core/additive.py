"""Additive dictionaries of the design: a weight pair is read as the sum of one table entry for each byte. The design alternates between the best codeword for
each weight pair and the least-squares tables while the error rate is reduced to the design rate (noisy channel relaxation, Gadkari and Rose 1999)."""
import numpy as np
import codeword_lib as L


def moments(T, P):
    """First and second moments of every table entry after flips. T: m x m x 256, P: 256 x 256 or one matrix per byte."""
    m = T.shape[1]; P = [P] * m if np.ndim(P) == 2 else P
    A = np.stack([T[:, b] @ P[b].T for b in range(m)], 1); A2 = np.stack([(T[:, b] ** 2) @ P[b].T for b in range(m)], 1)
    return A, A2


def tables(X, C, P, lam=1e-6, w=None):
    """Least-squares additive tables for codewords C and transition probabilities P (exact normal equations)."""
    N, m = C.shape; Pb = [P] * m if np.ndim(P) == 2 else P; W = np.full(N, 1 / N) if w is None else w; M = np.zeros((256 * m, 256 * m)); B = np.zeros((256 * m, X.shape[1]))
    for a in range(m):
        ia = slice(256 * a, 256 * a + 256); h = np.bincount(C[:, a], W, 256); M[ia, ia] = np.diag(h @ Pb[a])
        for i in range(X.shape[1]): B[ia, i] = Pb[a].T @ np.bincount(C[:, a], W * X[:, i], 256)
        for b in range(a):
            H = np.zeros((256, 256)); np.add.at(H, (C[:, a], C[:, b]), W); J = Pb[a].T @ H @ Pb[b]; ib = slice(256 * b, 256 * b + 256); M[ia, ib] = J; M[ib, ia] = J.T
    s = np.linalg.solve(M + lam / 256 * np.eye(256 * m), B)
    return np.stack([s[256 * b:256 * b + 256].T for b in range(m)], 1)                                         # weights x bytes x 256


def distortion(X, C, T, P):
    """Mean squared error per weight, exact expectation over flips."""
    m = T.shape[1]; A, A2 = moments(T, P); S = np.zeros_like(X); V = np.zeros(len(X))
    for b in range(m): a = A[:, b][:, C[:, b]].T; S += a; V += A2[:, b].sum(0)[C[:, b]] - (a * a).sum(1)
    return float((((X - S) ** 2).sum(1) + V).mean() / X.shape[1])
