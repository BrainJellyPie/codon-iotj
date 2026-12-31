"""Builds the task files from the downloaded archives in data/.
har.npz    UCI HAR raw inertial windows (official subject split)
motor.npz  UCI Sensorless Drive Diagnosis (random split fixed by seed 0; 40,000 training rows)
kws.npz    Speech Commands v0.02, 12 classes, 49 x 10 MFCC (official validation and test lists)
cifar.npz  CIFAR-10 images; cifar100.npz and cifar100_train.npz hold the CIFAR-100 images
usage: python core/prep_data.py [har motor kws cifar]"""
import sys, os, io, zipfile, tarfile, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import DATA as D


def har():
    z = zipfile.ZipFile(D + '/har.zip'); z2 = zipfile.ZipFile(io.BytesIO(z.read('UCI HAR Dataset.zip')))
    L = lambda n: np.loadtxt(io.BytesIO(z2.read('UCI HAR Dataset/' + n)))
    ch = [f'{a}_{b}' for a in ('body_acc', 'body_gyro', 'total_acc') for b in 'xyz']
    def split(s): return np.stack([L(f'{s}/Inertial Signals/{c}_{s}.txt') for c in ch], 1).astype('f4'), L(f'{s}/y_{s}.txt').astype(int) - 1, L(f'{s}/subject_{s}.txt').astype(int)
    X, y, s = split('train'); Xt, yt, st = split('test'); m, sd = X.mean((0, 2), keepdims=True), X.std((0, 2), keepdims=True)
    np.savez(D + '/har.npz', X=(X - m) / sd, y=y, s=s, Xt=(Xt - m) / sd, yt=yt); print('har', X.shape, Xt.shape)


def motor():
    z = zipfile.ZipFile(D + '/sdd.zip'); T = np.loadtxt(io.BytesIO(z.read([n for n in z.namelist() if n.endswith('.txt')][0])))
    T = T[np.random.default_rng(0).permutation(len(T))]; X = T[:, :-1]; q = np.quantile(X[:40000], [.01, .99], 0); X = np.clip(X, q[0], q[1])
    X = ((X - X[:40000].mean(0)) / (X[:40000].std(0) + 1e-12)).astype('f4'); y = T[:, -1].astype(int) - 1
    np.savez(D + '/motor.npz', X=X[:40000], y=y[:40000], Xt=X[40000:], yt=y[40000:]); print('motor', X.shape)


def kws():
    import torch
    torch.set_num_threads(2); WORDS = 'yes no up down left right on off stop go'.split(); rng = np.random.default_rng(0)
    n = 640; hop = 320; fb = np.zeros((40, n // 2 + 1)); mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    e = inv(np.linspace(mel(20), mel(7600), 42)); f = np.linspace(0, 8000, n // 2 + 1)
    for i in range(40): fb[i] = np.clip(np.minimum((f - e[i]) / (e[i + 1] - e[i]), (e[i + 2] - f) / (e[i + 2] - e[i + 1])), 0, None)
    fb = torch.tensor(fb, dtype=torch.float32); k = np.arange(10)[:, None]; dct = torch.tensor(np.cos(np.pi * k * (np.arange(40)[None] + .5) / 40) * np.sqrt(2 / 40), dtype=torch.float32); win = torch.hann_window(n)
    def mfcc(a):
        x = torch.tensor(a.astype('f4') / 32768); s = torch.stft(x, n, hop, window=win, center=False, return_complex=True).abs() ** 2
        return (torch.log(s.transpose(1, 2) @ fb.T + 1e-6) @ dct.T).numpy().astype('f4')
    tf = tarfile.open(D + '/speech.tar.gz', 'r:gz'); wav = {}; lists = {}; bg = []
    for m in tf:
        nm = m.name.lstrip('./')
        if nm.endswith('.txt') and 'list' in nm: lists[nm] = set(tf.extractfile(m).read().decode().split())
        elif nm.endswith('.wav'):
            w, fn = nm.split('/')[-2:]; b = tf.extractfile(m).read(); a = np.frombuffer(b[44:44 + 2 * ((len(b) - 44) // 2)], '<i2')
            if w == '_background_noise_': bg.append(a); continue
            if w not in WORDS and int(hashlib.md5(nm.encode()).hexdigest(), 16) % 7: continue        # one in seven of the other words
            wav[f'{w}/{fn}'] = np.pad(a[:16000], (0, max(0, 16000 - len(a))))
    te, va = lists['testing_list.txt'], lists['validation_list.txt']; out = {}
    for sp in ('train', 'val', 'test'):
        ks = sorted(k for k in wav if (k in te) == (sp == 'test') and (k in va) == (sp == 'val')); y = np.array([WORDS.index(k.split('/')[0]) if k.split('/')[0] in WORDS else 10 for k in ks])
        A = np.stack([wav[k] for k in ks]); m = int(np.bincount(y)[:10].mean()); sil = []
        for _ in range(m): b = bg[rng.integers(len(bg))]; o = rng.integers(len(b) - 16000); sil.append((b[o:o + 16000] * rng.random()).astype(np.int16))
        A = np.concatenate([A, np.stack(sil)]); y = np.r_[y, np.full(m, 11)]; out['X' + sp] = np.concatenate([mfcc(A[i:i + 2000]) for i in range(0, len(A), 2000)]); out['y' + sp] = y; print(sp, A.shape, np.bincount(y))
    mu, sd = out['Xtrain'].mean((0, 1)), out['Xtrain'].std((0, 1))
    f = lambda s: ((out['X' + s] - mu) / sd).astype('f4')
    np.savez(D + '/kws.npz', X=f('train'), y=out['ytrain'], Xv=f('val'), yv=out['yval'], Xt=f('test'), yt=out['ytest'])


def cifar():
    import pyarrow.parquet as pq
    from PIL import Image
    def rd(p, img, lab):
        t = pq.read_table(p).to_pydict(); return np.stack([np.asarray(Image.open(io.BytesIO(r['bytes'])).convert('RGB')) for r in t[img]]), np.array(t[lab])
    X, y = rd(D + '/cifar_train.parquet', 'img', 'label'); Xt, yt = rd(D + '/cifar_test.parquet', 'img', 'label'); np.savez(D + '/cifar.npz', X=X, y=y, Xt=Xt, yt=yt); print('cifar', X.shape, Xt.shape)
    Xt, yt = rd(D + '/cifar100_test.parquet', 'img', 'fine_label'); np.savez(D + '/cifar100.npz', Xt=Xt, yt=yt); print('cifar100', Xt.shape)
    X, y = rd(D + '/cifar100_train.parquet', 'img', 'fine_label'); np.savez(D + '/cifar100_train.npz', X=X, y=y); print('cifar100 training', X.shape)


if __name__ == '__main__':
    for f in (har, motor, cifar, kws):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f()
