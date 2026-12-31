"""Task networks (all below 80 kB of 8-bit weights), data loading, clean training, accuracy."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from paths import DATA as D
AMP = True


def conv1(i, o, k, s=2): return [nn.Conv1d(i, o, k, s, k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU()]
def lin(i, o): return [nn.Linear(i, o, bias=False), nn.BatchNorm1d(o), nn.ReLU()]
def conv2(i, o, k, s=1, g=1, p=None): return [nn.Conv2d(i, o, k, s, k // 2 if p is None else p, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU()]


class Res(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.f = nn.Sequential(*conv2(i, o, 3, st), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)); s.k = nn.Conv2d(i, o, 1, st, bias=False) if st > 1 else nn.Identity(); s.r = nn.ReLU()
    def forward(s, x): return s.r(s.f(x) + s.k(x))


def net(t):
    m = _net(t); return m.to(memory_format=torch.channels_last) if t in ('kws', 'cifar') else m


def _net(t):
    if t == 'har': return nn.Sequential(*conv1(9, 32, 7), *conv1(32, 48, 5), *conv1(48, 64, 3), nn.AdaptiveAvgPool1d(4), nn.Flatten(), *lin(256, 64), nn.Linear(64, 6))
    if t == 'motor': return nn.Sequential(*lin(48, 96), *lin(96, 96), nn.Linear(96, 11))
    if t == 'kws':                                                    # DS-CNN small (keyword spotting reference of MLPerf Tiny)
        b = []
        for _ in range(4): b += conv2(64, 64, 3, 1, 64) + conv2(64, 64, 1)
        return nn.Sequential(nn.Unflatten(1, (1, 49)), nn.Conv2d(1, 64, (10, 4), 2, (5, 1), bias=False), nn.BatchNorm2d(64), nn.ReLU(), *b, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 12))
    return nn.Sequential(*conv2(3, 16, 3), Res(16, 16, 1), Res(16, 32, 2), Res(32, 64, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))  # ResNet-8 (image reference of MLPerf Tiny)


CLASSES = dict(har=6, motor=11, kws=12, cifar=10)
EPOCHS = dict(har=15, motor=10, kws=14, cifar=16)                     # clean training
TUNE = dict(har=8, motor=5, kws=4, cifar=4)                           # fine-tuning, equal for all formats except binary weights
_c = {}


def data(t):
    """Returns train, validation and test tensors. Validation is carved out of the training split and never from the test split."""
    if t in _c: return _c[t]
    z = np.load(f'{D}/{t}.npz'); T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    if t == 'har':
        v = np.isin(z['s'], np.unique(z['s'])[-4:]); r = (T(z['X'][~v]), T(z['y'][~v]), T(z['X'][v]), T(z['y'][v]), T(z['Xt']), T(z['yt']))
    elif t == 'motor': r = (T(z['X'][:35000]), T(z['y'][:35000]), T(z['X'][35000:]), T(z['y'][35000:]), T(z['Xt'][:6000]), T(z['yt'][:6000]))
    elif t == 'kws': r = (T(z['X']), T(z['y']), T(z['Xv']), T(z['yv']), T(z['Xt']), T(z['yt']))
    else:
        m = np.array([125.3, 123., 113.9], 'f4'); s = np.array([63., 62.1, 66.7], 'f4'); f = lambda a: T(((a.astype('f4') - m) / s).transpose(0, 3, 1, 2))
        r = (f(z['X'][:46000]), T(z['y'][:46000]), f(z['X'][46000:]), T(z['y'][46000:]), f(z['Xt'][:5000]), T(z['yt'][:5000]))
    _c[t] = tuple(a.float() if a.is_floating_point() else a.long() for a in r); return _c[t]


def fwd(m, x):
    if x.dim() == 4: x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast('cpu', torch.bfloat16, enabled=AMP and x.dim() >= 3): return m(x)


def augment(t, x, g):
    if t == 'cifar':
        n = len(x); p = F.pad(x, (4, 4, 4, 4), mode='reflect'); i, j = torch.randint(0, 9, (2,), generator=g).tolist(); x = p[:, :, i:i + 32, j:j + 32]
        f = torch.rand(n, generator=g) < .5; x = torch.where(f[:, None, None, None], x.flip(3), x)
    if t == 'kws': x = torch.roll(x, int(torch.randint(-4, 5, (1,), generator=g)), 1)
    return x


def weights(m): return [p for p in m.parameters() if p.dim() > 1]


def fit(t, seed, m=None, epochs=None, lr=None, hook=None, ls=0.):
    """hook(step) corrupts the stored weights in place before the forward pass and returns a function that restores them."""
    torch.manual_seed(seed); m = m or net(t); X, y = data(t)[:2]; bs = 128; n = len(X) // bs; ep = epochs or EPOCHS[t]; g = torch.Generator().manual_seed(seed + 7)
    lr = lr or (4e-3 if t != 'cifar' else 6e-3); o = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4); sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=ep * n, pct_start=.25); m.train(); k = 0
    for _ in range(ep):
        pm = torch.randperm(len(X), generator=g)
        for i in range(n):
            b = pm[i * bs:i * bs + bs]; x = augment(t, X[b], g); undo = hook(k) if hook else None
            l = F.cross_entropy(fwd(m, x).float(), y[b], label_smoothing=ls); o.zero_grad(set_to_none=True); l.backward()
            if undo: undo()
            nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sc.step(); k += 1
    return m.eval()


@torch.no_grad()
def acc(m, X, y, bs=1000):
    return float(np.mean(torch.cat([fwd(m, b).argmax(1) for b in X.split(bs)]).eq(y).numpy()))
