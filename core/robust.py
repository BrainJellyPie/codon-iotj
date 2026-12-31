"""Fine-tuning with virtual devices, and accuracy in damaged memories. All formats use the same virtual devices."""
import os, sys, time, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets, formats as F, codeword_format as C, eval_lib as E
from paths import CACHE, CONFIG


SEL = json.load(open(CONFIG + '/selected.json'))                      # design rates and training ranges that were chosen on validation data
ONE = ('rquant', 'triple', 'hamming', 'cosq')


def make(name, task=None, tuned=False, p=None):
    """Compared formats by name. The formats with a design rate take the one that was selected for the task on validation data."""
    if name in ONE:
        p = p or SEL.get(f"{task}/{name}{'+' if tuned else ''}"); return C.Scalar(p or .05) if name == 'cosq' else getattr(F, name)(p)
    return dict(golay=F.Golay, bch=F.BCH, ldpc=F.LDPC)[name]()


def tune(task, seed, name, base, devices=48, lo=.01, hi=None, epochs=None, refit=25, lr=1e-3, fmt=None):
    """Straight-through training: the forward and backward passes use the weights that a random device would read, the update goes to the intact weights."""
    hi = hi or SEL.get(f'{task}/{name}+hi', .2); m = nets.net(task); m.load_state_dict(base); f = fmt or make(name, task, True); W = nets.weights(m); rng = np.random.default_rng(900 + seed); ps = np.exp(rng.uniform(np.log(lo), np.log(hi), devices)); st = {}
    def hook(k):
        keep = [w.data.clone() for w in W]; ws = [w.numpy().ravel().astype(float) for w in keep]
        if k % refit == 0: f.fit(ws)
        elif isinstance(f, (C.Codeword, C.OneByteAdaptive)): f.m = [float(w.std()) + 1e-12 for w in ws]
        d = int(rng.integers(devices)); im = f.enc(ws)
        if (d, 'm') not in st: st[d, 'm'] = F.Memory('fleet', ps[d], 5000 + d).masks(len(im))
        r = F.apply(im, *st[d, 'm'])
        if isinstance(f, (C.Codeword, C.OneByteAdaptive)) and f.mode != 'fixed':
            if (d, tuple(f.d)) not in st: st[d, tuple(f.d)] = (*f.infer(r), {})                                       # one estimation for each device, then reused
            out = f.dec(r, st[d, tuple(f.d)])
        else: out = f.dec(r)
        for w, o in zip(W, out): w.data.copy_(torch.from_numpy(o).view_as(w))
        def undo():
            for w, q in zip(W, keep): w.data.copy_(q)
        return undo
    return nets.fit(task, seed, m, epochs or nets.TUNE[task], lr, hook, .05)


def score(m, task, f, grid, X, y, masks=None):
    """grid: list of (kind, p, device). Returns accuracies (%); masks are cached so that all formats meet the same cells."""
    ws = E.layers(m); f.fit(ws); im = f.enc(ws); masks = {} if masks is None else masks; out = []
    for kind, p, d in grid:
        if p == 0: r = im
        else:
            k = (kind, p, d, len(im)); masks[k] = masks[k] if k in masks else F.Memory(kind, p, d).masks(len(im)); r = F.apply(im, *masks[k])
        E.put(m, f.dec(r)); out.append(100 * nets.acc(m, X, y))
    E.put(m, [w.astype(np.float32) for w in ws]); return np.array(out)
