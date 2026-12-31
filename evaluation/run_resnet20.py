"""ResNet-20 for CIFAR-100 (0.27 million weights), fine-tuned for one pass over the training images with virtual devices. usage: python evaluation/run_resnet20.py two|bch|rel|relinf      (rel: reliable bits with fixed tables, relinf: with the adaptive reading)
Needs cache/cifar100_resnet20-23dac2f1.pt from the releases of the pytorch-cifar-models repository."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
import torch.nn as nn; sys.path.append(paths.MODELS)
torch.set_num_threads(1); n = sys.argv[1]; D = paths.DATA
import pytorch_cifar_models as M
mu, sd = np.array([.5070, .4865, .4409], 'f4'), np.array([.2673, .2564, .2761], 'f4'); f = lambda a: torch.from_numpy(((a.astype('f4') / 255 - mu) / sd).transpose(0, 3, 1, 2).copy()); a = np.load(D + '/cifar100_train.npz'); X, y = f(a['X']), torch.from_numpy(a['y']).long()
z = np.load(nets.D + '/cifar100.npz'); g = np.random.default_rng(1).permutation(10000)[:1500]; Xt, yt = f(z['Xt'][g][:1000]), torch.from_numpy(z['yt'][g][:1000]).long()
m = M.cifar100_resnet20(pretrained=False); m.load_state_dict(torch.load(R.CACHE + '/cifar100_resnet20-23dac2f1.pt', weights_only=True)); m = m.to(memory_format=torch.channels_last)
W = nets.weights(m); print('weights', sum(w.numel() for w in W), 'float %.1f' % (100 * nets.acc(m.eval(), Xt, yt, 250)), flush=True); mk = lambda: Two(.05) if n == 'two' else ReliableBits(4096, 1, 'fixed', False, .05) if n == 'rel' else ReliableBits(4096, 2, 'adaptive', False, .05) if n == 'relinf' else R.make(n); fm = mk(); rng = np.random.default_rng(900); ps = np.exp(rng.uniform(np.log(.01), np.log(.1), 48)); st = {}; par = list(m.parameters()); opt = torch.optim.SGD(par, .02, momentum=.9, weight_decay=1e-4); S = len(X) // 128; sch = torch.optim.lr_scheduler.OneCycleLR(opt, .02, total_steps=S, pct_start=.2); G = torch.Generator().manual_seed(7); pm = torch.randperm(len(X), generator=G); m.train(); t0 = time.time()
for k in range(S):
    b = pm[k * 128:k * 128 + 128]; x = nets.augment('cifar', X[b], G); keep = [w.data.clone() for w in W]; ws = [w.numpy().ravel().astype(float) for w in keep]
    if k % 25 == 0: fm.fit(ws)
    elif (isinstance(fm, C.Codeword) or n == 'relinf'): fm.m = [float(w.std()) + 1e-12 for w in ws]
    d = int(rng.integers(48)); im = fm.enc(ws)
    if d not in st: st[d] = F.Memory('fleet', ps[d], 5000 + d).masks(len(im)); st[d, 'z'] = None
    r = F.apply(im, *st[d])
    if (isinstance(fm, C.Codeword) or n == 'relinf'):
        if st[d, 'z'] is None: st[d, 'z'] = (*fm.infer(r), {})
        o = fm.dec(r, st[d, 'z'])
    else: o = fm.dec(r)
    for w, v in zip(W, o): w.data.copy_(torch.from_numpy(v).view_as(w))
    l = nn.functional.cross_entropy(nets.fwd(m, x).float(), y[b], label_smoothing=.05); opt.zero_grad(set_to_none=True); l.backward()
    for w, q in zip(W, keep): w.data.copy_(q)
    nn.utils.clip_grad_norm_(par, 1.); opt.step(); sch.step()
    if k % 50 == 0: print(k, S, 'loss %.2f' % float(l.detach()), '%.0f s' % (time.time() - t0), flush=True)
m.eval(); P = (.01, .02, .05, .08, .12); grid = [('even', 0, 0)] + [(k, p, d) for k in KIND for p in P for d in range(2)]; masks = {}; res = {}
for nm, q in ([('two adaptive', Two(.05)), ('two fixed', C.Codeword(book(.05), 'fixed'))] if n == 'two' else [(n, mk())]):
    a = R.score(m, 'cifar', q, grid, Xt, yt, masks); res[nm] = a.round(3).tolist(); print(nm, 'intact %.1f' % a[0], 'memory', a[1:].reshape(5, 5, 2).mean((1, 2)).round(1), 'rate', a[1:].reshape(5, 5, 2).mean((0, 2)).round(1), 'mean %.2f' % a[1:].mean(), '%.0f s' % (time.time() - t0), flush=True)
json.dump(res, open(f'{OUT}/resnet20_{n}.json', 'w'))
