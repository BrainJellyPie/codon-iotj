"""Accuracy of the compared formats in all memories, for the original network (NAME) and for the network that is fine-tuned for the format (NAME+).
usage: python core/run_main.py TASK SEED"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets, paths, robust as R
torch.set_num_threads(1); t, s = sys.argv[1], int(sys.argv[2]); out = paths.OUT
KIND = ('even', 'leaky', 'lanes', 'banks', 'mcu'); RATE = (.01, .02, .05, .08, .12, .16, .2); DEV = dict(motor=5, har=5, kws=3, cifar=3)[t]; NT = dict(motor=6000, har=2947, kws=1500, cifar=1000)[t]
NAMES = ['rquant', 'triple', 'hamming', 'golay', 'bch', 'cosq']
grid = [('even', 0, 0)] + [(k, p, 1000 * s + d) for k in KIND for p in RATE for d in range(DEV)]; X, y = nets.data(t)[4:6]; g = np.random.default_rng(1).permutation(len(X))[:NT]; X, y = X[g], y[g]; masks = {}; base = torch.load(f'{R.CACHE}/base_{t}_{s}.pt')
res = dict(task=t, seed=s, kinds=KIND, rates=RATE, devices=DEV, n_test=NT, acc={}); m = nets.net(t); m.load_state_dict(base); m.eval(); res['float'] = 100 * nets.acc(m, X, y)
def ev(name, m, f):
    t0 = time.time(); a = R.score(m, t, f, grid, X, y, masks); res['acc'][name] = a.round(3).tolist(); json.dump(res, open(f'{out}/main_{t}_{s}.json', 'w'))
    print(t, s, '%-9s' % name, 'intact %.1f' % a[0], *['%s %.1f' % (k, v) for k, v in zip(KIND, a[1:].reshape(5, -1).mean(1))], 'mean %.2f' % a[1:].mean(), '%.0f s' % (time.time() - t0), flush=True)
for n in NAMES: ev(n, m, R.make(n, t))
ev('ldpc', m, R.make('ldpc'))
for n in NAMES:
    c = f'{R.CACHE}/tuned_{t}_{s}_{n}.pt'
    if os.path.exists(c): q = nets.net(t); q.load_state_dict(torch.load(c)); q.eval()      # tuned during the selection
    else: q = R.tune(t, s, n, base); torch.save(q.state_dict(), c)
    ev(n + '+', q, R.make(n, t, True))
    if n == 'golay': ev('ldpc+', q, R.make('ldpc'))                   # same 4-bit network, stronger code
