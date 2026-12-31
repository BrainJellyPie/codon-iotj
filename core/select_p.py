"""Design rate of the compared formats, chosen on validation data and virtual devices, for the original network (post) and for fine-tuned networks (tune).
The results go to config/selected_TASK.json. usage: python core/select_p.py TASK post tune"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets, robust as R
torch.set_num_threads(1); t = sys.argv[1]; parts = sys.argv[2:]; d = nets.data(t); X, y = d[2][:1500], d[3][:1500]; base = torch.load(f'{R.CACHE}/base_{t}_0.pt'); grid = [('fleet', p, 100 + i) for p in (.01, .02, .05, .08, .12, .2) for i in range(4)]; masks = {}; path = f'{R.CONFIG}/selected_{t}.json'; sel = json.load(open(path)) if os.path.exists(path) else {}
for part in parts:
    for n in R.ONE:
        r = {}
        for p in ((.0005, .005, .02, .05, .1) if n != 'cosq' else (.025, .05, .08)):
            if part == 'post': m = nets.net(t); m.load_state_dict(base); m.eval()
            else: m = R.tune(t, 0, n, base, hi=.2, fmt=R.make(n, p=p))
            r[p] = R.score(m, t, R.make(n, p=p), grid, X, y, masks).mean()
        k = f"{t}/{n}{'' if part == 'post' else '+'}"; sel[k] = max(r, key=r.get); print(k, {a: round(b, 1) for a, b in r.items()}, '->', sel[k], flush=True); json.dump(sel, open(path, 'w'))
