"""Training of the task networks without bit errors. usage: python core/train_base.py TASK SEED [SEED ...]"""
import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets, paths
torch.set_num_threads(1); torch.backends.mkldnn.enabled = True
t = sys.argv[1]
for s in map(int, sys.argv[2:]):
    t0 = time.time(); m = nets.fit(t, s); d = nets.data(t)
    torch.save(m.state_dict(), f'{paths.CACHE}/base_{t}_{s}.pt')
    print(t, s, 'val %.4f test %.4f' % (nets.acc(m, *d[2:4]), nets.acc(m, *d[4:6])), 'weights', sum(p.numel() for p in nets.weights(m)), 'other', sum(p.numel() for p in m.parameters() if p.dim() <= 1), '%.0f s' % (time.time() - t0), flush=True)
