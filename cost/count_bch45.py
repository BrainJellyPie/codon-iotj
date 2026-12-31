"""Executed instructions of the BCH (255,37) decoder, which corrects 45 errors, for 2 %, 5 % and 12 % errors. usage: python cost/count_bch45.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from count import *
g = np.random.default_rng(0); out = {}
n = 3072; g.integers(0, 256, (2, n), dtype=np.uint8); g.integers(-63, 63, (4, 2, 16), dtype=np.int8); g.integers(-127, 127, 256, dtype=np.int8); g.integers(0, 4, (2, n // 512 * 8), dtype=np.uint8)      # keeps the random numbers of the error patterns
ex=np.zeros(1024,np.uint8); lg=np.zeros(256,np.uint8); v=1
for i in range(255):
    ex[i]=v; lg[v]=i; v<<=1
    if v&256: v^=0b100011101
for i in range(255,1024): ex[i]=ex[i-255]
for p in (.02,.05,.12):
    c=[]; ok=0; N=16
    for _ in range(N):
        e=(g.random(250)<p); b=np.zeros(32,np.uint8); [b.__setitem__(x>>3,b[x>>3]|(1<<(x&7))) for x in np.nonzero(e)[0]]
        r0,k,a=call('bch45',b,ex,lg,45); c.append(k); ok+=(a[0]==0).all() if e.sum()<=45 else 1
    assert ok==N,(p,ok); out[f'BCH (255,37), t = 45, {p}']=float(np.mean(c))/32; print(p,out[f'BCH (255,37), t = 45, {p}'])
json.dump(out, open(paths.OUT + '/cost_bch45.json', 'w'), indent=1); print(out)
