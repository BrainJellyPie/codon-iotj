"""Damage classes that the device keeps for the image network and for normal random weights of the same number, with even damage. usage: python evaluation/image_classes.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
out = {}; m = load('cifar', 'one_cifar_0_0.12'); f = Two(.12); ws = E.layers(m); f.fit(ws); g = np.random.default_rng(3)
gauss=[g.standard_normal(len(w)) for w in ws]; h=Two(.12); h.fit(gauss)
for nm,F_,W_ in (('stored network',f,ws),('random weights',h,gauss)):
    im=F_.enc(W_); c=[]
    for p in (0,.02,.08,.2):
        for d_ in range(5):
            r=im if p==0 else F.apply(im,*F.Memory('even',p,d_).masks(len(im))); c.append(len(F_.infer(r)[0]))
    out[nm]=c; print(nm,c,flush=True)
json.dump(out, open(OUT + '/image_classes.json', 'w'))
