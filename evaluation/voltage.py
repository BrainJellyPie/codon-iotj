"""Failed cells in each block of the two FPGA boards at all measured voltages. usage: python evaluation/voltage.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
import glob, re
R = paths.FPGA + '/Fault Characterization/'; out={}
for nm,pat in (('VC707','VC707/RawData/*.bin'),('KC705','KC705-B/RowData/*.bin')):
    B={}
    for f in sorted(glob.glob(R+pat)):
        v=float(re.search(r'-(0\.\d+)\.bin',f).group(1)); t=open(f,'rb').read(); 
        try: b=np.frombuffer(bytes.fromhex(t.decode()),np.uint8)[::2]
        except Exception as e: print(f,'unreadable',e); continue
        n=len(b)//1024; F=np.unpackbits(b[:n*1024].reshape(n,1024,1),axis=2,bitorder='little')==0; B[v]=(F.sum((1,2)),F.sum((0,1)))
    lo=min(B); k0=B[lo][0]; order=np.argsort(-k0); 
    for v in sorted(B):
        k=B[v][0]; s=np.sort(k)[::-1]; m=len(k)//10
        if k.sum()==0: continue
        print(nm,v,'blocks',len(k),'failed',k.sum(),'rate %.2e'%(k.sum()/len(k)/8192),'intact blocks %.2f'%(k==0).mean(),'worst tenth holds %.2f'%(s[:m].sum()/k.sum()),'held by worst tenth at lowest V %.2f'%(k[order[:m]].sum()/k.sum())); out[f'{nm}/{v}']=dict(failed=int(k.sum()),rate=float(k.sum()/len(k)/8192),intact=float((k==0).mean()),worst=float(s[:m].sum()/k.sum()),same=float(k[order[:m]].sum()/k.sum()))
json.dump(out, open(paths.OUT + '/voltage.json', 'w'))
