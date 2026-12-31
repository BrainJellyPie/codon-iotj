"""Collects the chosen settings in config/selected.json. The speech and image tasks take the larger one of the design rates that were found for the activity and motor tasks.
usage: python core/merge_sel.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import CONFIG as D; d = {}
for t in ('motor', 'har', 'kws', 'cifar'):
    p = f'{D}/selected_{t}.json'; d.update(json.load(open(p)) if os.path.exists(p) else {})
for n in ('rquant', 'triple', 'hamming', 'cosq'):
    v = [d[f'{t}/{n}+'] for t in ('motor', 'har') if f'{t}/{n}+' in d]
    for t in ('kws', 'cifar'): d.setdefault(f'{t}/{n}+', max(v)) if v else None
json.dump(d, open(D + '/selected.json', 'w'), indent=1); print(d)
