"""Builds the two measured memory files.
sram_pref.npz     power-up readouts of 84 STM32 Nucleo boards (crps.csv of Zenodo record 7529513): cnt[chip, byte, bit] = readings (of nine) in which the cell is one
fpga_profile.npz  undervolting faults of a VC707 board at 0.54 V (github.com/behzadsalami/fpga-brams-undervoltig-study): relative vulnerability of blocks and bit positions
usage: python core/prep_memory.py      reads data/crps.csv and the clone of the FPGA repository"""
import os, sys, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths
csv.field_size_limit(10 ** 9); out = paths.DATA; crps, vc = out + '/crps.csv', paths.FPGA + '/Fault Characterization/VC707/RawData/VC707-0.54.bin'; R = {}
with open(crps, newline='') as f:
    for r in csv.DictReader(f): R.setdefault(r['uid'], {}).setdefault(int(r['address'], 16), []).append((r['created_at'], r['data']))
U = sorted(u for u, a in R.items() if len(a) == 160 and min(map(len, a.values())) >= 9); C = np.zeros((len(U), 160 * 512, 8), np.uint8)
for i, u in enumerate(U):
    for j, a in enumerate(sorted(R[u])):
        for _, s in sorted(R[u][a])[:9]: C[i, j * 512:j * 512 + 512] += np.unpackbits(np.array(s.split(','), np.uint8)[:, None], axis=1, bitorder='little')
print('boards', len(U), C.shape); np.savez_compressed(out + '/sram_pref.npz', cnt=C, uids=np.array(U))
b = np.frombuffer(bytes.fromhex(open(vc, 'rb').read().decode()), np.uint8)[::2]                                       # both bytes of every 16-bit word are identical in the file, one is used
F = np.unpackbits(b.reshape(-1, 1024, 1), axis=2, bitorder='little') == 0; k = F.sum((1, 2)); l = F.sum((0, 1)); print('blocks', len(k), 'faults', k.sum(), 'lanes', l)
np.savez(out + '/fpga_profile.npz', block=(k + .5) / 8193, lane=l / l.mean(), faults=k)
