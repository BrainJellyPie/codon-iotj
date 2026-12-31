"""Executed instructions of the read functions, of the decoders with 5 % errors, and of the estimation, counted in an Armv7E-M instruction-set simulator.
usage: python cost/count.py      (needs ziglang, unicorn and pyelftools)"""
import sys, os, json, subprocess, struct, tempfile, numpy as np
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS, UC_HOOK_CODE
from unicorn.arm_const import *
from elftools.elf.elffile import ELFFile
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(here), 'core')); import codeword_lib as L, paths
tmp = tempfile.mkdtemp(); obj = tmp + '/k.elf'
open(tmp + '/l.ld', 'w').write('SECTIONS { . = 0x10000; .text : { *(.text*) *(.rodata*) } .data : { *(.data*) *(.bss*) } /DISCARD/ : { *(.ARM.*) *(.comment*) } }')
subprocess.run([sys.executable, '-m', 'ziglang', 'cc', '-target', 'thumb-freestanding-eabihf', '-mcpu=cortex_m4+vfp4d16sp', '-O2', '-fno-vectorize', '-fno-unroll-loops', '-ffreestanding', '-fno-builtin', '-nostdlib', '-fno-sanitize=all', '-Wl,-T,' + tmp + '/l.ld', '-Wl,--entry=0', '-Wl,--no-gc-sections', '-o', obj, here + '/kernels.c'], check=True)
e = ELFFile(open(obj, 'rb')); sym = {s.name: s['st_value'] for s in e.get_section_by_name('.symtab').iter_symbols()}; seg = [(s['sh_addr'], s.data()) for s in e.iter_sections() if s['sh_flags'] & 2 and s['sh_type'] == 'SHT_PROGBITS']


def call(fn, *args):
    """args: int or numpy array (copied in and out). Returns (r0, instructions, arrays after the call)."""
    u = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS); u.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M4) if 'UC_CPU_ARM_CORTEX_M4' in globals() else None
    lo = min(a for a, _ in seg) & ~0xfff; u.mem_map(lo, 0x40000); stop = lo + 0x3f000; u.mem_map(0x20000000, 0x800000); u.mem_map(0xE000E000, 0x1000)
    for a, d in seg: u.mem_write(a, d)
    # enable the floating-point unit: a two-instruction stub writes CPACR
    p = 0x20000000; loc = []; vals = []
    for a in args:
        if isinstance(a, np.ndarray): b = a.tobytes(); u.mem_write(p, b); vals.append(p); loc.append((p, a)); p += (len(b) + 63) & ~63
        else: vals.append(int(a))
    sp = 0x207FF000; st = vals[4:]; u.mem_write(sp, b''.join(struct.pack('<I', v & 0xffffffff) for v in st) or b'\0'); u.reg_write(UC_ARM_REG_SP, sp)
    for r, v in zip((UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3), vals): u.reg_write(r, v & 0xffffffff)
    u.reg_write(UC_ARM_REG_LR, stop | 1); u.mem_write(stop, b'\x00\xbf\x00\xbf'); n = [0]; u.hook_add(UC_HOOK_CODE, lambda *_: n.__setitem__(0, n[0] + 1)); u.emu_start(sym[fn] | 1, stop)
    r0 = u.reg_read(UC_ARM_REG_R0); return r0 - (1 << 32) if r0 >> 31 else r0, n[0], [np.frombuffer(bytes(u.mem_read(q, a.nbytes)), a.dtype).reshape(a.shape) for q, a in loc]


if __name__ == '__main__':
    g = np.random.default_rng(0); N = 6144; out = {}
    r = g.integers(0, 256, N, dtype=np.uint8); t = g.integers(-60, 60, 256, dtype=np.int8); o = np.zeros(N, np.int8)
    _, n, a = call('rd_int8', r, o, N); assert (a[1] == r.astype(np.int8)).all(); out['INT8'] = n / N
    _, n, a = call('rd_lut', r, t, o, N); assert (a[2] == t[r]).all(); out['one-byte table'] = n / N
    k = 4; A_, B_ = g.integers(-60, 60, (2, k, 2, 256), dtype=np.int8); w = N // 2; z0, z1 = g.integers(0, k, (2, w // 512 * 8), dtype=np.uint8); p0, p1 = r[:w], r[w:]
    _, n, a = call('rd_codeword', p0, p1, A_, B_, z0, z1, o, w); j = np.arange(w); s = j // 512 * 8 + j % 8; q = a[6].reshape(-1, 2)
    assert (q[:, 0] == A_[z0[s], 0, p0] + B_[z1[s], 0, p1]).all() and (q[:, 1] == A_[z0[s], 1, p0] + B_[z1[s], 1, p1]).all(); out['two-byte codeword'] = n / N
    g.integers(-60, 60, (k, 256), dtype=np.int8); g.integers(0, k, N // 512 * 8, dtype=np.uint8)                       # keeps the random numbers of the error patterns below
    enc, fix, syn = L.golay_tables(); W = N // 3; m = g.integers(0, 4096, W); cw = enc[m] ^ np.array([sum(1 << int(b) for b in np.nonzero(g.random(24) < .05)[0]) for _ in range(W)]); lev = np.arange(-8, 8, dtype=np.int8)
    F = np.where(fix < 0, 0xFFFF, (np.maximum(fix, 0) >> 12)).astype(np.uint16); _, n, a = call('rd_golay', *[((cw >> 8 * i) & 255).astype(np.uint8) for i in range(3)], np.concatenate(syn).astype(np.uint16), F, lev, o, W)
    f = fix[syn[0][cw & 255] ^ syn[1][(cw >> 8) & 255] ^ syn[2][cw >> 16]]; d = (cw ^ np.maximum(f, 0)) >> 12; ref = np.stack([lev[(d >> 4 * i) & 15] for i in range(3)], 1); ref[f < 0] = 0; assert (a[6][:3 * W].reshape(-1, 3) == ref).all(); out['Golay (24,12)'] = n / N
    # BCH(127,50,13): GF(128) with x^7 + x + 1; the all-zero word with random errors exercises the whole decoder
    ex = np.zeros(512, np.uint8); lg = np.zeros(128, np.uint8); v = 1
    for i in range(127):
        ex[i] = v; lg[v] = i; v <<= 1
        if v & 128: v ^= 0b10000011
    for i in range(127, 512): ex[i] = ex[i - 127]
    c = []; ok = 0
    for _ in range(24):
        e_ = (g.random(125) < .05); b = np.zeros(16, np.uint8); [b.__setitem__(j >> 3, b[j >> 3] | (1 << (j & 7))) for j in np.nonzero(e_)[0]]
        r0, n, a = call('bch_decode', b, ex, lg, 13); c.append(n); ok += (a[0] == 0).all() if e_.sum() <= 13 else 1
    assert ok == 24, ok; out['BCH (127,50), t = 13'] = float(np.mean(c)) / 16
    # LDPC (3,6), 2048 cells, 256 four-bit weights and as many check bits
    nb = 2048
    while True:
        idx = np.concatenate([g.permutation(nb) for _ in range(3)]).reshape(-1, 6)
        if all(len(set(x)) == 6 for x in idx.tolist()): break
        for _ in range(200):
            bad = [i for i, x in enumerate(idx.tolist()) if len(set(x)) < 6]
            if not bad: break
            for i in bad: j = g.integers(len(idx)); a_, b_ = g.integers(6, size=2); idx[i, a_], idx[j, b_] = idx[j, b_], idx[i, a_]
        if not [i for i, x in enumerate(idx.tolist()) if len(set(x)) < 6]: break
    ch = np.where(g.random(nb) < .05, -20, 20).astype(np.int8); r0, n, a = call('ldpc_decode', ch, idx.astype(np.uint16), np.zeros(nb * 3, np.int8), np.zeros(nb, np.int16), nb, 50); assert (a[3] > 0).all(); out['LDPC, 2048 bits'] = n / 256; out['LDPC iterations'] = r0
    _, n, _ = call('mac', r.astype(np.int8), r.astype(np.int8), N); out['multiply-accumulate'] = n / N
    _, n, a = call('hist', r, np.zeros((N // 512 * 8, 256), np.uint8), N); out['group histogram'] = n / N
    try:
        _, n, _ = call('score', a[1][:16], np.zeros(256, np.float32) - 1, np.zeros(16, np.float32), 16); out['class score per group'] = n / 16
        code = np.sort(g.choice(256, 40, replace=False)).astype(np.uint8); h = g.random(40).astype(np.float32); h /= h.sum(); S = (g.random((8, 2)) * .1).astype(np.float32); cnt = g.integers(1, 50, 256).astype(np.float32); _, n, a = call('em_group', cnt, code, h, 40, S, np.zeros((8, 2), np.float32), np.zeros((8, 2), np.float32), np.zeros(256, np.float32)); out['EM update, one class and group'] = n
        import codeword_format as C; H = np.zeros(256); H[code] = h; lq, Fl, Wx = C.Inference([H]).stats(0, S.astype(float)); assert np.allclose(np.log(a[6]), lq, atol=1e-3) and np.allclose(a[4], np.tensordot(cnt, Fl, (0, 0)), rtol=1e-3) and np.allclose(a[5], np.tensordot(cnt, Wx, (0, 0)), rtol=1e-3); out['EM check'] = 'equal to the reference implementation'
    except Exception as x: out['fp_error'] = str(x)
    import codeword_format as C; b = C.CodewordList(paths.TABLES + '/normal_0.12.npz'); NB = L.BITS[:16, :4]
    def nib(S):
        o = []
        for k in (4, 0):
            M = np.ones((16, 16))
            for q in range(4): f = S[k + q][NB[:, q]][:, None]; M *= np.where(NB[:, q][:, None] != NB[:, q][None], f, 1 - f)
            o.append(M.T.ravel())
        return o
    S0, S1 = g.random((2, 8, 2)) * .2; M = np.concatenate(nib(S1) + nib(S0)).astype(np.float32); B = g.standard_normal((2, 256)).astype(np.float32); J = len(b.h); _, n, a = call('half', B, M, b.V.astype(np.uint8), b.h.astype(np.float32), b.mu.astype(np.float32), J, np.zeros((2, 256), np.float32)); out['dictionary half round'] = n
    P0, P1 = C.rows(S0, b.V[:, 0]), C.rows(S1, b.V[:, 1]); e = P1 @ B.T; ref = ((b.h[:, None] * (b.mu - e)).T @ P0) / (b.h @ P0); assert np.allclose(a[5], ref, atol=2e-3), np.abs(a[5] - ref).max()
    for q in (0, 1):
        code = np.nonzero(b.H[q] > 0)[0].astype(np.uint8); _, n, a = call('em_group', cnt, code, b.H[q][code].astype(np.float32), len(code), S, np.zeros((8, 2), np.float32), np.zeros((8, 2), np.float32), np.zeros(256, np.float32)); out[f'EM update, plane {q}, {len(code)} byte values'] = n
    print(json.dumps(out, indent=1)); json.dump(out, open(paths.OUT + '/cost_read.json', 'w'), indent=1)
