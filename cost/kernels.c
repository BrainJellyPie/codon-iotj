/* Reading kernels for one memory image, Armv7E-M. Each call turns n stored weights into signed 8-bit values in a small scratch buffer. */
#include <stdint.h>
#define K __attribute__((noinline,used))
typedef uint8_t u8; typedef int8_t s8; typedef uint16_t u16; typedef uint32_t u32; typedef int16_t s16;

K void rd_int8(const u8 *r, s8 *o, int n) { for (int i = 0; i < n; i++) o[i] = (s8)r[i]; }
K void rd_lut(const u8 *r, const s8 *t, s8 *o, int n) { for (int i = 0; i < n; i++) o[i] = t[r[i]]; }      /* one table: COSQ, MSET, Hamming (8,4), majority vote */

/* two-byte codeword: A and B hold two 256-entry tables per damage class; z0 and z1 hold the class of each group (64 bytes, stride 8) */
K void rd_codeword(const u8 *p0, const u8 *p1, const s8 *A, const s8 *B, const u8 *z0, const u8 *z1, s8 *o, int words) {
  for (int b = 0; b < words; b += 512, z0 += 8, z1 += 8)
    for (int s = 0; s < 8; s++) {
      const s8 *ta = A + 512 * z0[s], *tb = B + 512 * z1[s];
      for (int j = b + s; j < b + 512; j += 8) { u32 x = p0[j], y = p1[j]; o[2 * j] = ta[x] + tb[y]; o[2 * j + 1] = ta[256 + x] + tb[256 + y]; }
    }
}
/* extended Golay [24,12,8], three 4-bit weights per word, syndrome tables */
K void rd_golay(const u8 *p0, const u8 *p1, const u8 *p2, const u16 *S, const u16 *fix, const s8 *lev, s8 *o, int words) {
  for (int j = 0; j < words; j++) {
    u32 a = p0[j], b = p1[j], c = p2[j], s = S[a] ^ S[256 + b] ^ S[512 + c]; u32 f = fix[s];
    if (f == 0xFFFF) { o[0] = o[1] = o[2] = 0; } else { u32 m = ((b >> 4) | (c << 4)) ^ f; o[0] = lev[m & 15]; o[1] = lev[(m >> 4) & 15]; o[2] = lev[m >> 8]; }
    o += 3;
  }
}
/* BCH over GF(2^7), t = 13, code words of 125 bits (16 bytes), bounded-distance decoding: syndromes, Berlekamp-Massey, Chien search */
K int bch_decode(u8 *w, const u8 *ex, const u8 *lg, int t) {
  u8 S[26], C[28] = {1}, B[28] = {1}, T[28]; int any = 0;
  for (int i = 0; i < 2 * t; i++) S[i] = 0;
  for (int j = 0; j < 125; j++) if (w[j >> 3] >> (j & 7) & 1) { int e = j; for (int i = 0; i < 2 * t; i += 2) { S[i] ^= ex[e]; e += 2 * j; while (e >= 127) e -= 127; } }
  for (int i = 0; i < t; i++) { u8 v = S[i]; S[2 * i + 1] = v ? ex[2 * lg[v] % 127] : 0; any |= v; }
  if (!any) return 0;
  int L = 0, m = 1; u8 b = 1;
  for (int n = 0; n < 2 * t; n++) {
    u8 d = S[n]; for (int i = 1; i <= L; i++) if (C[i] && S[n - i]) d ^= ex[lg[C[i]] + lg[S[n - i]]];
    if (!d) { m++; continue; }
    int q = lg[d] - lg[b]; if (q < 0) q += 127;
    if (2 * L <= n) { for (int i = 0; i < 28; i++) T[i] = C[i]; for (int i = 0; i + m < 28; i++) if (B[i]) C[i + m] ^= ex[q + lg[B[i]]]; L = n + 1 - L; for (int i = 0; i < 28; i++) B[i] = T[i]; b = d; m = 1; }
    else { for (int i = 0; i + m < 28; i++) if (B[i]) C[i + m] ^= ex[q + lg[B[i]]]; m++; }
  }
  if (L > t) return -1;
  u8 e[14]; int cnt = 0, pos[14]; for (int i = 1; i <= L; i++) e[i] = C[i] ? lg[C[i]] : 255;
  for (int j = 0; j < 127; j++) { u8 v = 1; for (int i = 1; i <= L; i++) if (e[i] != 255) { v ^= ex[e[i]]; e[i] = e[i] + 127 - i >= 127 ? e[i] - i + (e[i] < i ? 127 : 0) : e[i] + 127 - i; } if (!v && cnt < 14) pos[cnt++] = j; }
  if (cnt != L) return -1;
  for (int i = 0; i < cnt; i++) if (pos[i] < 125) w[pos[i] >> 3] ^= 1 << (pos[i] & 7);
  return cnt;
}
K void __aeabi_memclr(u8 *p, u32 n) { while (n--) *(volatile u8 *)p++ = 0; }
K void __aeabi_memcpy(u8 *d, const u8 *q, u32 n) { while (n--) *(volatile u8 *)d++ = *q++; }
/* BCH over GF(2^8) with x^8 + x^4 + x^3 + x^2 + 1, code words of 250 bits, corrects up to 45 errors */
K int bch45(u8 *w, const u8 *ex, const u8 *lg, int t) {
  u8 S[90], C[92] = {1}, B[92] = {1}, T[92]; int any = 0;
  for (int i = 0; i < 2 * t; i++) S[i] = 0;
  for (int j = 0; j < 250; j++) if (w[j >> 3] >> (j & 7) & 1) { int e = j, d = 2 * j; while (d >= 255) d -= 255; for (int i = 0; i < 2 * t; i += 2) { S[i] ^= ex[e]; e += d; if (e >= 255) e -= 255; } }
  for (int i = 0; i < t; i++) { u8 v = S[i]; S[2 * i + 1] = v ? ex[2 * lg[v] % 255] : 0; any |= v; }
  if (!any) return 0;
  int L = 0, m = 1; u8 b = 1;
  for (int n = 0; n < 2 * t; n++) {
    u8 d = S[n]; for (int i = 1; i <= L; i++) if (C[i] && S[n - i]) d ^= ex[lg[C[i]] + lg[S[n - i]]];
    if (!d) { m++; continue; }
    int q = lg[d] - lg[b]; if (q < 0) q += 255;
    if (2 * L <= n) { for (int i = 0; i < 92; i++) T[i] = C[i]; for (int i = 0; i + m < 92; i++) if (B[i]) C[i + m] ^= ex[q + lg[B[i]]]; L = n + 1 - L; for (int i = 0; i < 92; i++) B[i] = T[i]; b = d; m = 1; }
    else { for (int i = 0; i + m < 92; i++) if (B[i]) C[i + m] ^= ex[q + lg[B[i]]]; m++; }
  }
  if (L > t) return -1;
  u8 e[46]; int cnt = 0, pos[46]; for (int i = 1; i <= L; i++) e[i] = C[i] ? lg[C[i]] : 255;
  for (int j = 0; j < 255; j++) { u8 v = 1; for (int i = 1; i <= L; i++) if (e[i] != 255) { v ^= ex[e[i]]; int f = e[i] - i; if (f < 0) f += 255; e[i] = f; } if (!v && cnt < 46) pos[cnt++] = j; }
  if (cnt != L) return -1;
  for (int i = 0; i < cnt; i++) if (pos[i] < 250) w[pos[i] >> 3] ^= 1 << (pos[i] & 7);
  return cnt;
}
/* rate-1/2 LDPC, column weight 3, row weight 6, normalised min-sum with 8-bit messages; idx lists the six bits of every check */
K int ldpc_decode(const s8 *ch, const u16 *idx, s8 *msg, s16 *q, int n, int iters) {
  int m = n / 2; for (int i = 0; i < n; i++) q[i] = ch[i]; for (int i = 0; i < 6 * m; i++) msg[i] = 0; int it;
  for (it = 0; it < iters; it++) {
    int bad = 0;
    for (int c = 0; c < m; c++) {
      const u16 *x = idx + 6 * c; s8 *g = msg + 6 * c; int m1 = 127, m2 = 127, ar = 0, sg = 0, v[6];
      for (int k = 0; k < 6; k++) { int t = q[x[k]] - g[k]; v[k] = t; int a = t < 0 ? -t : t; if (t < 0) sg ^= 1; if (a < m1) { m2 = m1; m1 = a; ar = k; } else if (a < m2) m2 = a; }
      bad |= sg; m1 = (m1 * 3) >> 2; m2 = (m2 * 3) >> 2;
      for (int k = 0; k < 6; k++) { int a = k == ar ? m2 : m1; if (sg ^ (v[k] < 0)) a = -a; g[k] = a; q[x[k]] = v[k] + a; }
    }
    if (!bad) break;
  }
  return it;
}
/* one inner loop of a layer, for scale: multiply-accumulate of n int8 weights with int8 activations */
K int mac(const s8 *w, const s8 *a, int n) { int s = 0; for (int i = 0; i < n; i++) s += w[i] * a[i]; return s; }
/* estimation: histograms of the address groups, scores of the classes, and one expectation-maximisation update for one class and one byte group (single precision) */
K void hist(const u8 *r, u8 *H, int n) { for (int b = 0; b < n; b += 512) for (int s = 0; s < 8; s++, H += 256) for (int j = b + s; j < b + 512; j += 8) H[r[j]]++; }
K void score(const u8 *H, const float *logq, float *ll, int groups) { for (int g = 0; g < groups; g++, H += 256) { float t = 0; for (int r = 0; r < 256; r++) if (H[r]) t += H[r] * logq[r]; ll[g] = t; } }
K void em_group(const float *cnt, const u8 *code, const float *h, int rows, const float *S /*8x2*/, float *f, float *w, float *q) {
  float hi[256], lo[256];                                     /* transition probability of each nibble pair: [read][written] */
  for (int r = 0; r < 16; r++) for (int c = 0; c < 16; c++) {
    float a = 1, d = 1; for (int b = 0; b < 4; b++) { int v = c >> b & 1, x = (r >> b & 1) != v; float s0 = S[2 * b + v], s1 = S[2 * b + 8 + v]; d *= x ? s0 : 1.0f - s0; a *= x ? s1 : 1.0f - s1; }
    lo[16 * r + c] = d; hi[16 * r + c] = a; }
  for (int r = 0; r < 256; r++) {
    float mh[16], ml[16], tot = 0; for (volatile int i = 0; i < 16; i++) mh[i] = ml[i] = 0; const float *H = hi + 16 * (r >> 4), *L = lo + 16 * (r & 15);
    for (int i = 0; i < rows; i++) { u32 c = code[i]; float p = h[i] * H[c >> 4] * L[c & 15]; mh[c >> 4] += p; ml[c & 15] += p; tot += p; }
    q[r] = tot; if (cnt[r] == 0) continue; float k = cnt[r] / tot;
    for (int b = 0; b < 8; b++) { const float *m = b < 4 ? ml : mh; int bb = b & 3; float o = 0; for (int c = 1 << bb; c < 16; c = (c + 1) | (1 << bb)) o += m[c]; o *= k; float z = cnt[r] - o; w[2 * b] += z; w[2 * b + 1] += o; if (r >> b & 1) f[2 * b] += z; else f[2 * b + 1] += o; }
  }
}
/* one half round of the dictionary fit for one class: from the partner dictionary B (256 x 2) to the new dictionary A (256 x 2). H and L hold the read probabilities of the high and low half byte, [read][written]. */
static void push(const float *T, const float *H, const float *L, float *E) {      /* E[written] = sum over read bytes of P(read | written) T[read] */
  float X[256]; for (int h = 0; h < 16; h++) for (int c = 0; c < 16; c++) { float t = 0; for (int r = 0; r < 16; r++) t += L[16 * r + c] * T[16 * h + r]; X[16 * h + c] = t; }
  for (int c = 0; c < 256; c++) { float t = 0; for (int h = 0; h < 16; h++) t += H[16 * h + (c >> 4)] * X[16 * h + (c & 15)]; E[c] = t; } }
static void pull(const float *W, const float *H, const float *L, float *Q) {      /* Q[read] = sum over written bytes of W[written] P(read | written) */
  float X[256]; for (int h = 0; h < 16; h++) for (int r = 0; r < 16; r++) { float t = 0; for (int c = 0; c < 16; c++) t += L[16 * r + c] * W[16 * h + c]; X[16 * h + r] = t; }
  for (int r = 0; r < 256; r++) { float t = 0; for (int h = 0; h < 16; h++) t += H[16 * (r >> 4) + h] * X[16 * h + (r & 15)]; Q[r] = t; } }
K void half(const float *B, const float *M /* H, L of partner; H, L of own; 4 x 256 */, const u8 *V, const float *h, const float *mu, int J, float *A) {
  static float E[2][256], W[3][256], Q[256]; for (int i = 0; i < 2; i++) push(B + 256 * i, M, M + 256, E[i]);
  for (int i = 0; i < 3; i++) for (int c = 0; c < 256; c++) W[i][c] = 0;
  for (int j = 0; j < J; j++) { u32 a = V[2 * j], b = V[2 * j + 1]; W[2][a] += h[j]; for (int i = 0; i < 2; i++) W[i][a] += h[j] * (mu[2 * j + i] - E[i][b]); }
  pull(W[2], M + 512, M + 768, Q); for (int i = 0; i < 2; i++) { pull(W[i], M + 512, M + 768, A + 256 * i); for (int r = 0; r < 256; r++) A[256 * i + r] /= Q[r]; } }

/* interleaved cells: cell k of each codeword byte lies in part k of the memory, shifted by k bit positions; eight codeword bytes are collected at a time by an 8 x 8 bit transposition */
K void rd_gather_rot(const u8 *r, int step, u8 *o) {
#define T_(k) (((u32)r[(k) * step] * 0x0101u >> (k)) & 255u)
  for (int i = 0; i < step; i++, r++, o += 8) {
    u32 x = T_(7) << 24 | T_(6) << 16 | T_(5) << 8 | T_(4), y = T_(3) << 24 | T_(2) << 16 | T_(1) << 8 | r[0], t;
    t = (x ^ (x >> 7)) & 0x00AA00AA; x ^= t ^ (t << 7); t = (y ^ (y >> 7)) & 0x00AA00AA; y ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC; x ^= t ^ (t << 14); t = (y ^ (y >> 14)) & 0x0000CCCC; y ^= t ^ (t << 14);
    t = (x & 0xF0F0F0F0) | ((y >> 4) & 0x0F0F0F0F); y = ((x << 4) & 0xF0F0F0F0) | (y & 0x0F0F0F0F);
    o[7] = t >> 24; o[6] = t >> 16; o[5] = t >> 8; o[4] = t; o[3] = y >> 24; o[2] = y >> 16; o[1] = y >> 8; o[0] = y;
  }
}
