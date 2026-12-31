"""Draws the eight figures of the article from figures/figdata.npz (collect.py writes this file).
usage: python figures/make_figures.py [figure numbers]      e.g.  python figures/make_figures.py 1 4
The figures have the width of the text block (516 pt). They are written to out/figures/."""
import os, sys, numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as LSC, LogNorm, to_rgb
from matplotlib.patches import PathPatch, FancyBboxPatch, Rectangle, Circle, Polygon, Patch
from matplotlib.path import Path
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), 'out', 'figures'); os.makedirs(OUT, exist_ok=True); D = np.load(os.path.join(HERE, 'figdata.npz'), allow_pickle=False)
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if f.name != 'Inter']      # only the TrueType files next to this script, which embed cleanly in PDF
for f in ('Regular', 'Italic', 'Bold'): fm.fontManager.addfont(os.path.join(HERE, f'Inter-{f}.ttf'))
W = 516 / 72.27                                                         # text width of the two-column page in inches
LETTER, BASE, SMALL = 9, 8.5, 7.7                                       # panel letters, titles and axis names, ticks and notes (pt)

# line and marker colors, text shades of the same hue (at least 4.5:1 on white), pale fills
NAVY, BRICK, OCHRE, FOREST, PLUM, GREY = '#2B4F76', '#AC4238', '#B9812A', '#437A60', '#75507F', '#68717B'
INTER, TEAL, GOLD = '#D2694F', '#1F6F6B', '#C08A2E'
CORAL, SAND, SLATE, STONE, STEEL = '#C8694D', '#E6BE73', '#5F8BA8', '#877C69', '#5B86A8'
TXT = {OCHRE: '#875A0E', CORAL: '#A9482D', SLATE: '#3E6A86', STONE: '#6A604E', STEEL: '#3B6688', GREY: '#59626C'}
INK, MIST, BAND, PALE = '#20262D', '#E3E7EB', '#F4F2EC', '#C9D3DC'
tx = lambda c: TXT.get(c, c)
DIV = LSC.from_list('div', ['#44709A', '#86A9C4', '#C6D7E2', '#F8F4EA', '#EFCDB9', '#D88F78', '#B4584C'])
HEAT = LSC.from_list('heat', ['#FBF6E9', '#F4DFB4', '#E6B27A', '#CF7458', '#A04650', '#6B2F4C'])
COOL = LSC.from_list('cool', ['#F4F6F2', '#D3E2DF', '#9CC0C0', '#5F93AC', '#3C678F', '#274567'])
CELL = LSC.from_list('cell', ['#FCF6EA', '#EFEDE2', '#D3E1E2', '#A8C6D1', '#74A3B9'])
mpl.rcParams.update({'font.family': 'Inter', 'font.size': SMALL, 'axes.labelsize': BASE, 'axes.titlesize': BASE, 'xtick.labelsize': SMALL, 'ytick.labelsize': SMALL, 'legend.fontsize': SMALL,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.edgecolor': '#59616B', 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.major.pad': .4, 'ytick.major.pad': 1.6, 'axes.labelpad': 1.2, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic',
    'mathtext.bf': 'Inter:bold', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600, 'figure.dpi': 200, 'axes.axisbelow': True, 'savefig.bbox': 'standard'})

# one marker and one color for each format in all figures: name, color, marker, open marker
FMT = dict(randbet=('RandBET', GREY, 'v', 0), hamming=('Hamming', OCHRE, 'P', 0), golay=('Golay', FOREST, 's', 0), ldpc=('LDPC', SLATE, 'X', 0), triple=('MSET', STONE, '*', 0), bch=('BCH (127,50)', PLUM, '^', 0), cosq=('COSQ', NAVY, 'v', 0),
           strong=('BCH (255,37), binary', GOLD, 's', 0), vote=('vote, binary', TEAL, 'D', 0), two=('two-byte in place, adaptive', BRICK, 'o', 0), two_f=('two-byte in place, fixed', BRICK, 'o', 1), twoi=('two-byte interleaved, adaptive', INTER, 's', 0), twoi_f=('two-byte interleaved, fixed', INTER, 's', 1))
MEM = ('even', 'leaky', 'weak', 'chip', 'block'); TASK = ('har', 'motor', 'kws', 'cifar'); TN = dict(har='Activity', motor='Motor', kws='Speech', cifar='Image')


def new(h): return plt.figure(figsize=(W, h))


def ax_in(fig, x, y, w, h, **k):
    """Axes placed in inches from the top-left corner."""
    a, b = fig.get_size_inches(); return fig.add_axes([x / a, 1 - (y + h) / b, w / a, h / b], **k)


def tag(fig, x, y, s, title=None):
    a, b = fig.get_size_inches(); t = fig.text(x / a, 1 - y / b, f'({s})', weight='bold', size=LETTER, va='top', ha='left')
    if title: fig.text(t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width + .045 / a, 1 - (y + .005) / b, title, size=BASE, va='top', ha='left')


DX = .146                                                               # axis name below the axis line (inches)


def finish(fig):
    """Axis names at a fixed distance; names taller than their axis start at its top edge, so that they clear the panel letters."""
    h = fig.get_size_inches()[1]
    for a in fig.axes:
        if a.get_xlabel(): a.xaxis.set_label_coords(.5, -DX / (a.get_position().height * h))
    fig.canvas.draw(); q = fig.canvas.get_renderer()
    for a in fig.axes:
        l = a.yaxis.label
        if l.get_text():
            b, e = l.get_window_extent(q), a.get_window_extent(q); d = b.y1 - e.y1
            if d > 0: a.yaxis.set_label_coords(((b.x1 if a.yaxis.get_label_position() == 'left' else b.x0) - e.x0) / e.width, .5 - d / e.height)
    return fig


def frame(a): [s.set_visible(True) for s in a.spines.values()]


def grid(a, axis='y'): a.grid(True, axis=axis, color='#E6E8EA', lw=.5, zorder=0)


def cbar(fig, im, x, y, w, h, t, l, name):
    c = ax_in(fig, x, y, w, h); b = fig.colorbar(im, cax=c); b.outline.set_linewidth(.4); c.set_yticks(t, l); c.minorticks_off(); c.tick_params(length=1.4, pad=1.2); c.set_ylabel(name, labelpad=1); return c


def fig1():
    """How measured memories fail."""
    fig = new(2.42); xl, wl, y1, h1, y2, h2 = .42, 2.92, .165, .77, 1.395, .73; xe, we, xf, wf = 4.33, 1.12, 5.95, 1.08
    a = ax_in(fig, xl, y1, wl, h1); im = a.imshow(D['f1_map'] / 9, cmap=DIV, vmin=0, vmax=1, aspect='auto', interpolation='nearest'); frame(a); a.set_xticks(np.arange(0, 513, 64) - .5, [str(i) for i in range(0, 65, 8)]); a.set_yticks([0, 28, 55]); a.set_ylabel('64-byte line'); a.set_xlabel('Byte address within a line')
    cbar(fig, im, xl + wl + .05, y1, .07, h1, [0, .5, 1], ['0', '50', '100'], 'Ones (%)')
    b = ax_in(fig, xe, y1, we, h1); v = D['f1_offset']; g = np.random.default_rng(0)
    for o in range(8): c = (CORAL, BRICK, 'o') if o < 4 else (STEEL, NAVY, 's'); b.bar(o, v[:, o].mean() - .5, bottom=.5, width=.8, color=c[0], alpha=.4, lw=0); b.plot(o + g.uniform(-.27, .27, 84), v[:, o], c[2], ms=1.25, mew=0, color=c[1], alpha=.75)
    b.axhline(.5, color=GREY, lw=.6); b.set_xticks(range(8)); b.set_ylim(0, 1); b.set_yticks([0, .5, 1], ['0', '50', '100']); b.set_xlabel('Address in 8 bytes'); b.set_ylabel('Ones (%)')
    d = ax_in(fig, xf, y1, wf, h1); q, r = D['f1_within'], D['f1_between']; bins = np.linspace(0, .5, 26) * 100
    d.hist(q * 100, bins, weights=np.full(len(q), 100 / len(q)), color=SAND, ec=TXT[OCHRE], lw=.4); d.hist(r * 100, bins, weights=np.full(len(r), 100 / len(r)), color='#C3AEC9', ec=PLUM, lw=.4, hatch='/////'); d.set_xlim(0, 48); d.set_ylim(0, 72); d.set_yticks([0, 30, 60]); d.set_xticks([0, 20, 40]); d.set_xlabel('Differing cells (%)'); d.set_ylabel('Share (%)')
    d.text(8, 71, 'one chip,\nnine readings', color=tx(OCHRE), va='top', linespacing=1.0); d.text(47, 23, 'two chips', color=PLUM, va='bottom', ha='right')
    e = ax_in(fig, xl, y2, wl, h2); k = D['f1_blocks']; G = np.full(2060, np.nan); G[:] = k; G = G.reshape(103, 20).T; e.set_facecolor('#F7F5EF'); im = e.pcolormesh(np.arange(104), np.arange(21), np.ma.masked_less(G, 1), cmap=HEAT, norm=LogNorm(.7, 300), edgecolors='white', lw=.12)
    e.set_ylim(20, 0); e.set_xlim(0, 103); frame(e); e.set_xticks([0, 25, 50, 75, 100], ['0', '500', '1000', '1500', '2000']); e.set_yticks([0, 10, 20]); e.set_xlabel('Memory block'); e.set_ylabel('Block in column'); cbar(fig, im, xl + wl + .05, y2, .07, h2, [1, 10, 100], ['1', '10', '100'], 'Failed cells')
    q = ax_in(fig, xe, y2, we, h2)
    for nm, c, m in (('VC707', BRICK, 'o'), ('KC705', NAVY, 's')): v = D[f'f1_volt_{nm}']; q.semilogy(v[0], v[1], marker=m, ms=3, color=c, lw=1.2, mfc='white', mew=.9)
    q.text(.5665, 2.6e-2, 'VC707', color=BRICK); q.text(.5285, 1.2e-5, 'KC705', color=NAVY); q.set_xlabel('Supply voltage (V)'); q.set_ylabel('Failed cells (%)', labelpad=0); q.set_xticks([.54, .57, .60], ['0.54', '0.57', '0.60']); q.set_yticks([1e-5, 1e-3, 1e-1]); q.minorticks_off(); q.set_ylim(8e-6, .3)
    u = ax_in(fig, xf, y2, wf, h2); s = np.sort(k)[::-1]; X = np.arange(1, 2061) / 2060 * 100; Y = np.cumsum(s) / s.sum() * 100; u.fill_between(X, Y, X, color=SAND, alpha=.3, lw=0); u.plot(X, Y, color=OCHRE, lw=1.5); u.plot([0, 100], [0, 100], color=GREY, lw=.8, ls=(0, (3, 2))); t = np.interp(10, X, Y); u.plot([10, 10, 0], [0, t, t], color=BRICK, lw=.7); u.plot(10, t, 'o', ms=3.4, color=BRICK, mec='white', mew=.4)
    u.set_xlim(0, 100); u.set_ylim(0, 103); u.set_xticks([0, 50, 100]); u.set_yticks([0, 50, 100]); u.set_xlabel('Worst blocks (%)'); u.set_ylabel('Failed cells (%)', labelpad=0); u.text(99, 20, 'evenly spread', color=tx(GREY), ha='right')
    for x, y, l, n in ((.03, .01, 'a', 'Preferred cell values of one microcontroller'), (3.93, .01, 'b', '84 chips'), (5.53, .01, 'c', 'Chip identity'), (.03, 1.23, 'd', 'Failed cells in 2060 memory blocks at 0.54 V'), (3.93, 1.23, 'e', 'Supply voltage'), (5.53, 1.23, 'f', 'Concentration')): tag(fig, x, y, l, n)
    return finish(fig)


def mosaic(ax, w, mu, lim, ext, corners, k=.68, seed=1, **q):
    """Patches of weight pairs that share one codeword, tinted by the mean pair of the codeword."""
    m = mu[w] / lim; u, v = (np.clip(m[..., 0], -1, 1) + 1) / 2, (np.clip(m[..., 1], -1, 1) + 1) / 2; c = [np.array(to_rgb(x)) for x in corners]; col = c[0] * ((1 - u) * (1 - v))[..., None] + c[1] * (u * (1 - v))[..., None] + c[2] * ((1 - u) * v)[..., None] + c[3] * (u * v)[..., None]
    r = k * np.clip(np.hypot(m[..., 0], m[..., 1]), 0, 1)[..., None] ** .75; col = np.array(to_rgb('#FCF8EC')) * (1 - r) + col * r; col = np.clip(col * (.965 + .07 * np.random.default_rng(seed).random(len(mu)))[w][..., None], 0, 1); e = np.zeros(w.shape, bool); e[1:] |= w[1:] != w[:-1]; e[:, 1:] |= w[:, 1:] != w[:, :-1]
    if len(w) > 500: e[:-1] |= e[1:]
    col[e] = 1; return ax.imshow(col, extent=ext, interpolation='antialiased', **q)


def fig2():
    """Method drawing without results."""
    T0, TH, GAP = .025, 1.185, .285; B0 = T0 + TH + GAP; BH = TH; H = B0 + BH + .025; G1, G2 = T0 + TH + .095, T0 + TH + .2; fig = new(H); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 7.16); ax.set_ylim(H, 0); ax.axis('off'); rng = np.random.default_rng(3); S7 = SMALL - .1
    OT, FT, BT, NT, PT = TXT[OCHRE], FOREST, BRICK, NAVY, PLUM

    def box(x, y, w, h, fc, ec, lw=.8, r=.05, z=1): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))

    def txt(x, y, s, c=INK, size=S7, ha='center', va='center', w='normal', z=9, **k): return ax.text(x, y, s, size=size, color=c, ha=ha, va=va, weight=w, zorder=z, **k)

    def head(x, y, n, s, c): ax.add_patch(Circle((x + .08, y + .085), .07, fc='white', ec=c, lw=1., zorder=8)); txt(x + .08, y + .088, str(n), c, w='bold'); txt(x + .185, y + .088, s, c, BASE - .1, 'left', w='bold')

    def wire(pts, c=INK, lw=1., r=.055, tip=True, z=6, ls='-', ms=6., start=False):
        p = [np.array(q, float) for q in pts]; v, k = [p[0]], [Path.MOVETO]
        for i in range(1, len(p) - 1): a, b, d = p[i - 1], p[i], p[i + 1]; na, nd = np.linalg.norm(a - b), np.linalg.norm(d - b); q = min(r, na / 2, nd / 2); v += [b + (a - b) / na * q, b, b + (d - b) / nd * q]; k += [Path.LINETO, Path.CURVE3, Path.CURVE3]
        e = p[-1]; u = (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2]); v.append(e - u * (.045 if tip else 0)); k.append(Path.LINETO); ax.add_patch(PathPatch(Path(v, k), fc='none', ec=c, lw=lw, zorder=z, ls=ls, capstyle='round'))
        if tip: n = np.array([-u[1], u[0]]); t = .034 * ms / 6.5; ax.add_patch(Polygon([e, e - u * .078 * ms / 6.5 + n * t, e - u * .06 * ms / 6.5, e - u * .078 * ms / 6.5 - n * t], fc=c, ec=c, lw=.3, zorder=z + .1))
        if start: ax.add_patch(Circle(p[0], .02, fc=c, ec='white', lw=.4, zorder=z + .1))

    def neural(x, y, w, h, c, lay=(4, 5, 5, 3)):
        g = np.random.default_rng(0); P = [[(x + w * i / (len(lay) - 1), y + h * (j + .5) / n) for j in range(n)] for i, n in enumerate(lay)]
        for A, B in zip(P[:-1], P[1:]):
            for a in A:
                for b in B: v = g.normal(); ax.plot([a[0], b[0]], [a[1], b[1]], color=CORAL if v > 0 else STEEL, lw=.25 + .45 * min(abs(v), 1.6), alpha=.55, zorder=3)
        for q in sum(P, []): ax.add_patch(Circle(q, .02, fc='white', ec=c, lw=.85, zorder=4))

    def heat(M, x, y, w, h, cmap, lo, hi, lw=.3):
        n, m = M.shape; nm = mpl.colors.Normalize(lo, hi)
        for i in range(n):
            for j in range(m): ax.add_patch(Rectangle((x + w * j / m, y + h * i / n), w / m, h / n, fc=cmap(nm(M[i, j])), ec='white', lw=lw, zorder=4))
    FILL = dict(n='#F4F7FA', o='#FCF8EE', p='#F9F4FA', f='#F2F7F3', b='#FCF4F0'); cls = [FOREST, OCHRE, BRICK, STEEL]; pale = lambda c, a=.42: a * np.array(to_rgb(c)) + 1 - a
    # 1 network weights
    x, w = .03, 1.29; box(x, T0, w, TH, FILL['n'], NAVY); head(x + .03, T0 + .02, 1, 'Network weights', NT); neural(x + .1, T0 + .205, 1.09, .4, NAVY); txt(x + w / 2, T0 + .685, 'layers of any scale', tx(GREY)); hx = np.linspace(-3.2, 3.2, 120)
    for i, (b, c, n) in enumerate(((1.7, FOREST, r'$\sigma_1$'), (1., STEEL, r'$\sigma_2$'), (.6, BRICK, r'$\sigma_3$'))): x0 = x + .08 + i * .4; f = np.exp(-.5 * (hx / b) ** 2) / b ** .5; f = T0 + .93 - .135 * f; ax.fill_between(x0 + (hx + 3.2) / 6.4 * .33, T0 + .93, f, color=c, alpha=.22, lw=0, zorder=3); ax.plot(x0 + (hx + 3.2) / 6.4 * .33, f, color=c, lw=1, zorder=4); txt(x0 + .165, T0 + .99, n, tx(c))
    txt(x + w / 2, T0 + 1.105, r'weight pair $(w_1, w_2)$')
    # 2 codeword lists
    x, w = 1.47, 2.36; box(x, T0, w, TH, FILL['o'], OCHRE); head(x + .03, T0 + .02, 2, 'Universal codeword list', OT); s = .59
    for i, (n, c) in enumerate((('for 12%', BRICK), ('for 5%', OCHRE), ('for 2.5%', STEEL))): xx = x + .1 + i * (s + .195); mosaic(ax, D[f'f3_words{i}'], D[f'f3_mu{i}'], 2.7, (xx, xx + s, T0 + .195 + s, T0 + .195), ('#2F5D86', '#C2563F', '#3F7A60', '#E0A73E'), zorder=4, aspect='auto'); ax.add_patch(Rectangle((xx, T0 + .195), s, s, fc='none', ec=INK, lw=.5, zorder=5)); txt(xx + s / 2, T0 + .845, n, tx(c))
    ax.set_xlim(0, 7.16); ax.set_ylim(H, 0); q = np.array([.25, .2, .16, .13, .1, .08, .065, .05]); xs = x + .08 + np.arange(9) * .068; yb = T0 + 1.145
    for i, v in enumerate(q): ax.add_patch(Rectangle((xs[i], yb - v * .9), .068, v * .9, fc=HEAT(.12 + 1.9 * v), ec='white', lw=.4, zorder=4))
    txt(xs[2] + .045, yb - .2, 'error rate', BT, ha='left'); yb1 = T0 + .92
    for xx, l1, l2 in ((x + .86, 'choose', 'codewords'), (x + 1.66, 'fit both', 'dictionaries')): box(xx, yb1, .64, .235, 'white', OCHRE, .7, .035, 3); txt(xx + .32, yb1 + .066, l1); txt(xx + .32, yb1 + .173, l2)
    wire([(x + 1.5, yb1 + .066), (x + 1.66, yb1 + .066)], OCHRE, .95, ms=5.2); wire([(x + 1.66, yb1 + .17), (x + 1.5, yb1 + .17)], OCHRE, .95, ms=5.2); wire([(xs[-1] + .03, yb - .035), (x + .86, yb - .035)], OCHRE, .95, ms=5.2)
    # 3 codeword
    x, w = 3.98, 1.2; box(x, T0, w, TH, FILL['p'], PLUM); head(x + .03, T0 + .02, 3, 'Codeword', PT); bt = np.array([[78 >> (7 - j) & 1 for j in range(8)], [145 >> (7 - j) & 1 for j in range(8)]]); yr = (T0 + .345, T0 + .69)
    for b in (0, 1):
        txt(x + .1, yr[b] + .064, rf'$c_{b + 1}$', PT, SMALL + .3)
        for j in range(8): ax.add_patch(Rectangle((x + .2 + j * .116, yr[b]), .107, .128, fc='#DCCBE0' if bt[b, j] else 'white', ec=PLUM, lw=.6, zorder=4)); txt(x + .2535 + j * .116, yr[b] + .068, str(bt[b, j]))
    for i, (n, c) in enumerate(((r'$w_1$', BRICK), (r'$w_2$', NAVY))):
        xx = x + .38 + i * .56; txt(xx, T0 + .995, n, c, SMALL + .3)
        for b in (0, 1):
            for j in range(8): ax.plot([xx, x + .2535 + j * .116], [T0 + .93, yr[b] + .13], color=c, lw=.35, alpha=.55 if b else .25, zorder=3)
    txt(x + w / 2, T0 + .262, 'one byte in each plane', tx(GREY)); txt(x + w / 2, T0 + 1.11, '16 shared cells', tx(GREY))
    # 4 memory planes
    x, w = 5.33, 1.8; box(x, T0, w, TH, FILL['f'], FOREST); head(x + .03, T0 + .02, 4, 'Memory planes', FT); ch = .092; Y0 = T0 + .395
    for b in (0, 1):
        X0 = x + .13 + b * .84
        for d in (2, 1): ax.add_patch(Rectangle((X0 + .032 * d, Y0 - .032 * d), .68, 6 * ch, fc='white', ec=FOREST, lw=.6, zorder=3 - d * .1, ls=(0, (2.4, 1.3))))
        z = np.array([[0, 0, 1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 0, 0, 1, 1], [2, 2, 2, 2, 2, 2, 2, 2], [0, 3, 0, 1, 0, 0, 1, 1], [3, 0, 0, 1, 3, 0, 0, 1], [0, 0, 1, 1, 0, 0, 1, 1]])[:, ::(-1 if b else 1)]
        for i in range(6):
            for j in range(8):
                ax.add_patch(Rectangle((X0 + j * .085, Y0 + i * ch), .085, ch, fc=pale(cls[z[i, j]]), ec='white', lw=.45, zorder=4))
                for _ in range([0, 1, 3, 1][z[i, j]]): ax.plot(X0 + (j + .18 + .64 * rng.random()) * .085, Y0 + (i + .18 + .64 * rng.random()) * ch, 'x', ms=2.1, mew=.65, color='#5C1D1A', zorder=5)
        ax.add_patch(Rectangle((X0, Y0), .68, 6 * ch, fc='none', ec=INK, lw=.6, zorder=5)); txt(X0 + .31, T0 + .255, f'plane {b + 1}')
    txt(x + w / 2, T0 + 1.11, 'dashed: virtual devices', FT)
    # 5 histograms of the address groups
    x, w = 5.33, 1.8; box(x, B0, w, BH, FILL['f'], FOREST); head(x + .03, B0 + .02, 5, 'Group histograms', FT)
    for i in range(4):
        y0 = B0 + .385 + i * .18; q = D['f2_hist'][i] / D['f2_hist'][i].max(); ax.add_patch(Rectangle((x + .1, y0 - .115), .1, .115, fc=pale(cls[i]), ec=cls[i], lw=.6, zorder=4)); ax.plot([x + .25, x + 1.73], [y0, y0], color='#9AA39C', lw=.45, zorder=3)
        for j in range(64): ax.add_patch(Rectangle((x + .26 + j * .0229, y0 - .155 * q[j] ** .7), .019, .155 * q[j] ** .7, fc=cls[i], ec='none', zorder=4))
    txt(x + w / 2, B0 + 1.0, r'read bytes $r_1, r_2$ of each group'); txt(x + w / 2, B0 + 1.115, 'no reference copy, no labels', tx(GREY))
    # 6 damage classes
    x, w = 3.47, 1.71; box(x, B0, w, BH, FILL['b'], BRICK); head(x + .03, B0 + .02, 6, 'Damage classes', BT); S = D['f2_rates']
    for i in range(4): xx = x + .3 + i * .36; heat(np.sqrt(S[i]), xx, B0 + .235, .17, .5, HEAT, 0, 1.15); ax.add_patch(Rectangle((xx - .012, B0 + .223), .194, .524, fc='none', ec=cls[i], lw=1.1, zorder=5)); txt(xx + .085, B0 + .82, rf'$S_{i + 1}$', tx(cls[i]), SMALL + .3)
    txt(x + .15, B0 + .485, 'bit positions', tx(GREY), rotation=90); yb1 = B0 + .915
    for xx, l1, l2 in ((x + .07, 'update', 'flip rates'), (x + .94, 'assign', 'groups')): box(xx, yb1, .7, .235, 'white', BRICK, .7, .035, 3); txt(xx + .35, yb1 + .066, l1); txt(xx + .35, yb1 + .173, l2)
    wire([(x + .94, yb1 + .066), (x + .77, yb1 + .066)], BRICK, .95, ms=5.2); wire([(x + .77, yb1 + .17), (x + .94, yb1 + .17)], BRICK, .95, ms=5.2)
    # 7 class dictionaries
    x, w = 1.47, 1.85; box(x, B0, w, BH, FILL['n'], NAVY); head(x + .03, B0 + .02, 7, 'Class dictionaries', NT); px = x + 1.64; ya, yc = B0 + .275, B0 + .55; hh = .17
    for M, n, yy, c, j in ((D['f2_A'], r'$A(r_1)$', ya, cls[1], 21), (D['f2_B'], r'$B(r_2)$', yc, cls[3], 11)): heat(M.T, x + .43, yy, 1.0, hh, DIV, -1.9, 1.9, .15); ax.add_patch(Rectangle((x + .418, yy - .012), 1.024, hh + .024, fc='none', ec=c, lw=1.1, zorder=5)); txt(x + .22, yy + hh / 2, n, size=SMALL + .1); ax.add_patch(Rectangle((x + .43 + j / 32, yy - .03), 1 / 32, hh + .06, fc='none', ec=INK, lw=1., zorder=7))
    ym = (ya + yc + hh) / 2; ax.add_patch(Circle((px, ym), .066, fc='white', ec=NAVY, lw=.9, zorder=7)); txt(px, ym - .003, '+', NAVY, 9)
    wire([(x + .43 + 21.5 / 32, ya - .035), (x + .43 + 21.5 / 32, ya - .07), (px, ya - .07), (px, ym - .068)], cls[1], .95, ms=5); wire([(x + .43 + 11.5 / 32, yc + hh + .035), (x + .43 + 11.5 / 32, yc + hh + .075), (px, yc + hh + .075), (px, ym + .068)], tx(cls[3]), .95, ms=5)
    box(x + .06, B0 + .885, 1.06, .255, 'white', NAVY, .7, .035, 3); txt(x + .59, B0 + .96, 'residual means by'); txt(x + .59, B0 + 1.068, r'backfitting $A$ and $B$'); wire([(x + .2, B0 + .885), (x + .2, B0 + .715)], NAVY, .9, ms=5); wire([(px + .066, ym), (px + .135, ym), (px + .135, B0 + .925)], NAVY, .95, ms=5)
    for i, (n, c) in enumerate(((r'$\hat w_1$', '#F3D9CF'), (r'$\hat w_2$', '#D6E2EC'))): ax.add_patch(Rectangle((x + 1.24 + i * .28, B0 + .925), .27, .195, fc=c, ec=NAVY, lw=.7, zorder=5)); txt(x + 1.375 + i * .28, B0 + 1.026, n, size=SMALL + .1)
    # 8 scale and prediction
    x, w = .03, 1.29; box(x, B0, w, BH, FILL['o'], OCHRE); head(x + .03, B0 + .02, 8, 'Scale, prediction', OT); neural(x + .1, B0 + .48, 1.09, .42, OCHRE)
    for i, v in enumerate((.93, .8, .88, .7)): xx = x + .22 + i * .24; ax.add_patch(Rectangle((xx, B0 + .24), .17, .19, fc='white', ec=OCHRE, lw=.6, zorder=4)); ax.add_patch(Rectangle((xx, B0 + .43 - .19 * v), .17, .19 * v, fc='#F0D6A0', ec=OCHRE, lw=.6, zorder=4.1))
    txt(x + w / 2, B0 + .99, r'divide by layer scale $g_\ell$'); txt(x + w / 2, B0 + 1.105, 'prediction and loss', tx(GREY))
    # wires between the steps
    wire([(1.32, T0 + .6), (1.47, T0 + .6)], NAVY, 1.3, ms=7); wire([(3.83, T0 + .6), (3.98, T0 + .6)], OCHRE, 1.3, ms=7); wire([(5.18, yr[0] + .064), (5.255, yr[0] + .064), (5.255, Y0 + .14), (5.46, Y0 + .14)], PLUM, 1., ms=5.5); wire([(5.18, yr[1] + .064), (5.255, yr[1] + .064), (5.255, T0 + 1.015), (6.245, T0 + 1.015), (6.245, T0 + .85), (6.30, T0 + .85)], PLUM, 1., ms=4.6)
    wire([(2.2, T0 + TH), (2.2, B0)], OCHRE, 1.1, ms=6.2); txt(2.14, G1 + .045, 'codeword means', OT, ha='right'); wire([(6.35, T0 + TH), (6.35, B0)], BRICK, 1.4, ms=7); wire([(6.95, T0 + TH), (6.95, B0)], BRICK, 1.4, ms=7); txt(6.65, G1 + .045, 'cells fail', BT)
    wire([(6.35, G2), (2.95, G2), (2.95, B0)], BRICK, 1.1, ms=6.2, start=True); wire([(4.75, G2 - .05), (4.75, G2 + .035)], 'white', 3.4, tip=False, z=6.5); wire([(3.0, T0 + TH), (3.0, G1), (4.75, G1), (4.75, B0)], OCHRE, 1.1, ms=6.2, z=6.8)
    txt(3.75, G1, 'reference frequencies', OT, bbox=dict(fc='white', ec='none', pad=.7)); txt(5.5, G2 - .002, r'damaged bytes $r_1, r_2$', BT, bbox=dict(fc='white', ec='none', pad=.7))
    wire([(5.33, B0 + .55), (5.18, B0 + .55)], FOREST, 1.3, ms=7); wire([(3.47, B0 + .55), (3.32, B0 + .55)], BRICK, 1.3, ms=7); wire([(1.47, B0 + .55), (1.32, B0 + .55)], NAVY, 1.3, ms=7); wire([(.5, B0), (.5, T0 + TH)], BRICK, 1.2, ms=6.8, ls=(0, (3, 1.6))); txt(.57, G1 + .045, 'gradient', BT, ha='left')
    return finish(fig)


MKEY = ('even', 'leaky', 'lanes', 'mcu', 'banks')
A = lambda k, t: D[f'acc/{k}/{t}'] if f'acc/{k}/{t}' in D.files else np.full((1, 5, 7), np.nan)
SRC = dict(randbet='rquant', two='two adaptive', two_f='two fixed', twoi='twoi adaptive', twoi_f='twoi fixed'); acc = lambda k, t: A(SRC.get(k, k), t)


def sty(k, main=None):
    n, c, m, o = FMT[k]; p = k == 'two'; return dict(color=c, marker=m, ms=(3.7 if m == 'o' else 3.2) if p else 2.9, lw=1.9 if p else 1.0, mfc='white' if o else c, mec=c if o else 'white', mew=.85 if o else .35, ls=(0, (3.2, 1.3)) if o else (0, (5, 1)) if k == 'twoi' else '-', zorder=6 if p else 5 if k == 'twoi' else 3) | (dict(lw=1.4, ms=3.) if k == 'twoi' else {})


def hnd(k, **q): return Line2D([], [], label=FMT[k][0], **dict(sty(k), **q))


def fig3():
    """The two-byte codewords."""
    fig = new(2.42); y1, s, y2, h2 = .165, 1.955, 1.395, .725; lim = 2.75
    a = ax_in(fig, .35, y1, s, s); mosaic(a, D['f3_words0'], D['f3_mu0'], lim, (-lim, lim, -lim, lim), ('#3F7A60', '#E0A73E', '#2F5D86', '#C2563F'), .72, origin='lower', aspect='auto'); frame(a)
    for p in D['f3_stars']:
        for q in p[1:]: a.plot([p[0][0], q[0]], [p[0][1], q[1]], color=INK, lw=.7, zorder=4); a.plot(*q, 'o', ms=3, mfc='white', mec=INK, mew=.8, zorder=5)
        a.plot(*p[0], '*', ms=9, mfc='#FFD66B', mec=INK, mew=.7, zorder=6)
    a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_xticks([-2, 0, 2]); a.set_yticks([-2, 0, 2]); a.set_xlabel('First weight (s.d.)'); a.set_ylabel('Second weight (s.d.)', labelpad=-3); sb = .93
    for i, (k, t, c) in enumerate((('rquant', 'RandBET', NAVY), ('two', 'proposed', BRICK))):
        b = ax_in(fig, 2.75, y1 + i * (s - sb), sb, sb); e = np.linspace(-2.75, 2.75, 45); b.pcolormesh(e, e, np.ma.masked_less(D[f'f3_land_{k}'].T, 1), cmap=COOL if i == 0 else HEAT, norm=LogNorm(.6, 9000), rasterized=True); b.plot(*D['f3_pair'], '*', ms=8, mfc='#FFD66B', mec=INK, mew=.7); frame(b); b.set_xlim(-2.75, 2.75); b.set_ylim(-2.75, 2.75); b.set_xticks([-2, 0, 2], ['−2', '0', '2'] if i else []); b.set_yticks([-2, 0, 2]); b.text(-2.6, -2.7, t, va='bottom', color=c)
    b.set_xlabel('First weight (s.d.)')
    c = ax_in(fig, 4.3, y1, 1.93, .77); P = D['f3_rates']; grid(c); Z = dict(rquant=('RandBET', GREY, 'v'), hamming=('Hamming', OCHRE, 'P'), golay=('Golay', FOREST, 's'), bch=('BCH (127,50)', PLUM, '^'), cosq=('COSQ', NAVY, 'v'), two=('proposed', BRICK, 'o'))
    for k, (n, col, m) in Z.items(): c.loglog(P, D[f'f3_curve_{k}'], color=col, marker=m, ms=3 if k == 'two' else 2.7, lw=1.9 if k == 'two' else 1.05, mec='white', mew=.35, zorder=6 if k == 'two' else 3)
    c.set_xlim(.9, 27); c.set_ylim(8e-3, 2.4); c.set_xticks([1, 2, 5, 10, 20], ['1', '2', '5', '10', '20']); c.set_yticks([.01, .1, 1], ['0.01', '0.1', '1']); c.minorticks_off(); c.set_xlabel('Bit error rate (%)'); c.set_ylabel('Storage error')
    for k, y in {'golay': 2.6, 'bch': 1.3, 'hamming': .65, 'rquant': .32, 'cosq': .16, 'two': .08}.items(): n, col = Z[k][:2]; c.annotate(n, (25.5, D[f'f3_curve_{k}'][-1]), (33, y), color=tx(col), size=SMALL, va='center', annotation_clip=False, arrowprops=dict(arrowstyle='-', lw=.5, color=col, shrinkA=0, shrinkB=0, relpos=(0, .5)))
    d = ax_in(fig, 4.4, y2, 2.68, h2); R_ = D['f3_reading']; K = (('fixed reading', dict(marker='s', ms=4, mfc='white', mec=NAVY, mew=1.)), ('one estimated class', dict(marker='D', ms=3.6, color=SAND, mec=TXT[OCHRE], mew=.7)), ('damage classes', dict(marker='o', ms=4.4, color=BRICK, mec='white', mew=.4)))
    for i in range(5): d.plot([R_[i].min(), R_[i].max()], [i, i], color=MIST, lw=3.6, solid_capstyle='round', zorder=1); [d.plot(R_[i][j], i, ls='', zorder=3 + j, **K[j][1]) for j in range(3)]
    d.set_yticks(range(5), MEM); d.set_ylim(4.6, -.6); d.set_xlim(0, .7); d.set_xticks([0, .1, .2, .3, .4], ['0', '0.1', '0.2', '0.3', '0.4']); d.set_xlabel('Storage error at 12% errors', x=.35); d.tick_params(axis='y', length=0)
    for y, (t, k) in zip((.2, 1.4, 2.6), K): d.plot(.43, y, ls='', **k); d.text(.448, y + .03, t, va='center')
    for x, y, l, t in ((.03, .01, 'a', 'Codeword list and one-bit errors'), (2.45, .01, 'b', 'Pairs at 8% errors'), (3.87, .01, 'c', 'Storage error for even damage'), (3.87, 1.23, 'd', 'Reading of the same bytes in five memories')): tag(fig, x, y, l, t)
    return finish(fig)


def fig4():
    """Accuracy of the formats, and the same bytes with two ways of reading."""
    H = 3.02; fig = new(H); P = D['rates']; M = ['golay', 'ldpc', 'bch', 'cosq', 'strong', 'vote', 'twoi', 'two']; x0, gp = .42, .235; w = (W - x0 - .03 - 3 * gp) / 4
    for i, t in enumerate(TASK):
        x = x0 + i * (w + gp); a = ax_in(fig, x, .52, w, .92); grid(a); f = D['float'][i]
        for k in M: a.plot(P, acc(k, t).mean((0, 1)), **sty(k))
        a.axhline(f, color=INK, lw=.8, ls=(0, (1, 1.5))); a.set_xscale('log'); a.set_xlim(.9, 22.5); a.set_xticks([1, 2, 5, 10, 20], ['1', '2', '5', '10', '20']); a.minorticks_off(); a.set_ylim(5, 103); a.set_yticks([20, 40, 60, 80, 100], ['20', '40', '60', '80', '100'] if i == 0 else [])
        if i == 0: a.set_ylabel('Accuracy (%)')
        tag(fig, .03 if i == 0 else x - .16, .35, 'abcd'[i], TN[t]); b = ax_in(fig, x, 1.93, w, .88); grid(b); lo = 100
        for j in range(0, 5, 2): b.axvspan(j - .5, j + .5, color=BAND, lw=0, zorder=0)
        for k, col, m, dx in (('two', BRICK, 'o', -.17), ('twoi', INTER, 's', .17)):
            u, v = acc(k + '_f', t).mean((0, 2)), acc(k, t).mean((0, 2)); X = np.arange(5) + dx; b.vlines(X, u, v, color=col, lw=3.2, alpha=.28, zorder=2); b.plot(X, u, m, ms=3.7 if m == 'o' else 3.3, mfc='white', mec=col, mew=.9, zorder=4); b.plot(X, v, m, ms=4.3 if m == 'o' else 3.9, color=col, mec='white', mew=.4, zorder=5); lo = np.nanmin([lo, *u, *v])
        b.set_xticks(range(5), MEM); b.tick_params(axis='x', length=0); lo = 0 if not np.isfinite(lo) else lo; b.set_ylim(np.floor((lo - 4) / 10) * 10, 101); b.set_xlim(-.5, 4.5); b.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, integer=True))
        if i == 0: b.set_ylabel('Mean accuracy (%)')
        tag(fig, .03 if i == 0 else x - .16, 1.76, 'efgh'[i], TN[t])
    fig.text((x0 + (W - .03 - x0) / 2) / W, 1 - (1.44 + DX) / H, 'Bit error rate (%)', ha='center', va='top', size=BASE)
    SH = lambda k, **q: Line2D([], [], label=FMT[k][0].replace('two-byte ', ''), **dict(sty(k), **q)); fig.legend(handles=[hnd(k) for k in ('golay', 'cosq', 'ldpc', 'bch', 'strong', 'vote')] + [SH('two'), SH('two_f', ls=''), SH('twoi'), SH('twoi_f', ls='')] + [Line2D([], [], color=INK, lw=.8, ls=(0, (1, 1.5)), label='float')], loc='upper center', bbox_to_anchor=(.5, 1.008), ncol=6, columnspacing=1., handlelength=1.6, handletextpad=.4, borderpad=.1, labelspacing=.25); return finish(fig)


def fig5():
    """All formats on all tasks and memories."""
    N = {'rquant': 'RandBET', 'triple': 'MSET', 'hamming': 'Hamming (8,4)', 'golay': 'Golay (24,12)', 'bch': 'BCH (127,50)', 'ldpc': 'LDPC (2048)', 'cosq': 'COSQ', 'vote': 'Vote, binary', 'strong': 'BCH (255,37), binary', 'two fixed': 'In place, fixed', 'two adaptive': 'In place, adaptive', 'twoi fixed': 'Interleaved, fixed', 'twoi adaptive': 'Interleaved, adaptive'}; ch, y0 = .125, .275; H = y0 + 13 * ch + .02; fig = new(H); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    x0, gp, mw = 1.27, .06, .36; XM = W - .69; cw = (XM - .09 - x0 - 3 * gp) / 20; nm = mpl.colors.Normalize(10, 100); y = y0; V = {k: np.concatenate([A(k, t).mean((0, 2)) for t in TASK]) for k in N}; best = np.nanmax(np.array(list(V.values())).round(6), 0); top = max(np.nanmean(v) for v in V.values())
    for k in sorted(N, key=lambda k: np.nanmean(V[k])):
        pr = 'adaptive' in k; c1 = BRICK if k[0] == 't' else TEAL; c1 = c1 if pr else INK; ax.text(x0 - .05, y + ch / 2 + .002, N[k], ha='right', va='center', color=c1)
        for j in range(20):
            xx = x0 + j * cw + (j // 5) * gp; v = V[k][j]
            if np.isfinite(v): ax.add_patch(Rectangle((xx, y), cw, ch, fc=CELL(nm(v)), ec='white', lw=.5)); ax.text(xx + cw / 2, y + ch / 2 + .003, f'{v:.0f}', ha='center', va='center', weight='bold' if v >= best[j] - 1e-5 else 'normal')
        mu = np.nanmean(V[k]); ax.add_patch(Rectangle((XM, y + .014), mw * mu / 100, ch - .028, fc='#D79A8F' if pr and k[0] == 't' else '#9CC7C3' if pr else PALE, ec=c1 if pr else '#8C9BA8', lw=.45)); ax.text(XM + mw * mu / 100 + .03, y + ch / 2 + .003, f'{mu:.1f}', ha='left', va='center', color=c1, weight='bold' if mu >= top - 1e-9 else 'normal'); y += ch
    for k, t in enumerate(TASK):
        xx = x0 + k * (5 * cw + gp); ax.text(xx + 2.5 * cw, .068, f'{TN[t]} (float {D["float"][k]:.1f})', ha='center', va='center', size=BASE); ax.plot([xx + .02, xx + 5 * cw - .02], [.145, .145], color=GREY, lw=.6)
        for j, m in enumerate(MEM): ax.text(xx + (j + .5) * cw, .213, m, ha='center', va='center', size=SMALL - 1.3)
    ax.text(XM + .325, .068, 'Mean (%)', ha='center', va='center', size=BASE); ax.plot([XM, W - .04], [.145, .145], color=GREY, lw=.6); return finish(fig)


def fig6():
    """What the stored bytes reveal."""
    fig = new(2.355); hm, y0, gm = .3, .165, .065
    for i, (k, t) in enumerate((('mcu', 'Chip memory at 12% errors'), ('banks', 'Block memory at 12% errors'))):
        x = .64 + i * 3.6; w = 2.38; lo, hi, cm = (-24, 24, DIV) if i == 0 else (0, 100, HEAT)
        for j, (s, n) in enumerate((('true', 'true'), ('est', 'estimate'))):
            a = ax_in(fig, x, y0 + j * (hm + gm), w, hm); im = a.imshow(D[f'f6_map_{k}_{s}'], cmap=cm, vmin=lo, vmax=hi, aspect='auto', interpolation='nearest'); frame(a); a.set_yticks([0, 7], ['1', '8']); a.set_xticks(range(0, 70, 10), range(0, 70, 10) if j else []); a.text(-.06, .5, n, transform=a.transAxes, ha='right', va='center')
        a.set_xlabel('Region of 512 bytes'); cbar(fig, im, x + w + .04, y0, .065, 2 * hm + gm, [-20, 0, 20] if i == 0 else [0, 50, 100], ['−20', '0', '20'] if i == 0 else ['0', '50', '100'], 'Difference (points)'); tag(fig, .03 + i * 3.6, .01, 'ab'[i], t)
    y, h = 1.29, .765; a = ax_in(fig, .46, y, 1.05, h)
    for k, c, m in (('banks', OCHRE, 'o'), ('mcu', NAVY, 's')): a.plot(*D[f'f6_group_{k}'], m, ms=1.4, mew=0, alpha=.35, color=c, rasterized=True)
    a.plot([0, 100], [0, 100], color=GREY, lw=.8, ls=(0, (3, 2))); a.set_xlim(-2, 102); a.set_ylim(-2, 102); a.set_xticks([0, 50, 100]); a.set_yticks([0, 50, 100]); a.set_xlabel('True rate (%)'); a.set_ylabel('Estimate (%)', labelpad=0); a.text(2, 99, 'chip', color=NAVY, va='top'); a.annotate('', (18, 26), (13, 80), arrowprops=dict(arrowstyle='-', lw=.5, color=NAVY)); a.text(101, 2, 'block', color=tx(OCHRE), ha='right')
    b = ax_in(fig, 2.13, y, 1.6, h); N = D['f6_n']; grid(b); b.loglog(N, D['f6_err_reference'].mean(0), color=NAVY, marker='s', ms=2.8, lw=1.1, mfc='white', mew=.85, zorder=4); b.loglog(N, D['f6_err_bound'].mean(0), color=INK, lw=1.1, ls=(0, (3, 1.5)), zorder=5); b.loglog(N, D['f6_err_estimated'].mean(0), color=BRICK, marker='o', ms=3, lw=1.7, mfc='white', mew=.85, zorder=4)
    for t, m in zip(TASK, ('^', 'v', '<', '>')): q = D[f'f6_net/{t}']; n = np.unique(q[:, 0]); b.plot(n * 1.0, [q[q[:, 0] == i, 1].mean() for i in n], m, ms=2.6, color=OCHRE, mec=TXT[OCHRE], mew=.4, zorder=6)
    b.set_xticks([1000, 10000], ['1 kB', '10 kB']); b.set_ylim(.05, 60); b.set_yticks([.1, 1, 10], ['0.1', '1', '10']); b.minorticks_off(); b.set_xlabel('Bytes read'); b.set_ylabel('Error (points)', labelpad=1)
    b.legend(handles=[Line2D([], [], color=OCHRE, marker='^', ls='', ms=3, mec=TXT[OCHRE], mew=.4, label='stored networks'), Line2D([], [], color=BRICK, lw=1.7, marker='o', ms=3, mfc='white', mew=.85, label='random codewords'), Line2D([], [], color=INK, lw=1.1, ls=(0, (3, 1.5)), label='bound')], loc='upper right', bbox_to_anchor=(1.03, 1.12), handlelength=1.6, handletextpad=.4, labelspacing=.1, borderpad=.1); b.text(560, .062, 'reference copy', color=NAVY)
    n = np.arange(5)
    for i, (k, t) in enumerate((('mcu', 'chip memory'), ('banks', 'block memory'))):
        c = ax_in(fig, 4.27 + i * 1.47, y, 1.13, h); grid(c); v = D[f'f6_test/{k}']; c.set_ylim(0, .56); c.set_yticks([0, .2, .4], ['0', '0.2', '0.4'] if i == 0 else [])
        for j, (r, col) in enumerate(((5, SLATE), (12, OCHRE), (20, BRICK))): c.plot(n, v[j, :5], '-o', color=col, ms=2.8, lw=1.1, mfc='white', mew=.85, zorder=4); c.axhline(v[j, 5], color=col, lw=1.5, ls=(0, (3, 1.2)), zorder=3); c.text(4.42, v[j, 5], f'{r}%', color=tx(col), ha='left', va='center', clip_on=False)
        c.set_xticks(n, ['1', '2', '4', '8', '16']); c.set_xlim(-.3, 4.3); c.set_xlabel('Test bytes per 64 bytes'); c.text(4.25, .55, t, ha='right', va='top')
        if i == 0: c.set_ylabel('Storage error', labelpad=1)
    for x, l, t in ((.03, 'c', 'Address groups'), (1.68, 'd', 'Sample size'), (3.85, 'e', 'Test bytes (circles) and stored bytes (dashed)')): tag(fig, x, 1.125, l, t)
    return finish(fig)


def fig7():
    """Single chips, supply voltage, and other damage patterns."""
    H = 2.86; fig = new(H); g = np.random.default_rng(0); M = [(FMT[k][0], '#D9998C' if k == 'two_f' else FMT[k][1]) for k in ('bch', 'cosq', 'strong', 'vote', 'two_f', 'two')]; x0, gp = .42, .12; w = (W - x0 - .02 - 3 * gp) / 4
    for k, (t, p) in enumerate((('har', 12), ('har', 20), ('motor', 12), ('motor', 20))):
        a = ax_in(fig, x0 + k * (w + gp), .165, w, .88); grid(a); R_ = D[f'f7_chips/{t}/{p}']
        for i, (n, c) in enumerate(M):
            v = R_[i]; d = mpl.mlab.GaussianKDE(v + g.normal(0, .15, 84)) if v.std() > .3 else None; y = np.linspace(max(v.min() - 3, 0), min(v.max() + 3, 100), 160)
            if d is not None: q = d(y); q = q / q.max() * .4; a.fill_betweenx(y, i, i + q, color=c, alpha=.28, lw=0); a.plot(i + q, y, color=c, lw=.7)
            a.plot(i - .08 - .28 * g.random(84), v, 'o', ms=1.4, mew=0, color=c, alpha=.75); a.plot([i - .36, i + .36], [np.median(v)] * 2, color=INK, lw=1.1, zorder=5)
        a.set_xlim(-.5, 5.55); a.set_ylim(0, 103); a.set_yticks([0, 50, 100], ['0', '50', '100'] if k == 0 else []); a.set_xticks([])
        if k == 0: a.set_ylabel('Accuracy (%)', labelpad=.6)
        tag(fig, .03 if k == 0 else x0 + k * (w + gp) - .06, .01, 'abcd'[k], f'{TN[t]}, {p}% errors')
    y2, h2 = 1.57, .92; F = ('bch', 'cosq', 'strong', 'vote', 'two_f', 'two', 'twoi'); a = ax_in(fig, .42, y2, 1.75, h2); grid(a); mv = D['f7_mv']
    for k in F: a.plot(mv, D[f'f7_off/{SRC.get(k, k)}'], **dict(sty(k), marker='', ms=0))
    a.axvline(0, color=GREY, lw=.7, ls=(0, (2, 2))); a.set_xlim(mv[0], mv[-1]); a.set_ylim(0, 100); a.set_yticks([0, 50, 100]); a.set_xlabel('Voltage deviation (mV)'); a.set_ylabel('Accuracy (%)', labelpad=.6)
    b = ax_in(fig, 2.67, y2, 1.55, h2); grid(b)
    for k in F: b.plot(D['f7_sig'], D[f'f7_low/{SRC.get(k, k)}'], **dict(sty(k), marker='', ms=0))
    b.set_xlim(0, D['f7_sig'][-1]); b.set_ylim(0, 103); b.set_yticks([0, 50, 100]); b.set_xlabel('Spread of the voltage (mV)'); b.set_ylabel('Accuracy (%)', labelpad=.6)
    c = ax_in(fig, 4.77, y2, 2.36, h2); grid(c); X = 0
    for t in ('har', 'motor'):
        for j, pat in enumerate(('columns', 'rows')):
            for z, k in enumerate(('two', 'twoi')): u, v = (D[f'f7_fault/{t}/{k} {m}'][j].mean() for m in ('fixed', 'adaptive')); xx = X - .22 + .24 * z; col = FMT[k][1]; c.vlines(xx, u, v, color=col, lw=3.4, alpha=.28); c.plot(xx, u, FMT[k][2], ms=4 if z == 0 else 3.6, mfc='white', mec=col, mew=.95, zorder=4); c.plot(xx, v, FMT[k][2], ms=4.6 if z == 0 else 4, color=col, mec='white', mew=.4, zorder=5)
            for q, m, col in ((D[f'f7_fault/{t}/bch'][j].mean(), '^', PLUM), (D[f'f7_fault/{t}/cosq'][j].mean(), 'v', NAVY), (D[f'f7_fault/{t}/vote'][j].mean(), 'D', FMT['vote'][1]), (D[f'f7_fault/{t}/strong'][j].mean(), 's', FMT['strong'][1])): c.plot(X + .3, q, m, ms=3.6, color=col, mec='white', mew=.3, zorder=4)
            X += 1.15
    c.set_xticks([1.15 * i + .08 for i in range(4)], ['columns', 'rows'] * 2); c.tick_params(axis='x', length=0); c.set_ylim(25, 103); c.set_yticks([40, 60, 80, 100]); c.set_ylabel('Accuracy (%)', labelpad=.6); c.set_xlim(-.5, 4.05); c.text(.66, 27, 'Activity', ha='center', va='bottom', color=tx(GREY)); c.text(2.96, 27, 'Motor', ha='center', va='bottom', color=tx(GREY)); c.axvline(1.78, color=MIST, lw=.8)
    for x, l, t in ((.03, 'e', 'Deviation from the set voltage'), (2.28, 'f', 'Device at the 5th percentile'), (4.33, 'g', 'Failed columns and rows')): tag(fig, x, 1.41, l, t)
    fig.legend(handles=[dict_h(k) for k in F[:-1] + ('twoi_f', 'twoi')], loc='upper center', bbox_to_anchor=(.5, 1 - 1.065 / H), ncol=4, columnspacing=2., handlelength=1.7, handletextpad=.4, borderpad=.1, labelspacing=.2); return finish(fig)


def dict_h(k): return Line2D([], [], label=FMT[k][0].replace('two-byte ', '').replace(' weights', ''), **dict(sty(k)))


def fig8():
    """Parts, settings, cost, and protected memory."""
    H = 2.6; fig = new(H); V = ['true rates known', 'full method', 'no scale correction', 'one class', 'fixed, own training', 'fixed, scaled', 'fixed reading', 'no fine-tuning']; ya, ha, yb, hb = .165, .97, 1.62, .66
    for i, t in enumerate(('har', 'motor')):
        a = ax_in(fig, 1.22 + i * 1.23, ya, 1.05, ha); Q = D[f'f8_parts/{t}']
        for j in range(8): v = Q[j]; fc, ec = (('#D79A8F', BRICK) if j == 1 else ('#F3DDB0', OCHRE) if j == 0 else (PALE, '#8C9BA8')); a.barh(j, v.mean(), .76, fc=fc, ec=ec, lw=.5); a.plot(v, np.full(len(v), j), 'o', ms=2., mfc='white', mec=INK, mew=.55, zorder=4); a.text(3, j - .02, f'{v.mean():.1f}', va='center')
        a.set_ylim(7.55, -.55); a.set_xlim(0, 100); a.set_xticks([0, 50, 100], ['0', '50', '100' if i else '']); a.set_yticks(range(8), V if i == 0 else []); a.tick_params(axis='y', length=0); tag(fig, (.03, 2.29)[i], .01, 'ab'[i], TN[t])
    fig.text((1.22 + 1.14) / W, 1 - (ya + ha + DX) / H, 'Accuracy (%)', ha='center', va='top', size=BASE)
    for i, (k, n, xl, tk) in enumerate((('K', 'Classes', 'Damage classes', ['1', '2', '3', '4', '5', '6']), ('block', 'Region', 'Region (bytes)', ['128', '', '512', '', '2048', '']))):
        x = .42 + i * 1.7; a = ax_in(fig, x, yb, 1.4, hb); v = D[f'f8_sweep/{k}']; grid(a)
        for z, (c, m) in enumerate(((OCHRE, 'o'), (NAVY, 's'))): y = v[:, :, z]; a.fill_between(range(6), y.min(0), y.max(0), color=c, alpha=.16, lw=0); a.plot(range(6), y.mean(0), '-' + m, color=c, ms=2.8, lw=1.2, mfc='white', mew=.85)
        a.axvline({'K': 3, 'block': 2}[k], color=BRICK, lw=5, alpha=.15, zorder=0); a.set_ylim(28, 97); a.set_yticks([40, 60, 80], ['40', '60', '80'] if i == 0 else []); a.set_xticks(range(6), tk); a.set_xlabel(xl); a.set_xlim(-.35, 5.35)
        if i == 0: a.set_ylabel('Accuracy (%)', labelpad=.6)
        if i == 0: a.text(5.2, 30, 'block memory', color=tx(OCHRE), ha='right'); a.text(5.2, 43, 'chip memory', color=NAVY, ha='right')
        tag(fig, .03 if i == 0 else x - .12, yb - .165, 'cd'[i], n)
    a = ax_in(fig, 4.27, ya, 2.84, ha); C = {}; NK = {'rquant': 'randbet', 'two adaptive': 'two', 'twoi adaptive': 'twoi'}
    for k, c in zip(D['cost_keys'], D['cost']): C[NK.get(str(k), str(k))] = (c, np.nanmean([np.nanmean(A(str(k), t)) for t in TASK]))
    lo, hi = min(c[1] for c in C.values()) - 5, max(c[1] for c in C.values()) + 5; near = sorted([k for k in C if C[k][0] < 100], key=lambda k: -C[k][1]); ty = np.linspace(hi - .05 * (hi - lo), lo + .07 * (hi - lo), len(near))
    for k, (x, y) in C.items():
        n, c, m, o = FMT[k]; n = n.replace('two-byte ', ''); p = k == 'two'; a.plot(x, y, m, ms=5.6 if p else 4.6, mfc='white' if o else c, mec=c if o else 'white', mew=.9 if o else .4, zorder=5 if p else 4)
        if x < 100: a.annotate(n, (x, y), (30, ty[near.index(k)]), size=SMALL, color=tx(c), va='center', arrowprops=dict(arrowstyle='-', lw=.55, color=c, shrinkA=2, shrinkB=3, relpos=(0, .5)))
        else: a.annotate(n, (x, y), (18 if k == 'strong' else -4 if k == 'ldpc' else 0, 9 if k == 'bch' else -9), textcoords='offset points', size=SMALL, color=tx(c), ha='right' if k == 'strong' else 'center', va='center')
    a.set_xscale('log'); a.set_xlim(2.8, 9000); a.set_ylim(lo, hi); a.set_xlabel('Instructions per weight'); a.set_ylabel('Mean accuracy (%)', labelpad=.6); a.set_xticks([10, 100, 1000], ['10', '100', '1000']); a.minorticks_off(); tag(fig, 3.78, .01, 'e', 'Reading cost against accuracy')
    a = ax_in(fig, 4.27, yb, 2.84, hb); grid(a); Q = D['f8_real']; NM_ = ['Motor', 'Speech', 'Activity', 'Image', 'ResNet']
    for i in range(5): f, d, w = Q[i]; a.vlines(i - .1, min(f, d), max(f, d), color=NAVY, lw=3.6, alpha=.22); a.plot(i - .1, f, 's', ms=4, mfc='white', mec=NAVY, mew=.95, zorder=4); a.plot(i - .1, d, 's', ms=4.2, color=NAVY, mec='white', mew=.4, zorder=5); a.plot(i + .2, w, 'o', ms=4.6, color=BRICK, mec='white', mew=.4, zorder=5)
    a.set_xticks(range(5), NM_); a.tick_params(axis='x', length=0, labelsize=SMALL - .8); a.set_xlim(-2.75, 4.5); a.set_ylim(33, 105); a.set_yticks([40, 60, 80, 100]); a.set_ylabel('Accuracy (%)', labelpad=.6)
    a.legend(handles=[Line2D([], [], marker='s', ls='', ms=4, mfc='white', mec=NAVY, mew=.95, label='reliable bits, fixed'), Line2D([], [], marker='s', ls='', ms=4.2, color=NAVY, mec='white', mew=.4, label='reliable bits, adaptive'), Line2D([], [], marker='o', ls='', ms=4.6, color=BRICK, mec='white', mew=.4, label='two-byte, adaptive')], loc='center left', bbox_to_anchor=(-.01, .5), handlelength=.8, handletextpad=.3, labelspacing=.12, borderpad=.1); tag(fig, 3.78, yb - .165, 'f', 'Real-valued weights, 4 kB of protected memory'); return finish(fig)


NAMES = {1: 'fig1_damage', 2: 'fig2_method', 3: 'fig3_code', 4: 'fig4_accuracy', 5: 'fig5_matrix', 6: 'fig6_blind', 7: 'fig7_scale', 8: 'fig8_parts'}
DRAW = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8}
if __name__ == '__main__':
    for i in [int(a) for a in sys.argv[1:]] or range(1, 9):
        fig = DRAW[i](); w, h = fig.get_size_inches(); assert h <= w * 9 / 21; fig.savefig(os.path.join(OUT, NAMES[i] + '.pdf')); plt.close(fig); print(f'{NAMES[i]}.pdf  {w * 25.4:.1f} x {h * 25.4:.1f} mm')
