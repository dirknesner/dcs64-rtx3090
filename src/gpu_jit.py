"""Verschmolzene Arbeitsgaenge mit eigens erzeugtem Kerncode je Gruppe (Labor, 04.12.2026).

Wie gpu_fusion.py (Nebenklassen eines kleinen Raums V, ein Laden und ein Schreiben je Gruppe), aber ohne Deuter im Kern:
fuer jede Gruppe wird CUDA-Quelltext geschrieben, in dem alle Masken feste Zahlen sind und die 2^d Eintraege einer
Nebenklasse in Registern liegen (a0, a1, ...). Die Messung mit dem Deuter (Felder je Faden) lag bei 120-220 ps je Eintrag,
weil die Felder aller Faeden zusammen nicht in den Zwischenspeicher der Karte passen.
Die Struktur haengt nur von Ordnung und Schnitten ab; die Gewichte (pf) kommen je Scheibe als Feld.
"""
import numpy as np, cupy as cp
from gpu_lab import BLOCK, _grid
from gpu_fusion import _erzeuger, _lebend_nach, gruppen, _struktur, _gewichte, _par, _xor

KOPF_C64 = r'''
#include <cuComplex.h>
typedef unsigned long long u64;
typedef cuFloatComplex cf;
typedef cuFloatComplex TT;
__device__ __forceinline__ cf ld(const TT* T, u64 i) { return T[i]; }
__device__ __forceinline__ void st(TT* T, u64 i, cf a) { T[i] = a; }
'''
KOPF_HALB = r'''
#include <cuComplex.h>
#include <cuda_fp16.h>
typedef unsigned long long u64;
typedef cuFloatComplex cf;
typedef __half2 TT;
__device__ __forceinline__ cf ld(const TT* T, u64 i) { float2 f = __half22float2(T[i]); return make_cuFloatComplex(f.x, f.y); }
__device__ __forceinline__ void st(TT* T, u64 i, cf a) { T[i] = __floats2half2_rn(a.x, a.y); }
__device__ __forceinline__ cf hu(TT h) { float2 f = __half22float2(h); return make_cuFloatComplex(f.x, f.y); }
__device__ __forceinline__ TT hp(cf a) { return __floats2half2_rn(a.x, a.y); }
'''
KOPF_ACHT = r'''
#include <cuComplex.h>
typedef unsigned long long u64;
typedef cuFloatComplex cf;
struct TT { signed char x, y; };
__device__ __forceinline__ cf ld(const TT* T, u64 i) { TT t = T[i]; return make_cuFloatComplex((float)t.x, (float)t.y); }
__device__ __forceinline__ void st(TT* T, u64 i, cf a) { TT t; t.x = (signed char)fminf(fmaxf(rintf(a.x), -127.f), 127.f);
    t.y = (signed char)fminf(fmaxf(rintf(a.y), -127.f), 127.f); T[i] = t; }
'''
KOPF = r'''
#define PAR(x) ((int)(__popcll(x) & 1))
__device__ __forceinline__ cf cm(cf a, cf b) { return cuCmulf(a, b); }
__device__ __forceinline__ cf ca(cf a, cf b) { return make_cuFloatComplex(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ cf cs(cf a, cf b) { return make_cuFloatComplex(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ cf ng(cf a) { return make_cuFloatComplex(-a.x, -a.y); }
__device__ __forceinline__ cf sk(float s, cf a) { return make_cuFloatComplex(s * a.x, s * a.y); }
__device__ __forceinline__ float bt(float m, cf a) { return fmaxf(m, fmaxf(fabsf(a.x), fabsf(a.y))); }
extern "C" __global__ void k_lesen(const TT* T, const u64* adr, cf* aus, u64 n, cf f) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) aus[i] = ca(aus[i], cm(f, ld(T, adr[i])));
}
'''
ZIEL = 32.0     # halbe Genauigkeit: groesster Betrag je Gruppe wird auf etwa diesen Wert skaliert (Grenze 65504)
ZIEL8 = 96.0    # 8 Bit je Zahl: groesster Betrag auf etwa 96 (Grenze 127, Rest ist Luft fuer andere Scheiben und Proben)


def _c(x): return f'0x{x:x}ull'


def _dazu_p(basis, piv, g, bev):
    """Stufenform mit freier Pivotwahl: bevorzugte Bits (neu oder sterbend) werden Pivot, sonst das hoechste Bit."""
    for b, p in zip(basis, piv):
        if g >> p & 1: g ^= b
    if not g: return basis, piv
    kand = g & bev; p = (kand if kand else g).bit_length() - 1
    return [b ^ g if b >> p & 1 else b for b in basis] + [g], piv + [p]


def _packen(L):
    """Kerncode so umschreiben, dass die Eintraege in halber Genauigkeit gepackt in den Registern liegen (h0, h1, ...: je ein
    32-Bit-Register statt zwei). Damit passen 128 statt 64 Eintraege in einen Faden; jeder Gang packt aus, rechnet in einfacher
    Genauigkeit und packt wieder ein. Laden und Schreiben kommen ohne Umwandlung aus."""
    import re
    aus = []
    for z in L:
        if z.startswith('const u64 rep') or z.startswith('//'): aus.append(z); continue
        m = re.match(r'^cf a(\d+) = ld\(T, (.*)\);$', z)
        if m: aus.append(f'TT h{m.group(1)} = T[{m.group(2)}];'); continue
        m = re.match(r'^cf a(\d+) = make_cuFloatComplex\(0\.f, 0\.f\);$', z)
        if m: aus.append(f'TT h{m.group(1)} = __floats2half2_rn(0.f, 0.f);'); continue
        if z.startswith('if (kal)') or z.startswith('else {'):
            z = re.sub(r'st\(T, ([^,]+), a(\d+)\);', r'T[\1] = h\2;', z); aus.append(re.sub(r'bt\(mxl, a(\d+)\)', r'bt(mxl, hu(h\1))', z)); continue
        neu = []
        for t in z.split(';'):
            t2 = re.sub(r'\ba(\d+) = ', r'h\1 = ', t); t2 = re.sub(r'\ba(\d+)\b', r'hu(h\1)', t2)
            m = re.match(r'^(\s*(?:\{ )?)((?:h\d+ = )+)(.*)$', t2)
            if m:
                k = re.match(r'^hu\((h\d+)\)$', m.group(3)); t2 = m.group(1) + m.group(2) + (k.group(1) if k else f'hp({m.group(3)})')
            neu.append(t2)
        aus.append(';'.join(neu))
    return aus


def quelltext(name, ops, ein, packen=None):
    """CUDA-Quelltext einer Gruppe. Rueckgabe (text, n_faeden, lebend_danach, d).
    packen: ab dieser Dimension liegen die Eintraege gepackt in halber Genauigkeit in den Registern (nur Speicherart halb)."""
    lebend = ein; alle = ein
    for op in ops: lebend = _lebend_nach(op, lebend); alle |= lebend
    aus = lebend; bev = (alle & ~ein) | (alle & ~aus)
    for op in ops:
        if op[0] == 'NEUMISCH': bev |= 1 << op[5]
        if op[0] == 'MISCH': bev |= 1 << op[2]
    basis, piv = [], []
    for op in ops:
        for g in _erzeuger(op): basis, piv = _dazu_p(basis, piv, g, bev)
    d = len(basis); D = 1 << d; pivm = sum(1 << p for p in piv); maske = alle & ~pivm
    loc = lambda X: sum(((X >> p) & 1) << i for i, p in enumerate(piv))
    fm = lambda M: sum(_par(b & M) << i for i, b in enumerate(basis))
    off = [_xor(basis, j) for j in range(D)]
    for X in [g for op in ops for g in _erzeuger(op)]: assert X == _xor(basis, loc(X))
    neu = alle & ~ein; assert neu & ~pivm == 0, 'neues Bit ist kein Pivot'
    L = []
    # Vertreter der Nebenklasse: Bits von i laufweise auf die Maske
    teile = []; m = maske; cum = 0
    while m:
        low = m & -m; t = m + low; lauf = m & ~t; pos = low.bit_length() - 1
        teile.append(f'(((i >> {cum}) << {pos}) & {_c(lauf)})'); cum += bin(lauf).count('1'); m &= t
    L.append('const u64 rep = ' + (' | '.join(teile) if teile else '0ull') + ';')
    for j in range(D):
        L.append(f'cf a{j} = ' + (f'ld(T, rep ^ {_c(off[j])});' if not off[j] & neu else 'make_cuFloatComplex(0.f, 0.f);'))
    def laufzeit(R, tag):            # Paritaet des Vertreters zu R: fest 0 oder Laufzeitgroesse
        if R & maske == 0: return None
        L.append(f'const int {tag} = PAR(rep & {_c(R & maske)});'); return tag
    def vz(sgn, st, X):              # Vorzeichen (fest oder Laufzeit) mal Ausdruck X
        if sgn is None: return f'ng({X})' if st else X
        return f'sk({"-" if st else ""}{sgn}, {X})'
    for o, op in enumerate(ops):
        t = op[0]; L.append(f'// {o}: {t}')
        if t == 'DUP':
            p = op[1]; x1 = loc(1 << p); sm = fm(1 << p); assert (1 << p) & maske == 0
            for j in range(D):
                if not _par(j & sm): L.append(f'a{j ^ x1} = a{j};')
            continue
        if t == 'MISCH':
            x1 = loc(op[1])
            for j in range(D):
                if j < j ^ x1: L.append(f'a{j} = a{j ^ x1} = ca(a{j}, a{j ^ x1});')
            continue
        if t == 'NEU': _, q, l, _, p = op
        elif t == 'DIAG': _, l, _, p = op
        elif t == 'PAAR': _, G, l, _, p = op
        else: _, l, _, p, K, k = op
        lm = fm(l); pm = fm(1 << p) if p >= 0 else 0
        l0 = laufzeit(l, f'l{o}'); p0 = laufzeit(1 << p, f'p{o}') if p >= 0 else None
        sg = None
        if l0: sg = f'sg{o}'; L.append(f'const float {sg} = {l0} ? -1.f : 1.f;')
        def F(xs, w):                # Gewicht phi[x][w] mit x = p0 ^ xs
            if p0 is None: return f'pf[{4 * o + 2 * xs + w}]'
            return f'({p0} ? pf[{4 * o + 2 * (1 - xs) + w}] : pf[{4 * o + 2 * xs + w}])'
        fn = {}
        def FF(xs, w):               # als benannte Groesse, einmal je Gruppe geladen
            if (xs, w) not in fn:
                fn[(xs, w)] = f'f{o}_{xs}{w}'; L.append(f'const cf f{o}_{xs}{w} = {F(xs, w)};')
            return fn[(xs, w)]
        xs_ = lambda j: _par(j & pm); st_ = lambda j: _par(j & lm)
        if t == 'NEU':
            x1 = loc(1 << q); sm = fm(1 << q); assert (1 << q) & maske == 0
            for j in range(D):
                if not _par(j & sm):
                    f0, f1 = FF(xs_(j), 0), FF(xs_(j), 1)
                    L.append(f'a{j ^ x1} = {vz(sg, st_(j), f"cm({f1}, a{j})")}; a{j} = cm({f0}, a{j});')
        elif t == 'DIAG':
            gn = {}
            for j in range(D):
                key = (xs_(j), st_(j))
                if key not in gn:
                    f0, f1 = FF(key[0], 0), FF(key[0], 1); gn[key] = f'g{o}_{key[0]}{key[1]}'
                    L.append(f'const cf {gn[key]} = ca({f0}, {vz(sg, key[1], f1)});')
                L.append(f'a{j} = cm({gn[key]}, a{j});')
        elif t == 'PAAR':
            x1 = loc(G); assert x1; top = 1 << (x1.bit_length() - 1)
            for j in range(D):
                if j & top: continue
                jd = j ^ x1; assert xs_(j) == xs_(jd); f0, f1 = FF(xs_(j), 0), FF(xs_(j), 1)
                L.append(f'{{ const cf u = a{j}, w = a{jd}; a{j} = ca(cm({f0}, u), {vz(sg, st_(jd), f"cm({f1}, w)")}); '
                         f'a{jd} = ca(cm({f0}, w), {vz(sg, st_(j), f"cm({f1}, u)")}); }}')
        else:                        # NEUMISCH
            x1 = loc(K); x2 = loc(1 << k); sm = fm(1 << k); s0 = laufzeit(1 << k, f's{o}')
            assert _par(x1 & sm) and _par(x2 & sm)
            def setze(ziel0, wert0, ziel1, wert1):   # s0 = 0: ziel0 <- wert0; s0 = 1: vertauscht
                if s0 is None: L.append(f'a{ziel0} = {wert0}; a{ziel1} = {wert1};')
                else: L.append(f'a{ziel0} = {s0} ? {wert1} : {wert0}; a{ziel1} = {s0} ? {wert0} : {wert1};')
            for j in range(D):
                if _par(j & sm): continue
                f0, f1 = FF(xs_(j), 0), FF(xs_(j), 1)
                if x1 == x2:
                    e0, e1 = j, j ^ x1; assert xs_(e0) == xs_(e1)
                    L.append(f'{{ const cf u = ca(a{e0}, a{e1}), up = ca({vz(sg, st_(e0), f"a{e0}")}, {vz(sg, st_(e1), f"a{e1}")});')
                    L.append(f'const cf r0 = cm({f0}, u), r1 = cm({f1}, up);'); setze(e0, 'r0', e1, 'r1'); L.append('}')
                else:
                    e0, e1, e2, e3 = j, j ^ x2, j ^ x1 ^ x2, j ^ x1
                    if e0 > e2: continue
                    assert xs_(e0) == xs_(e1) == xs_(e2) == xs_(e3)
                    L.append(f'{{ const cf u = ca(a{e0}, a{e3}), up = ca({vz(sg, st_(e0), f"a{e0}")}, {vz(sg, st_(e3), f"a{e3}")}), '
                             f'v = ca(a{e1}, a{e2}), vp = ca({vz(sg, st_(e1), f"a{e1}")}, {vz(sg, st_(e2), f"a{e2}")});')
                    L.append(f'const cf r0 = cm({f0}, u), r1 = cm({f1}, up), r2 = cm({f0}, v), r3 = cm({f1}, vp);')
                    setze(e0, 'r0', e3, 'r3'); setze(e1, 'r1', e2, 'r2'); L.append('}')
    # Zurueckschreiben, tote Eintraege auslassen
    tot = []
    for k in range(alle.bit_length()):
        if (alle & ~aus) >> k & 1: tot.append((laufzeit(1 << k, f'z{k}'), fm(1 << k)))
    L.append('// schreiben (oder beim Ausmessen nur den groessten Betrag merken)')
    S = []
    for j in range(D):
        bed = []; weg = False
        for z, m in tot:
            st = _par(j & m)
            if z is None: weg |= bool(st)
            else: bed.append(f'!{z}' if st == 0 else z)     # Eintrag lebt, wenn z ^ st == 0
        if weg: continue
        S.append(((f'if ({" && ".join(bed)}) ' if bed else ''), f'st(T, rep ^ {_c(off[j])}, a{j});', f'mxl = bt(mxl, a{j});'))
    L.append('if (kal) { ' + ' '.join(b + m for b, _, m in S) + ' }')
    L.append('else { ' + ' '.join(b + w for b, w, _ in S) + ' }')
    if packen is not None and d >= packen: L = _packen(L)
    text = (f'extern "C" __global__ void {name}(TT* T, const cf* pf, u64 n, int* mx, int kal) {{\n  float mxl = 0.f;\n'
            f'  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {{\n    '
            + '\n    '.join(L) + '\n  }\n  if (kal) atomicMax(mx, __float_as_int(mxl));\n}\n')
    return text, 1 << bin(maske).count('1'), aus, d


PHI_GANG = ('NEU', 'DIAG', 'PAAR', 'NEUMISCH')


def _gewichte_np(ops, typ=np.complex64):
    f = np.zeros((len(ops), 4), typ)
    for i, op in enumerate(ops):
        for x in op:
            if isinstance(x, np.ndarray): f[i] = np.resize(x, (2, 2)).ravel()
    return f


def _nach_doppelt(text):
    """Quelltext der einfachen Genauigkeit auf doppelte umschreiben (fuer Pruefbloecke)."""
    import re
    t = text.replace('cuFloatComplex', 'cuDoubleComplex').replace('cuCmulf', 'cuCmul').replace('fmaxf', 'fmax').replace('fabsf', 'fabs')
    t = t.replace('__float_as_int(mxl)', '__float_as_int((float)mxl)')
    t = re.sub(r'\bfloat\b(?!\))', 'double', t)
    return re.sub(r'(\d)\.f\b', r'\1.0', t)


class RechnerJ:
    """Erzeugter Kerncode je Gruppe. Struktur einmal je Ordnung, Gewichte je Lauf.
    halb=True: Tabelle in halber Genauigkeit (4 Byte je Eintrag), gerechnet wird in einfacher. Jede Gruppe bekommt einen
    festen Skalenfaktor 2^k (im ersten Lauf ausgemessen), damit die Betraege im Bereich der halben Genauigkeit bleiben."""
    def __init__(s, W, dmax=6, r=0.05, rng=None, maxops=32, halb=False, acht=False, doppel=False):
        s.W, s.acht = W, acht; s.halb = halb or acht        # halb = 'skalierter Speicher' (halbe Genauigkeit oder 8 Bit)
        s.doppel = doppel; s.typ = np.complex128 if doppel else np.complex64; assert not (doppel and s.halb)
        s.T = cp.zeros((1 << W, 2), cp.int8) if acht else cp.zeros((1 << W, 2), cp.float16) if halb else cp.zeros(1 << W, s.typ)
        s.dmax, s.r, s.rng, s.maxops = dmax, r, rng, maxops; s.key = None; s.gr = None; s.quelle = None; s.gift = False
        s.packen = 7         # Gruppen ab Dimension 7 rechnen mit gepackten Registern (nur bei halber Genauigkeit sinnvoll)
        if dmax > 6: assert halb and not acht, 'Dimension 7 nur mit halber Genauigkeit'
        s.kexp = None; s.mx = cp.zeros(1, cp.int32); s.maxe = None

    def uebersetzen(s, ops):
        teile = gruppen(ops, s.dmax, s.r, maxops=s.maxops, rng=s.rng); lebend = 0
        texte = [(KOPF_ACHT if s.acht else KOPF_HALB if s.halb else KOPF_C64) + KOPF]; gr = []
        for nr, (a, e) in enumerate(teile):
            text, n, lebend, d = quelltext(f'g{nr}', ops[a:e], lebend, s.packen if (s.halb and not s.acht) else None); texte.append(text)
            erster = next((i for i in range(a, e) if ops[i][0] in PHI_GANG), None)
            gr.append((f'g{nr}', a, n, d, e - a, erster))
        s.quelle = '\n'.join(texte)
        if s.doppel: s.quelle = _nach_doppelt(s.quelle)
        m = cp.RawModule(code=s.quelle, options=('-std=c++14',))
        s.gr = [(m.get_function(name), a, n, d, k, erster) for name, a, n, d, k, erster in gr]; s.lebend = lebend
        s.k_lesen = m.get_function('k_lesen'); s.kexp = None

    def _start(s):
        T = s.T
        if s.gift: T.fill(77 if s.acht else cp.nan)   # Pruefung: tote Eintraege werden nie gelesen, also kein Nullen noetig
        if s.halb: T[0, 0] = 1.0; T[0, 1] = 0.0
        else: T[0] = 1.0

    def lauf(s, ops):
        key = _struktur(ops)
        if key != s.key: s.uebersetzen(ops); s.key = key
        f = _gewichte_np(ops, s.typ); s._start(); T = s.T; u = np.uint64
        if s.halb and s.kexp is None:      # ausmessen: je Gruppe erst ohne Schreiben den groessten Betrag, dann skaliert rechnen
            s.kexp = []; s.maxe = []
            for k, a, n, d, _, erster in s.gr:
                pf = cp.asarray(f.ravel()); s.mx[0] = 0
                k((_grid(n),), (BLOCK,), (T, pf[4 * a:], u(n), s.mx, np.int32(1)))
                m = float(cp.asnumpy(s.mx).view(np.float32)[0]); e = 0.0
                if erster is not None and m > 0 and np.isfinite(m):
                    e = float(np.log2(ZIEL8 / m)) if s.acht else float(np.round(np.log2(ZIEL / m)))
                s.kexp.append(e); s.maxe.append(m * 2.0 ** e)
                if e: f[erster] *= np.float32(2.0 ** e)
                pf = cp.asarray(f.ravel()); k((_grid(n),), (BLOCK,), (T, pf[4 * a:], u(n), s.mx, np.int32(0)))
            return s.lebend
        if s.halb:
            for (_, _, _, _, _, erster), e in zip(s.gr, s.kexp):
                if e: f[erster] *= np.float32(2.0 ** e)
        pf = cp.asarray(f.ravel())
        for k, a, n, d, _, _ in s.gr: k((_grid(n),), (BLOCK,), (T, pf[4 * a:], u(n), s.mx, np.int32(0)))
        return s.lebend

    def lauf_pf(s, pf):
        """Schneller Weg: Struktur ist uebersetzt (und bei halb ausgemessen), pf = fertige Gewichte auf der Karte
        (Gaenge x 4, Skalenfaktoren schon eingerechnet)."""
        s._start(); T = s.T; u = np.uint64
        for k, a, n, d, _, _ in s.gr: k((_grid(n),), (BLOCK,), (T, pf[4 * a:], u(n), s.mx, np.int32(0)))

    def skalen(s, nops):
        """Faktor je Gang (2^k am ersten Gewichts-Gang jeder Gruppe, sonst 1) fuer lauf_pf."""
        f = np.ones(nops, np.float32)
        if s.halb:
            for (_, _, _, _, _, erster), e in zip(s.gr, s.kexp):
                if e: f[erster] = 2.0 ** e
        return f

    def lesen(s, offen, aus, faktor):
        """Werte an allen Belegungen der offenen Bits auf 'aus' (cupy complex64) aufaddieren."""
        m = len(offen); n = 1 << m; key = tuple(offen)
        if getattr(s, 'adr_key', None) != key:
            x = np.arange(1 << m, dtype=np.uint64); adr = np.zeros(1 << m, np.uint64)
            for i, b in enumerate(offen): adr |= ((x >> np.uint64(i)) & np.uint64(1)) << np.uint64(b)
            s.adr = cp.asarray(adr); s.adr_key = key
        K = sum(s.kexp) if s.kexp else 0
        s.k_lesen((_grid(n),), (BLOCK,), (s.T, s.adr, aus, np.uint64(n), s.typ(faktor * 2.0 ** -K)))


if __name__ == '__main__':
    # Pruefung gegen den dichten Zustand auf kleinen Schaltungen, mit Zerlegung; zufaellige und berechnete Gruppen
    from dcs_lab import zufall_ring, dicht, vergroessern, nach_graph, gewichte
    from plan_lab import planen
    rng = np.random.default_rng(13); falsch = 0; gepackt = 0
    ZIEL8 = 40.0    # kleine Schaltungen haben flache Tabellen, deren Betrag von Scheibe zu Scheibe um Faktor 2 schwankt: mehr Luft
    for fall in range(96):
        n = int(rng.integers(4, 15)); ops0 = zufall_ring(n, int(rng.integers(2, 10)), int(rng.integers(0, 12)), rng)
        ref = dicht(n, ops0); Tb, nt = vergroessern(n, ops0); N = n + nt; adj, J, D, P = nach_graph(Tb)
        x_fest = {q: int(rng.integers(2)) for q in range(n) if rng.random() < 0.3}
        phi = [p / np.sqrt(2.0) for p in gewichte(N, n, J, D, P, x_fest)]; ordnung = [int(v) for v in rng.permutation(N)]
        sk = [int(c) for c in rng.choice(range(n, N), min(3, nt), replace=False)] if nt else []
        offene_q = [v for v in ordnung if v < n and v not in x_fest]
        aus = cp.zeros(1 << len(offene_q), cp.complex128 if fall % 4 == 1 else cp.complex64); R = None; dmax = int(rng.integers(2, 6)); halb = fall % 4 >= 2; acht = fall % 8 >= 6; doppel = fall % 4 == 1
        if halb and not acht: dmax = int(rng.integers(3, 8))
        for zs in range(1 << len(sk)):
            plan, W, offen, faktor = planen(adj, ordnung, phi, {c: (zs >> i) & 1 for i, c in enumerate(sk)}, fusion=fall % 3 != 0)
            if R is None or R.W < W:
                R = RechnerJ(W, dmax=dmax, rng=rng if fall % 2 else None, halb=halb, acht=acht, doppel=doppel)
                if halb and not acht and fall % 8 == 3: R.packen = 2    # auch kleine Gruppen gepackt pruefen
            R.gift = True; R.lauf(plan); R.lesen(offen, aus, faktor)
        ist = cp.asnumpy(aus).astype(complex)
        r = []
        for x in range(1 << len(offene_q)):
            idx = [0] * n
            for q, b in x_fest.items(): idx[q] = b
            for i, q in enumerate(offene_q): idx[q] = (x >> i) & 1
            r.append(ref[tuple(idx)])
        r = np.array(r); k = np.argmax(abs(r))
        tol = 0.25 if acht else 2e-2 if halb else 1e-12 if doppel else 1e-5
        if np.max(abs(r)) < 1e-12: fehler = np.max(abs(ist)); ok = fehler < (1e-14 if doppel else 1e-7)      # Vorsilbe mit Wahrscheinlichkeit null
        else: ph = r[k] / ist[k]; fehler = np.max(abs(ist * ph - r)) / np.max(abs(r)); ok = fehler < tol and abs(abs(ph) - 1) < tol
        falsch += not ok; gepackt += R.quelle.count('hp(') > 2
        print(f'Fall {fall:2d}: n={n:2d} T={nt} offen={len(offene_q)} Schnitte={len(sk)} W={W} dmax={dmax} halb={int(halb)} acht={int(acht)} doppel={int(doppel)} Gruppen={len(R.gr)} '
              f'rel.Fehler={fehler:.1e} {"ok" if ok else "FALSCH"}', flush=True)
    print('falsch:', falsch, '; Faelle mit gepackten Gruppen:', gepackt)
