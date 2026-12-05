"""Verschmolzene Arbeitsgaenge fuer die Rangbreiten-Rechnung auf der Grafikkarte (Labor, 04.12.2026).

Idee: Mehrere aufeinanderfolgende Arbeitsgaenge aus plan_lab.planen koppeln nur Adressen, die sich um Vektoren eines
kleinen Raums V (Dimension d) unterscheiden. Die Tabelle zerfaellt in Nebenklassen von V mit je 2^d Eintraegen. Ein Faden
laedt eine Nebenklasse einmal, fuehrt alle Gaenge der Gruppe im Kleinen aus und schreibt einmal zurueck. Das spart die
Durchgaenge durch den Speicher; gpu_lab.py (ein Durchgang je Arbeitsgang) bleibt als gepruefte Vergleichsfassung.

Lokale Koordinaten: Basis b_0..b_{d-1} von V in reduzierter Stufenform (Pivot = hoechstes Bit), Adresse von j ist
rep ^ XOR(b_i fuer Bit i in j); rep hat alle Pivot-Bits 0. Jede lineare Abfrage (Bit p, Vorzeichen-Paritaet zu l) ist
Paritaet(rep & R) ^ Paritaet(j & m).
"""
import numpy as np, cupy as cp
from gpu_lab import Rechner, BLOCK, _grid

DMAX = 6      # 2^6 = 64 Eintraege je Faden
KERN = r'''
#include <cuComplex.h>
typedef unsigned long long u64;
#define PAR(x) ((int)(__popcll(x) & 1))
__device__ __forceinline__ u64 einsetzen(u64 i, u64 m) {   // Bits von i auf die gesetzten Bits von m, laufweise
    u64 c = 0;
    while (m) { u64 low = m & (~m + 1), t = m + low, lauf = m & ~t; int pos = __ffsll((long long)low) - 1;
        c |= (i << pos) & lauf; i >>= __popcll(lauf); m &= t; }
    return c;
}
__device__ __forceinline__ cuFloatComplex skal(float s, cuFloatComplex a) { return make_cuFloatComplex(s * a.x, s * a.y); }
extern "C" __global__ void k_gruppe(cuFloatComplex* T, u64 maske, const u64* off, int d, u64 lade, const u64* tot, int ntot,
                                    const u64* pi, const cuFloatComplex* pf, int nops, u64 n) {
    const int D = 1 << d;
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u64 rep = einsetzen(i, maske);
        cuFloatComplex A[64], B[64];
        for (int j = 0; j < D; j++) if ((lade >> j) & 1) A[j] = T[rep ^ off[j]];
        for (int o = 0; o < nops; o++) {
            const u64* r = pi + 9 * o; const cuFloatComplex* f = pf + 4 * o;
            const int typ = (int)r[0], x1 = (int)r[1], x2 = (int)r[2];
            const int s0 = PAR(rep & r[3]), l0 = PAR(rep & r[5]), p0 = PAR(rep & r[7]);
            const u64 sm = r[4], lm = r[6], pm = r[8];
            if (typ == 0) {            // DUP
                for (int j = 0; j < D; j++) if (!(s0 ^ PAR(j & sm))) A[j ^ x1] = A[j];
            } else if (typ == 1) {     // NEU
                for (int j = 0; j < D; j++) if (!(s0 ^ PAR(j & sm))) {
                    int x = p0 ^ PAR(j & pm); cuFloatComplex a = A[j]; float sg = (l0 ^ PAR(j & lm)) ? -1.f : 1.f;
                    A[j ^ x1] = skal(sg, cuCmulf(f[2 * x + 1], a)); A[j] = cuCmulf(f[2 * x], a); }
            } else if (typ == 2) {     // DIAG
                for (int j = 0; j < D; j++) {
                    int x = p0 ^ PAR(j & pm); float sg = (l0 ^ PAR(j & lm)) ? -1.f : 1.f;
                    A[j] = cuCmulf(cuCaddf(f[2 * x], skal(sg, f[2 * x + 1])), A[j]); }
            } else if (typ == 3) {     // PAAR (sm = hoechstes Bit von x1)
                for (int j = 0; j < D; j++) if (!(j & sm)) {
                    int jd = j ^ x1, x = p0 ^ PAR(j & pm); cuFloatComplex a = A[j], b = A[jd], f0 = f[2 * x], f1 = f[2 * x + 1];
                    float sc = (l0 ^ PAR(j & lm)) ? -1.f : 1.f, sd = (l0 ^ PAR(jd & lm)) ? -1.f : 1.f;
                    A[j] = cuCaddf(cuCmulf(f0, a), skal(sd, cuCmulf(f1, b)));
                    A[jd] = cuCaddf(cuCmulf(f0, b), skal(sc, cuCmulf(f1, a))); }
            } else if (typ == 4) {     // MISCH
                for (int j = 0; j < D; j++) if (!(s0 ^ PAR(j & sm))) A[j] = cuCaddf(A[j], A[j ^ x1]);
            } else {                   // NEUMISCH: x1 = K, x2 = Bit k
                for (int j = 0; j < D; j++) B[j] = A[j];
                for (int j = 0; j < D; j++) if (!(s0 ^ PAR(j & sm))) {
                    int jK = j ^ x1, x = p0 ^ PAR(j & pm); cuFloatComplex a = B[j], b = B[jK];
                    float sa = (l0 ^ PAR(j & lm)) ? -1.f : 1.f, sb = (l0 ^ PAR(jK & lm)) ? -1.f : 1.f;
                    A[j] = cuCmulf(f[2 * x], cuCaddf(a, b));
                    A[j ^ x2] = cuCmulf(f[2 * x + 1], cuCaddf(skal(sa, a), skal(sb, b))); }
            }
        }
        u64 dead = 0;
        for (int t = 0; t < ntot; t++) { u64 bm = tot[2 * t + 1]; dead |= PAR(rep & tot[2 * t]) ? ~bm : bm; }
        for (int j = 0; j < D; j++) if (!((dead >> j) & 1)) T[rep ^ off[j]] = A[j];
    }
}
'''
_mod = None
def mod():
    global _mod
    if _mod is None: _mod = cp.RawModule(code=KERN, options=('-std=c++14',))
    return _mod


def _par(x): return bin(x).count('1') & 1


def _erzeuger(op):
    t = op[0]
    if t == 'DUP': return [1 << op[1]]
    if t == 'NEU': return [1 << op[1]]
    if t == 'PAAR': return [op[1]]
    if t == 'MISCH': return [op[1]]
    if t == 'NEUMISCH': return [op[4], 1 << op[5]]
    return []


def _dazu(basis, g):
    """g in die reduzierte Stufenform aufnehmen (Pivot = hoechstes Bit, jedes Pivot nur in seinem Vektor)."""
    for b in basis:
        if g >> (b.bit_length() - 1) & 1: g ^= b
    if not g: return basis
    p = g.bit_length() - 1
    return [b ^ g if b >> p & 1 else b for b in basis] + [g]


def _lebend_nach(op, lebend):
    if op[0] in ('DUP', 'NEU'): return lebend | 1 << op[1]
    if op[0] == 'MISCH': return lebend & ~(1 << op[2])
    return lebend


def gruppen(ops, dmax=DMAX, r=0.3, maxops=32, rng=None):
    """Teilt die Arbeitsgaenge in Gruppen. Kosten je Gruppe: Speicher (Laden 2^|L_ein| + Schreiben 2^|L_aus|, je halbe
    Einheit) + r * Rechnen (Gaenge * 2^|L_alle|). Dynamische Programmierung; mit rng zufaellige Grenzen (fuer Pruefungen)."""
    n = len(ops); leb = [0]
    for op in ops: leb.append(_lebend_nach(op, leb[-1]))
    def lauf_ab(j):
        basis = []; alle = leb[j]; gaenge = 0
        for i in range(j, min(n, j + maxops)):
            for g in _erzeuger(ops[i]): basis = _dazu(basis, g)
            if len(basis) > dmax: return
            alle |= leb[i + 1]; gaenge += 2 if ops[i][0] == 'NEUMISCH' else 1
            ein, aus = bin(leb[j]).count('1'), bin(leb[i + 1]).count('1')
            yield i + 1, 0.5 * (2.0 ** ein + 2.0 ** aus) + r * gaenge * 2.0 ** bin(alle).count('1')
    if rng is not None:
        grenzen = [0]
        while grenzen[-1] < n:
            ende = grenzen[-1] + 1
            for i1, _ in lauf_ab(grenzen[-1]):
                ende = i1
                if rng.random() < 0.25: break
            grenzen.append(ende)
        return list(zip(grenzen[:-1], grenzen[1:]))
    best = [0.0] + [np.inf] * n; vor = [0] * (n + 1)
    for j in range(n):
        for i1, k in lauf_ab(j):
            if best[j] + k < best[i1]: best[i1] = best[j] + k; vor[i1] = j
    assert np.isfinite(best[n]), 'Gang passt nicht in eine Gruppe (dmax zu klein)'
    g = []; i = n
    while i > 0: g.append((vor[i], i)); i = vor[i]
    return g[::-1]


def uebersetzen(ops, teile):
    """Feste Struktur aller Gruppen (ohne Gewichte): Listen fuer off, pi, tot und je Gruppe (maske, d, lade, Zeiger)."""
    off_all = []; pi_all = []; tot_all = []; gr = []; lebend = 0
    for a, e in teile:
        basis = []; ein = lebend; alle = lebend
        for op in ops[a:e]:
            for g in _erzeuger(op): basis = _dazu(basis, g)
            lebend = _lebend_nach(op, lebend); alle |= lebend
        d = len(basis); piv = [b.bit_length() - 1 for b in basis]; pivm = sum(1 << p for p in piv)
        assert d <= DMAX
        loc = lambda X: sum(((X >> p) & 1) << i for i, p in enumerate(piv))
        fm = lambda M: sum(_par(b & M) << i for i, b in enumerate(basis))
        for X in [g for op in ops[a:e] for g in _erzeuger(op)]:      # jeder Erzeuger liegt in V
            assert X == _xor(basis, loc(X))
        off = [_xor(basis, j) for j in range(1 << d)]
        neu = alle & ~ein; assert neu & ~pivm == 0, 'neues Bit ist kein Pivot'
        lade = sum(1 << j for j in range(1 << d) if not (off[j] & neu))
        tot = []
        for k in range(alle.bit_length()):
            if (alle & ~lebend) >> k & 1:
                m = fm(1 << k); tot += [1 << k, sum(1 << j for j in range(1 << d) if _par(j & m))]
        for op in ops[a:e]:
            t = op[0]
            if t == 'DUP': rec = [0, loc(1 << op[1]), 0, 1 << op[1], fm(1 << op[1]), 0, 0, 0, 0]
            elif t == 'NEU':
                _, q, l, _, p = op; rec = [1, loc(1 << q), 0, 1 << q, fm(1 << q), l, fm(l)] + _pp(p, fm)
            elif t == 'DIAG':
                _, l, _, p = op; rec = [2, 0, 0, 0, 0, l, fm(l)] + _pp(p, fm)
            elif t == 'PAAR':
                _, G, l, _, p = op; x = loc(G); assert x; rec = [3, x, 0, 0, 1 << (x.bit_length() - 1), l, fm(l)] + _pp(p, fm)
            elif t == 'MISCH':
                _, K, k = op; rec = [4, loc(K), 0, 1 << k, fm(1 << k), 0, 0, 0, 0]
            else:
                _, l, _, p, K, k = op; rec = [5, loc(K), loc(1 << k), 1 << k, fm(1 << k), l, fm(l)] + _pp(p, fm)
            pi_all += rec
        maske = alle & ~pivm
        gr.append((maske, d, lade, len(off_all), len(tot_all), len(tot) // 2, a, e - a, 1 << bin(maske).count('1')))
        off_all += off; tot_all += tot
    u = lambda x: cp.asarray(np.array(x + [0], dtype=np.uint64))
    return dict(gr=gr, off=u(off_all), pi=u(pi_all), tot=u(tot_all), lebend=lebend)


def _xor(basis, j):
    x = 0
    for i, b in enumerate(basis):
        if j >> i & 1: x ^= b
    return x


def _pp(p, fm): return [1 << p, fm(1 << p)] if p >= 0 else [0, 0]


def _struktur(ops):
    return tuple((op[0],) + tuple(x for x in op[1:] if not isinstance(x, np.ndarray)) for op in ops)


def _gewichte(ops):
    f = np.zeros((len(ops), 4), np.complex64)
    for i, op in enumerate(ops):
        for x in op:
            if isinstance(x, np.ndarray): f[i] = np.resize(x, (2, 2)).ravel()
    return cp.asarray(f.ravel())


class RechnerF(Rechner):
    """Wie gpu_lab.Rechner, aber mit verschmolzenen Gruppen. Die Struktur wird einmal uebersetzt und fuer alle Scheiben
    und Proben mit gleicher Ordnung wiederverwendet; je Lauf werden nur die Gewichte neu hochgeladen."""
    def __init__(s, W, dmax=DMAX, r=0.3, rng=None):
        super().__init__(W); s.kg = mod().get_function('k_gruppe'); s.dmax, s.r, s.rng = dmax, r, rng; s.key = None; s.U = None

    def lauf(s, ops):
        key = _struktur(ops)
        if key != s.key:
            s.U = uebersetzen(ops, gruppen(ops, s.dmax, s.r, rng=s.rng)); s.key = key
        U = s.U; pf = _gewichte(ops); T = s.T; T.fill(0); T[0] = 1.0; u = np.uint64
        for maske, d, lade, o_off, o_tot, ntot, a, nops, n in U['gr']:
            s.kg((_grid(n),), (BLOCK,), (T, u(maske), U['off'][o_off:], np.int32(d), u(lade), U['tot'][o_tot:], np.int32(ntot),
                                         U['pi'][9 * a:], pf[4 * a:], np.int32(nops), u(n)))
        return U['lebend']


if __name__ == '__main__':
    # Pruefung gegen den dichten Zustand auf kleinen Schaltungen, mit Zerlegung; zufaellige und berechnete Gruppen
    from dcs_lab import zufall_ring, dicht, vergroessern, nach_graph, gewichte
    from plan_lab import planen
    rng = np.random.default_rng(13); falsch = 0
    for fall in range(60):
        n = int(rng.integers(4, 14)); ops0 = zufall_ring(n, int(rng.integers(2, 10)), int(rng.integers(0, 12)), rng)
        ref = dicht(n, ops0); Tb, nt = vergroessern(n, ops0); N = n + nt; adj, J, D, P = nach_graph(Tb)
        x_fest = {q: int(rng.integers(2)) for q in range(n) if rng.random() < 0.3}
        phi = [p / np.sqrt(2.0) for p in gewichte(N, n, J, D, P, x_fest)]; ordnung = [int(v) for v in rng.permutation(N)]
        sk = [int(c) for c in rng.choice(range(n, N), min(3, nt), replace=False)] if nt else []
        offene_q = [v for v in ordnung if v < n and v not in x_fest]
        aus = cp.zeros(1 << len(offene_q), cp.complex64); R = None; dmax = int(rng.integers(2, DMAX + 1))
        for zs in range(1 << len(sk)):
            plan, W, offen, faktor = planen(adj, ordnung, phi, {c: (zs >> i) & 1 for i, c in enumerate(sk)}, fusion=fall % 3 != 0)
            if R is None or R.W < W: R = RechnerF(W, dmax=dmax, rng=rng if fall % 2 else None)
            R.lauf(plan); R.lesen(offen, aus, faktor)
        ist = cp.asnumpy(aus).astype(complex)
        r = []
        for x in range(1 << len(offene_q)):
            idx = [0] * n
            for q, b in x_fest.items(): idx[q] = b
            for i, q in enumerate(offene_q): idx[q] = (x >> i) & 1
            r.append(ref[tuple(idx)])
        r = np.array(r); k = np.argmax(abs(r))
        if np.max(abs(r)) < 1e-12: fehler = np.max(abs(ist)); ok = fehler < 1e-7      # Vorsilbe mit Wahrscheinlichkeit null
        else: ph = r[k] / ist[k]; fehler = np.max(abs(ist * ph - r)) / np.max(abs(r)); ok = fehler < 1e-5 and abs(abs(ph) - 1) < 1e-5
        falsch += not ok
        print(f'Fall {fall:2d}: n={n:2d} T={nt} offen={len(offene_q)} Schnitte={len(sk)} W={W} dmax={dmax} Gruppen={len(R.U["gr"])} '
              f'rel.Fehler={fehler:.1e} {"ok" if ok else "FALSCH"}')
    print('falsch:', falsch)
