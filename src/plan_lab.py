"""Planer fuer die Rangbreiten-Rechnung (Labor, 04.12.2026).

Die Tabelle hat feste Adressbits (Breite W). Jeder Basisvektor des Schnitts besitzt ein Adressbit; freie Bits sind "tot"
(ihre 1-Haelfte ist Muell und wird nie gelesen). Pro Knoten entstehen wenige einfache Arbeitsgaenge:
  DUP(p)                 offenes Datenbit: T[c|p] = T[c]                      (neues lebendes Bit p)
  NEU(q, l, phi, p)      unabhaengiges g:  T[c|q] = phi1 * s(c) * T[c]; T[c] *= phi0
  PAAR(G, l, phi, p)     g = B'*G:         (a, b) = (T[c], T[c^G]) -> (phi0 a + phi1 s(c^G) b, phi0 b + phi1 s(c) a)
  DIAG(l, phi, p)        g = 0:            T[c] *= phi0 + phi1 s(c)
  MISCH(K, k)            Abhaengigkeit:    T[c] += T[c^K] fuer c_k = 0; Bit k wird tot
mit s(c) = (-1)^{popcount(c & l)}; phi = phi[x] mit x = Bit p von c (offenes Bit) oder fest.
Der numpy-Ausfuehrer hier dient der Pruefung; die Grafikkarte fuehrt dieselben Arbeitsgaenge aus.
"""
import numpy as np


def planen(adj, ordnung, phi, schnitt=None, fusion=False):
    """adj: Bitmasken; phi[v]: 1x2 (fest) oder 2x2 (offen); schnitt: {v: z} fest gesetzte Knoten (Zerlegung).
    Rueckgabe: ops, W (Tabellenbreite), offen_bits (Adressbit je offenem Knoten in Ordnungsreihenfolge), faktor."""
    N = len(adj); schnitt = schnitt or {}
    phi = [np.array(p, complex) for p in phi]
    # geschnittene Knoten: Phasen auf die Nachbarn, Gewicht und Kanten untereinander als Faktor
    faktor = 1.0 + 0j; cmask = 0
    for c, z in schnitt.items():
        cmask |= 1 << c
        faktor *= phi[c][0, z] if phi[c].shape[0] == 1 else np.nan   # offene Knoten nicht schneiden
    for c, z in schnitt.items():
        if z:
            for u in range(N):
                if adj[c] >> u & 1 and not (cmask >> u & 1):
                    phi[u] = phi[u] * np.array([1, -1])[None, :]
    ks = sorted(schnitt)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            if adj[a] >> b & 1 and schnitt[a] and schnitt[b]: faktor = -faktor
    R = ((1 << N) - 1) & ~cmask
    basis = []            # Liste (vektor, adressbit)
    frei = []; W = 0; ops = []; offen = []
    def nimm_bit():
        nonlocal W
        if frei: frei.sort(); return frei.pop(0)
        W += 1; return W - 1
    for v in ordnung:
        if cmask >> v & 1: continue
        R &= ~(1 << v)
        l = 0
        for vec, pos in basis:
            if vec >> v & 1: l |= 1 << pos
        Bp = [(vec & R, pos) for vec, pos in basis]
        g = adj[v] & R
        # Elimination: Abhaengigkeit unter B' und Darstellung von g
        piv = {}; K = None; kbit = None
        for vec, pos in Bp:
            w, combo = vec, 1 << pos
            while w:
                p = w.bit_length() - 1
                if p in piv: w ^= piv[p][0]; combo ^= piv[p][1]
                else: break
            if w: piv[w.bit_length() - 1] = (w, combo)
            else: assert K is None, 'zwei Abhaengigkeiten'; K, kbit = combo, pos
        w, G = g, 0
        while w:
            p = w.bit_length() - 1
            if p in piv: w ^= piv[p][0]; G ^= piv[p][1]
            else: break
        p_off = -1
        ph = phi[v]
        if ph.shape[0] == 2:
            p_off = nimm_bit(); ops.append(('DUP', p_off)); offen.append(p_off)
        if w and fusion and K is not None:   # NEU und MISCH in einem Gang: neues Bit nimmt den Platz von kbit
            ops.append(('NEUMISCH', l, ph, p_off, K, kbit))
            basis = [(vec, pos) for vec, pos in Bp if pos != kbit] + [(g, kbit)]
            continue
        if w:   # g unabhaengig
            q = nimm_bit(); ops.append(('NEU', q, l, ph, p_off)); neu = (g, q)
        else:
            neu = None
            ops.append(('PAAR', G, l, ph, p_off) if G else ('DIAG', l, ph, p_off))
        basis = [(vec, pos) for vec, pos in Bp if pos != kbit]
        if K is not None:
            ops.append(('MISCH', K, kbit)); frei.append(kbit)
        if neu: basis.append(neu)
    assert not basis, 'Rest im Schnitt'
    return ops, W, offen, faktor


def _s(c, l):
    x = c & l; par = np.zeros_like(c)
    while np.any(x): par ^= x & 1; x >>= 1
    return 1 - 2 * par


def ausfuehren_numpy(ops, W, N_eff):
    T = np.zeros(1 << W, complex); T[0] = 1.0
    lebend = 0
    alle = np.arange(1 << W, dtype=np.int64)
    def lebendige():
        return alle[(alle & ~lebend) == 0]
    for op in ops:
        c = lebendige()
        if op[0] == 'DUP':
            p = op[1]; T[c | (1 << p)] = T[c]; lebend |= 1 << p
        elif op[0] in ('NEU', 'PAAR', 'DIAG'):
            l, ph, p = op[2] if op[0] != 'DIAG' else op[1], op[3] if op[0] != 'DIAG' else op[2], op[4] if op[0] != 'DIAG' else op[3]
            x = (c >> p) & 1 if p >= 0 else np.zeros_like(c)
            phi0 = ph[x, 0] if ph.shape[0] == 2 else np.full(len(c), ph[0, 0])
            phi1 = ph[x, 1] if ph.shape[0] == 2 else np.full(len(c), ph[0, 1])
            if op[0] == 'NEU':
                q = op[1]; T[c | (1 << q)] = phi1 * _s(c, l) * T[c]; T[c] = phi0 * T[c]; lebend |= 1 << q
            elif op[0] == 'DIAG':
                T[c] = (phi0 + phi1 * _s(c, l)) * T[c]
            else:
                G = op[1]; a = T[c].copy(); b = T[c ^ G].copy()
                T[c] = phi0 * a + phi1 * _s(c ^ G, l) * b
        elif op[0] == 'NEUMISCH':
            _, l, ph, p, K, k = op
            c0 = c[((c >> k) & 1) == 0]; x = (c0 >> p) & 1 if p >= 0 else np.zeros_like(c0)
            phi0 = ph[x, 0] if ph.shape[0] == 2 else np.full(len(c0), ph[0, 0])
            phi1 = ph[x, 1] if ph.shape[0] == 2 else np.full(len(c0), ph[0, 1])
            A = T[c0].copy(); B = T[c0 ^ K].copy()
            T[c0] = phi0 * (A + B); T[c0 | (1 << k)] = phi1 * (_s(c0, l) * A + _s(c0 ^ K, l) * B)
        elif op[0] == 'MISCH':
            K, k = op[1], op[2]
            c0 = c[((c >> k) & 1) == 0]
            T[c0] = T[c0] + T[c0 ^ K]; lebend &= ~(1 << k)
    return T, lebend


if __name__ == '__main__':
    from dcs_lab import zufall_ring, dicht, vergroessern, nach_graph, gewichte
    rng = np.random.default_rng(7); falsch = 0
    for fall in range(40):
        n = int(rng.integers(3, 10)); ops0 = zufall_ring(n, int(rng.integers(1, 8)), int(rng.integers(0, 7)), rng)
        ref = dicht(n, ops0)
        Tb, nt = vergroessern(n, ops0); N = n + nt; adj, J, D, P = nach_graph(Tb)
        # zufaellig einige Datenbits fest, Rest offen; einige Hilfsknoten geschnitten
        x_fest = {q: int(rng.integers(2)) for q in range(n) if rng.random() < 0.4}
        phi = gewichte(N, n, J, D, P, x_fest)
        ordnung = [int(v) for v in rng.permutation(N)]
        kandidaten = [v for v in range(n, N)]
        schnitt_knoten = list(rng.choice(kandidaten, min(2, len(kandidaten)), replace=False)) if kandidaten else []
        summe = None
        for zs in range(1 << len(schnitt_knoten)):
            schnitt = {int(c): (zs >> i) & 1 for i, c in enumerate(schnitt_knoten)}
            plan, W, offen, faktor = planen(adj, ordnung, phi, schnitt, fusion=fall % 2 == 1)
            T, lebend = ausfuehren_numpy(plan, W, N)
            # Ergebnis ueber die offenen Bits auslesen
            werte = np.array([T[sum(((x >> i) & 1) << b for i, b in enumerate(offen))] for x in range(1 << len(offen))]) * faktor
            summe = werte if summe is None else summe + werte
        summe = summe / np.sqrt(2.0) ** N
        offene_q = [v for v in ordnung if v < n and v not in x_fest]
        # Referenz: Index x ueber offene Qubits in Ordnungsreihenfolge (Bit i = offene_q[i])
        r = []
        for x in range(1 << len(offene_q)):
            idx = [0] * n
            for q, b in x_fest.items(): idx[q] = b
            for i, q in enumerate(offene_q): idx[q] = (x >> i) & 1
            r.append(ref[tuple(idx)])
        r = np.array(r); k = np.argmax(abs(r))
        ph = r[k] / summe[k] if abs(summe[k]) > 0 else 0
        fehler = np.max(abs(summe * ph - r)); ok = fehler < 1e-10 and abs(abs(ph) - 1) < 1e-9
        falsch += not ok
        print(f'Fall {fall:2d}: n={n} T={nt} offen={len(offene_q)} Schnitte={len(schnitt_knoten)} W={W} Fehler={fehler:.1e} |Phase|={abs(ph):.10f} {"ok" if ok else "FALSCH"}')
    print('falsch:', falsch)
