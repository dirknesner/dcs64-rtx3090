"""Labor Stufe 1 (04.12.2026): dotierte Clifford-Schaltungen (IBM DCS) als vergroesserter Graphzustand.

Weg (bekannt aus Qiu et al. 2611.32757 und Ref. [46] dort):
  1. Jedes T auf Qubit q wird zu einem Hilfsqubit g: CNOT q->g, am Ende Projektion von g auf (<0| + w<1|), w = e^{i pi/4}.
  2. Die vergroesserte Schaltung ist rein Clifford -> Stabilisator-Tableau (Aaronson-Gottesman) -> Graphzustand mit lokalen Cliffords.
  3. Amplitude = Summe ueber z von (-1)^{Kanten} * prod_v phi_v(z_v), ausgerechnet entlang einer Knotenreihenfolge;
     die Tabelle hat 2^(Schnittrang) Eintraege (Rangbreiten-Rechnung). Offene Ausgabebits bekommen eine eigene Achse.
Alles eigener Code, nur numpy. Pruefung klein gegen den dichten Zustand.
"""
import re, numpy as np

W = np.exp(1j * np.pi / 4)
H2 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
S2 = np.diag([1, 1j]); Z2 = np.diag([1, -1])


def lies_qasm(pfad_oder_text):
    t = open(pfad_oder_text).read() if '\n' not in pfad_oder_text else pfad_oder_text
    ops, n = [], 0
    for z in t.splitlines():
        m = re.match(r'^(\w+)\s+(q\[\d+\](?:\s*,\s*q\[\d+\])*)\s*;', z.strip())
        if m and m.group(1) not in ('gate', 'qreg', 'include', 'creg', 'measure', 'barrier'):
            qs = [int(x) for x in re.findall(r'q\[(\d+)\]', m.group(2))]
            ops.append((m.group(1), qs)); n = max(n, 1 + max(qs))
    return n, ops


def zerlege(ops):
    """sx = h s h, sxdg = h sdg h, sdg = s s s; Rueckgabe nur h, s, cz, t."""
    out = []
    for g, qs in ops:
        if g in ('h', 's', 'cz', 't'): out.append((g, qs))
        elif g == 'sdg': out += [('s', qs)] * 3
        elif g == 'sx': out += [('h', qs), ('s', qs), ('h', qs)]
        elif g == 'sxdg': out += [('h', qs)] + [('s', qs)] * 3 + [('h', qs)]
        elif g == 'tdg': out += [('t', qs)] * 7
        elif g == 'z': out += [('s', qs)] * 2
        elif g == 'x': out += [('h', qs), ('s', qs), ('s', qs), ('h', qs)]
        elif g == 'cx': out += [('h', [qs[1]]), ('cz', qs), ('h', [qs[1]])]
        else: raise ValueError('Gatter ' + g)
    return out


class Tableau:
    """Nur Stabilisatorzeilen (Zustand), Vorzeichen wie Aaronson-Gottesman."""
    def __init__(s, n):
        s.n = n; s.x = np.zeros((n, n), bool); s.z = np.eye(n, dtype=bool); s.r = np.zeros(n, bool)
    def h(s, a):
        s.r ^= s.x[:, a] & s.z[:, a]; s.x[:, a], s.z[:, a] = s.z[:, a].copy(), s.x[:, a].copy()
    def s_(s, a):
        s.r ^= s.x[:, a] & s.z[:, a]; s.z[:, a] ^= s.x[:, a]
    def cx(s, a, b):
        s.r ^= s.x[:, a] & s.z[:, b] & ~(s.x[:, b] ^ s.z[:, a]); s.x[:, b] ^= s.x[:, a]; s.z[:, a] ^= s.z[:, b]
    def cz(s, a, b):
        s.h(b); s.cx(a, b); s.h(b)
    def zeile_mal(s, i, k):
        """Zeile i := Zeile k * Zeile i (Pauli-Produkt mit Vorzeichen)."""
        x1, z1, x2, z2 = s.x[k].astype(int), s.z[k].astype(int), s.x[i].astype(int), s.z[i].astype(int)
        g = np.where((x1 == 1) & (z1 == 1), z2 - x2, 0) + np.where((x1 == 1) & (z1 == 0), z2 * (2 * x2 - 1), 0) \
            + np.where((x1 == 0) & (z1 == 1), x2 * (1 - 2 * z2), 0)
        e = (2 * int(s.r[k]) + 2 * int(s.r[i]) + int(g.sum())) % 4
        assert e in (0, 2), e
        s.r[i] = e == 2; s.x[i] ^= s.x[k]; s.z[i] ^= s.z[k]


def nach_graph(T):
    """psi = H_J S_D Z_P |G> (bis auf globale Phase). Rueckgabe Adjazenz (Bitmasken), J, D, P."""
    n = T.n
    # 1. X-Teil vollen Rang: Zeilen reduzieren, fehlende Pivots ueber H holen
    zeile = 0; Jset = []
    for spalte in range(n):
        kand = [i for i in range(zeile, n) if T.x[i, spalte]]
        if not kand: continue
        p = kand[0]
        if p != zeile:
            T.x[[p, zeile]] = T.x[[zeile, p]]; T.z[[p, zeile]] = T.z[[zeile, p]]; T.r[[p, zeile]] = T.r[[zeile, p]]
        for i in range(n):
            if i != zeile and T.x[i, spalte]: T.zeile_mal(i, zeile)
        zeile += 1
    if zeile < n:   # Zeilen ohne X: H auf alle Spalten ohne X-Pivot macht X invertierbar (Vertauschbarkeit)
        pivots = set()
        for i in range(zeile): pivots.add(int(np.nonzero(T.x[i])[0][0]))
        Jset = [j for j in range(n) if j not in pivots]
        for a in Jset: T.h(a)
    # 2. X auf Einheitsmatrix bringen
    for spalte in range(n):
        kand = [i for i in range(spalte, n) if T.x[i, spalte]]
        assert kand, 'X nicht voller Rang'
        p = kand[0]
        if p != spalte:
            T.x[[p, spalte]] = T.x[[spalte, p]]; T.z[[p, spalte]] = T.z[[spalte, p]]; T.r[[p, spalte]] = T.r[[spalte, p]]
        for i in range(n):
            if i != spalte and T.x[i, spalte]: T.zeile_mal(i, spalte)
    assert (T.x == np.eye(n, dtype=bool)).all()
    # 3. Diagonale (Y statt X) mit S^dagger entfernen
    D = [i for i in range(n) if T.z[i, i]]
    for a in D:
        for _ in range(3): T.s_(a)
    assert not T.z[np.arange(n), np.arange(n)].any() and (T.x == np.eye(n, dtype=bool)).all()
    assert (T.z == T.z.T).all(), 'Gamma nicht symmetrisch'
    # 4. Vorzeichen mit Z entfernen
    P = [i for i in range(n) if T.r[i]]
    adj = [sum(1 << int(j) for j in np.nonzero(T.z[i])[0]) for i in range(n)]
    return adj, set(Jset), set(D), set(P)


def vergroessern(n, ops):
    """Clifford-Schaltung mit Hilfsqubits; Rueckgabe Tableau, Anzahl T, Lage (Zeit) je Hilfsqubit."""
    ops = zerlege(ops); nt = sum(1 for g, _ in ops if g == 't')
    T = Tableau(n + nt); k = n; zeit = []
    for g, qs in ops:
        if g == 'h': T.h(qs[0])
        elif g == 's': T.s_(qs[0])
        elif g == 'cz': T.cz(*qs)
        else: T.cx(qs[0], k); zeit.append(len(zeit)); k += 1
    return T, nt


def gewichte(N, n, J, D, P, x_fest):
    """phi[v] = 2x2: Zeile = Ausgabe (fuer offene Datenbits) bzw. Zeile 0 = feste Projektion, Spalte = z_v."""
    phi = []
    for v in range(N):
        L = np.eye(2, dtype=complex)
        if v in P: L = Z2 @ L
        if v in D: L = S2 @ L
        if v in J: L = H2 @ L
        if v >= n: b = np.array([[1, W]])                       # Hilfsqubit: <0| + w<1|
        elif x_fest.get(v) is None: b = np.eye(2)               # offen: beide Ausgaben
        else: b = np.eye(2)[[x_fest[v]]]
        phi.append(b @ L)
    return phi


def rang_rechnung(adj, ordnung, phi, offen_reihe=None):
    """Summe entlang der Ordnung. phi[v] hat 1 Zeile (fest) oder 2 Zeilen (offen -> neue Achse am Ende).
    Rueckgabe: Tensor ueber die offenen Bits in Ordnungsreihenfolge, groesste Tabellenbreite."""
    N = len(adj); R = (1 << N) - 1
    Tab = np.ones((1, 1), complex); basis = []; breite = 0
    for v in ordnung:
        R &= ~(1 << v)
        l = [(b >> v) & 1 for b in basis]
        Bp = [b & R for b in basis]; g = adj[v] & R
        piv = {}; neu = []; coord = []
        for w in Bp + [g]:
            combo = 0
            while w:
                p = w.bit_length() - 1
                if p in piv: w ^= piv[p][0]; combo ^= piv[p][1]
                else: break
            if w:   # reduzierter Rest wird neuer Basisvektor; Original = Rest + benutzte Basisvektoren
                s = len(neu); neu.append(w); piv[w.bit_length() - 1] = (w, 1 << s); coord.append(combo ^ (1 << s))
            else: coord.append(combo)
        r = len(basis); rn = len(neu)
        idx = np.zeros(1, np.int64); par = np.zeros(1, np.int8)
        for j in range(r):
            idx = np.concatenate([idx, idx ^ coord[j]]); par = np.concatenate([par, par ^ l[j]])
        m = coord[r]; sgn = 1 - 2 * par.astype(np.int64)
        ph = phi[v]; o = Tab.shape[1]; zk = ph.shape[0]
        Neu = np.zeros((1 << rn, o * zk), complex)
        for a in range(zk):
            sl = slice(a * o, (a + 1) * o)
            np.add.at(Neu[:, sl], idx, Tab * ph[a, 0])
            np.add.at(Neu[:, sl], idx ^ m, Tab * (sgn * ph[a, 1])[:, None])
        Tab = Neu; basis = neu; breite = max(breite, rn + int(np.log2(Tab.shape[1])))
    assert Tab.shape[0] == 1
    return Tab[0] / np.sqrt(2.0) ** N, breite


# ---------------- Pruefung gegen den dichten Zustand ----------------
def dicht(n, ops):
    psi = np.zeros(2 ** n, complex); psi[0] = 1; psi = psi.reshape([2] * n)
    for g, qs in zerlege(ops):
        if g == 'cz':
            a, b = qs; idx = [slice(None)] * n; idx[a] = 1; idx[b] = 1; psi[tuple(idx)] *= -1
        else:
            U = {'h': H2, 's': S2, 't': np.diag([1, W])}[g]; a = qs[0]
            psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [a])), 0, a)
    return psi   # Achse k = Qubit k


def zufall_ring(n, tiefe, nt, rng):
    ops = [('h', [q]) for q in range(n)]
    for L in range(tiefe):
        for q in range(L % 2, n - (n % 2 and L % 2 == 0), 2):
            ops.append(('cz', [q, (q + 1) % n]))
        for q in range(n):
            ops.append((rng.choice(['sx', 's', 'h', 'sxdg']), [q]))
    pos = sorted(rng.choice(len(ops), nt, replace=False))
    for k, p in enumerate(reversed(pos)):
        ops.insert(p, ('t', [int(rng.integers(n))]))
    return ops


def amplituden(n, ops, ordnung=None, x_fest=None):
    T, nt = vergroessern(n, ops); N = n + nt
    adj, J, D, P = nach_graph(T)
    x_fest = x_fest or {}
    phi = gewichte(N, n, J, D, P, x_fest)
    ordnung = list(range(N)) if ordnung is None else [int(v) for v in ordnung]
    vec, breite = rang_rechnung(adj, ordnung, phi)
    return vec, breite, adj, ordnung


if __name__ == '__main__':
    rng = np.random.default_rng(20261204); schlecht = 0
    for fall in range(40):
        n = int(rng.integers(3, 11)); tiefe = int(rng.integers(1, 9)); nt = int(rng.integers(0, 8))
        ops = zufall_ring(n, tiefe, nt, rng)
        ref = dicht(n, ops)
        T, ntt = vergroessern(n, ops); N = n + ntt
        ordnung = [int(v) for v in rng.permutation(N)]   # beliebige Ordnung, offene Bits in Ordnungsreihenfolge
        vec, breite, adj, _ = amplituden(n, ops, ordnung)
        daten = [v for v in ordnung if v < n]         # Reihenfolge der Achsen im Ergebnis
        ist = vec.reshape([2] * n)
        ist = np.transpose(ist, np.argsort(daten[::-1]))   # zuletzt bearbeitetes Bit = Achse 0
        # globale Phase angleichen
        k = np.argmax(abs(ref)); ph = ref.flat[k] / ist.flat[k]
        fehler = np.max(abs(ist * ph - ref)); ok = fehler < 1e-10 and abs(abs(ph) - 1) < 1e-10
        schlecht += not ok
        print(f'Fall {fall:2d}: n={n:2d} Tiefe={tiefe} T={ntt} N={N:2d} Breite={breite:2d} Fehler={fehler:.1e} |Phase|={abs(ph):.12f} {"ok" if ok else "FALSCH"}')
    print('falsch:', schlecht)
