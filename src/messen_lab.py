"""Feste Ausgabebits vorab ausmessen (Labor, 04.12.2026).

Bisher blieben die 44 festen Datenbits einer Probe als Knoten im vergroesserten Graphzustand (378 Knoten). Eine
Z-Messung mit vorgegebenem Ergebnis ist aber eine Clifford-Operation: Man kann sie im Tableau ausfuehren und die
gemessenen Qubits streichen. Uebrig bleibt ein Stabilisatorzustand auf den offenen Datenbits und den Hilfsqubits, also ein
kleinerer Graph. Schnittraenge koennen dabei nur gleich bleiben oder sinken (der neue Graph ist ein Knoten-Minor).
Die Struktur (Kanten, J, D) haengt nicht von den Messergebnissen ab, nur die Vorzeichen P; P ist affin in den Bits.
Amplitude = (1/sqrt 2)^(Anzahl zufaelliger Messungen) * Amplitude des Restzustands; widerspricht ein festgelegtes
Ergebnis dem Zustand, ist sie null.
"""
import numpy as np
from dcs_lab import Tableau, nach_graph, vergroessern, gewichte


def _loese(T, q):
    """Zeilenmenge, deren Produkt +-Z_q ist (Z_q liegt in der Gruppe). GF(2)-Elimination."""
    n = T.n; M = np.concatenate([T.x, T.z], axis=1).T.astype(np.uint8)       # 2n x n, Unbekannte = Zeilen
    t = np.zeros(2 * n, np.uint8); t[n + q] = 1
    A = np.concatenate([M, t[:, None]], axis=1); piv = []; z = 0
    for s in range(n):
        k = np.nonzero(A[z:, s])[0]
        if not len(k): continue
        k = k[0] + z
        if k != z: A[[k, z]] = A[[z, k]]
        m = A[:, s].astype(bool); m[z] = False; A[m] ^= A[z]
        piv.append(s); z += 1
        if z == 2 * n: break
    assert not A[z:, n].any(), 'Z_q nicht in der Gruppe'
    return [s for i, s in enumerate(piv) if A[i, n]]


def messen(T, fest):
    """Misst die Qubits in fest = {q: x} mit vorgegebenem Ergebnis. Rueckgabe (zufall, null): Anzahl zufaelliger Messungen
    und ob ein Ergebnis dem Zustand widerspricht. Danach hat jedes gemessene Qubit eine eigene Zeile +-Z_q (zeile_von)."""
    zeile_von = {}; zufall = 0; null = False
    for q, x in fest.items():
        idx = np.nonzero(T.x[:, q])[0]
        if len(idx):
            p = int(idx[0])
            for i in idx[1:]: T.zeile_mal(int(i), p)
            T.x[p] = False; T.z[p] = False; T.z[p, q] = True; T.r[p] = bool(x); zufall += 1
        else:
            menge = _loese(T, q); belegt = set(zeile_von.values())
            p = next(i for i in menge if i not in belegt)
            for i in menge:
                if i != p: T.zeile_mal(p, i)
            assert not T.x[p].any() and T.z[p, q] and T.z[p].sum() == 1
            if bool(T.r[p]) != bool(x): null = True
        zeile_von[q] = p
    return zufall, null, zeile_von


def streichen(T, zeile_von):
    """Gemessene Qubits aus dem Tableau entfernen. Rueckgabe (kleines Tableau, Liste der verbliebenen alten Qubits)."""
    for q, p in zeile_von.items():
        assert not T.x[:, q].any()
        for i in np.nonzero(T.z[:, q])[0]:
            if i != p: T.zeile_mal(int(i), p)
    rest_q = [q for q in range(T.n) if q not in zeile_von]; weg = set(zeile_von.values())
    rest_z = [i for i in range(T.n) if i not in weg]
    K = Tableau(len(rest_q)); K.x = T.x[np.ix_(rest_z, rest_q)].copy(); K.z = T.z[np.ix_(rest_z, rest_q)].copy(); K.r = T.r[rest_z].copy()
    return K, rest_q


def kleiner_graph(n, ops, fest):
    """Schaltung -> Graph ohne die festen Datenbits. Rueckgabe dict mit adj, J, D, P, rest (alte Nummern), n_offen, zufall, null.
    Knoten 0..n_offen-1 sind die offenen Datenbits (in aufsteigender alter Nummer), danach die Hilfsqubits."""
    T, nt = vergroessern(n, ops)
    zufall, null, zv = messen(T, fest); K, rest = streichen(T, zv)
    adj, J, D, P = nach_graph(K)
    return dict(adj=adj, J=J, D=D, P=P, rest=rest, n=n - len(fest), nt=nt, zufall=zufall, null=null)


if __name__ == '__main__':
    # Pruefung gegen den dichten Zustand: zufaellige Schaltungen, zufaellige feste Bits (auch alle), zufaellige Ordnung
    from dcs_lab import zufall_ring, dicht, rang_rechnung
    rng = np.random.default_rng(5); falsch = 0; nullen = 0; det = 0
    for fall in range(200):
        n = int(rng.integers(3, 10)); ops = zufall_ring(n, int(rng.integers(1, 8)), int(rng.integers(0, 8)), rng)
        ref = dicht(n, ops)
        anteil = rng.choice([0.3, 0.7, 1.0]); fest = {q: int(rng.integers(2)) for q in range(n) if rng.random() < anteil}
        g = kleiner_graph(n, ops, fest); N = g['n'] + g['nt']
        offene = [q for q in range(n) if q not in fest]
        idx = tuple(fest[q] if q in fest else slice(None) for q in range(n)); r = ref[idx]     # Achsen = offene Qubits aufsteigend
        det += g['zufall'] < len(fest)
        if g['null']:
            nullen += 1; ok = np.max(abs(r)) < 1e-12; fehler = np.max(abs(r))
        else:
            phi = gewichte(N, g['n'], g['J'], g['D'], g['P'], {})
            ordnung = [int(v) for v in rng.permutation(N)]
            vec, breite = rang_rechnung(g['adj'], ordnung, phi)
            vec = vec / np.sqrt(2.0) ** g['zufall']
            daten = [v for v in ordnung if v < g['n']]
            ist = vec.reshape([2] * g['n']); ist = np.transpose(ist, np.argsort(daten[::-1])) if g['n'] else ist
            k = np.argmax(abs(r))
            if np.max(abs(r)) < 1e-12: fehler = np.max(abs(ist)); ok = fehler < 1e-10      # Amplituden null durch die T-Projektion
            else: ph = r.flat[k] / ist.flat[k]; fehler = np.max(abs(ist * ph - r)); ok = fehler < 1e-10 and abs(abs(ph) - 1) < 1e-9
        falsch += not ok
        if not ok or fall < 6: print(f'Fall {fall:3d}: n={n} fest={len(fest)} zufaellig={g["zufall"]} null={g["null"]} Fehler={fehler:.1e} {"ok" if ok else "FALSCH"}')
    print(f'falsch: {falsch} von 200; Faelle mit Wahrscheinlichkeit null: {nullen}; mit festgelegten Messungen: {det}')
