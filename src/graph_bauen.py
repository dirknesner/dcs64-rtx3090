"""Baut den vergroesserten Graphzustand einer IBM-DCS-Schaltung und schreibt ihn als Datei (Labor)."""
import sys, json, time, numpy as np
from dcs_lab import lies_qasm, vergroessern, nach_graph, zerlege

def schnittraenge(adj, ordnung):
    N = len(adj); R = (1 << N) - 1; raenge = []; S = []
    for v in ordnung:
        R &= ~(1 << v); S.append(v)
        piv = {}; r = 0
        for s in S:
            w = adj[s] & R
            while w:
                p = w.bit_length() - 1
                if p in piv: w ^= piv[p]
                else: piv[p] = w; r += 1; break
        raenge.append(r)
    return raenge

if __name__ == '__main__':
    pfad, aus = sys.argv[1], sys.argv[2]
    t0 = time.time(); n, ops = lies_qasm(pfad)
    T, nt = vergroessern(n, ops); t1 = time.time()
    adj, J, D, P = nach_graph(T); t2 = time.time()
    N = n + nt; kanten = sum(bin(a).count('1') for a in adj) // 2
    # Zeit (CZ-Lage) je Hilfsqubit
    lage = [0] * n; tl = []
    for g, qs in ops:
        if g == 'cz': L = max(lage[qs[0]], lage[qs[1]]) + 1; lage[qs[0]] = lage[qs[1]] = L
        elif g == 't': tl.append(lage[qs[0]])
    json.dump({'n': n, 'nt': nt, 'adj': [str(a) for a in adj], 'J': sorted(J), 'D': sorted(D), 'P': sorted(P), 't_lage': tl,
               'datei': pfad.split('/')[-1]}, open(aus, 'w'))
    print(f'n={n} T={nt} N={N} Kanten={kanten} Tableau {t1-t0:.1f}s Graph {t2-t1:.1f}s')
    # einfache Ordnungen
    gad = list(range(n, N)); gad_zeit = sorted(gad, key=lambda v: tl[v - n])
    for name, o in [('Daten, dann Hilfs (T-Reihenfolge)', list(range(N))),
                    ('Hilfs nach Zeit, dann Daten', gad_zeit + list(range(n))),
                    ('Hilfs spaet zuerst, dann Daten', gad_zeit[::-1] + list(range(n)))]:
        r = schnittraenge(adj, o); print(f'  {name}: Breite {max(r)}')
