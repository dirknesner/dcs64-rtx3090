"""Kleiner Graph der IBM-Schaltung nach Ausmessen der festen Datenbits (Labor, 04.12.2026).
Aufruf: graph_klein.py schaltung.qasm ziel offen|einzel [alte_ordnung.txt]
offen: Qius 20 offene Bits bleiben, 44 werden gemessen; einzel: alle 64 gemessen.
Schreibt ziel.graph.json (wie graph_bauen, dazu rest und zufall), ziel.txt und ziel_start.txt fuer ordnung_suche."""
import sys, json, time, numpy as np
from dcs_lab import lies_qasm
from messen_lab import kleiner_graph
from graph_bauen import schnittraenge

QIU_OFFEN = [8, 9, 15, 7, 6, 5, 4, 3, 2, 0, 14, 13, 1, 11, 12, 63, 60, 59, 61, 62]
if __name__ == '__main__':
    pfad, ziel, art = sys.argv[1:4]
    n, ops = lies_qasm(pfad); offen = set(QIU_OFFEN) if art == 'offen' else set()
    rng = np.random.default_rng(1); t0 = time.time()
    g0 = kleiner_graph(n, ops, {q: 0 for q in range(n) if q not in offen})
    g1 = kleiner_graph(n, ops, {q: int(rng.integers(2)) for q in range(n) if q not in offen})
    assert g0['adj'] == g1['adj'] and g0['J'] == g1['J'] and g0['D'] == g1['D'] and g0['rest'] == g1['rest'], 'Struktur haengt von der Vorsilbe ab'
    N = g0['n'] + g0['nt']; kanten = sum(bin(a).count('1') for a in g0['adj']) // 2
    print(f'{art}: N={N} (offene Daten {g0["n"]}, Hilfs {g0["nt"]}), Kanten {kanten}, zufaellige Messungen {g0["zufall"]} von {n - len(offen)}, '
          f'null {g0["null"]}/{g1["null"]}, P unterscheidet sich in {len(g0["P"] ^ g1["P"])} Knoten, {time.time() - t0:.0f} s', flush=True)
    json.dump({'n': g0['n'], 'nt': g0['nt'], 'adj': [str(a) for a in g0['adj']], 'J': sorted(g0['J']), 'D': sorted(g0['D']), 'P': sorted(g0['P']),
               'rest': g0['rest'], 'zufall': g0['zufall']}, open(ziel + '.graph.json', 'w'))
    with open(ziel + '.txt', 'w') as f:
        f.write(f'{N} {g0["n"]}\n')
        for a in g0['adj']:
            nb = [j for j in range(N) if a >> j & 1]; f.write(' '.join(map(str, [len(nb)] + nb)) + '\n')
    if len(sys.argv) > 4:      # alte Ordnung (alte Nummern, Schnitte mit c) auf die verbliebenen Knoten uebertragen
        zeile = [z for z in open(sys.argv[4]).read().split('\n') if z.strip() and not z.startswith('#')][-1].split()
        neu = {q: i for i, q in enumerate(g0['rest'])}
        alt = [int(t.rstrip('c')) for t in zeile]; o = [neu[v] for v in alt if v in neu]
        o = [v for v in o if v >= g0['n']] + [v for v in o if v < g0['n']]          # offene Daten ans Ende
        r = schnittraenge(g0['adj'], o); print(f'alte Ordnung ohne Schnitte uebertragen: Schnittrang hoechstens {max(r)}', flush=True)
        open(ziel + '_start.txt', 'w').write(' '.join(map(str, o)) + '\n')
