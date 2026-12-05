"""Ein Block der IBM-Schaltung: 44 Datenbits fest (Vorsilbe), 20 offen -> 2^20 Amplituden (Labor, 04.12.2026).
Aufruf: block_lauf.py graph.json ordnung.txt [seed] [max_schnitte_laufen]
ordnung.txt: letzte Zeile der Suche, geschnittene Knoten mit 'c' markiert."""
import sys, json, time, numpy as np, cupy as cp
from dcs_lab import gewichte
from plan_lab import planen
from gpu_lab import Rechner


def laden(graph, ordnung_datei):
    d = json.load(open(graph)); n, nt = d['n'], d['nt']; adj = [int(a) for a in d['adj']]
    zeile = [z for z in open(ordnung_datei).read().split('\n') if z.strip() and not z.startswith('#')][-1].split()
    ordnung = [int(t.rstrip('c')) for t in zeile]; schnitt = [int(t.rstrip('c')) for t in zeile if t.endswith('c')]
    return d, n, nt, adj, set(d['J']), set(d['D']), set(d['P']), ordnung, schnitt


def block(d, n, nt, adj, J, D, P, ordnung, schnitt, vorsilbe, offen_q, R=None, max_schnitte=None, zeiten=None):
    N = n + nt
    x_fest = {q: b for q, b in vorsilbe.items()}
    phi = [p / np.sqrt(2.0) for p in gewichte(N, n, J, D, P, x_fest)]   # 1/sqrt(2) je Knoten verteilt, sonst Ueberlauf in complex64
    aus = cp.zeros(1 << len(offen_q), cp.complex64)
    anzahl = 1 << len(schnitt) if max_schnitte is None else min(1 << len(schnitt), max_schnitte)
    for zs in range(anzahl):
        t0 = time.time()
        plan, W, offen, faktor = planen(adj, ordnung, phi, {c: (zs >> i) & 1 for i, c in enumerate(schnitt)}, fusion=True)
        t1 = time.time()
        if R is None: R = Rechner(W)
        assert W <= R.W
        R.lauf(plan); R.lesen(offen, aus, faktor); cp.cuda.Device().synchronize()
        if zeiten is not None: zeiten.append((t1 - t0, time.time() - t1, W, len(plan)))
    return aus, R


if __name__ == '__main__':
    d, n, nt, adj, J, D, P, ordnung, schnitt = laden(sys.argv[1], sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1; ms = int(sys.argv[4]) if len(sys.argv) > 4 else None
    daten_reihe = [v for v in ordnung if v < n]; offen_q = daten_reihe[-20:]
    assert not set(schnitt) & set(offen_q), 'offener Knoten geschnitten'
    rng = np.random.default_rng(seed); vorsilbe = {q: int(rng.integers(2)) for q in daten_reihe[:-20]}
    print(f'N={n+nt} Schnitte={len(schnitt)} (davon Daten {sum(1 for c in schnitt if c < n)}) laufen {ms or (1 << len(schnitt))}', flush=True)
    zeiten = []; t0 = time.time()
    aus, R = block(d, n, nt, adj, J, D, P, ordnung, schnitt, vorsilbe, offen_q, max_schnitte=ms, zeiten=zeiten)
    t = time.time() - t0
    for z in zeiten[:3]: print(f'  Scheibe: Plan {z[0]:.2f} s, Karte {z[1]:.2f} s, W={z[2]}, Arbeitsgaenge {z[3]}')
    a = cp.asnumpy(aus).astype(complex)
    print(f'Zeit {t:.1f} s fuer {len(zeiten)} Scheiben; hochgerechnet {t / len(zeiten) * (1 << len(schnitt)):.1f} s je Block')
    print(f'Summe |a|^2 im Block (nur bei allen Scheiben sinnvoll): {np.sum(abs(a)**2):.6e}, erwartet ~2^-44 = {2.0**-44:.6e}')
