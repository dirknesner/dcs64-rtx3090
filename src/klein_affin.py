"""Vorzeichen P des kleinen Graphen als affine Funktion der festen Bits (Labor, 04.12.2026).
Aufruf: klein_affin.py schaltung.qasm ziel offen|einzel   -> ziel.affin.npz (fest_q, P0, M); P(x) = P0 xor Summe_i x_i M[i]"""
import sys, numpy as np
from dcs_lab import lies_qasm
from messen_lab import kleiner_graph
from graph_klein import QIU_OFFEN

if __name__ == '__main__':
    pfad, ziel, art = sys.argv[1:4]
    n, ops = lies_qasm(pfad); offen = set(QIU_OFFEN) if art == 'offen' else set(); fest_q = [q for q in range(n) if q not in offen]
    def P(x):
        g = kleiner_graph(n, ops, dict(zip(fest_q, x))); assert not g['null'] and g['zufall'] == len(fest_q)
        v = np.zeros(g['n'] + g['nt'], bool); v[sorted(g['P'])] = True; return v
    P0 = P([0] * len(fest_q)); M = np.array([P([int(i == k) for i in range(len(fest_q))]) ^ P0 for k in range(len(fest_q))])
    rng = np.random.default_rng(3)
    for _ in range(5):
        x = rng.integers(2, size=len(fest_q)); assert (P(list(map(int, x))) == (P0 ^ (M[x == 1].sum(0) % 2).astype(bool))).all(), 'nicht affin'
    np.savez(ziel + '.affin.npz', fest_q=np.array(fest_q), P0=P0, M=M); print(f'{art}: affin bestaetigt an 5 Zufallsvorsilben, {M.any(1).sum()} von {len(fest_q)} Bits wirken auf Vorzeichen')
