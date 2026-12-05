"""Proben ziehen auf dem kleinen Graphen, Plan nur einmal (Labor, 04.12.2026).
Aufruf: proben_lauf.py ziel ordnung.txt dmax halb|voll pruef scores.csv anzahl
        proben_lauf.py ziel ordnung.txt dmax halb|voll zeit anzahl [seed]
Je Probe: 44-Bit-Vorsilbe (aus scores.csv bzw. gleichverteilt gezogen), ein Block 2^20 ueber alle Scheiben, daraus die
restlichen 20 Bits exakt nach den Blockwahrscheinlichkeiten. Struktur, Gruppen und Skalen stehen nach dem ersten Lauf fest;
je Scheibe aendern sich nur Vorzeichen: phi_v Spalte 1 mal (-1)^(P_v + Zahl der geschnittenen Nachbarn mit z = 1)."""
import sys, os, csv, time, numpy as np, cupy as cp
from block_lauf import laden
from dcs_lab import gewichte
from plan_lab import planen
from gpu_jit import RechnerJ, _gewichte_np, PHI_GANG


class Zieher:
    def __init__(s, ziel, ordnung_datei, dmax=6, halb=True, acht=False, doppel=False):
        d, n, nt, adj, J, D, _, ordnung, schnitt = laden(ziel + '.graph.json', ordnung_datei); N = n + nt
        A = np.load(ziel + '.affin.npz'); s.fest_q = [int(q) for q in A['fest_q']]; s.P0 = A['P0']; s.M = A['M']; s.rest = d['rest']
        s.n, s.N, s.schnitt = n, N, schnitt; s.offen_v = [v for v in ordnung if v < n]
        assert not set(schnitt) & set(s.offen_v) and len(s.offen_v) == n
        phi = [p / np.sqrt(2.0) for p in gewichte(N, n, J, D, set(), {})]            # ohne Vorzeichen P
        ops, W, s.offen, f0 = planen(adj, ordnung, phi, {c: 0 for c in schnitt}, fusion=True)
        ka = os.environ.get('KACHEL')         # 'dk,zuschauer,bk,dsub': Gruppen bis Dimension dk als Kacheln (gpu_kachel.py)
        if ka:
            from gpu_kachel import RechnerK
            dk, zu, bk, ds = [int(x) for x in ka.split(',')]
            s.R = RechnerK(W, dk=dk, zuschauer=zu, bk=bk, dsub=ds, halb=halb, acht=acht, doppel=doppel)
        else:
            dm = int(os.environ.get('DMAX', dmax))     # DMAX=7: Gruppen bis Dimension 7 mit gepackten Registern
            s.R = RechnerJ(W, dmax=dm, halb=halb, acht=acht, doppel=doppel)
            if os.environ.get('PACKEN'): s.R.packen = int(os.environ['PACKEN'])
        s.W = W; s.typ = s.R.typ
        s.ops = ops
        s.R.lauf(ops)                                                              # uebersetzen und (bei halb) Skalen ausmessen
        knoten = [v for v in ordnung if v not in set(schnitt)]; it = iter(knoten)
        s.vop = np.array([next(it) if op[0] in PHI_GANG else -1 for op in ops]); assert next(it, None) is None
        s.basis = _gewichte_np(ops, s.typ) * s.R.skalen(len(ops))[:, None]         # Gaenge x 4
        ns = len(schnitt); s.S = 1 << ns
        nb = np.array([[adj[c] >> v & 1 for v in range(N)] for c in schnitt], bool).reshape(ns, N)
        zb = np.array([[(zs >> i) & 1 for i in range(ns)] for zs in range(s.S)], bool)   # Scheibe x Schnitt
        s.cpar = (zb.astype(np.int64) @ nb.astype(np.int64) % 2).astype(bool)            # Scheibe x Knoten
        s.zb = zb; s.phic = np.array([phi[c][0] for c in schnitt]).reshape(ns, 2)        # Gewicht des Schnittknotens je z
        kanten = np.array([[adj[a] >> b & 1 for b in schnitt] for a in schnitt], bool).reshape(ns, ns)
        s.kvz = np.array([(-1.0) ** (np.sum(np.triu(kanten, 1) & np.outer(z, z))) for z in zb])
        s.aus = cp.zeros(1 << n, s.typ); s.gaenge = len(ops); s.norm = np.sqrt(2.0) ** -len(s.fest_q)

    def vorzeichen(s, xf):
        return s.P0 ^ (s.M[np.asarray(xf) == 1].sum(0) % 2).astype(bool)

    def block(s, xf, scheiben=None):
        """Block zur Vorsilbe xf (Bits der festen Qubits in der Reihenfolge fest_q). Ergebnis in s.aus (auf der Karte).
        scheiben: nur diese Scheiben rechnen (gekappte Rechnung mit entsprechend kleinerer Treue); None = alle."""
        Pv = s.vorzeichen(xf); vz = 1.0 - 2.0 * (s.cpar ^ Pv[None, :])                   # Scheibe x Knoten
        g = np.where(s.vop >= 0, 1, 0)[None, :] * vz[:, s.vop] + np.where(s.vop >= 0, 0, 1)[None, :]
        pf = np.repeat(s.basis[None], s.S, 0); pf[:, :, 1] *= g; pf[:, :, 3] *= g
        pf = cp.asarray(pf.astype(s.typ).reshape(s.S, -1))
        pc = s.phic.copy(); pc[:, 1] *= 1.0 - 2.0 * Pv[s.schnitt]                       # Schnittknoten: Spalte 1 mal (-1)^P
        s.aus.fill(0)
        for zs in (range(s.S) if scheiben is None else scheiben):
            f = s.kvz[zs] * np.prod([pc[i, int(s.zb[zs, i])] for i in range(len(s.schnitt))]) * s.norm
            s.R.lauf_pf(pf[zs]); s.R.lesen(s.offen, s.aus, f)
        return s.aus

    def ziehen(s, u):
        """Index im Block nach den Blockwahrscheinlichkeiten (u gleichverteilt in [0,1)), dazu Blocksumme."""
        p = cp.abs(s.aus.astype(cp.complex128)) ** 2; c = cp.cumsum(p); ges = float(c[-1])
        return int(cp.searchsorted(c, cp.float64(u * ges), side='right')), ges

    def bits(s, xf, idx):
        """64-Bit-Folge (Qiskit: linkes Zeichen = Qubit 63) aus Vorsilbe und Blockindex."""
        x = dict(zip(s.fest_q, map(int, xf)))
        for i, v in enumerate(s.offen_v): x[s.rest[v]] = (idx >> i) & 1
        return ''.join(str(x[q]) for q in range(63, -1, -1))


if __name__ == '__main__':
    ziel, ordn, dmax, art, was = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    t0 = time.time(); Z = Zieher(ziel, ordn, dmax, art == 'halb', art == 'acht', art == 'doppel'); cp.cuda.Device().synchronize()
    print(f'bereit nach {time.time() - t0:.1f} s: W={Z.W}, {Z.S} Scheiben, {Z.gaenge} Gaenge in {len(Z.R.gr)} Gruppen, Speicher {art}', flush=True)
    if was == 'pruef':
        for z in list(csv.DictReader(open(sys.argv[6])))[:int(sys.argv[7])]:
            b = z['bitstring_qiskit']; x = {q: int(b[63 - q]) for q in range(64)}; xf = [x[q] for q in Z.fest_q]
            t1 = time.time(); a = cp.asnumpy(Z.block(xf)).astype(complex); t = time.time() - t1
            idx = sum(x[Z.rest[v]] << i for i, v in enumerate(Z.offen_v)); p = abs(a[idx]) ** 2; ref = float(z['probability_fp64'])
            assert Z.bits(xf, idx) == b
            if len(sys.argv) > 8:
                n = Z.n; perm = [n - 1 - Z.offen_v.index(n - 1 - k) for k in range(n)]; kan = np.transpose(a.reshape([2] * n), perm).reshape(-1)
                import os
                f = sys.argv[8] + '_' + z['sample_id'] + '.npy'
                if os.path.exists(f):
                    r = np.load(f); F = abs(np.vdot(kan, r)) ** 2 / (np.vdot(kan, kan).real * np.vdot(r, r).real)
                    pa = abs(kan) ** 2 / np.sum(abs(kan) ** 2); pb = abs(r) ** 2 / np.sum(abs(r) ** 2)
                    print(f'      gegen {f}: Treue des Blocks {F:.6f} (Verlust {1 - F:.1e}), Abstand der Verteilungen (TV) {0.5 * np.sum(abs(pa - pb)):.1e}, XEB im Block {np.sum(pa * pb) / np.sum(pb * pb):.4f}')
                else: np.save(f, kan)
            print(f"Probe {z['sample_id']:>4}: unsere p = {p:.6e}, Qiu fp64 = {ref:.6e}, rel. Abweichung {abs(p - ref) / ref:.1e}, {t:.2f} s, p genau {p:.15e} Qiu {ref:.15e}", flush=True)
    else:
        K = int(sys.argv[6]); rng = np.random.default_rng(int(sys.argv[7]) if len(sys.argv) > 7 else 1); zeiten = []; summen = []
        for k in range(K):
            t1 = time.perf_counter(); xf = rng.integers(2, size=len(Z.fest_q)); Z.block(xf); idx, ges = Z.ziehen(rng.random())
            b = Z.bits(xf, idx); zeiten.append(time.perf_counter() - t1); summen.append(ges * 2.0 ** len(Z.fest_q))
        z = np.array(zeiten[1:] if K > 1 else zeiten)
        print(f'{K} Proben: {z.mean():.3f} s je Probe (kleinste {z.min():.3f}, groesste {z.max():.3f}); 1.389 Proben waeren {z.mean() * 1389:.0f} s')
        print(f'Blocksumme mal 2^44 (1 = Vorsilbe so wahrscheinlich wie gleichverteilt): Mittel {np.mean(summen):.4f}, kleinste {np.min(summen):.4f}, groesste {np.max(summen):.4f}; endlich {np.isfinite(summen).all()}')
