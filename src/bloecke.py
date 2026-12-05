"""Bloecke fuer festgelegte Zufallsvorsilben speichern oder mit gespeicherten vergleichen (Labor, 04.12.2026).
Aufruf: bloecke.py ziel ordnung.txt halb|voll speichern|vergleichen datei_vorsilbe anzahl [scheiben]
speichern: datei_vorsilbe_<k>.npy (Bit i des Index = offenes Datenbit i). vergleichen: Treue, c und XEB im Block gegen die Datei.
scheiben: nur die ersten so vielen Scheiben rechnen."""
import sys, time, numpy as np, cupy as cp
from proben_lauf import Zieher

ziel, ordn, art, was, datei, K = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
Z = Zieher(ziel, ordn, 6, art == 'halb'); k = len(Z.fest_q); n = Z.n; m = int(sys.argv[7]) if len(sys.argv) > 7 else Z.S
perm = [n - 1 - Z.offen_v.index(n - 1 - j) for j in range(n)]; rng = np.random.default_rng(424242); erg = []
print(f'{ziel} {ordn}: W={Z.W}, {m} von {Z.S} Scheiben, {len(Z.R.gr)} Gruppen', flush=True)
for i in range(K):
    xf = rng.integers(2, size=k); cp.cuda.Device().synchronize(); t0 = time.perf_counter()
    v = Z.block(xf, None if m == Z.S else list(range(m))); cp.cuda.Device().synchronize(); t = time.perf_counter() - t0
    v = np.transpose(cp.asnumpy(v).astype(complex).reshape([2] * n), perm).reshape(-1)
    if was == 'speichern': np.save(f'{datei}_{i}.npy', v.astype(np.complex64)); erg.append((t,))
    else:
        a = np.load(f'{datei}_{i}.npy').astype(complex); nv, na = np.vdot(v, v).real, np.vdot(a, a).real
        pv, pa = abs(v) ** 2 / nv, abs(a) ** 2 / na
        erg.append((t, abs(np.vdot(v, a)) ** 2 / (nv * na), 2.0 ** (k / 2) * abs(np.vdot(v, a)) / np.sqrt(nv), len(a) * float(np.sum(pv * pa)) - 1))
e = np.array(erg)
if was == 'speichern': print(f'{K} Bloecke gespeichert, {e[1:, 0].mean() if K > 1 else e[0, 0]:.3f} s je Block')
else: print(f'Treue des Blocks {e[:, 1].mean():.4f} (kleinste {e[:, 1].min():.4f}), c {e[:, 2].mean():.4f}, XEB im Block {e[:, 3].mean():.3f}, '
            f'{e[1:, 0].mean() if K > 1 else e[0, 0]:.3f} s je Block; 1.389 Proben waeren {(e[1:, 0].mean() if K > 1 else e[0, 0]) * 1389:.0f} s')
