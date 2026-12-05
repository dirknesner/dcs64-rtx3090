"""Voller Lauf: Proben der IBM-Schaltung DCS64 (QAT #245) auf einer Grafikkarte ziehen (Labor, 04.12.2026).

Verfahren wie Qiu et al. (arXiv 2611.32757, Algorithmus 2): je Probe eine gleichverteilte 44-Bit-Vorsilbe, ein Block mit
allen 2^20 Ergaenzungen, daraus die restlichen 20 Bits nach den Blockwahrscheinlichkeiten. Eigener Rechenweg: feste Bits
vorab ausgemessen (kleiner Graph), verschmolzene Gruppen mit erzeugtem Kerncode, Tabelle in halber Genauigkeit.
Vor dem Lauf festgelegt und in protokoll.json geschrieben: Startwert, Ordnung, Pruefproben, Pruefsummen der Dateien.
Zufall je Probe aus default_rng([startwert, i]) - unabhaengig von der Reihenfolge, damit jede Probe nachrechenbar ist.

Aufruf: voll_lauf.py ziel ordnung.txt ordner anzahl startwert pruefproben [scheiben]
scheiben: nur die ersten so vielen Scheiben rechnen (gekappte Rechnung, Treue entsprechend kleiner; ziel darf ein Graph
ohne einige T-Gatter sein). Die Treue belegt dann pruef_lauf.py gegen die exakte Schaltung.
Schreibt ordner/protokoll.json, ordner/proben.jsonl (eine Zeile je Probe, sofort gesichert), ordner/pruef_<i>.npy
(Block der Pruefprobe, complex64, Bit k des Index = offenes Datenbit k). Vorhandene Proben werden uebersprungen."""
import sys, os, json, time, hashlib, socket, subprocess
T_START = time.monotonic()
import numpy as np, cupy as cp
from proben_lauf import Zieher


def pruefsumme(pfad): return hashlib.sha256(open(pfad, 'rb').read()).hexdigest()


def zufall(startwert, i, k):
    """Vorsilbe (k Bits) und Zugzahl u der Probe i."""
    rng = np.random.default_rng([startwert, i]); return rng.integers(2, size=k), float(rng.random())


def pruefmenge(startwert, anzahl, m):
    return sorted(int(x) for x in np.random.default_rng([startwert, 10 ** 9]).choice(anzahl, size=m, replace=False))


if __name__ == '__main__':
    ziel, ordn, ordner = sys.argv[1:4]; anzahl, startwert, m = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    nsch = int(sys.argv[7]) if len(sys.argv) > 7 else None
    os.makedirs(ordner, exist_ok=True); hier = os.path.dirname(os.path.abspath(__file__)); pruef = pruefmenge(startwert, anzahl, m)
    dateien = [ziel + '.graph.json', ziel + '.affin.npz', ordn] + [os.path.join(hier, f) for f in
               ('voll_lauf.py', 'proben_lauf.py', 'gpu_jit.py', 'gpu_fusion.py', 'gpu_lab.py', 'plan_lab.py', 'dcs_lab.py', 'block_lauf.py')]
    pruefset = set(pruef)
    prot = dict(aufgabe='DCS64, Quantum Advantage Tracker #245, dcs_nq64_depth73_checks12_t314.qasm', verfahren='gleichverteilte 44-Bit-Vorsilbe, Block 2^20, halbe Genauigkeit im Speicher', graph=ziel, scheiben_gerechnet=nsch,
                anzahl=anzahl, startwert=startwert, pruefproben=pruef, dmax=6, ordnung=ordn, rechner=socket.gethostname(),
                karte=subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(),
                beginn_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pruefsummen={os.path.basename(f): pruefsumme(f) for f in dateien},
                kern_zwischenspeicher=os.environ.get('CUPY_CACHE_DIR', 'Standard'))
    pp = os.path.join(ordner, 'protokoll.json')
    if not os.path.exists(pp): json.dump(prot, open(pp, 'w'), indent=1, ensure_ascii=False)
    else:
        alt = json.load(open(pp)); assert all(alt[k] == prot[k] for k in ('anzahl', 'startwert', 'pruefproben', 'pruefsummen')), 'Protokoll passt nicht zum Lauf'
    pj = os.path.join(ordner, 'proben.jsonl'); fertig = set()
    if os.path.exists(pj): fertig = {json.loads(z)['i'] for z in open(pj) if z.strip()}
    Z = Zieher(ziel, ordn, 6, True); k = len(Z.fest_q); n = Z.n; sch = None if nsch is None else list(range(nsch)); t_sichern = 0.0
    perm = [n - 1 - Z.offen_v.index(n - 1 - j) for j in range(n)]
    aus = open(pj, 'a'); t_bereit = time.monotonic() - T_START
    print(f'bereit nach {t_bereit:.1f} s; {len(fertig)} Proben schon da; Pruefproben {len(pruef)}', flush=True)
    for i in range(anzahl):
        if i in fertig: continue
        t1 = time.monotonic(); xf, u = zufall(startwert, i, k)
        Z.block(xf, sch); idx, ges = Z.ziehen(u); idx = min(idx, (1 << n) - 1)
        a = cp.asnumpy(Z.aus); kan = np.ascontiguousarray(np.transpose(a.reshape([2] * n), perm).reshape(-1))
        bits = Z.bits(xf, idx); idx_kan = sum(int(bits[63 - Z.rest[v]]) << v for v in range(n))
        assert kan[idx_kan] == a[idx] and np.isfinite(ges)
        if i in pruefset:
            ts = time.monotonic(); np.save(os.path.join(ordner, f'pruef_{i}.npy'), kan); t_sichern += time.monotonic() - ts
        z = dict(i=i, vorsilbe=''.join(map(str, xf)), u=u, index=idx_kan, bits=bits, blocksumme=ges, p=float(abs(complex(a[idx])) ** 2),
                 block_sha256=hashlib.sha256(kan.tobytes()).hexdigest(), t=time.monotonic() - T_START, dauer=time.monotonic() - t1)
        aus.write(json.dumps(z) + '\n'); aus.flush()
        if i % 100 == 0: print(f'Probe {i}: {z["t"]:.0f} s seit Start, {z["dauer"]:.3f} s', flush=True)
    os.fsync(aus.fileno()); aus.close(); t_ende = time.monotonic() - T_START
    print(f'fertig: {anzahl - len(fertig)} Proben in diesem Lauf, {t_ende:.1f} s vom Start des Programms bis zur letzten gesicherten Probe', flush=True)
    json.dump(dict(proben_in_diesem_lauf=anzahl - len(fertig), sekunden_start_bis_letzte_probe=t_ende, sekunden_bis_bereit=t_bereit, davon_sekunden_pruefbloecke_sichern=t_sichern,
                   ende_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), open(os.path.join(ordner, f'laufzeit_{int(time.time())}.json'), 'w'), indent=1)
