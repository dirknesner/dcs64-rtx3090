"""Pruefung aller Bloecke eines Laufs auf einer Mietkarte mit viel Speicher (Labor, 04.12.2026).

Je Probe: (1) der Block des Laufs wird mit demselben Programm in halber Genauigkeit nachgerechnet und ueber die Pruefsumme
mit dem im Lauf benutzten Block verglichen (block_gleich); (2) der Bezug wird mit anderer Ordnung in doppelter Genauigkeit
gerechnet; (3) c = 2^(k/2) |<v|a>| / ||v|| und die ideale Wahrscheinlichkeit der gezogenen Bitfolge.
Die Proben werden in aufsteigender Nummer geprueft, so viele Zeit und Guthaben hergeben; das haengt nicht von Ergebnissen ab.
Aufruf: pruef_miete.py ziel_lauf ordnung_lauf scheiben|- ziel_bezug ordnung_bezug ordner von bis hoechstens_sekunden"""
import sys, os, json, time, hashlib
T0 = time.monotonic()
import numpy as np, cupy as cp
from proben_lauf import Zieher
from voll_lauf import zufall

zl, ol, sch, zb, ob, ordner = sys.argv[1:7]; von, bis, tmax = int(sys.argv[7]), int(sys.argv[8]), float(sys.argv[9])
sch = None if sch == '-' else list(range(int(sch)))
prot = json.load(open(os.path.join(ordner, 'protokoll.json')))
proben = {json.loads(z)['i']: json.loads(z) for z in open(os.path.join(ordner, 'proben.jsonl')) if z.strip()}
ZH = Zieher(zl, ol, 6, True); ZD = Zieher(zb, ob, 6, False, False, True); k = len(ZH.fest_q); n = ZH.n
assert ZH.fest_q == ZD.fest_q and ZH.rest[:n] == ZD.rest[:n]
ph = [n - 1 - ZH.offen_v.index(n - 1 - j) for j in range(n)]; pd = [n - 1 - ZD.offen_v.index(n - 1 - j) for j in range(n)]
pj = os.path.join(ordner, 'pruefung_doppelt.jsonl'); fertig = set()
if os.path.exists(pj): fertig = {json.loads(z)['i'] for z in open(pj) if z.strip()}
aus = open(pj, 'a'); zaehler = 0
print(f'bereit nach {time.monotonic() - T0:.0f} s: Lauf W={ZH.W} {ZH.S} Scheiben (gerechnet {len(sch) if sch else ZH.S}), Bezug W={ZD.W} {ZD.S} Scheiben doppelt; '
      f'Karte {cp.cuda.runtime.getDeviceCount()}x, Speicher belegt {cp.get_default_memory_pool().used_bytes() / 2**30:.1f} GiB', flush=True)
for i in range(von, bis):
    if i in fertig: continue
    if time.monotonic() - T0 > tmax: print('Zeitgrenze erreicht', flush=True); break
    t1 = time.monotonic(); xf, u = zufall(prot['startwert'], i, k); assert ''.join(map(str, xf)) == proben[i]['vorsilbe']
    v = cp.asnumpy(ZH.block(xf, sch)); v = np.ascontiguousarray(np.transpose(v.reshape([2] * n), ph).reshape(-1))
    gleich = hashlib.sha256(v.tobytes()).hexdigest() == proben[i]['block_sha256']; t2 = time.monotonic()
    a = cp.asnumpy(ZD.block(xf)); a = np.transpose(a.reshape([2] * n), pd).reshape(-1); v = v.astype(complex)
    nv, na = np.sqrt(np.vdot(v, v).real), np.sqrt(np.vdot(a, a).real); c = 2.0 ** (k / 2) * abs(np.vdot(v, a)) / nv
    pa = abs(a) ** 2 / na ** 2; pv = abs(v) ** 2 / nv ** 2; idx = proben[i]['index']
    z = dict(i=i, block_gleich=bool(gleich), c=c, verlust=1 - min(c, 1.0), q_mal_2k=na ** 2 * 2.0 ** k, treue_block=abs(np.vdot(v, a)) ** 2 / (nv * na) ** 2,
             tv=0.5 * float(np.sum(abs(pa - pv))), p_doppelt=float(abs(a[idx]) ** 2), p_lauf=proben[i]['p'], dauer_lauf=t2 - t1, dauer=time.monotonic() - t1)
    aus.write(json.dumps(z) + '\n'); aus.flush(); zaehler += 1
    if zaehler <= 5 or zaehler % 25 == 0:
        print(f"Probe {i:4d}: Block gleich {gleich}, c = {c:.6f}, Treue {z['treue_block']:.7f}, p doppelt {z['p_doppelt']:.6e} / Lauf {z['p_lauf']:.6e}, "
              f"{z['dauer_lauf']:.2f} + {z['dauer'] - z['dauer_lauf']:.2f} s, seit Start {time.monotonic() - T0:.0f} s", flush=True)
print(f'ENDE: {zaehler} Proben in diesem Durchgang, {time.monotonic() - T0:.0f} s', flush=True)
