"""Pruefbloecke in doppelter Genauigkeit und Treue-Schranke (Labor, 04.12.2026).

Fuer jede vorab festgelegte Pruefprobe wird der Block mit einer anderen Ordnung (Breite 30) in doppelter Genauigkeit neu
gerechnet (a_p) und mit dem im Lauf benutzten Block (v_p, halbe Genauigkeit) verglichen. Wie Qiu et al., Satz 2:
c_p = 2^(k/2) |<v_p|a_p>| / ||v_p||, Verlust l_p = 1 - min(c_p, 1); Treue F >= (1 - u)^2, wobei u die obere Schranke fuer den
mittleren Verlust aus der Kullback-Leibler-Chernoff-Ungleichung bei 95 % Sicherheit ist.
Aufruf: pruef_lauf.py ziel ordnung.txt ordner [doppel|voll|halb]
ziel und ordnung gehoeren zur EXAKTEN Schaltung (Bezug). doppel: doppelte Genauigkeit (Breite 30 noetig, 61 s je Block);
voll: einfache Genauigkeit (Breite 31, 4 s je Block; weicht von doppelt um etwa 1e-6 ab). Bei gekappten Laeufen liefert der
Bezug auch die ideale Wahrscheinlichkeit jeder gezogenen Bitfolge (fuer die XEB)."""
import sys, os, json, time, numpy as np, cupy as cp
from proben_lauf import Zieher
from voll_lauf import zufall


def kl(a, b):
    a = min(max(a, 1e-300), 1 - 1e-16); return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def schranke(mittel, n, delta=0.05):
    lo, hi = mittel, 1 - 1e-12; ziel = np.log(1 / delta) / n
    for _ in range(200):
        mi = 0.5 * (lo + hi)
        if kl(mittel, mi) > ziel: hi = mi
        else: lo = mi
    return hi


if __name__ == '__main__':
    ziel, ordn, ordner = sys.argv[1:4]; prot = json.load(open(os.path.join(ordner, 'protokoll.json'))); art = sys.argv[4] if len(sys.argv) > 4 else 'doppel'
    proben = {json.loads(z)['i']: json.loads(z) for z in open(os.path.join(ordner, 'proben.jsonl')) if z.strip()}
    Z = Zieher(ziel, ordn, 6, art == 'halb', False, art == 'doppel'); k = len(Z.fest_q); n = Z.n
    perm = [n - 1 - Z.offen_v.index(n - 1 - j) for j in range(n)]; pj = os.path.join(ordner, 'pruefung.jsonl'); fertig = set()
    if os.path.exists(pj): fertig = {json.loads(z)['i'] for z in open(pj) if z.strip()}
    aus = open(pj, 'a'); print(f'bereit: W={Z.W}, {Z.S} Scheiben, Bezug in Genauigkeit {art}', flush=True); zaehler = 0
    for i in prot['pruefproben']:
        if i in fertig: continue
        t1 = time.time(); xf, u = zufall(prot['startwert'], i, k); assert ''.join(map(str, xf)) == proben[i]['vorsilbe']
        a = cp.asnumpy(Z.block(xf)).astype(complex); a = np.transpose(a.reshape([2] * n), perm).reshape(-1)
        v = np.load(os.path.join(ordner, f'pruef_{i}.npy')).astype(complex)
        nv, na = np.sqrt(np.vdot(v, v).real), np.sqrt(np.vdot(a, a).real); c = 2.0 ** (k / 2) * abs(np.vdot(v, a)) / nv
        pa = abs(a) ** 2 / na ** 2; pv = abs(v) ** 2 / nv ** 2; idx = proben[i]['index']
        z = dict(i=i, c=c, verlust=1 - min(c, 1.0), q_mal_2k=na ** 2 * 2.0 ** k, treue_block=abs(np.vdot(v, a)) ** 2 / (nv * na) ** 2, tv=0.5 * float(np.sum(abs(pa - pv))),
                 p_doppelt=float(abs(a[idx]) ** 2), p_lauf=proben[i]['p'], dauer=time.time() - t1)
        aus.write(json.dumps(z) + '\n'); aus.flush()
        zaehler += 1
        if zaehler <= 5 or zaehler % 100 == 0: print(f"Pruefprobe {i:4d}: c = {c:.6f}, Treue des Blocks {z['treue_block']:.7f}, TV {z['tv']:.1e}, p doppelt {z['p_doppelt']:.6e} gegen Lauf {z['p_lauf']:.6e}, {z['dauer']:.1f} s", flush=True)
    aus.close(); E = [json.loads(z) for z in open(pj) if z.strip()]; m = len(E); ml = float(np.mean([e['verlust'] for e in E])); u = schranke(ml, m)
    erg = dict(bezug=art, pruefproben=m, mittlerer_verlust=ml, obere_schranke_verlust_95=u, treue_untergrenze_95=(1 - u) ** 2, treue_obergrenze_bei_null_verlust=(1 - schranke(0.0, m)) ** 2,
               mittel_c=float(np.mean([e['c'] for e in E])), mittlere_treue_block=float(np.mean([e['treue_block'] for e in E])), mittel_tv=float(np.mean([e['tv'] for e in E])))
    json.dump(erg, open(os.path.join(ordner, 'pruefung.json'), 'w'), indent=1); print(json.dumps(erg, indent=1))
