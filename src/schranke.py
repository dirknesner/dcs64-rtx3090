"""Treue-Schranke aus einer Pruefdatei (jsonl mit Feld verlust). Aufruf: schranke.py pruefung.jsonl"""
import sys, json, numpy as np
def kl(a, b):
    a = min(max(a, 1e-300), 1 - 1e-16); return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
def schranke(mittel, n, delta=0.05):
    lo, hi = mittel, 1 - 1e-12; ziel = np.log(1 / delta) / n
    for _ in range(200):
        mi = 0.5 * (lo + hi)
        if kl(mittel, mi) > ziel: hi = mi
        else: lo = mi
    return hi
E = [json.loads(z) for z in open(sys.argv[1]) if z.strip()]; m = len(E); ml = float(np.mean([e['verlust'] for e in E])); u = schranke(ml, m)
y = np.array([e['p_doppelt'] for e in E]) * 2.0 ** 64
erg = dict(pruefproben=m, bloecke_gleich=sum(1 for e in E if e.get('block_gleich', True)), mittlerer_verlust=ml, treue_untergrenze_95=(1 - u) ** 2,
           obergrenze_bei_null_verlust=(1 - schranke(0.0, m)) ** 2, mittlere_treue_block=float(np.mean([e['treue_block'] for e in E])),
           xeb_dieser_proben=float(y.mean() - 1), xeb_standardfehler=float(y.std(ddof=1) / np.sqrt(m)),
           rel_abweichung_p_median=float(np.median([abs(e['p_lauf'] - e['p_doppelt']) / e['p_doppelt'] for e in E])))
print(json.dumps(erg, indent=1))
