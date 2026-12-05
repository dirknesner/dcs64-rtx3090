"""Auswertung des vollen Laufs (Labor, 04.12.2026). Aufruf: auswertung.py ordner
Lineare XEB = Mittel(2^64 p) - 1 mit den Wahrscheinlichkeiten aus dem Lauf (halbe Genauigkeit im Speicher; die Pruefproben
zeigen, wie genau diese sind). Treue-Schaetzung der gleichverteilten Vorsilbe: (Mittel sqrt(2^44 * Blocksumme))^2."""
import sys, os, json, glob, numpy as np
o = sys.argv[1]; P = [json.loads(z) for z in open(os.path.join(o, 'proben.jsonl')) if z.strip()]; P.sort(key=lambda z: z['i']); n = len(P)
assert [z['i'] for z in P] == list(range(n)), 'Luecken oder doppelte Nummern'
y = np.array([z['p'] for z in P]) * 2.0 ** 64; xeb = y.mean() - 1; se = y.std(ddof=1) / np.sqrt(n)
rng = np.random.default_rng(1); bs = np.array([y[rng.integers(n, size=n)].mean() - 1 for _ in range(20000)])
X = np.array([z['blocksumme'] for z in P]) * 2.0 ** 44; F = np.mean(np.sqrt(X)) ** 2
dauer = np.array([z['dauer'] for z in P]); tmax = max(z['t'] for z in P)
lz = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(o, 'laufzeit_*.json')))]
erg = dict(proben=n, verschiedene_bitfolgen=len({z['bits'] for z in P}), verschiedene_vorsilben=len({z['vorsilbe'] for z in P}),
           xeb=float(xeb), xeb_standardfehler=float(se), xeb_bootstrap95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           groesstes_2hoch64_p=float(y.max()), kleinstes_2hoch64_p=float(y.min()),
           blocksumme_mal_2hoch44=dict(mittel=float(X.mean()), streuung=float(X.std()), kleinste=float(X.min()), groesste=float(X.max())),
           treue_schaetzung_gleichverteilte_vorsilbe=float(F), sekunden_je_probe_mittel=float(dauer.mean()), sekunden_je_probe_groesste=float(dauer.max()),
           sekunden_start_bis_letzte_probe=[z['sekunden_start_bis_letzte_probe'] for z in lz], laeufe=len(lz), t_letzte_probe=float(tmax))
if os.path.exists(os.path.join(o, 'pruefung.jsonl')):
    E = [json.loads(z) for z in open(os.path.join(o, 'pruefung.jsonl')) if z.strip()]
    r = np.array([abs(e['p_lauf'] - e['p_doppelt']) / e['p_doppelt'] for e in E]); yd = np.array([e['p_doppelt'] for e in E]) * 2.0 ** 64
    se_d = float(yd.std(ddof=1) / np.sqrt(len(yd)))
    if len(E) == n: erg['xeb_mit_bezugswahrscheinlichkeiten'] = dict(xeb=float(yd.mean() - 1), standardfehler=se_d, hinweis='alle Proben mit dem exakten Bezug bewertet; das ist die massgebliche XEB')
    erg['pruefproben'] = dict(anzahl=len(E), rel_abweichung_p_median=float(np.median(r)), rel_abweichung_p_groesste=float(r.max()),
                              xeb_dieser_proben_doppelt=float(yd.mean() - 1), xeb_dieser_proben_lauf=float(np.mean([e['p_lauf'] for e in E]) * 2.0 ** 64 - 1))
json.dump(erg, open(os.path.join(o, 'auswertung.json'), 'w'), indent=1); print(json.dumps(erg, indent=1))
