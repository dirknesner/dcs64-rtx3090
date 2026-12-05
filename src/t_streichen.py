"""Schaltung ohne ausgewaehlte T-Gatter schreiben (starker Zweig T -> 1, Gewicht cos^2(pi/8) je Gatter) (Labor, 04.12.2026).
Aufruf: t_streichen.py ein.qasm aus.qasm k            -> die k fruehesten T-Gatter (nach CZ-Lage) fehlen
        t_streichen.py ein.qasm aus.qasm nr1,nr2,...   -> die T-Gatter mit diesen Nummern (Reihenfolge in der Datei, ab 0) fehlen"""
import sys, re
if __name__ == '__main__':
    ein, aus, was = sys.argv[1:4]; zeilen = open(ein).read().split('\n'); lage = {}; tz = []
    for i, z in enumerate(zeilen):
        m = re.match(r'^(\w+)\s+(q\[\d+\](?:\s*,\s*q\[\d+\])*)\s*;', z.strip())
        if not m or m.group(1) in ('gate', 'qreg', 'include', 'creg', 'measure', 'barrier'): continue
        qs = [int(x) for x in re.findall(r'q\[(\d+)\]', m.group(2))]
        if m.group(1) == 'cz': L = max(lage.get(qs[0], 0), lage.get(qs[1], 0)) + 1; lage[qs[0]] = lage[qs[1]] = L
        elif m.group(1) == 't': tz.append((lage.get(qs[0], 0), i))
    if ',' in was or (was.isdigit() and False): weg = {tz[int(x)][1] for x in was.split(',')}
    else: weg = {i for _, i in sorted(tz)[:int(was)]}
    open(aus, 'w').write('\n'.join(z for i, z in enumerate(zeilen) if i not in weg))
    print(f'{len(tz)} T-Gatter, {len(weg)} gestrichen (Lagen {sorted(L for L, i in tz if i in weg)}), geschrieben {aus}')
