// Suche einer Knotenreihenfolge mit wenig Speicherverkehr (Labor, 04.12.2026, zweite Fassung).
// Die Karte fuehrt mehrere Knoten als Gruppe in einem Durchgang aus (gpu_jit.py): gelesen wird die Tabelle am Anfang,
// geschrieben am Ende der Gruppe. Kosten = log2(Summe ueber Gruppen (2^Breite_ein + 2^Breite_aus) / 2) + Schnitte.
// Eine Gruppe fasst hoechstens GMAX Erzeuger (neues Bit 1, Paar 1, Abhaengigkeit 1, offenes Datenbit 1, diagonal 0).
// Die beste Gruppeneinteilung findet eine dynamische Programmierung. Grenze: Breite an Gruppengrenzen <= grenze,
// innerhalb einer Gruppe <= grenze + spitze (Zwischenspitzen liegen in Registern, nicht in der Tabelle).
// Offene Datenknoten werden nicht geschnitten. Startdatei: letzte Zeile ohne '#', Schnitte mit 'c'.
// Die letzten 'offen' Datenknoten der Ordnung bleiben offen. Optional werden Knoten "geschnitten" (z fest, 2x Arbeit je Knoten).
// Bau: g++ -O3 -march=native -o ordnung_suche ordnung_suche.cpp
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <chrono>
using namespace std;
static const int WMAX = 8;               // bis 512 Knoten
struct BS { uint64_t w[WMAX]; };
static int N, NDATA, NW, OFFEN, GMAX = 6, SPITZE = 0;
static vector<BS> ADJ;
static inline bool get(const BS& b, int i) { return b.w[i >> 6] >> (i & 63) & 1; }
static inline void clr(BS& b, int i) { b.w[i >> 6] &= ~(1ull << (i & 63)); }
static inline int lead(const BS& b) { for (int k = NW - 1; k >= 0; --k) if (b.w[k]) return k * 64 + 63 - __builtin_clzll(b.w[k]); return -1; }
static inline void xr(BS& a, const BS& b) { for (int k = 0; k < NW; ++k) a.w[k] ^= b.w[k]; }
static inline BS band(const BS& a, const BS& b) { BS c; for (int k = 0; k < NW; ++k) c.w[k] = a.w[k] & b.w[k]; return c; }

// Breiten entlang der Ordnung; geschnittene Knoten (cut[v]) sind entfernt.
static void breiten(const vector<int>& ord, const vector<char>& cut, vector<int>& out, vector<int>& gens) {
    BS R; memset(&R, 0, sizeof R);
    for (int v = 0; v < N; ++v) if (!cut[v]) R.w[v >> 6] |= 1ull << (v & 63);
    static vector<BS> bas; static vector<int> piv; bas.clear(); piv.clear();
    int seen_data = 0, ndata_live = 0;
    for (int v = 0; v < NDATA; ++v) if (!cut[v]) ++ndata_live;
    int offen = 0; out.clear(); gens.clear();
    for (int v : ord) {
        if (cut[v]) continue;
        clr(R, v); int gz = 0;
        // Spalte v entfernen: zugehoeriger Pivot-Vektor
        for (size_t i = 0; i < bas.size(); ++i) {
            if (piv[i] == v) {
                BS b = bas[i]; clr(b, v);
                bas.erase(bas.begin() + i); piv.erase(piv.begin() + i);
                for (size_t j = 0; j < bas.size(); ++j) clr(bas[j], v);
                // b neu einsortieren
                for (size_t j = 0; j < bas.size(); ++j) if (get(b, piv[j])) xr(b, bas[j]);
                int p = lead(b);
                if (p >= 0) { for (size_t j = 0; j < bas.size(); ++j) if (get(bas[j], p)) xr(bas[j], b); bas.push_back(b); piv.push_back(p); }
                else gz += 1;   // Abhaengigkeit: ein Bit stirbt
                goto entfernt;
            }
        }
        for (size_t j = 0; j < bas.size(); ++j) clr(bas[j], v);
        entfernt:
        {   // Zeile v hinzufuegen
            BS b = band(ADJ[v], R); bool leer = lead(b) < 0;
            for (size_t j = 0; j < bas.size(); ++j) if (get(b, piv[j])) xr(b, bas[j]);
            int p = lead(b);
            if (p >= 0) { for (size_t j = 0; j < bas.size(); ++j) if (get(bas[j], p)) xr(bas[j], b); bas.push_back(b); piv.push_back(p); }
            if (!leer) gz += 1;   // neues Bit oder Paar
        }
        if (v < NDATA) { ++seen_data; if (seen_data > ndata_live - OFFEN) { ++offen; gz += 1; } }
        out.push_back((int)bas.size() + offen); gens.push_back(gz);
    }
}
static int GRENZB = 0;   // groesste Breite an einer Gruppengrenze der letzten Auswertung
static double kosten(const vector<int>& ord, const vector<char>& cut, int grenze, int* maxb) {
    static vector<int> b, g; static vector<double> f; static vector<int> vor;
    breiten(ord, cut, b, g);
    int M = (int)b.size(), m = 0; for (int x : b) m = max(m, x);
    // f[i]: kleinster Verkehr bis nach Knoten i (Grenze nach Knoten i); Breite vor dem ersten Knoten ist 0
    f.assign(M + 1, 1e300); vor.assign(M + 1, 0); f[0] = 0;
    auto gew = [&](int w) { return w > grenze ? ldexp(1.0, w + 4 * (w - grenze)) : ldexp(1.0, w); };
    for (int j = 0; j < M; ++j) {
        if (f[j] >= 1e300) continue;
        double ein = gew(j ? b[j - 1] : 0); int gs = 0;
        for (int i = j + 1; i <= M; ++i) {
            gs += g[i - 1]; if (gs > GMAX && i > j + 1) break;
            double k = f[j] + ein + gew(b[i - 1]);
            if (k < f[i]) { f[i] = k; vor[i] = j; }
        }
    }
    int nc = 0; for (char c : cut) nc += c;
    *maxb = m; GRENZB = 0; for (int i = M; i > 0; i = vor[i]) GRENZB = max(GRENZB, b[i - 1]);
    double k = log2(f[M] / 2) + nc;
    if (m > grenze + SPITZE) k += 4.0 * (m - grenze - SPITZE);
    return k;
}

// Gierige Ordnung: jeweils den Knoten nehmen, nach dem der Schnittrang am kleinsten ist (Zufall bei Gleichstand).
static int rang_nach(const vector<BS>& bas, const vector<int>& piv, BS R, int v) {
    vector<BS> b2 = bas; vector<int> p2 = piv; clr(R, v);
    for (size_t i = 0; i < b2.size(); ++i) if (p2[i] == v) {
        BS b = b2[i]; clr(b, v); b2.erase(b2.begin() + i); p2.erase(p2.begin() + i);
        int p = lead(b); if (p >= 0) { for (size_t j = 0; j < b2.size(); ++j) if (get(b2[j], p)) xr(b2[j], b); b2.push_back(b); p2.push_back(p); }
        break; }
    for (auto& b : b2) clr(b, v);
    BS w = band(ADJ[v], R);
    for (size_t j = 0; j < b2.size(); ++j) if (get(w, p2[j])) xr(w, b2[j]);
    return (int)b2.size() + (lead(w) >= 0);
}
static vector<int> gierig(mt19937_64& rng, double rausch) {
    BS R; memset(&R, 0, sizeof R); for (int v = 0; v < N; ++v) R.w[v >> 6] |= 1ull << (v & 63);
    vector<BS> bas; vector<int> piv; vector<char> fertig(N, 0); vector<int> ord; int data_rest = NDATA;
    uniform_real_distribution<double> U(0, 1);
    for (int step = 0; step < N; ++step) {
        double bestw = 1e9; int bestv = -1;
        for (int v = 0; v < N; ++v) if (!fertig[v]) {
            // offene Datenbits ans Ende: Datenknoten erst nehmen, wenn sonst nichts bleibt? Nein: Strafe fuer die letzten OFFEN Daten
            int r = rang_nach(bas, piv, R, v);
            double w = r + (v < NDATA && data_rest <= OFFEN ? 1.0 : 0.0) + rausch * U(rng);
            if (w < bestw) { bestw = w; bestv = v; }
        }
        int v = bestv; fertig[v] = 1; ord.push_back(v); if (v < NDATA) --data_rest;
        // Zustand fortschreiben
        clr(R, v);
        for (size_t i = 0; i < bas.size(); ++i) if (piv[i] == v) {
            BS b = bas[i]; clr(b, v); bas.erase(bas.begin() + i); piv.erase(piv.begin() + i);
            int p = lead(b); if (p >= 0) { for (size_t j = 0; j < bas.size(); ++j) if (get(bas[j], p)) xr(bas[j], b); bas.push_back(b); piv.push_back(p); }
            break; }
        for (auto& b : bas) clr(b, v);
        BS w = band(ADJ[v], R);
        for (size_t j = 0; j < bas.size(); ++j) if (get(w, piv[j])) xr(w, bas[j]);
        int p = lead(w); if (p >= 0) { for (size_t j = 0; j < bas.size(); ++j) if (get(bas[j], p)) xr(bas[j], w); bas.push_back(w); piv.push_back(p); }
    }
    return ord;
}
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "ordnung_suche2 graph.txt start_ord.txt grenze sekunden seed [offen=20] [max_schnitte=0] [gier_n=0] [spitze=0] [gmax=6]\n"); return 1; }
    FILE* f = fopen(argv[1], "r"); if (fscanf(f, "%d %d", &N, &NDATA) != 2) return 1;
    NW = (N + 63) / 64; ADJ.assign(N, BS{});
    for (int v = 0; v < N; ++v) { int d; if (fscanf(f, "%d", &d) != 1) return 1; for (int i = 0; i < d; ++i) { int u; if (fscanf(f, "%d", &u) != 1) return 1; ADJ[v].w[u >> 6] |= 1ull << (u & 63); } }
    fclose(f);
    vector<int> ord; vector<char> cut(N, 0);
    {   FILE* g = fopen(argv[2], "r"); static char zeile[1 << 16]; string letzte;
        while (fgets(zeile, sizeof zeile, g)) { if (zeile[0] != '#' && strlen(zeile) > 2) letzte = zeile; } fclose(g);
        char* tok = strtok(&letzte[0], " \t\n");
        while (tok) { int v = atoi(tok); ord.push_back(v); if (tok[strlen(tok) - 1] == 'c') cut[v] = 1; tok = strtok(nullptr, " \t\n"); }
        if ((int)ord.size() != N) { fprintf(stderr, "Startordnung hat %d statt %d Knoten\n", (int)ord.size(), N); return 1; } }
    int grenze = atoi(argv[3]); double sek = atof(argv[4]); unsigned seed = atoi(argv[5]);
    OFFEN = argc > 6 ? atoi(argv[6]) : 20; int maxcut = argc > 7 ? atoi(argv[7]) : 0;
    if (argc > 9) SPITZE = atoi(argv[9]); if (argc > 10) GMAX = atoi(argv[10]);
    mt19937_64 rng(seed); uniform_real_distribution<double> U(0, 1);
    int gier_n = argc > 8 ? atoi(argv[8]) : 0;
    if (gier_n > 0) {   // mehrere gierige Laeufe, bester als Start
        int mb0; double best0 = kosten(ord, cut, grenze, &mb0);
        for (int k = 0; k < gier_n; ++k) {
            auto o = gierig(rng, k == 0 ? 0.0 : 0.9); int mbk; double Kk = kosten(o, cut, grenze, &mbk);
            fprintf(stderr, "gierig %d: Breite %d, log2 Arbeit %.2f\n", k, mbk, Kk);
            if (Kk < best0) { best0 = Kk; ord = o; }
        }
    }
    int mb; double K = kosten(ord, cut, grenze, &mb), bestK = K; auto best = ord; auto bestcut = cut; int bestmb = mb;
    fprintf(stderr, "Start: Breite %d, an Gruppengrenzen %d, log2 Verkehr %.2f\n", mb, GRENZB, K);
    auto t0 = chrono::steady_clock::now(); long it = 0; double T0 = 1.0, T1 = 0.01;
    while (true) {
        double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count(); if (el > sek) break;
        double T = T0 * pow(T1 / T0, el / sek);
        auto o2 = ord; auto c2 = cut; int typ = rng() % (maxcut ? 4 : 3);
        int i = rng() % N, j = rng() % N;
        if (typ == 0) swap(o2[i], o2[j]);
        else if (typ == 1) { int v = o2[i]; o2.erase(o2.begin() + i); o2.insert(o2.begin() + j, v); }
        else if (typ == 2) { if (i > j) swap(i, j); if (j - i > 40) j = i + 40; reverse(o2.begin() + i, o2.begin() + j + 1); }
        else { int v = rng() % N; if (v < NDATA) continue; int nc = 0; for (char c : c2) nc += c; if (!c2[v] && nc >= maxcut) continue; c2[v] ^= 1; }
        int m2; double K2 = kosten(o2, c2, grenze, &m2); ++it;
        if (K2 <= K || U(rng) < exp((K - K2) / T)) { ord = o2; cut = c2; K = K2; mb = m2; if (K < bestK) { bestK = K; best = ord; bestcut = cut; bestmb = mb; } }
    }
    int nc = 0; for (char c : bestcut) nc += c; kosten(best, bestcut, grenze, &bestmb);
    fprintf(stderr, "Ende nach %ld Schritten: Breite %d, an Gruppengrenzen %d, Schnitte %d, log2 Verkehr %.2f\n", it, bestmb, GRENZB, nc, bestK);
    printf("# breite %d grenzbreite %d schnitte %d log2verkehr %.3f\n", bestmb, GRENZB, nc, bestK);
    for (int v : best) printf("%d%s ", v, bestcut[v] ? "c" : ""); printf("\n");
}
