"""Rangbreiten-Rechnung auf der Grafikkarte (Labor, 04.12.2026). Fuehrt die Arbeitsgaenge aus plan_lab.planen aus.
Tabelle complex64 (float2), Adressen 64 Bit; jeder Kern laeuft ueber die lebendigen Adressen (Bits einsetzen)."""
import numpy as np, cupy as cp, time

KERN = r'''
#include <cuComplex.h>
typedef unsigned long long u64;
__device__ __forceinline__ u64 einsetzen(u64 i, u64 maske) {   // Bits von i der Reihe nach auf die gesetzten Bits der Maske
    u64 c = 0;
    while (maske) { u64 b = maske & (~maske + 1); if (i & 1) c |= b; i >>= 1; maske ^= b; }
    return c;
}
__device__ __forceinline__ float vz(u64 c, u64 l) { return (__popcll(c & l) & 1) ? -1.f : 1.f; }
__device__ __forceinline__ cuFloatComplex mul(cuFloatComplex a, cuFloatComplex b) { return cuCmulf(a, b); }
__device__ __forceinline__ cuFloatComplex skal(float s, cuFloatComplex a) { return make_cuFloatComplex(s * a.x, s * a.y); }
extern "C" {
__global__ void k_dup(cuFloatComplex* T, u64 lebend, int p, u64 n) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u64 c = einsetzen(i, lebend); T[c | (1ull << p)] = T[c]; }
}
__global__ void k_neu(cuFloatComplex* T, u64 lebend, int q, u64 l, int p, const cuFloatComplex* phi, u64 n) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u64 c = einsetzen(i, lebend); int x = p >= 0 ? (int)((c >> p) & 1) : 0;
        cuFloatComplex a = T[c];
        T[c | (1ull << q)] = skal(vz(c, l), mul(phi[2 * x + 1], a)); T[c] = mul(phi[2 * x], a); }
}
__global__ void k_diag(cuFloatComplex* T, u64 lebend, u64 l, int p, const cuFloatComplex* phi, u64 n) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u64 c = einsetzen(i, lebend); int x = p >= 0 ? (int)((c >> p) & 1) : 0;
        cuFloatComplex f = cuCaddf(phi[2 * x], skal(vz(c, l), phi[2 * x + 1])); T[c] = mul(f, T[c]); }
}
__global__ void k_paar(cuFloatComplex* T, u64 maske, u64 G, u64 l, int p, const cuFloatComplex* phi, u64 n) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u64 c = einsetzen(i, maske), d = c ^ G; int x = p >= 0 ? (int)((c >> p) & 1) : 0;
        cuFloatComplex a = T[c], b = T[d], f0 = phi[2 * x], f1 = phi[2 * x + 1];
        T[c] = cuCaddf(mul(f0, a), skal(vz(d, l), mul(f1, b)));
        T[d] = cuCaddf(mul(f0, b), skal(vz(c, l), mul(f1, a))); }
}
__global__ void k_misch(cuFloatComplex* T, u64 maske, u64 K, u64 n) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u64 c = einsetzen(i, maske); T[c] = cuCaddf(T[c], T[c ^ K]); }
}
__global__ void k_neumisch(cuFloatComplex* T, u64 maske, int k, u64 Ks, u64 K, u64 l, int p, const cuFloatComplex* phi, u64 n) {
    // NEU und MISCH zusammen; Ks = K ohne Bit k. Je Faden ein Paar (Ks = 0) oder ein Vierer {c, c^Ks} x {Bit k}
    u64 ek = 1ull << k;
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u64 c = einsetzen(i, maske); int x = p >= 0 ? (int)((c >> p) & 1) : 0;
        cuFloatComplex f0 = phi[2 * x], f1 = phi[2 * x + 1];
        cuFloatComplex A = T[c], B = T[c ^ K];
        if (Ks) {
            u64 d = c ^ Ks; cuFloatComplex C = T[d], E = T[d ^ K];
            T[d] = mul(f0, cuCaddf(C, E)); T[d | ek] = mul(f1, cuCaddf(skal(vz(d, l), C), skal(vz(d ^ K, l), E)));
        }
        T[c] = mul(f0, cuCaddf(A, B)); T[c | ek] = mul(f1, cuCaddf(skal(vz(c, l), A), skal(vz(c ^ K, l), B))); }
}
__global__ void k_lesen(const cuFloatComplex* T, const u64* adr, cuFloatComplex* aus, u64 n, cuFloatComplex f) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) aus[i] = cuCaddf(aus[i], mul(f, T[adr[i]]));
}
}
'''
_mod = None
def mod():
    global _mod
    if _mod is None: _mod = cp.RawModule(code=KERN, options=('-std=c++14',))
    return _mod

BLOCK = 256
def _grid(n): return int(min(max(1, (n + BLOCK - 1) // BLOCK), 65535 * 16))


class Rechner:
    def __init__(s, W):
        s.W = W; s.T = cp.zeros(1 << W, cp.complex64)
        m = mod(); s.k = {k: m.get_function('k_' + k) for k in ('dup', 'neu', 'diag', 'paar', 'misch', 'neumisch', 'lesen')}

    def lauf(s, ops):
        T = s.T; T.fill(0); T[0] = 1.0; lebend = 0; u = np.uint64
        for op in ops:
            a = bin(lebend).count('1')
            if op[0] == 'DUP':
                n = 1 << a; s.k['dup']((_grid(n),), (BLOCK,), (T, u(lebend), np.int32(op[1]), u(n))); lebend |= 1 << op[1]
            elif op[0] == 'NEU':
                _, q, l, ph, p = op; n = 1 << a
                f = cp.asarray(np.resize(ph, (2, 2)).astype(np.complex64).ravel())
                s.k['neu']((_grid(n),), (BLOCK,), (T, u(lebend), np.int32(q), u(l), np.int32(p), f, u(n))); lebend |= 1 << q
            elif op[0] == 'DIAG':
                _, l, ph, p = op; n = 1 << a
                f = cp.asarray(np.resize(ph, (2, 2)).astype(np.complex64).ravel())
                s.k['diag']((_grid(n),), (BLOCK,), (T, u(lebend), u(l), np.int32(p), f, u(n)))
            elif op[0] == 'PAAR':
                _, G, l, ph, p = op; h = G & -G; n = 1 << (a - 1)
                f = cp.asarray(np.resize(ph, (2, 2)).astype(np.complex64).ravel())
                s.k['paar']((_grid(n),), (BLOCK,), (T, u(lebend & ~h), u(G), u(l), np.int32(p), f, u(n)))
            elif op[0] == 'NEUMISCH':
                _, l, ph, p, K, k = op; Ks = K & ~(1 << k); m = lebend & ~(1 << k)
                if Ks: m &= ~(1 << (Ks.bit_length() - 1))
                n = 1 << bin(m).count('1')
                f = cp.asarray(np.resize(ph, (2, 2)).astype(np.complex64).ravel())
                s.k['neumisch']((_grid(n),), (BLOCK,), (T, u(m), np.int32(k), u(Ks), u(K), u(l), np.int32(p), f, u(n)))
            else:
                _, K, k = op; n = 1 << (a - 1)
                s.k['misch']((_grid(n),), (BLOCK,), (T, u(lebend & ~(1 << k)), u(K), u(n))); lebend &= ~(1 << k)
        return lebend

    def lesen(s, offen, aus, faktor):
        """Werte an allen Belegungen der offenen Bits auf 'aus' (cupy complex64) aufaddieren."""
        m = len(offen); x = np.arange(1 << m, dtype=np.uint64); adr = np.zeros(1 << m, np.uint64)
        for i, b in enumerate(offen): adr |= ((x >> np.uint64(i)) & np.uint64(1)) << np.uint64(b)
        adr = cp.asarray(adr); n = 1 << m
        s.k['lesen']((_grid(n),), (BLOCK,), (s.T, adr, aus, np.uint64(n), np.complex64(faktor)))


if __name__ == '__main__':
    # Pruefung gegen den dichten Zustand auf kleinen Schaltungen, mit Zerlegung
    from dcs_lab import zufall_ring, dicht, vergroessern, nach_graph, gewichte
    from plan_lab import planen
    rng = np.random.default_rng(11); falsch = 0
    for fall in range(30):
        n = int(rng.integers(4, 14)); ops0 = zufall_ring(n, int(rng.integers(2, 10)), int(rng.integers(0, 10)), rng)
        ref = dicht(n, ops0); Tb, nt = vergroessern(n, ops0); N = n + nt; adj, J, D, P = nach_graph(Tb)
        x_fest = {q: int(rng.integers(2)) for q in range(n) if rng.random() < 0.3}
        phi = gewichte(N, n, J, D, P, x_fest); ordnung = [int(v) for v in rng.permutation(N)]
        sk = [int(c) for c in rng.choice(range(n, N), min(3, nt), replace=False)] if nt else []
        offene_q = [v for v in ordnung if v < n and v not in x_fest]
        aus = cp.zeros(1 << len(offene_q), cp.complex64); R = None
        for zs in range(1 << len(sk)):
            plan, W, offen, faktor = planen(adj, ordnung, phi, {c: (zs >> i) & 1 for i, c in enumerate(sk)}, fusion=fall % 2 == 1)
            if R is None or R.W < W: R = Rechner(W)
            R.lauf(plan); R.lesen(offen, aus, faktor)
        ist = cp.asnumpy(aus).astype(complex) / np.sqrt(2.0) ** N
        r = []
        for x in range(1 << len(offene_q)):
            idx = [0] * n
            for q, b in x_fest.items(): idx[q] = b
            for i, q in enumerate(offene_q): idx[q] = (x >> i) & 1
            r.append(ref[tuple(idx)])
        r = np.array(r); k = np.argmax(abs(r)); ph = r[k] / ist[k]
        fehler = np.max(abs(ist * ph - r)) / np.max(abs(r)); ok = fehler < 1e-5 and abs(abs(ph) - 1) < 1e-5
        falsch += not ok
        print(f'Fall {fall:2d}: n={n:2d} T={nt} offen={len(offene_q)} Schnitte={len(sk)} W={W} rel.Fehler={fehler:.1e} {"ok" if ok else "FALSCH"}')
    print('falsch:', falsch)
