# IBM's DCS64 task on one gaming GPU from 2020

This repository holds the samples, the audits and the code for classically sampling IBM's circuit `ibm_boston_dcs_nq64_depth73_checks12` (Quantum Advantage Tracker, [#245](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/245)) on a single NVIDIA GeForce RTX 3090 (24 GB, released 2020).

Qubitwerk · Coolblack GmbH · 4 and 5 December 2026 · https://qubitwerk.com/en/research#quantenrechner

Tracker submission: [#272](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/272)

## Results

![time and certified fidelity](figures/dcs64_time_fidelity.svg)

Every row is 1,389 samples, the number of IBM's post-selected shots.

| | time | fidelity (95 % lower bound) | linear XEB |
|---|---|---|---|
| IBM Heron r3 (#245) | 870 s | 0.349 | 0.390 ± 0.034 |
| 8 × NVIDIA H200 (#263) | 864 s | 0.908 | 1.009 ± 0.038 |
| **1 × RTX 3090, fast** | **759 s** | **0.579** | **0.628 ± 0.038** |
| **1 × RTX 3090, exact** | **1,935 s** | **0.994** | **1.035 ± 0.039** |

- **Time** runs from program start to the last saved sample. It includes compiling the GPU kernels. Graph and vertex order are prepared once beforehand.
- **Fidelity** is the lower bound at 95 % confidence from auditing every one of the 1,389 blocks. It uses the KL-Chernoff bound on the mean loss l = 1 − min(c, 1), where c = 2^(k/2)·|⟨v|a⟩|/‖v‖, as in #263. The bound on the fidelity is (1 − u)².
- **XEB** uses exact probabilities of the full circuit.

The machine is an Intel Core i9-10900K with 62 GiB RAM and one RTX 3090.

## Method

The sampler follows the uniform-prefix, conditional rank-width approach of [#263](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/263) (Qiu et al.) and [#249](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/249) (Renaud).

1. **Gadgets.** Every T gate becomes a magic-state ancilla. The enlarged Clifford circuit is turned into a graph state with an Aaronson–Gottesman tableau (`dcs_lab.py`).
2. **Prefix measured out.** For each sample, 44 output bits are drawn uniformly. Instead of keeping them as vertices, they are measured out in the tableau with forced outcomes. This leaves a reduced graph of 334 vertices with 20 open data bits (`messen_lab.py`, `graph_klein.py`). The structure does not depend on the prefix. Only the signs do, and they are affine in the prefix bits (`klein_affin.py`).
3. **Block of 2^20 amplitudes.** The amplitudes of all 2^20 completions are computed by rank-width dynamic programming along a linear vertex order. Vertex cuts split the work into slices (`plan_lab.py`).
4. **GPU kernels.** Consecutive steps are fused into groups of up to dimension 6. For every group, straight-line CUDA code is generated, with 64 entries held in registers (`gpu_jit.py`, grouping in `gpu_fusion.py`). The table is kept in half precision in memory, with a scale of 2^k per group, and computed in fp32. The run is memory-bandwidth bound at about 700–770 GB/s.
5. **Order search.** `ordnung_suche2.cpp` searches vertex orders and cuts by randomized local search with annealing. The cost is the memory traffic after optimal grouping, which is found by dynamic programming.
6. **Fast run.** The 3 earliest T gates are removed (`t_streichen.py`). Each removed gate keeps the strong branch of weight cos²(π/8) = 0.854. The ideal fidelity is therefore 0.854³ = 0.622, and the graph needs fewer slices. The audit compares every block with the full, exact circuit.

## Reproduce

You need an NVIDIA GPU with 24 GB, Python 3.12, numpy 2.0, cupy-cuda13x 14.2 and the CUDA 13 runtime.

```
cd data
export PYTHONPATH=../src
# fast run: without the 3 earliest T gates, all slices
python ../src/voll_lauf.py ohne3 orders/a3_4.txt run_fast 1389 2026120501 1389
# audit every block against the exact circuit
python ../src/pruef_lauf.py klein_offen orders/f_8.txt run_fast voll
python ../src/auswertung.py run_fast
# exact run (full circuit)
python ../src/voll_lauf.py klein_offen orders/ka_1.txt run_exact 1389 20261204 64
```

With the same seeds, the samples are identical to `results/`. The randomness of each sample comes from `default_rng([seed, i])`.

Code comments and identifiers are in German.

## Files

- `results/fast`, `results/exact`
  - `protokoll.json`: fixed before the run. It holds the seed, the audited samples and the SHA-256 of every program and data file.
  - `proben.jsonl`: the samples
  - `pruefung*.jsonl`: per-block audits
  - `auswertung.json`, `pruefung.json`, `schranke_doppelt.json`: summaries
  - logs
- `src`: the programs.
  - The fast run used exactly these files. The checksums in `results/fast/protokoll.json` match.
  - The exact run used earlier revisions of `voll_lauf.py`, `proben_lauf.py` and `gpu_jit.py`. Its `gpu_jit.py` is `src/history/gpu_jit_exact_run.py`, and the checksum matches. The later revisions only add optional switches.
  - `pruef_doppelt.py`: the double-precision audit of the exact run, run on a rented A100. Every block was bit-identical to the RTX 3090.
- `data`: reduced graphs, sign tables and orders.
- `circuits`: IBM's original circuit from #245 as a zip (the qasm has SHA-256 7a0b8aa6…73e5) and the circuit without the 3 earliest T gates.

## Limits

- This holds for this one task. It was solved classically before, on 8 H200 GPUs in 864 s (#263).
- IBM's tightened instance [#264](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/264) is still open.
- This is lab code, separate from the Qubitwerk simulator.

## License

Apache License 2.0, see `LICENSE`. Copyright 2026 Coolblack GmbH.

If you use this work, please cite: Qubitwerk (Coolblack GmbH), "IBM DCS64 on one RTX 3090", 2026, https://qubitwerk.com/en/research#quantenrechner
