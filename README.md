# GRC-PIM

**Gated Residual Calibration for soft-decision error correction in RRAM processing-in-memory (PIM).**

Public code, RTL and result data for the manuscript
*GRC-PIM: Gated Residual Calibration of Multi-Cycle Soft Information for Error Correction in Processing-in-Memory*.

GRC-PIM results are simulations or synthesis-based projections, not measurements of fabricated GRC-PIM silicon. The decoder reference in Figure 5 is a published 40 nm measurement.

**Start here:** [Check the published numbers](#check-the-published-numbers) without installing PyTorch, [install the simulator](#install) to run experiments, or [browse the figure and data index](DATA_MANIFEST.md).

## What it does

RRAM PIM arrays suffer conductance drift, which correlates the errors of repeated reads. GRC-PIM sits between the PIM readout and a GF(3) NB-LDPC channel decoder:

```
PIM readout (T = 4 cycles) → B′ soft-LLR product → gated GEMV residual → GF(3) BP decoder
```

- **B′** fuses the T reads into a per-symbol log-likelihood vector. It needs no training and is the default path.
- **GEMV residual calibrator**: a 425-parameter floating-point model (13 features per symbol) that adds a clipped correction to B′.
- **Gate**: the correction is applied only when the temporal-disagreement (drift) score lies inside a calibrated band, τ_d ≤ d_global ≤ τ_d^max, **and** the mean acceptance score clears its threshold, ḡ ≥ τ_g. Otherwise the algorithm returns B′. In the fixed-point RTL a closed gate returns the integer anchor at the block output, and the downstream ECC mux selects the buffer priors.

Deployed thresholds:

| Scale | τ_d | τ_d^max | τ_g |
|-------|-----|---------|-----|
| 1024-symbol, rate 16/17 | 0.004 | 0.021 | 0.6 |
| 256-symbol, rate 8/9 | 0.002 | 0.025 | 0.6 |

The drift score is the consecutive-cycle bit-disagreement rate of Eq. (7) in the manuscript, the one definition shared by `global_drift_score`, the RTL `DRIFT_DETECTOR_CODEWORD` and its Python model (checked under every cycle permutation by `tests/test_cosim.py::test_drift_score_python_rtl_permutations`). The drift band was placed on held-out validation streams (evaluation seeds 101–103) with `results/revision_n100k/calib/place_thresholds.py --propose`. τ_g is a fixed design value.

## Results at a glance

E2 (matched strong drift), 10 seeds, 100,000 codewords per seed, 3 BP iterations, at p_bit = 5×10⁻³:

| Scale | B′ → GRC-PIM | Gain | Seeds admitted by the gates |
|-------|--------------|------|-----------------------------|
| 1024-symbol | BER 3.92×10⁻³ → 2.19×10⁻³ | 1.79 ± 0.08× | 10/10 |
| 256-symbol | SER 2.00×10⁻³ → 9.30×10⁻⁴ | 2.17 ± 0.13× | 10/10 |

Read these with their limits:

- **The gate has an in-distribution cost.** Over the five-point p_bit sweep it admits 46 of 50 seed × operating-point combinations at the 1024-symbol scale and 38 of 50 at the 256-symbol scale. A rejected combination returns B′ (gain exactly 1). Averaged over the sweep, the deployed gain is 1.79 ± 0.20× and 1.85 ± 0.45×; with both gates forced open it is 1.86 ± 0.09× and 2.12 ± 0.08×, and the calibrator improves on B′ at all 100 combinations.
- **Under mismatch (E5, i.i.d.-trained model on strong drift)** the acceptance gate rejects the correction at every tested point and the output equals B′. Ungated, the mismatched model costs 2.1–4.1% in SER at the 256-symbol scale for p_bit ≥ 10⁻³ and is neutral at the 1024-symbol scale.
- **Codeword risk depends on the denominator.** The headline tables use one floating-point decision per seed and operating point. In the codeword replay at K=256, p_bit=10⁻⁴, seven of ten seeds admit every word: coverage and seed-mean leakage are both 70%, yet 511 of 543 harmful corrections are admitted (94.1% pooled leakage). The score is not a calibrated estimate of individual risk. Supplementary Table S16 reports both estimators.
- **Four reads cost four reads.** Against the T=1 control on the same software channel and decoder (not the chip’s ADC lookup), B′ alone is worth 1.8–2.1× (1024 BER) and 5.1–10.4× (256 SER); the whole chain is 3.8 ± 0.9× and 24 ± 16× at p_bit = 5×10⁻³, for 4× the readout time and energy.
- **Simpler fusions fall short.** A per-cycle discount (ρ = 0.9) gains 1.03–1.04×, and a linear head on the same features recovers roughly half of the GEMV gain.
- **The fixed-point RTL reproduces the floating-point error rates.** The released datapath (`pim_predecoder/hw/fixed_point.py`, `rtl/INT8_GEMV_MLP.v`) keeps int8 LLR lanes in 1/2-nat units, folds the feature divisors into INT8 weights, requantises int32 accumulators, uses 256-entry tanh/sigmoid look-ups and applies the gate-scaled residual. On the first block of every published E2 stream (100 blocks, 200,000 codewords; `results/revision_n100k/percodeword/precision_sweep/`, columns `v2_*`) its pooled bit-error counts are within 0.1 % / 1.1 % (anchor) and 2 % (gated output) of floating point at the 1024- / 256-symbol scales; drift decisions agree on every word and acceptance decisions on 97.9 % / 99.4 %. The RTL is bit-exact with the model (`tests/test_cosim.py`). An earlier INT8 prototype (`rtl/Weights_v1`, `hw/legacy_int8.py`) did not implement the algorithm (its residual was 14–15× the anchor); `scripts/paired_precision_diagnostic.py` and `run_precision_sweep.sh` document both. These are software-decoder results on integer priors, not ECC_TOP BER.
- **The noise model is phenomenological**: bit-level injection with parameters chosen for order-of-magnitude consistency with published RRAM data, not fitted to devices.

Per-point values are in the result files indexed by [`DATA_MANIFEST.md`](DATA_MANIFEST.md).

## Check the published numbers

From the directory containing `figures/` and `pim_predecoder/`, run the following with Python 3.14. It reads the bundled JSON using only the standard library: no training, downloads or RTL tools. Each gain is the mean of ten **per-seed** B′/GRC-PIM ratios, not the ratio of two mean error rates.

```bash
python3 - <<'PY'
from pim_predecoder.result_data import aggregate_1024_e2, aggregate_256_e2, row_at_p

for metric, sweep in (("1024 BER", aggregate_1024_e2), ("256 SER", aggregate_256_e2)):
    row = row_at_p(sweep(), 5e-3)
    print(f"{metric}: gain {row.gain_seed_mean:.2f}x; gate open {row.n_open}/{row.n_seeds}")
PY
```

Expected output:

```text
1024 BER: gain 1.79x; gate open 10/10
256 SER: gain 2.17x; gate open 10/10
```

The paired single-read control (Supplementary Table S18) and the per-codeword gate study (Supplementary Tables S16–S17) read the same way, also from the standard library:

```bash
python3 - <<'PY'
import json
from pim_predecoder.result_data import PERCODEWORD, single_read_summary

for scale in (1024, 256):
    r = next(x for x in single_read_summary(scale) if abs(x["p_bit"] - 5e-3) < 1e-12)
    print(f"{scale}: T=1 {r['T1_mean']:.2e}  B' {r['T4_mean']:.2e}  GRC-PIM {r['stream_mean']:.2e}"
          f"  (T=1 / GRC-PIM per seed {r['ratio_stream_mean']:.1f} +- {r['ratio_stream_std']:.1f}x)")
    a = json.loads((PERCODEWORD / f"summary_{scale}.json").read_text())["5e-03"]
    print(f"      per-codeword gate: coverage {a['coverage_percw'][0]:.3f}, "
          f"P(accept|harmful) {a['harmful_leakage'][0]:.3f}, worst +{a['worst_cw_excess_bits_max']} bits")
PY
```

Expected output:

```text
1024: T=1 8.10e-03  B' 4.14e-03  GRC-PIM 2.28e-03  (T=1 / GRC-PIM per seed 3.8 +- 0.9x)
      per-codeword gate: coverage 0.995, P(accept|harmful) 0.991, worst +8 bits
256: T=1 1.28e-02  B' 2.04e-03  GRC-PIM 8.96e-04  (T=1 / GRC-PIM per seed 24.0 +- 16.4x)
      per-codeword gate: coverage 0.924, P(accept|harmful) 0.929, worst +8 bits
```

## Install

To **rerun** the experiments and tests, create a Python 3.14 virtual environment from this same directory. On Linux or macOS:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r pim_predecoder/requirements.txt -r pim_predecoder/requirements-dev.txt
```

`requirements.txt` is the runtime set. `requirements-dev.txt` adds pytest and matplotlib; it does not include the runtime packages, so install both.

The GF(3) matrices and reference decoder RTL are vendored as regular files under `deps/NBLDPC_PIM/`. No submodule step is needed.

Optional tools:

| Tool | Needed for |
|------|------------|
| Icarus Verilog (`iverilog`, `vvp`) | RTL cosimulation tests and testbenches |
| `yosys` and the Nangate45 liberty file | Re-running the area synthesis (`pim_predecoder/rtl/run_synth.sh`) |
| `aihwkit` | Only the device-calibrated channel cross-check (`--channel aihwkit`). It may not provide wheels for the Python version used above; install it in a separate virtual environment and set `AIHW_PY` to that interpreter. The import is lazy, so nothing else needs it. |

## Quick check

```bash
python3 -m pim_predecoder.scripts.smoke
python3 -m pytest pim_predecoder/tests -m "not rtl"
python3 -m pytest pim_predecoder/tests -m rtl        # needs iverilog and vvp
```

`make -C pim_predecoder test-fast` and `test-rtl` wrap the same pytest commands. They use the active environment’s `python3` by default.

## Figures

The six PNGs in [`figures/`](figures/) are numbered as in the manuscript.

### Fig. 1: system architecture

![Fig. 1: GRC-PIM system architecture](figures/fig1.png)

| Block | Code |
|-------|------|
| Multi-cycle PIM noise (E1–E5) | `pim_predecoder/core/noise3d.py` |
| Encode and GF(3) BP decode | `pim_predecoder/core/codec.py` |
| B′ soft-LLR, GEMV calibrator and gates | `pim_predecoder/core/gemv_calibrator.py` |
| H/G matrices | `deps/NBLDPC_PIM/DAC_TEST/` |
| RTL reference | `pim_predecoder/rtl/`, `pim_predecoder/hw/` |

### Fig. 2: error rates under E2 strong drift

![Fig. 2: BER and SER under E2 strong drift](figures/fig2.png)

Ten-seed sweep at both code scales with the deployed thresholds. Filled squares mark points where all ten seeds are admitted; light squares mark points where the acceptance gate closes some seeds; open diamonds show the calibrator with both gates forced open.

Data: [`revision_n100k/recal/`](pim_predecoder/results/revision_n100k/recal/). The [headline check](#check-the-published-numbers) reads these files.

### Fig. 3: read budget against the calibrator

![Fig. 3: error rate against read depth, and calibrator gain against residual reach](figures/fig3.png)

A drift event that inverts one bit of a column in k of the T reads moves the B′ margin between the stored symbol and the wrong one by L·(T − 2k), with L = ln((1−p)/p). B′ is right while k < T/2, tied at T/2 and wrong beyond it. On ten measured cells (1024 symbols, p_bit = 5×10⁻³, 20,000 codewords per seed, three seeds) the calibrator adds nothing where no event inverts a majority of the reads (gain 0.87–1.00×), and elsewhere its gain orders with the reach of the bounded residual: 1.25–1.30× at a reach of 0.23–0.25, 1.49–1.87× at 0.38, and 5.7 ± 0.6× at 0.76.

Two consequences. With drift that holds a column for three reads, as in the training channel, **six reads of B′ alone are about 17× more accurate than four reads with the calibrator**, at 1.5× the read cost. With drift that holds for five reads, more reads help B′ little and a calibrator trained on that channel keeps a 1.25–1.49× gain. The calibrator is worth its area when read depth is fixed or drift outlasts half the read window.

Data and scripts: [`review_response/`](pim_predecoder/results/review_response/) (`run_grid.sh`, `run_grid_extra.sh`, `margin_analysis.py`). The same directory holds the robustness sweeps (receiver flip-rate mismatch, row-burst rate, drift persistence), the held-out acceptance screen and the calibrator variants. A variant that adds the raw reads to the features scores 3.22 ± 0.18× at four reads there, but that is an artefact of the simulated read window (drift events start inside it, so early reads are more reliable): with the read order reversed it gains 1.83 ± 0.12×, the same as the published 13-feature model (`order_diagnostic.py`). On a stationary channel, where a drift event may already be in progress at the first read (`--drift_pre_window`), models retrained on it gain 1.47 ± 0.04× (13 features) and 1.79 ± 0.07× (raw reads), and the raw-read gain does not change with read order (1.72 ± 0.10×); two probes (eight order-invariant columns of the same parameter count, 1.59 ± 0.07×; adjacent-cycle transition indicators, 1.65 ± 0.05×) lie between the 13-feature and raw-read models, so the advantage is shared between added capacity and the position of the changes (`run_stationary.sh`, `run_ablation.sh`).

The held-out calibration of cycle-discounted fusion (Supplementary Fig. S2) is in [`revision_n100k/wbp/calib/`](pim_predecoder/results/revision_n100k/wbp/calib/): the mean gain falls from 1.03× at ρ = 0.9 to 0.51× at ρ = 0.25 at the 1024-symbol scale, and from 1.04× to 0.24× at the 256-symbol scale. On the 100,000-codeword test sweep, ρ = 0.9 gains 1.034 ± 0.014× and 1.036 ± 0.045×; `wbp_formal()` reads dedicated files where available and the columns of the same-seed linear runs otherwise.

### Fig. 4: gate behaviour across E1–E5

![Fig. 4: gate behaviour across E1–E5](figures/fig4.png)

| ID | Train / test channel | Role |
|----|----------------------|------|
| E1 | weak / weak | Matched weak drift |
| E2 | strong / strong | Matched strong drift; every headline number refers to it |
| E3 | weak / i.i.d. | Fitted drift absent at test time |
| E4 | i.i.d. / i.i.d. | No temporal correlation to exploit |
| E5 | i.i.d. / strong | Mismatch; the case the acceptance gate exists for |

Channels are (p_drift, p_row_burst) per cycle: strong (5×10⁻³, 5×10⁻³), weak (5×10⁻⁴, 1×10⁻³), i.i.d. (0, 0).

This figure is a **single-seed diagnostic**: 1024-symbol scale, seed 1, 800 codewords, p_bit = 5×10⁻³, with a diagnostic lower drift threshold of 0.015 rather than the deployed band. Only E2 passes both gates (2.08× at this budget, which must not be compared with the ten-seed 1.79×). In E5 the drift score clears the threshold but the acceptance gate rejects the correction, so GRC-PIM equals B′.

```bash
python3 - <<'PY'
import json
from pathlib import Path
for s in ["E1", "E2", "E3", "E4", "E5"]:
    j = json.loads(Path(f"pim_predecoder/results/paper1024_{s}_gemv_gated.json").read_text())
    r = next(x for x in j["rows"] if x["p_bit"] == 5e-3)
    print(f"{s}: drift={r['drift_score']:.4f} gate={r['use_gemv']} "
          f"BER {r['Bp_post_BER']:.4g} -> {r['GEMV_post_BER']:.4g}")
PY
```

### Fig. 5: hardware cost

![Fig. 5: hardware cost at two design points](figures/fig5.png)

Two design points are reported because the area target (0.05 mm²) and the decoder's per-codeword latency (about 15 μs) are not met together.

| Metric | Config A: minimum area | Config B: throughput-matched |
|--------|------------------------|------------------------------|
| Datapath | 1 INT8 MAC, sequential (V2 fixed-point) | 3-stage pipeline, 280 multipliers as built (199 if time-shared) |
| Cycles per symbol (RTL simulation) | 401 | 2 in steady state |
| MLP compute time per K=1024 codeword from core cycles at an assumed 200 MHz | 2181 μs (145× the decoder) | 10.9 μs (0.73×) |
| Area, 28 nm projection (8-symbol tile) | 0.027 mm² | 0.20–0.23 mm² shared; 0.26 mm² as built |
| Area, 40 nm projection (8-symbol tile) | 0.054 mm², 6.7% of the decoder | 0.40 mm², 50% |

The serial top at full codeword size projects to 0.75 / 2.77 mm² at 40 nm for N=288 / 1088 (both synthesised). The 10.9 μs figure is derived from the pipelined MLP core's steady-state rate, not the top's end-to-end latency; the external ECC prior mux is not in the synthesis top.

Area is `yosys` cell area against the open Nangate45 library, projected to the target node with an assumed 60% placement utilisation. No place-and-route or timing closure was performed, and 200 MHz is an assumed clock. Power is an analytical estimate for Config A only (about 0.4–0.8 mW active) and is not characterised for Config B. The decoder reference is the 40 nm prototype of Shi et al.

Code: `pim_predecoder/rtl/` (RTL, testbenches, `run_synth.sh`, `synth_area.json`) and `pim_predecoder/hw/`. Commands are in [`pim_predecoder/README.md`](pim_predecoder/README.md).

### Fig. 6: workload-scale accuracy translation (ResNet-18, CIFAR-10)

![Fig. 6: ResNet-18 CIFAR-10 accuracy translation](figures/fig6.png)

The key above the plot lists the E1–E5 scenarios with E2 highlighted: both coded curves use E2 error rates at every noise level.

This is a **two-stage translation, not an end-to-end run**. INT8 weights receive independent bit flips at the ten-seed mean post-decoding BER of each 1024-symbol E2 pipeline; the raw reference is flipped at p_bit alone, without drift or bursts. Error correlation and the GF(3)-symbol to INT8 mapping are discarded, so the percentage points are indicative.

At p_bit = 5×10⁻³: raw reference 71.8%, B′ + decoder 77.9%, GRC-PIM 86.6% Top-1 (clean INT8 reference 91.5%; 10 weight-corruption realisations per point). GRC-PIM is above B′ + decoder at all five tested points, and below the raw reference at the three lowest p_bit values, where the raw reference sees a milder channel.

The benchmark and its trained INT8 checkpoint are included; CIFAR-10 is not. The first run downloads CIFAR-10 through torchvision into `data/` at the repository root:

```bash
python3 -m pim_predecoder.bench_inference --n_seeds 10
```

This rewrites `pim_predecoder/results/inference_accuracy.json` and `.csv`.

## Reproduction ladder

| Level | Goal | How |
|-------|------|-----|
| 0 | Environment works | Quick check above |
| 1 | Inspect the bundled numbers | Snippets above; file index in [`DATA_MANIFEST.md`](DATA_MANIFEST.md) |
| 2 | Re-run one E2 point from a bundled checkpoint | Command below |
| 3 | Re-run the reported sweeps | `run_*.sh` scripts next to each result set; `experiments.gemv` per seed |
| 4 | RTL cosimulation and synthesis | [`pim_predecoder/README.md`](pim_predecoder/README.md) |

Level 2, one 1024-symbol E2 point at a reduced 2,000-codeword budget with the deployed thresholds:

```bash
python3 -m pim_predecoder.experiments.gemv \
  --matrix_info 1024 --matrix_rate 16_17 \
  --train_steps 600 --train_batch 48 --seed 1 \
  --n_codewords 2000 --p_bits 5e-3 \
  --drift_score_threshold 0.004 --drift_score_max 0.021 --model_gate_threshold 0.6 \
  --out_json E2_1024_s1_check.json --label E2_check
```

With these training arguments the seed-1 checkpoint in `pim_predecoder/_cache/` is reused; other values train a new model. A 2,000-codeword run will not reproduce the 100,000-codeword figures exactly.

Level 3 is expensive: the headline tables are 10 seeds × 5 operating points × 100,000 codewords per code scale. Each result JSON records the channel, seed, scale and threshold settings of the run that produced it. Bit-identical regeneration across machines, thread counts or library versions is not guaranteed.

## Using this repository

GRC-PIM is a reliability layer between PIM readout and a soft-decision decoder, not an inference framework.

| Direction | Entry point |
|-----------|-------------|
| ECC algorithm research: sweep p_bit, code scale, gates and baselines | `pim_predecoder/experiments/gemv.py`, `pim_predecoder/experiments/ablation.py` |
| Noise and drift studies: E1–E5, drift-rate sweep, threshold placement | `pim_predecoder/core/noise3d.py`, `pim_predecoder/results/revision_n100k/` |
| RTL integration: INT8 weight export, cosimulation with the NB-LDPC decoder RTL | `pim_predecoder/hw/`, `pim_predecoder/cosim/`, `pim_predecoder/rtl/` |
| System co-design: off-chip feature construction against on-chip GEMV and gating | [`pim_predecoder/hw/FEATURE_OFFLOAD.md`](pim_predecoder/hw/FEATURE_OFFLOAD.md) |
| Porting to another memory technology | Retrain on a new noise model and recalibrate all three thresholds |

`FEATURE_OFFLOAD.md` records a deliberate boundary: the 13 per-symbol features are built off-chip and streamed on `FEAT_IN`, while the RTL implements B′ accumulation, the drift score, the INT8 MLP and LLR output. Read it before integrating the RTL; skip it for Python-only simulation.

## Repository layout

```
.
├── README.md, DATA_MANIFEST.md, LICENSE, CITATION.cff
├── figures/                  # fig1.png … fig6.png
├── pim_predecoder/
│   ├── core/                 # codec, noise models, GEMV calibrator and gates
│   ├── experiments/          # gemv.py, ablation.py
│   ├── hw/ cosim/ rtl/       # hardware models, cosimulation, Verilog, synthesis script
│   ├── bench_inference.py    # ResNet-18 accuracy translation
│   ├── result_data.py        # aggregation of the bundled result files
│   ├── results/              # result JSON and the scripts that produced them
│   ├── _cache/               # trained checkpoints
│   └── tests/
└── deps/NBLDPC_PIM/          # vendored GF(3) matrices and reference decoder RTL
```

Not included: the manuscript sources and PDFs, the manuscript plotting scripts, patent materials, peer-review correspondence, and the CIFAR-10 dataset.

## Citation, license and third-party material

Cite the GRC-PIM manuscript and this software; metadata is in [`CITATION.cff`](CITATION.cff). The project is released under the [MIT License](LICENSE).

`deps/NBLDPC_PIM/` is redistributed unchanged from [NBLDPC_PIM](https://github.com/carabdis/NBLDPC_PIM) (Shi et al.); follow the upstream terms for that directory. CIFAR-10 and `aihwkit` are third-party and obtained separately.

---

## E6 — correlation-aware likelihood baselines

Same multi-cycle reads, same GF(3) BP decoder; methods: B′, temperature-scaled B′, order-invariant histogram LUT (35 states), ordered LUT (256 states, hierarchical backoff), and the GRC residual with its external block-level abstention off (the learned per-symbol multiplier g(x) inside the residual mapping is retained; this is not a g(x)=1 ablation). NLL and Brier are pooled from per-block sums; ECE is available only for the matched diagnostic (the full-scale blocks predate the field, so it is reported as NA there, never as a block-mean substitute). Full headline: K=3, ten seeds, 10^5 codewords/seed (50 blocks of 2,000), original and stationary channels.

```bash
python3 -m pim_predecoder.experiments.e6_correlation_baselines \
  --channel original --test-k 3 --seed 1 --n-codewords 100000 --block-size 2000 \
  --out pim_predecoder/results/revision_n100k/e6_full/blocks/e6_original_K3_s1.json
python3 -m pim_predecoder.scripts.e6_report \
  --glob 'pim_predecoder/results/revision_n100k/e6_full/blocks/e6_*.json' \
  --outdir pim_predecoder/results/revision_n100k/e6_full
```

Result (pooled integer counts, hierarchical paired bootstrap): original K=3 histogram LUT 4.49x [4.30,4.69] vs GRC 1.79x [1.75,1.84]; stationary 2.42x [2.35,2.50] vs 1.46x [1.43,1.48]. A matched-training diagnostic is under `revision_n100k/e6_final/matched/`; see `e6_final/consistency_audit.json` for denominators and isolation.
