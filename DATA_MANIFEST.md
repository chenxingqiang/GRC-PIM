# GRC-PIM data manifest

Index of the artifacts bundled with this release: figure PNGs, result JSON, the scripts that produced them, trained checkpoints and RTL weight ROMs. For an overview and commands, see [`README.md`](README.md).

Paths below are relative to `pim_predecoder/results/` unless they start with another directory. `{…}` lists alternatives and `s{N}` is the seed.

## Figures (`figures/`)

File numbers follow the manuscript.

| File | Content | Underlying data |
|------|---------|-----------------|
| `fig1.png` | System architecture | Drawing, no data |
| `fig2.png` | BER/SER under E2 strong drift, both code scales | `revision_n100k/recal/` |
| `fig3.png` | Read budget: error rate against read depth, calibrator gain against residual reach | `review_response/margin_summary.json` (from `grid/`, `persist/`) |
| `fig4.png` | Gate behaviour across E1–E5 (single-seed diagnostic) | `paper1024_E{1..5}_gemv_gated.json` |
| `fig5.png` | Hardware cost at two design points | `pim_predecoder/rtl/synth_area.json`, RTL cycle counts |
| `fig6.png` | ResNet-18 CIFAR-10 accuracy translation | `inference_accuracy.json` |

The scripts that draw the manuscript figures are not part of this release.

## Result file format

Experiment JSON files written by `experiments/gemv.py` share one shape: run settings at the top level (channel, seed, code scale, codeword budget, thresholds) and one entry per p_bit operating point under `rows`.

| Field in `rows[]` | Meaning |
|-------------------|---------|
| `p_bit` | Independent bit-flip probability of the operating point |
| `Bp_post`, `GEMV_post` | Post-decoding **symbol** error rate of B′ and of GRC-PIM as gated |
| `Bp_post_BER`, `GEMV_post_BER` | The same as **bit** error rates |
| `use_gemv` | Whether the gates admitted the correction |
| `drift_score`, `drift_score_sd` | Temporal-disagreement score and its across-block s.d. |
| `GEMV_gate` | Mean acceptance score ḡ |
| `GEMV_ungated_post`, `GEMV_ungated_post_BER` | Calibrator with both gates forced open; recorded by the runs for seeds 4–10 |
| `Maj_post*`, `Affine_post*` | Majority-vote and per-column LLR-scaling baselines |
| `resolution_floor` | Symbol-level counting floor; divide by two for BER (two bits per symbol) |

Older and smaller runs carry a subset of these fields. The manuscript reports BER at the 1024-symbol scale and SER at the 256-symbol scale. For seeds 1–3 an open gate means the gated value is also the ungated one; the single closed point among them (1024-symbol, seed 3, p_bit = 10⁻⁴) has its ungated value in `revision_n100k/recal/E2_1024_s3_n100k_td011_ungated_full.json`.

`pim_predecoder/result_data.py` aggregates these files across seeds; the README shows a short example.

## Headline E2 results (10 seeds × 100,000 codewords)

| Content | Files |
|---------|-------|
| 1024-symbol sweep, deployed thresholds | `revision_n100k/recal/E2_1024_s{1..10}_n100k_td011.json` |
| 256-symbol sweep, deployed thresholds | `revision_n100k/recal/E2_256_s{1..10}_n100k_td005.json` |
| Paired precision / prior-interface diagnostic (K=1024, seed 1, first E2 block, software BP; **not** ECC_TOP BER) | `revision_n100k/percodeword/paired_precision_diagnostic.json`, `pim_predecoder/scripts/paired_precision_diagnostic.py` |
| Same comparison on the first block of every published E2 stream (10 seeds × 5 p_bit × 2 scales), legacy V1 prototype (`int8_*`) and the released V2 fixed-point datapath (`v2_*`) against floating point | `revision_n100k/percodeword/precision_sweep/pps_{1024,256}_s{1..10}.json`, `summary.json`; `scripts/paired_precision_sweep.py`, `scripts/paired_precision_summary.py` |
| Per-codeword gate evaluation on the first 10,000 codewords of each published E2 stream (10 seeds × 5 p_bit, both scales); each decoded codeword carries B′, ungated, per-codeword-gated and single-read (cycle 0, T=1) error counts on the same reads | `revision_n100k/percodeword/pc_{1024,256}_s{1..10}.npz` + `.json`, `summary.json`, `summary_{1024,256}.json` |
| Synthesis against codeword size, each with the minimal symbol-index width | `pim_predecoder/rtl/synth_scale/synth_n{8,32,128,288,1088}.json` |
| Majority-vote and per-column scaling baselines | Columns of the two file sets above |
| Cycle-discounted fusion, ρ = 0.9, test sweep | `revision_n100k/wbp/E2_{256,1024}_s{N}_n100k_rho09.json`; see note |
| Linear head on the same 13 features, ungated | `revision_n100k/linear/E2_{256,1024}_s{1..10}_n100k_linear_ungated.json` |
| Linear head, gated diagnostic (seeds 1–3) | `revision_n100k/linear/E2_{256,1024}_s{1..3}_n100k_linear.json` |
| ResNet-18 accuracy translation | `inference_accuracy.json`, `inference_accuracy.csv` |

The `td011` / `td005` suffixes are the file names the runs were archived under and are kept as stable identifiers. Every file carries `drift_score_definition = "eq7_consecutive_cycle_disagreement"`: the drift scores were re-derived on the manuscript's Eq. (7) from the archived read streams (`scripts/replay_drift_eq7.py`, which checks each replay against the stored value before writing; the superseded `4·var` value is retained as `drift_score_legacy_var4`), and the band in force is the one recorded in `drift_score_threshold` / `drift_score_max` of each file (0.004–0.021 and 0.002–0.025), applied by `scripts/regate_results.py`. No gate decision of a reported experiment changed.

Note: dedicated ρ = 0.9 files exist for seeds 1–3 at the 1024-symbol scale and seeds 1–5 at the 256-symbol scale. For the other seeds there is no dedicated file: the discounted path is recorded in `revision_n100k/linear/E2_{scale}_s{N}_n100k_linear_ungated.json` as `Wbp_*` columns, with `wbp_rho` at the top level. `wbp_formal()` in `pim_predecoder/result_data.py` resolves the file for each seed.

## Threshold calibration and gate analyses

| Content | Files |
|---------|-------|
| Held-out validation sweep (evaluation seeds 101–103; matched, weak and i.i.d. channels) | `revision_n100k/calib/val_{256,1024}_{matched,weak,iid}_s{1..3}.json`, `run_calib.sh` |
| Drift-band placement and exact τ_d sensitivity | `revision_n100k/calib/place_thresholds.py` |
| τ_g sensitivity | `revision_n100k/calib/tau_g_sensitivity.py`, `tau_g_sensitivity.json` |
| Held-out cycle-discount grid (ρ ∈ {0.9, 0.75, 0.5, 0.25}) | `revision_n100k/wbp/calib/wbp_calib_{256,1024}_s{1..3}_rho*.json` |
| Drift-score spread at per-codeword granularity | `revision_n100k/ood/granularity/` |
| E1–E5 gate diagnostic (seed 1, 800 codewords, drift threshold 0.015) | `paper1024_E{1..5}_gemv_gated.json` |
| E5 with both gates forced open (3 seeds, both scales) | `revision_n100k/nogate/nogate_{256,1024}_s{1..3}.json`, `run_nogate.sh` |
| Drift-rate sweep at the 1024-symbol scale (3 seeds) | `revision_n100k/drift_sweep/`, `run_drift_sweep.sh` |
| Model seed × data-stream seed cross evaluation | `revision_n100k/crossed/`, `run_crossed.sh` |
| Component-level gate ablation | `ablation/` |

## Robustness checks

| Content | Budget | Files |
|---------|--------|-------|
| Decoder strength: 3, 8 and 15 BP iterations | 10,000 codewords per seed, seeds 1–3 | `decoder_strength/`, `run_decoder_strength.sh` |
| Correlation-aware likelihood baselines, E6 (histogram/ordered LUT, temperature, GRC ungated) | K=3 10k codewords/seed (10 blocks), K=2/4 5k/seed (5 blocks), 3 seeds; pooled counts + hierarchical paired bootstrap | `experiments/e6_correlation_baselines.py`, `scripts/aggregate_e6.py`, `scripts/audit_e6.py`, `results/revision_n100k/e6/{summary.json,audit.json,blocks/}` |
| E6 full headline: 10 seeds x 100k, K=3, both channels | hist-LUT 4.49x/2.42x vs GRC 1.79x/1.46x; pooled + hierarchical paired bootstrap | `experiments/e6_correlation_baselines.py`, `scripts/e6_report.py`, `results/revision_n100k/e6_full/{summary.json,pairwise_comparison.csv,per_seed.csv,per_block.csv,calibration_metrics.csv,audit.json,blocks/}` |
| E6 matched LUT-training diagnostic (the residual is not retrained) | Original-K2 / Stationary-K2 / Stationary-K3, 3 seeds x 5,000 cw, tables re-fitted on test channel; the only E6 runs with per-block 15-bin ECE | `results/revision_n100k/e6_final/matched/`, `results/revision_n100k/e6_final/consistency_audit.json` |
| Device-calibrated channel cross-check (needs `aihwkit` 1.1.0; programming, retention-drift and 1/f read noise enabled) | 20,000 codewords per seed, seeds 1–3 | `revision_n100k/ood/aihwkit/`, `run_aihwkit.sh` |
| Neural belief-propagation decoder on the same B′ prior (800 training steps) | 20,000 codewords per seed, seeds 1–3 | `revision_n100k/nbp/neural_bp_{1024,256}_s{1..3}_st800.json`, `aggregate_nbp.py` |
| Read-budget grid (T × drift persistence), receiver flip-rate and row-burst robustness, held-out acceptance screen | 20,000 codewords per seed, seeds 1–3 (screen: 4,000 codewords, seeds 1–10) | `review_response/{grid,pmis,persist,burst,screen}/`, `run_grid.sh`, `run_grid_extra.sh`, `run_robustness.sh`, `aggregate.py`, `margin_analysis.py`, `margin_summary.json` |
| Calibrator variants against drift persistence (training across persistences; raw reads as features) | 20,000 codewords per seed, seeds 1–3 | `review_response/mixed/`, `run_mixed.sh`, `aggregate_mixed.py`, `mixed_summary.json` |
| Read-order reversal and per-event-class errors for the raw-read variant (shows its extra gain is a read-window artefact) | 4,000 codewords per seed, seeds 1–3 | `review_response/order_diagnostic.py`, `order_diagnostic_s{1,2,3}.json`, `aggregate_order.py`, `order_summary.json` |
| Stationary channel (drift start drawn from [−(K−1), T)): retrained 13-feature and raw-read models, transfer of the default-channel models, and the paired read-order check | 20,000 codewords per seed (check: 4,000), seeds 1–3 | `review_response/stationary/`, `run_stationary.sh`, `run_ablation.sh`, `aggregate_stationary.py`, `stationary_summary.json`, `order_diagnostic_stationary_s{1,2,3}.json`, `order_summary_stationary.json` |
| Read-depth sweep, T = 2…6 | 2,000 codewords per seed, seeds 1–3 | `supplementary/tsweep/T{T}_s{S}.json`, `supplementary/tsweep_summary.json` |
| Feature-group dropout | 2,000 codewords, seed 1 | `supplementary/feature_dropout_1024.json` |
| Area-projection sensitivity | From synthesis output | `area_sensitivity/compute_area_sensitivity.py` |

E6 `reproducibility_manifest.json` records the commit at which the report was generated. The block files record their full channel/seed configuration but do not embed the commit that generated them; that generation commit is not recoverable from the archives, and the earlier claim that it was recorded per block has been withdrawn. A later report commit over unchanged block files (their SHA256 are listed) is expected, not a provenance gap. Pattern-support and backoff statistics are produced by `scripts/audit_e6.py` from its own draws, not from the ten-seed blocks: a 2,000-codeword draw (seed 909) for the support counts and an independent 1,000-codeword draw (seed 9001) for the backoff rate; the ten-seed archives store no per-pattern counts.

The device-calibrated cross-check replaces the noise physics with a third-party model. It is a model-to-model transfer and does not substitute for measured device data.

## Earlier and exploratory runs

The remaining files under `pim_predecoder/results/` are kept for provenance and are **not** behind the numbers summarised in the README. They use smaller codeword budgets, three seeds or earlier threshold settings:

- top-level `E1*.json`, `E2_gemv_gated*.json`, `E5_*.json` and `paper1024_E2_s{2,3}_gemv_gated.json`;
- `baselines/`;
- `revision_n100k/E2_{256,1024}_s{1..3}_n100k.json` (100,000 codewords before the drift band was recalibrated);
- `revision_n100k/ood/ood_1024_C*` and `id_1024_bandpass_s*` (a conductance-channel gate study);
- `supplementary/threshold_sensitivity_1024.json` (a 2,000-codeword threshold sweep).

Do not mix their values with the ten-seed results.

## Hardware data

| Content | Files |
|---------|-------|
| Logic-only synthesis with the per-symbol buffers left as memory macros, and the buffer-cost summary (assumed bit area, no memory compiler) | `pim_predecoder/rtl/run_synth_mem.sh`, `synth_mem_report.py`, `synth_mem_summary.py`, `pim_predecoder/rtl/synth_mem/` |
| Synthesis area report of the 8-symbol tile at the RTL's default parameters (4-bit symbol index: 22,435 cells; `synth_scale/synth_n8.json` uses a 3-bit index: 21,026 cells) and the script that produces both | `pim_predecoder/rtl/synth_area.json`, `pim_predecoder/rtl/run_synth.sh` |
| Throughput testbenches (sequential and pipelined datapath) | `pim_predecoder/rtl/TestBench/GEMV_LANES_TB.v`, `GEMV_PIPE_TB.v` |
| Exported INT8 weight ROMs | `pim_predecoder/rtl/Weights/*.hex`, `quant_meta.json` |
| Cosimulation stimulus and golden vectors | `pim_predecoder/rtl/cosim*/` |

The bundled ROMs are exported from the 1024-symbol seed-1 E2 checkpoint. Area figures are projections from synthesis cell area; no place-and-route, timing closure or switching-activity power analysis was performed.

## Checkpoints (`pim_predecoder/_cache/`)

| Pattern | Content |
|---------|---------|
| `gemv_k1024_*_T4_d5e-03_b5e-03_s600_bs48_h24_seed{1..10}.pt` | 1024-symbol GEMV calibrators behind the headline sweep |
| `gemv_k256_*_T4_d5e-03_b5e-03_s900_bs128_h24_seed{1..10}.pt` | 256-symbol GEMV calibrators behind the headline sweep |
| `affine_*`, `linear_*` | Per-column scaling and linear-head baselines |
| `*_d0e+00_b0e+00_*`, `*_d5e-04_b1e-03_*` | Models trained on the i.i.d. and weak-drift channels (E1, E3–E5, validation) |
| `*_T{2,3,5,6}_*` | Read-depth sweep |
| `resnet18_cifar10_int8.pt` | ResNet-18 used by `bench_inference.py` |

Naming: `{model}_k{K}_n{N}_r{rate}_T{cycles}_d{p_drift}_b{p_row_burst}_s{steps}_bs{batch}[_h{hidden}]_seed{S}.pt`. An experiment reuses a checkpoint only when all of these settings match; otherwise it trains and caches a new one.

## Required to re-run

- `deps/NBLDPC_PIM/DAC_TEST/`: the GF(3) parity-check and generator matrices, vendored.
- `pim_predecoder/_cache/`: checkpoints, or pass `--force_train` to retrain.
- CIFAR-10 for `bench_inference.py`: downloaded by torchvision on first use; not bundled.

## Not bundled

Manuscript sources and PDFs, manuscript plotting scripts, patent materials, peer-review correspondence, run logs, and the CIFAR-10 dataset.

## License

[MIT](LICENSE). `deps/NBLDPC_PIM/` follows its upstream terms.
