# GRC-PIM Hardware Reference (Verilog)

Pre-silicon RTL aligned with `deps/NBLDPC_PIM` tape-out conventions:

| Module | Role |
|--------|------|
| `GRC_LLR_LUT.v` | `LLR_READ_LUT` (per-read candidate log-likelihoods, `-dist * PENALTY` in 1/2-nat units; used by the top) plus the decoder's own `GRC_MESSAGE_TRANS` / `B_PRIME_ACCUM` kept for reference |
| `DRIFT_DETECTOR.v` | Global temporal bit-disagreement score (Q16) + `GRC_DUAL_GATE` |
| `INT8_GEMV_MLP.v` | 425-param fixed-point GEMV MLP (13→24→3 + gate), V2: int32 accumulators, three `(M, n)` requantisers, 256-entry tanh and sigmoid look-ups, gate-scaled residual on int8 LLR lanes. `GEMV_MLP_CORE` (sequential, `LANES`/`PIPE`) and the 3-stage symbol pipeline `GEMV_MLP_PIPE` (`ROWS_PER_CYCLE`); bit-exact with `hw/fixed_point.py` |
| `GRC_PIM_TOP.v` | Top integration: per-read LUT → 12-bit lane accumulate → max-normalised int8 anchor → optional GEMV residual → NB-LDPC prior LLR. `PENALTY` input (11 at p_bit = 5e-3) sets the LLR scale |
| `LLR_INT8_TO_ECC3.v` | Adapter to the decoder's 3-bit priors: arithmetic shift by `SHIFT` (1: 1/2-nat lanes → 1-nat), then saturate to [-4, 3] |

Python companions:

| File | Role |
|------|------|
| `pim_predecoder/hw/llr.py` | Simulation LLR front-end matching Verilog LUT |
| `pim_predecoder/hw/fixed_point.py` | V2 fixed-point golden model and exporter (anchor LUT, requantised MLP, LUTs) |
| `pim_predecoder/hw/simulate.py` | Cycle-level model of the top (anchor path, dual gate) around the golden model |
| `pim_predecoder/hw/export_weights.py` | PyTorch checkpoint → V2 `.hex` ROMs (hidden scale calibrated on a training-channel draw) |
| `pim_predecoder/hw/legacy_int8.py` | The superseded V1 prototype (`rtl/Weights_v1`), kept for the paired diagnostics that document its failure |

## Generate weight ROMs

```bash
python3 -m pim_predecoder.hw.export_weights \
  --checkpoint pim_predecoder/_cache/gemv_k1024_n1088_r16_17_T4_d5e-03_b5e-03_s600_bs48_h24_seed1.pt \
  --out-dir pim_predecoder/rtl/Weights
```

Outputs: `fc1_w.hex`, `fc1_b.hex` (int32), `fc2_w.hex`, `fc2_b.hex`, `gate_w.hex`, `gate_b.hex`, `requant.hex` (M1 n1 M2 n2 Mg ng), `tanh_lut.hex`, `sigmoid_lut.hex`, `quant_meta.json`.

Fixed-point check against the floating-point algorithm on the first block of every published E2 stream:
`pim_predecoder/results/revision_n100k/percodeword/run_precision_sweep.sh` (columns `v2_*` in the per-seed JSON).

## Simulate (Icarus Verilog)

```bash
bash pim_predecoder/rtl/run_sim.sh
```

Run from repository root so `$readmemh` paths resolve.

Throughput regression: the sequential FSM (401 cycles/symbol) against the three-stage symbol
pipeline (cold start 4, steady state 2 cycles/symbol), including a bit-exactness check against
the sequential core over eight symbols.

```bash
iverilog -g2012 -DROWS_PER_CYCLE=15 -DNSYM=8 -o /tmp/gemv_pipe_tb.o \
  pim_predecoder/rtl/INT8_GEMV_MLP.v pim_predecoder/rtl/TestBench/GEMV_PIPE_TB.v
vvp /tmp/gemv_pipe_tb.o   # prints PIPE_RESULT ... checks=ok
```

## Integration with NB-LDPC decoder

1. **Upstream:** Reuse `NBLDPC_Verilog/ECC_BUFFER.v` multi-cycle ADC capture.
2. **LLR path:** Replace per-cycle `MESSAGE_TRANS` output with `GRC_PIM_TOP` accumulated/corrected LLR bus (`OUT_LLR`, 3×8-bit signed).
3. **Downstream:** Use the INT8-to-ECC9 adapter to form the decoder priors. See the [integration boundary](../hw/FEATURE_OFFLOAD.md).

Default thresholds (1024-scale, Eq. (7) consecutive-cycle scale): `TAU_D_Q16 = 262` (0.004), `TAU_D_MAX_Q16 = 1376` (0.021), `TAU_G_Q16 = 39321` (0.6). Synthesise at the deployed codeword size with `run_synth.sh -N 1088` (or `-N 288`); the RTL default `N_SYMBOLS = 8` is a demonstrator tile.
Both are module parameters; the 256-scale configuration uses `TAU_D_Q16 = 328` (0.005).
See `research/sn-article.tex` Sec. 4.4 for how these were calibrated.

## Simulation cross-check (Python)

```python
from pim_predecoder.hw.llr import soft_llr_product_hw, compare_llr_frontends
# compare against init_llr_from_bits / soft_llr_product in core/gemv_calibrator.py
```

## Notes

- This is a **reference RTL** for architecture alignment and cosim, not a placed-and-routed tape-out block.
- Feature extraction (13-D per symbol) is assumed to run in the digital front-end; the testbench supplies `FEAT_IN` directly.
- `GEMV_MLP_CORE` and `GEMV_MLP_PIPE` are bit-exact with `fixed_point.FixedPointParams.forward`; `tests/test_cosim.py::test_cosim_rtl_residual_path_applied` checks the top on E2 reads with the gate open.
