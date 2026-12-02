"""Aggregate the read-budget grid and the robustness sweeps into tables.

Reads pim_predecoder/results/review_response/{grid,pmis,persist,burst,screen}
and prints, per cell, the mean B' and calibrator error rates over seeds, the
per-seed gain (B'/GEMV) as mean +/- sample s.d., and the mean drift score.
Gains are means of per-seed ratios, matching the manuscript convention.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def rows(path: Path) -> list[dict]:
    return json.loads(path.read_text())["rows"]


def cell(files: list[Path], key_bp: str, key_gm: str, idx: int = 0) -> dict:
    per = []
    for f in files:
        r = rows(f)[idx]
        g = (r[key_bp] / r[key_gm]) if r[key_gm] > 0 else float("nan")
        per.append((r[key_bp], r[key_gm], g, r["drift_score"], r["GEMV_gate"]))
    bp = mean(p[0] for p in per)
    gm = mean(p[1] for p in per)
    g = [x for x in (p[2] for p in per) if x == x]
    return dict(n=len(per), bp=bp, gm=gm,
                gain_mean=mean(g) if g else float("nan"),
                gain_sd=stdev(g) if len(g) > 1 else 0.0,
                drift=mean(p[3] for p in per),
                gate=mean(p[4] for p in per),
                seeds=[round(x, 3) for x in g])


def show(title: str, files: list[Path], key_bp="Bp_post_BER",
         key_gm="GEMV_post_BER", idx: int = 0) -> None:
    if not files:
        print(f"{title}: no files")
        return
    c = cell(files, key_bp, key_gm, idx)
    print(f"{title:26s} n={c['n']}  B'={c['bp']:.3e}  GEMV={c['gm']:.3e}  "
          f"gain={c['gain_mean']:.2f}+-{c['gain_sd']:.2f}  drift={c['drift']:.4f}  "
          f"gate={c['gate']:.2f}  {c['seeds']}")


def main() -> None:
    print("== read-budget grid (1024-symbol, p_bit=5e-3, ungated) ==")
    for T in (4, 6, 8):
        for K in (3, 5):
            fs = sorted((ROOT / "grid").glob(f"grid_T{T}_K{K}_s*.json"))
            show(f"T={T} K={K}", fs)

    print("\n== receiver flip-rate mismatch (T=4, K=3, deployed) ==")
    for f in ("0.25", "0.5", "1", "2", "4"):
        fs = sorted((ROOT / "pmis").glob(f"f{f}_s*.json"))
        if not fs:
            continue
        for i, r in enumerate(rows(fs[0])):
            sub = [q for q in fs if len(rows(q)) > i]
            show(f"factor {f}, p={r['p_bit']:g}", sub, idx=i)

    print("\n== drift persistence (T=4, p_bit=5e-3) ==")
    for k in (1, 2, 3, 4):
        show(f"K={k}", sorted((ROOT / "persist").glob(f"K{k}_s*.json")))

    print("\n== row-burst rate (T=4, K=3, p_bit=1e-3) ==")
    for b in ("0", "1e-3", "5e-3", "1e-2", "2e-2"):
        show(f"burst {b}", sorted((ROOT / "burst").glob(f"b{b}_s*.json")))

    print("\n== held-out acceptance screen (eval stream 101) ==")
    for scale in (1024, 256):
        fs = sorted((ROOT / "screen").glob(f"screen_{scale}_s*.json"))
        if not fs:
            continue
        print(f"-- {scale}-symbol --")
        pb = [r["p_bit"] for r in rows(fs[0])]
        for i, p in enumerate(pb):
            gates = [rows(f)[i]["GEMV_gate"] for f in fs]
            dec = [rows(f)[i]["use_gemv"] for f in fs]
            print(f"  p={p:g}: held-out gate {min(gates):.3f}-{max(gates):.3f}  "
                  f"deployed decisions {sum(bool(d) for d in dec)}/{len(dec)}")


if __name__ == "__main__":
    main()
