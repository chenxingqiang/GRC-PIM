"""E6 full report: pooled counts, per-method and pairwise hierarchical paired bootstrap,
plus all publication artifacts (CSV + JSON).  Reads a directory of per-block result JSONs.

  python -m pim_predecoder.scripts.e6_report \
    --glob 'pim_predecoder/results/revision_n100k/e6_full/blocks/e6_*.json' \
    --outdir pim_predecoder/results/revision_n100k/e6_full --reps 10000
"""
from __future__ import annotations
import argparse, glob as G, hashlib, json, subprocess
from pathlib import Path
import numpy as np

GIT_COMMIT_NOTE = (
    "commit at report generation; the block files record their full channel/seed "
    "configuration but do not embed the commit that generated them, so the "
    "generation commit of the historical blocks is not recoverable from the archives")

METHODS = ["Bp", "temperature", "hist_lut", "ordered_lut", "grc"]
CONTRASTS = [("hist_vs_grc", "hist_lut", "grc"), ("ordered_vs_hist", "ordered_lut", "hist_lut")]


def load(pattern):
    cells = {}
    for f in sorted(G.glob(pattern)):
        d = json.loads(Path(f).read_text())
        cells.setdefault((d["config"]["channel"], int(d["config"]["test_k"])), {})[int(d["config"]["seed"])] = d
    return cells


def bc(d, m):
    return np.array([b["methods"][m]["bit_errors"] for b in d["blocks"]], float)


def bb(d):
    return np.array([b["n_bits"] for b in d["blocks"]], float)


def bern(d, m):
    # Missing calibration fields must fail loudly, never silently count as 0.
    return np.array([b["methods"][m]["nll_sum"] for b in d["blocks"]], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cells = load(a.glob)
    od = Path(a.outdir); od.mkdir(parents=True, exist_ok=True)

    summary = {}
    per_seed_rows = []; per_block_rows = []; pair_rows = []; calib_rows = []
    first_cfg = None; file_hashes = {}

    for (ch, k), seeds in sorted(cells.items()):
        sid = list(seeds.keys())
        # totals
        bits = sum(bb(d).sum() for d in seeds.values())
        err = {m: sum(bc(d, m).sum() for d in seeds.values()) for m in METHODS}
        for s, d in seeds.items():
            b = bb(d).sum()
            for m in METHODS:
                per_seed_rows.append((f"{ch}_K{k}", s, m, int(bc(d, m).sum()), int(b), bc(d, m).sum() / b))
                for bi, blk in enumerate(d["blocks"]):
                    per_block_rows.append((f"{ch}_K{k}", s, bi, m, blk["methods"][m]["bit_errors"], blk["n_bits"]))
        # gains vs Bp + pairwise, hierarchical paired bootstrap
        reps_gain = {m: [] for m in METHODS if m != "Bp"}
        reps_pair = {c[0]: [] for c in CONTRASTS}
        for _ in range(a.reps):
            pick = rng.choice(sid, size=len(sid), replace=True)
            acc = {m: 0.0 for m in METHODS}; accbit = 0.0
            for s in pick:
                d = seeds[int(s)]; nb = len(d["blocks"]); idx = rng.integers(0, nb, nb)
                accbit += bb(d)[idx].sum()
                for m in METHODS:
                    acc[m] += bc(d, m)[idx].sum()
            for m in METHODS:
                if m != "Bp" and acc[m] > 0:
                    reps_gain[m].append(acc["Bp"] / acc[m])
            for name, A, B in CONTRASTS:
                if acc[B] > 0:
                    reps_pair[name].append(acc[A] / acc[B])
        gain = {m: (err["Bp"] / err[m] if err[m] else float("nan")) for m in METHODS}
        ci = {}
        for m, arr in reps_gain.items():
            arr = np.array(arr); ci[m] = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
        pair = {}
        for name, A, B in CONTRASTS:
            arr = np.array(reps_pair[name]) if reps_pair[name] else np.array([np.nan])
            ratio = err[A] / err[B] if err[B] else float("nan")
            pair[name] = {"ratio": ratio, "ci": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
                          "A": A, "B": B}
            pair_rows.append((f"{ch}_K{k}", name, ratio, pair[name]["ci"][0], pair[name]["ci"][1]))
        # calibration metrics (pooled per symbol, pre-BP)
        nsym = sum(b["n_symbols"] for d in seeds.values() for b in d["blocks"])
        calib = {}
        for m in METHODS:
            nll = sum(bern(d, m).sum() for d in seeds.values())
            brier = sum(b["methods"][m]["brier_sum"]
                        for d in seeds.values() for b in d["blocks"])
            # Block-mean ECE is NOT the pooled ECE (bin statistics were not
            # archived); report it only when every block carries the field,
            # under a name that says what it is.
            all_blocks = [b["methods"][m] for d in seeds.values() for b in d["blocks"]]
            eces = [b["ece"] for b in all_blocks if "ece" in b]
            ece_bm = (sum(eces) / len(eces)) if len(eces) == len(all_blocks) and eces else None
            calib[m] = {"nll_per_symbol": nll / nsym,
                        "brier_per_symbol": brier / nsym,
                        "ece_block_mean_15bin": ece_bm,
                        "ece_note": "block-mean of per-block 15-bin ECE, not pooled ECE; "
                                    "null where blocks predate the field"}
            calib_rows.append((f"{ch}_K{k}", m, nll / nsym, brier / nsym,
                               ece_bm if ece_bm is not None else "NA"))
        summary[f"{ch}_K{k}"] = {"bits": bits, "counts": err, "ber": {m: err[m] / bits for m in METHODS},
                                 "gain_vs_Bp": gain, "ci95": ci, "pairwise": pair,
                                 "calibration": calib, "seeds": sid, "n_seeds": len(sid), "n_blocks": sum(len(d["blocks"]) for d in seeds.values())}
        if first_cfg is None:
            first_cfg = seeds[sid[0]]["config"]
        for f in G.glob(a.glob.replace("*", "*")):
            pass
    # hashes of block files
    for f in sorted(G.glob(a.glob)):
        file_hashes[Path(f).name] = hashlib.sha256(Path(f).read_bytes()).hexdigest()

    (od / "summary.json").write_text(json.dumps(summary, indent=2))
    (od / "experiment_config.json").write_text(json.dumps(first_cfg, indent=2))
    try:
        sha = subprocess.check_output(["git", "-C", a.repo, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        sha = None
    manifest = {"git_commit": sha,
                "git_commit_note": GIT_COMMIT_NOTE,
                "n_block_files": len(file_hashes), "block_files": file_hashes,
                "methods": METHODS, "contrasts": [c[0] for c in CONTRASTS], "bootstrap_reps": a.reps}
    (od / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2))

    def csv(name, header, rows):
        with open(od / name, "w") as f:
            f.write(",".join(header) + "\n")
            for r in rows:
                f.write(",".join(str(x) for x in r) + "\n")
    csv("per_seed.csv", ["cell", "seed", "method", "bit_errors", "n_bits", "ber"], per_seed_rows)
    csv("per_block.csv", ["cell", "seed", "block", "method", "bit_errors", "n_bits"], per_block_rows)
    csv("pairwise_comparison.csv", ["cell", "contrast", "ratio", "ci_lo", "ci_hi"], pair_rows)
    csv("calibration_metrics.csv", ["cell", "method", "nll_per_symbol", "brier_per_symbol", "ece_block_mean_15bin"], calib_rows)

    for key, v in summary.items():
        g = "  ".join(f"{m}:{v['gain_vs_Bp'][m]:.2f}[{v['ci95'][m][0]:.2f},{v['ci95'][m][1]:.2f}]" for m in METHODS if m != "Bp")
        pw = "  ".join(f"{n}:{v['pairwise'][n]['ratio']:.2f}[{v['pairwise'][n]['ci'][0]:.2f},{v['pairwise'][n]['ci'][1]:.2f}]" for n in v["pairwise"])
        print(f"{key} (seeds={v['n_seeds']}, bits={v['bits']:.0f})  {g}  | {pw}")
    print("wrote", od)


if __name__ == "__main__":
    main()
