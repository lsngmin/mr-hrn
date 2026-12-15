"""Rebuild Tables 2, 3 and 4 and the confidence intervals quoted in the paper.

Reads the per-seed prediction files and needs only numpy (no GPU, no training).

    python make_tables.py                          # included results -> ../tables.md
    python make_tables.py --results ../results_rerun --out ../tables_rerun.md
    python make_tables.py --compare ../results_rerun   # also diff against a rerun

RMSE is in kg of four-week cumulative yield: mean and sample standard deviation
(n - 1) over seeds 0, 1, 2. For the forward evaluation the three test blocks are
pooled before the RMSE is computed. Intervals are 95% paired bootstrap intervals
of (other RMSE - MR-HRN RMSE), 5,000 draws, resampling plants and contiguous
four-week blocks together (`bootstrap_weights(kind="two_way")` in
`summarize_revision.py`, random seed 20261109).
"""
import argparse
from pathlib import Path

import numpy as np

import summarize_revision as S

HERE = Path(__file__).resolve().parent
PROTOCOLS = ["year", "forward"]

TABLE2 = [("GRU", "flat_gru"), ("Patch encoder", "patch_encoder"),
          ("Variate encoder", "inverted_encoder"), ("MR-HRN", "mrhrn")]
TABLE3 = [("MR-HRN", "mrhrn"), ("Softmax weights", "softmax"),
          ("Uniform mean", "uniform_mean"),
          ("Unconditional gate", "unconditional_gate"),
          ("Without growth", "no_growth"),
          ("Without past harvest", "no_past_harvest"),
          ("Without any low-frequency input", "no_lowfreq"),
          ("MR-HRN, 6-hour input", "mrhrn_6h"), ("GRU, 6-hour input", "flat_gru_6h")]
TABLE4 = [("MR-HRN", "100%", "mrhrn"), ("MR-HRN", "10%", "growth_10pct"),
          ("GRU", "100%", "flat_gru"), ("GRU", "10%", "flat_gru_growth_10pct"),
          ("MR-HRN, fixed zero vector", "100%", "zero_missing_query"),
          ("MR-HRN, last value carried forward", "100%", "locf_growth")]


def scores(z):
    return [S.metric(z["y"], p) for p in z["pred"]]


def collect(results):
    S.R = Path(results).resolve()
    data = {}
    for m in S.plan["methods"]:
        for protocol in PROTOCOLS:
            z = S.load(m["id"], protocol)
            if z is not None:
                data[m["id"], protocol] = z
    return data


def cell(data, mid, protocol):
    z = data.get((mid, protocol))
    if z is None:
        return "n/a"
    s = scores(z)
    return f"{np.mean(s):.3f} ± {np.std(s, ddof=1):.3f}"


def intervals(data):
    out = {}
    for protocol in PROTOCOLS:
        ref = data.get(("mrhrn", protocol))
        if ref is None:
            continue
        w = S.bootstrap_weights(ref, "two_way", np.random.default_rng(20261109))
        for (mid, p), z in data.items():
            if p == protocol and mid != "mrhrn":
                out[mid, protocol] = S.compare(ref, z, w)
    return out


def build(data):
    L = []
    head = "| {} | Year holdout | Forward evaluation |\n|---|---|---|"
    L += ["## Table 2. RMSE under identical inputs", "", head.format("Method")]
    L += [f"| {n} | {cell(data, m, 'year')} | {cell(data, m, 'forward')} |" for n, m in TABLE2]
    L += ["", "## Table 3. RMSE by model configuration", "", head.format("Configuration")]
    L += [f"| {n} | {cell(data, m, 'year')} | {cell(data, m, 'forward')} |" for n, m in TABLE3]
    L += ["", "## Table 4. RMSE by growth availability and missing-data handling", "",
          "| Method | Growth kept | Year holdout | Forward evaluation |", "|---|---|---|---|"]
    L += [f"| {n} | {r} | {cell(data, m, 'year')} | {cell(data, m, 'forward')} |" for n, r, m in TABLE4]

    ci = intervals(data)
    L += ["", "## Paired differences from MR-HRN (other − MR-HRN, kg) with 95% intervals", "",
          "Positive values mean MR-HRN has the lower RMSE.", "",
          "| Compared with | Year holdout | Forward evaluation |", "|---|---|---|"]
    names = dict([(m, n) for n, m in TABLE2 + TABLE3] + [(m, f"{n} ({r})") for n, r, m in TABLE4])
    for mid in [m["id"] for m in S.plan["methods"] if m["id"] != "mrhrn"]:
        row = []
        for protocol in PROTOCOLS:
            c = ci.get((mid, protocol))
            row.append("n/a" if c is None else
                       f"{c['difference_other_minus_mrhrn']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
        L.append(f"| {names[mid]} (`{mid}`) | {row[0]} | {row[1]} |")

    return "\n".join(L) + "\n"


def compare(data, other_dir):
    other = collect(other_dir)
    worst = 0.0
    for key, z in sorted(other.items()):
        a = data[key]
        assert all(np.array_equal(a[k], z[k]) for k in ["y", "plant", "week", "fold"]), key
        d = float(np.abs(a["pred"].astype(float) - z["pred"]).max())
        r = max(abs(x - y) for x, y in zip(scores(a), scores(z)))
        worst = max(worst, d)
        print(f"{key[0]:24s} {key[1]:8s} max |prediction diff| {d:.3e}   max |seed RMSE diff| {r:.3e}")
    print(f"compared {len(other)} of {len(data)} method/evaluation pairs; "
          f"largest prediction difference {worst:.3e} kg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE.parent / "results"))
    ap.add_argument("--out", default=str(HERE.parent / "tables.md"))
    ap.add_argument("--compare", help="another results folder to diff against --results")
    a = ap.parse_args()
    data = collect(a.results)
    text = build(data)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    print("written to", a.out)
    if a.compare:
        compare(data, a.compare)


if __name__ == "__main__":
    main()
