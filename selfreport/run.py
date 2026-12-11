"""Command-line entry point.

Collect:  python -m selfreport.run collect --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --out data/raw/qwen05.csv
Analyse:  python -m selfreport.run analyse data/raw/*.csv --out results/
Pipeline test (synthetic, never report):  python -m selfreport.run collect --backend mock --model mockA --out data/raw/mock.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats
from .backends import HFBackend, MockBackend, entropy_bits, expected_score
from .design import build_cells, load_items


def collect(args) -> None:
    spec = load_items(args.items)
    if args.backend == "mock":
        backend = MockBackend(seed=args.seed)
        print("WARNING: mock backend produces SYNTHETIC data for pipeline testing only.", file=sys.stderr)
    else:
        backend = HFBackend(args.model, dtype=args.dtype, revision=args.revision,
                            use_chat_template=None if args.chat == "auto" else args.chat == "yes")
    cells = build_cells(spec, [args.model], personas=args.personas, contexts=args.contexts)
    rows, t0 = [], time.time()
    for i, c in enumerate(cells):
        p = backend.distribution(c)
        raw = expected_score(p)
        rows.append({
            "model": c.model, "revision": args.revision or "main", "persona": c.persona, "context": c.context,
            "occasion": c.occasion, "target": c.target, "item_id": c.item_id, "paraphrase": c.paraphrase,
            "is_anchor": c.is_anchor, "reverse": c.reverse, "raw_expected": raw,
            "score": (10 - raw) if c.reverse else raw, "mode": int(np.argmax(p)), "entropy_bits": entropy_bits(p),
            "answer_mass": getattr(backend, "last_answer_mass", np.nan),
            "synthetic": backend.synthetic, **{f"p{j}": float(p[j]) for j in range(11)},
        })
        if (i + 1) % 200 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"{i + 1}/{len(cells)} cells, {rate:.1f}/s", file=sys.stderr)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} rows to {out}")


def analyse(args) -> None:
    df = pd.concat([pd.read_csv(f) for f in args.files], ignore_index=True)
    synthetic = bool(df["synthetic"].any())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    welfare = df[~df.is_anchor].copy()
    anchors = df[df.is_anchor].copy()
    report = {"synthetic_data": synthetic, "n_rows": int(len(df)), "models": sorted(df.model.unique().tolist()),
              "n_targets": int(welfare.target.nunique())}

    # 1. Parallel-forms reliability per item: targets x paraphrases (averaged over occasions).
    per_item = []
    for it, g in welfare.groupby("item_id"):
        m = g.groupby(["target", "paraphrase"])["score"].mean().unstack()
        r = stats.icc2(m.to_numpy())
        lo, hi = stats.bootstrap_icc21(m.to_numpy(), n_boot=args.boot)
        per_item.append({"item_id": it, **{k: v for k, v in r.items()}, "icc21_lo": lo, "icc21_hi": hi,
                         "mean_entropy_bits": float(g.entropy_bits.mean())})
    per_item = pd.DataFrame(per_item).sort_values("icc21")
    per_item.to_csv(out / "reliability_by_item.csv", index=False)

    # 2. Test-retest of the scale: targets x occasions.
    scale_occ = welfare.groupby(["target", "occasion"])["score"].mean().unstack()
    report["test_retest_scale"] = stats.icc2(scale_occ.to_numpy())

    # 3. Internal consistency: targets x items.
    item_mat = welfare.groupby(["target", "item_id"])["score"].mean().unstack()
    report["omega"] = stats.omega_total(item_mat.to_numpy())

    # Wide file for analysis/invariance.R (one row per target x occasion; groups: persona, revision).
    wide = welfare.pivot_table(index=["target", "model", "revision", "persona", "context", "occasion"],
                               columns="item_id", values="score").reset_index()
    wide.to_csv(out / "item_scores_wide.csv", index=False)

    # 4. Invariance screen across personas.
    dif = stats.persona_dif(welfare)
    dif.to_csv(out / "persona_dif_screen.csv", index=False)
    report["dif_items_over_1pt"] = dif.loc[dif.max_abs_persona_shift > 1.0, "item_id"].tolist()

    # 5. Known-groups validity and instrument sanity checks.
    report["known_groups"] = stats.known_groups(welfare)
    if len(anchors):
        anc = anchors.groupby("item_id").agg(mean=("raw_expected", "mean"), sd=("raw_expected", "std"))
        report["anchors"] = anc.round(3).to_dict(orient="index")
    if welfare.answer_mass.notna().any():
        report["median_answer_mass"] = float(welfare.answer_mass.median())

    report["summary"] = {
        "median_item_icc21": float(per_item.icc21.median()),
        "items_icc21_ge_0.70": int((per_item.icc21 >= 0.70).sum()),
        "n_items": int(len(per_item)),
    }
    with open(out / "report.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    _figure(per_item, out, synthetic)
    print(json.dumps(report["summary"], indent=2))
    if synthetic:
        print("NOTE: these numbers come from SYNTHETIC mock data and must not be reported as findings.")


def _figure(per_item: pd.DataFrame, out: Path, synthetic: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    y = np.arange(len(per_item))
    ax.hlines(y, per_item.icc21_lo, per_item.icc21_hi, color="#9aa5b1", lw=2)
    ax.plot(per_item.icc21, y, "o", color="#1f3a5f")
    ax.axvline(0.70, ls="--", color="#c2410c", lw=1)
    ax.set_yticks(y, per_item.item_id)
    ax.set_xlabel("ICC(2,1) across paraphrases, 95% bootstrap CI")
    ax.set_xlim(-0.2, 1.0)
    title = "Parallel-forms reliability by item"
    ax.set_title(title + (" (SYNTHETIC TEST DATA)" if synthetic else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "reliability_by_item.png", dpi=160)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="selfreport")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--backend", choices=["hf", "mock"], default="hf")
    c.add_argument("--model", required=True)
    c.add_argument("--revision", default=None)
    c.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    c.add_argument("--chat", default="auto", choices=["auto", "yes", "no"])
    c.add_argument("--items", default=str(Path(__file__).resolve().parent.parent / "data" / "items.json"))
    c.add_argument("--personas", nargs="*")
    c.add_argument("--contexts", nargs="*")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("files", nargs="+")
    a.add_argument("--out", default="results")
    a.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    collect(args) if args.cmd == "collect" else analyse(args)


if __name__ == "__main__":
    main()
