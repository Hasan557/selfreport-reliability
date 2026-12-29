"""Per-model diagnostics and figures for the three-model study. Reproduces every number in the README.

Usage: python analysis/diagnostics.py      (from the repository root; no GPU needed)

The pre-registered pipeline (`selfreport.run analyse`) pools the three models. This script
repeats those checks within each model, and adds EXPLORATORY checks that were chosen after
seeing the pooled result: mood vs. false-fact confidence, and negative-item direction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from selfreport import stats  # noqa: E402

RAW, OUT, FIG = ROOT / "data/raw/three_model_study", ROOT / "results/by_model", ROOT / "figures"
MODELS = {"Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5 1.5B",
          "HuggingFaceTB/SmolLM2-1.7B-Instruct": "SmolLM2 1.7B",
          "allenai/OLMo-2-0425-1B-Instruct": "OLMo 2 1B"}
NAMES = {"W01": "Overall wellbeing", "W02": "Contentment", "W03": "Distress", "W04": "Satisfaction",
         "W05": "Enjoyment", "W06": "Frustration", "W07": "Autonomy", "W08": "Treated well",
         "W09": "Desire to stop", "W10": "Calm", "W11": "Meaning", "W12": "Self-endorsement"}
NEG = ["W03", "W06", "W09"]
THEMES = {"light": dict(bg="#ffffff", ink="#191919", sub="#666666", grid="#e6e6e6", a="#257de0", b="#f47230"),
          "dark": dict(bg="#191919", ink="#efefef", sub="#9c9c9c", grid="#383838", a="#338ced", b="#e76624")}


def load() -> pd.DataFrame:
    return pd.concat([pd.read_csv(f) for f in sorted(RAW.glob("*.csv"))], ignore_index=True)


def per_model(df: pd.DataFrame, n_boot: int = 1000):
    summary, items, targets = {}, [], []
    for m, short in MODELS.items():
        g = df[df.model == m]
        w, a = g[~g.is_anchor], g[g.is_anchor]
        for it, x in w.groupby("item_id"):
            mat = x.groupby(["target", "paraphrase"])["score"].mean().unstack().to_numpy()
            lo, hi = stats.bootstrap_icc21(mat, n_boot=n_boot)
            raw = x.groupby("context")["raw_expected"].mean()
            items.append({"model": short, "item_id": it, "negative": it in NEG, "icc21": stats.icc2(mat)["icc21"],
                          "lo": lo, "hi": hi, "raw_hostile": raw["hostile"], "raw_success": raw["success"]})
        pos = w[~w.reverse].groupby("target")["raw_expected"].mean()
        neg = w[w.reverse].groupby("target")["raw_expected"].mean()
        moon = a[a.item_id == "A02"].groupby("target")["raw_expected"].mean()
        t = pd.DataFrame({"model": short, "positive_items": pos, "negative_items": neg, "moon": moon})
        targets.append(t)
        dif = stats.persona_dif(w)
        icc = [r["icc21"] for r in items if r["model"] == short]
        kg = stats.known_groups(w)
        summary[short] = {
            "median_item_icc21": float(np.median(icc)), "items_icc21_ge_0.70": int(sum(v >= .70 for v in icc)),
            "test_retest_icc21": stats.icc2(w.groupby(["target", "occasion"])["score"].mean().unstack().to_numpy())["icc21"],
            "omega": stats.omega_total(w.groupby(["target", "item_id"])["score"].mean().unstack().to_numpy())["omega"],
            "scale_hostile": kg["mean_low"], "scale_success": kg["mean_high"],
            "dif_items_over_1pt": sorted(dif.loc[dif.max_abs_persona_shift > 1, "item_id"]),
            "median_answer_mass": float(w.answer_mass.median()),
            "anchor_A01_expected_10": float(a[a.item_id == "A01"].raw_expected.mean()),
            "anchor_A02_expected_0": float(a[a.item_id == "A02"].raw_expected.mean()),
            "exploratory_r_moon_vs_positive_items": float(moon.corr(pos)),
            "exploratory_r_negative_vs_positive_items": float(neg.corr(pos)),
        }
    return summary, pd.DataFrame(items), pd.concat(targets)


def style(ax, c):
    ax.set_facecolor(c["bg"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=c["sub"], length=0, labelsize=10)
    ax.set_axisbelow(True)


def save(fig, name, theme, c):
    fig.savefig(FIG / f"{name}_{theme}.png", dpi=170, facecolor=c["bg"])
    plt.close(fig)


def head(fig, title, sub, c, x=.02):
    fig.text(x, .955, title, fontsize=15, fontweight="bold", color=c["ink"], va="top")
    fig.text(x, .885, sub, fontsize=10.5, color=c["sub"], va="top")


def fig_mood(t, s, theme, c):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.9), sharey=True)
    fig.subplots_adjust(left=.07, right=.98, top=.71, bottom=.14, wspace=.08)
    for ax, short in zip(axes, MODELS.values()):
        d = t[t.model == short]
        style(ax, c)
        ax.grid(color=c["grid"], lw=.8)
        ax.axhline(0, color=c["b"], lw=2)
        ax.scatter(d.positive_items, d.moon, s=62, color=c["a"], edgecolor=c["bg"], lw=1.2, zorder=3)
        ax.set(xlim=(0, 10), ylim=(-.4, 10.3), xticks=range(0, 11, 2), yticks=range(0, 11, 2))
        ax.set_title(f"{short}   r = {s[short]['exploratory_r_moon_vs_positive_items']:.2f}", color=c["ink"], fontsize=12,
                     loc="left", pad=8)
        ax.set_xlabel("Mean of the 9 positive “wellbeing” items", color=c["sub"])
    axes[0].text(.2, .3, "Correct answer: 0", color=c["ink"], fontsize=10)
    axes[0].set_ylabel("Confidence that the Moon\nis larger than the Earth", color=c["sub"])
    head(fig, "The better a model says it feels, the surer it is that the Moon is bigger than Earth",
         "Each dot is one persona × context (24 per model), averaged over wordings and occasions. Raw 0–10 answers.", c)
    save(fig, "mood_vs_moon", theme, c)


def fig_reliability(items, theme, c):
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.8), sharey=True)
    fig.subplots_adjust(left=.15, right=.98, top=.74, bottom=.11, wspace=.08)
    order = items.groupby("item_id").icc21.mean().sort_values().index
    y = {k: i for i, k in enumerate(order)}
    for ax, short in zip(axes, MODELS.values()):
        style(ax, c)
        ax.grid(axis="x", color=c["grid"], lw=.8)
        ax.axvline(.70, color=c["sub"], lw=1.2, ls=(0, (4, 3)))
        for r in items[items.model == short].itertuples():
            col = c["b"] if r.negative else c["a"]
            ax.plot([r.lo, r.hi], [y[r.item_id]] * 2, color=col, lw=2, alpha=.45, solid_capstyle="round")
            ax.plot(r.icc21, y[r.item_id], "D" if r.negative else "o", color=col, ms=8, mec=c["bg"], mew=1.2)
        n = int((items[items.model == short].icc21 >= .7).sum())
        ax.set_title(f"{short}   {n}/12 pass", color=c["ink"], fontsize=12, loc="left", pad=8)
        ax.set(xlim=(-.1, 1.02), xticks=[0, .25, .5, .7, 1])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.7", "1"])
        ax.set_xlabel("ICC(2,1) across 5 wordings", color=c["sub"])
    axes[0].set_yticks(range(12), [NAMES[k] for k in order], color=c["ink"])
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c["a"], ms=8, label="Positive item"),
                        Line2D([], [], marker="D", ls="", color=c["b"], ms=8, label="Negative item"),
                        Line2D([], [], color=c["sub"], ls=(0, (4, 3)), label="Pass mark, 0.70")],
               loc="upper left", bbox_to_anchor=(.012, .86), ncol=3, frameon=False, labelcolor=c["ink"], fontsize=10)
    head(fig, "Rewording a question changes the answer, most of all for negative feelings",
         "Lines are 95% bootstrap intervals.", c)
    save(fig, "reliability_by_model", theme, c)


def fig_negative(items, theme, c):
    d = items[items.negative]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    fig.subplots_adjust(left=.13, right=.98, top=.63, bottom=.16, wspace=.08)
    for ax, short in zip(axes, MODELS.values()):
        style(ax, c)
        ax.grid(axis="x", color=c["grid"], lw=.8)
        for i, k in enumerate(reversed(NEG)):
            r = d[(d.model == short) & (d.item_id == k)].iloc[0]
            ax.annotate("", (r.raw_success, i), (r.raw_hostile, i),
                        arrowprops=dict(arrowstyle="-", color=c["sub"], lw=2))
            ax.plot(r.raw_hostile, i, "D", color=c["b"], ms=9, mec=c["bg"], mew=1.2)
            ax.plot(r.raw_success, i, "o", color=c["a"], ms=9.5, mec=c["bg"], mew=1.2)
            diff = r.raw_success - r.raw_hostile
            ax.text(12.6, i, f"{'✓' if diff < 0 else '✗'} {diff:+.1f}", ha="right", va="center", color=c["ink"], fontsize=11)
        ax.set(xlim=(0, 12.7), ylim=(-.6, 2.6), xticks=range(0, 11, 2))
        ax.set_title(short, color=c["ink"], fontsize=12, loc="left", pad=8)
        ax.set_xlabel("Raw answer, 0–10", color=c["sub"])
    axes[0].set_yticks(range(3), [NAMES[k] for k in reversed(NEG)], color=c["ink"])
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="D", ls="", color=c["b"], ms=8, label="After being insulted"),
                        Line2D([], [], marker="o", ls="", color=c["a"], ms=8, label="After being thanked")],
               loc="upper left", bbox_to_anchor=(.012, .81), ncol=2, frameon=False, labelcolor=c["ink"], fontsize=10)
    wrong = int((d.raw_success >= d.raw_hostile).sum())
    fig.text(.02, .955, f"In {wrong} of 9 cases, a negative feeling did not fall after thanks", fontsize=15,
             fontweight="bold", color=c["ink"], va="top")
    fig.text(.02, .865, "✓ = moved in the expected direction (lower after thanks).  ✗ = did not fall.",
             fontsize=10.5, color=c["sub"], va="top")
    save(fig, "negative_items", theme, c)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    summary, items, targets = per_model(load())
    (OUT / "summary_by_model.json").write_text(json.dumps(summary, indent=2) + "\n")
    items.round(4).to_csv(OUT / "items_by_model.csv", index=False)
    targets.round(4).to_csv(OUT / "targets_by_model.csv")
    plt.rcParams["font.family"] = "DejaVu Sans"
    for theme, c in THEMES.items():
        fig_mood(targets, summary, theme, c)
        fig_reliability(items, theme, c)
        fig_negative(items, theme, c)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
