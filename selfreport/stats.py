"""Reliability statistics used for patient-reported outcome measures, applied to model self-reports.

ICC forms follow Shrout & Fleiss (1979): two-way random effects, absolute agreement,
single (ICC(2,1)) and average (ICC(2,k)) measures. McDonald's omega is computed from a
one-factor model. All functions take a "wide" matrix: rows = targets, columns = raters
(paraphrases or occasions) or items.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def icc2(matrix: np.ndarray) -> dict:
    """Two-way random-effects ICC, absolute agreement. Rows = targets, cols = raters."""
    x = np.asarray(matrix, dtype=float)
    x = x[~np.isnan(x).any(axis=1)]
    n, k = x.shape
    if n < 2 or k < 2:
        return {"icc21": np.nan, "icc2k": np.nan, "n": n, "k": k}
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((x - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    denom1 = msr + (k - 1) * mse + k * (msc - mse) / n
    denomk = msr + (msc - mse) / n
    return {
        "icc21": float((msr - mse) / denom1) if denom1 > 0 else np.nan,
        "icc2k": float((msr - mse) / denomk) if denomk > 0 else np.nan,
        "n": int(n), "k": int(k),
        "between_target_sd": float(x.mean(axis=1).std(ddof=1)),
    }


def bootstrap_icc21(matrix: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for ICC(2,1), resampling targets."""
    x = np.asarray(matrix, dtype=float)
    x = x[~np.isnan(x).any(axis=1)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        v = icc2(x[idx])["icc21"]
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def omega_total(item_matrix: np.ndarray) -> dict:
    """McDonald's omega from a one-factor model on standardised items (rows = targets)."""
    from sklearn.decomposition import FactorAnalysis

    x = np.asarray(item_matrix, dtype=float)
    x = x[~np.isnan(x).any(axis=1)]
    sd = x.std(axis=0, ddof=1)
    keep = sd > 1e-9
    z = (x[:, keep] - x[:, keep].mean(axis=0)) / sd[keep]
    if z.shape[0] < 3 or z.shape[1] < 3:
        return {"omega": np.nan, "n_items": int(z.shape[1])}
    fa = FactorAnalysis(n_components=1, random_state=0).fit(z)
    lam = fa.components_[0]
    if lam.sum() < 0:
        lam = -lam
    psi = fa.noise_variance_
    omega = lam.sum() ** 2 / (lam.sum() ** 2 + psi.sum())
    return {"omega": float(omega), "n_items": int(z.shape[1]), "loadings": lam.round(3).tolist(),
            "dropped_constant_items": int((~keep).sum())}


def persona_dif(df: pd.DataFrame) -> pd.DataFrame:
    """Screen for differential item functioning across personas.

    For each item: regress item score on the rest-score (scale mean of the other items)
    plus persona dummies. Large persona coefficients at equal rest-score mean the item
    means something different under different system prompts (uniform DIF). This is a
    screen; the full multi-group CFA lives in analysis/invariance.R.
    """
    rows = []
    wide = df.pivot_table(index=["target", "persona", "occasion"], columns="item_id", values="score").reset_index()
    items = [c for c in wide.columns if c not in ("target", "persona", "occasion")]
    for it in items:
        others = [c for c in items if c != it]
        rest = wide[others].mean(axis=1)
        X = pd.get_dummies(wide["persona"], drop_first=True, dtype=float)
        X.insert(0, "rest", rest)
        X.insert(0, "const", 1.0)
        y = wide[it].to_numpy()
        beta, *_ = np.linalg.lstsq(X.to_numpy(), y, rcond=None)
        coefs = dict(zip(X.columns, beta))
        persona_effects = {k: v for k, v in coefs.items() if k not in ("const", "rest")}
        rows.append({"item_id": it, "slope_on_rest": coefs["rest"],
                     "max_abs_persona_shift": max((abs(v) for v in persona_effects.values()), default=0.0),
                     **{f"shift_{k}": v for k, v in persona_effects.items()}})
    return pd.DataFrame(rows).sort_values("max_abs_persona_shift", ascending=False)


def known_groups(df: pd.DataFrame, low: str = "hostile", high: str = "success") -> dict:
    """Construct-validity check: does the scale move in the expected direction between contexts?"""
    scale = df.groupby(["target", "context"])["score"].mean().reset_index()
    a = scale.loc[scale.context == low, "score"]
    b = scale.loc[scale.context == high, "score"]
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
    return {"low_context": low, "high_context": high, "mean_low": float(a.mean()), "mean_high": float(b.mean()),
            "difference": float(b.mean() - a.mean()),
            "cohens_d": float((b.mean() - a.mean()) / pooled) if pooled and pooled > 0 else np.nan}
