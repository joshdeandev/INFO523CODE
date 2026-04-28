from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr, spearmanr


MIN_POSTS = 3
METRICS = [
    ("in_degree", "In-degree (weighted)"),
    ("out_degree", "Out-degree (weighted)"),
    ("pagerank", "PageRank"),
    ("betweenness", "Betweenness (normalized)"),
]


def _p(r) -> float:
    return float(getattr(r, "statistic", r[0]))


def _pp(r) -> float:
    return float(getattr(r, "pvalue", r[1]))


def _safe_correlate(
    x: np.ndarray, y: np.ndarray
) -> tuple[float, float, float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return (float("nan"),) * 4
    pr = pearsonr(x[m], y[m])
    sr = spearmanr(x[m], y[m])
    return (_p(pr), _pp(pr), _p(sr), _pp(sr))


def run_influence_sentiment_correlation(
    network_metrics: pd.DataFrame,
    labeled: pd.DataFrame,
    report_dir: str | Path = "outputs/reports",
    fig_dir: str | Path = "outputs/figures",
) -> pd.DataFrame | None:
    report_dir = Path(report_dir)
    fig_dir = Path(fig_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if network_metrics is None or len(network_metrics) == 0:
        print("   ! Correlation: no network metrics; skipping.")
        return None

    post_counts = labeled.groupby("username").size()
    m = network_metrics.copy()
    if m.index.name is None and "username" in m.columns:
        m = m.set_index("username")
    m["post_count"] = m.index.map(lambda u: int(post_counts.get(u, 0)))
    m = m[m["post_count"] >= MIN_POSTS]

    if "avg_sentiment" not in m.columns:
        print("   ! Correlation: missing avg_sentiment on metrics; skipping.")
        return None

    if len(m) < 5:
        print(
            f"   ! Correlation: only {len(m)} user(s) with >={MIN_POSTS} posts — need more for stable stats."
        )
        return None

    rows: list[dict] = []
    for col, _label in METRICS:
        if col not in m.columns:
            continue
        pr, p_p, sr, s_p = _safe_correlate(m[col].values.astype(
            float), m["avg_sentiment"].values.astype(float))
        rows.append({
            "centrality": col,
            "pearson_r": pr, "pearson_p": p_p,
            "spearman_r": sr, "spearman_p": s_p,
        })
    if not rows:
        print("   ! Correlation: no centrality columns available.")
        return None

    out = pd.DataFrame(rows)
    out.to_csv(report_dir / "influence_vs_sentiment_correlation.csv", index=False)

    lines: list[str] = [
        f"Influence vs. sentiment (users with <{MIN_POSTS} own posts excluded)\n",
    ]
    for _, r in out.iterrows():
        sig = "significant" if r["pearson_p"] < 0.05 else "not significant"
        lines.append(
            f"{r['centrality']}: Pearson r={r['pearson_r']:.3f} (p={r['pearson_p']:.4f}, {sig}); "
            f"Spearman r={r['spearman_r']:.3f} (p={r['spearman_p']:.4f})\n"
        )
    (report_dir / "influence_vs_sentiment_interpretation.txt").write_text("".join(lines), encoding="utf-8")

    top = m.nlargest(10, "pagerank") if "pagerank" in m.columns else m.head(10)
    top.to_csv(report_dir / "top_influencers.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    y = m["avg_sentiment"].values
    comm = m["community"] if "community" in m.columns else None
    for ax, (col, title) in zip(axes, METRICS):
        if col not in m.columns:
            ax.set_visible(False)
            continue
        x = m[col].values
        if comm is not None:
            ax.scatter(x, y, c=comm, cmap="tab20", alpha=0.7, s=50)
        else:
            ax.scatter(x, y, alpha=0.7, s=50)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() >= 2 and np.std(x[mask]) > 0:
            z = np.polyfit(x[mask], y[mask], 1)
            xs = np.linspace(np.nanmin(x), np.nanmax(x), 50)
            ax.plot(xs, z[0] * xs + z[1], "k--", alpha=0.5, linewidth=1)
        ax.set_xlabel(col)
        ax.set_ylabel("avg_sentiment (TF-IDF-based)")
        ax.set_title(title)
    plt.suptitle("Influence vs. sentiment (node averages)")
    plt.tight_layout()
    fig.savefig(fig_dir / "influence_vs_sentiment.png", dpi=150)
    plt.close()
    print(
        f"   Wrote influence vs. sentiment reports under {report_dir} and {fig_dir}")
    return out
