from pathlib import Path

import pandas as pd

from pipeline.acquisition import TruthSocialAcquirer
from pipeline.exploration import DataExplorer
from pipeline.cleaning import DataCleaner
from pipeline.sentiment import TfidfSentimentPipeline
from pipeline.network import NetworkAnalyzer
from pipeline.correlation import run_influence_sentiment_correlation


def _load_users(path: str = "users.txt") -> list[str]:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(
            f"Missing {path}. Run scripts/build_users.py first to create a user list.")
    text = p.read_text(encoding="utf-8")
    users: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            users.append(s)
    return users


def run() -> None:
    users = _load_users()
    if not users:
        raise SystemExit(
            "No usernames in users.txt (or file is empty). Add at least one user.")

    print("\n=== STAGE 1: Acquisition ===")
    raw = TruthSocialAcquirer().acquire(users, posts_per_user=200)

    print("\n=== STAGE 2: Exploration ===")
    DataExplorer().explore(raw)

    print("\n=== STAGE 3: Cleaning ===")
    clean = DataCleaner().clean(raw)
    if len(clean) == 0:
        raise SystemExit(
            "No posts left after cleaning. Check language filters and min length.")

    print("\n=== STAGE 4: TF-IDF sentiment labeling + classification ===")
    sent = TfidfSentimentPipeline()
    artifacts = sent.fit_transform(clean)
    labeled = artifacts["df"]
    print(f"   Chosen model: {artifacts['model_name']}")

    print("\n=== STAGE 5: Network analysis ===")
    labeled = labeled.copy()
    labeled["vader_compound"] = pd.to_numeric(
        labeled["tfidf_polarity"], errors="coerce").fillna(0.0)
    net = NetworkAnalyzer()
    G = net.build_graph(labeled)
    metrics = net.analyze(G)

    print("\n=== STAGE 6: Influence vs. sentiment ===")
    if metrics is not None and len(metrics) > 0:
        run_influence_sentiment_correlation(
            metrics, labeled, net.report_dir, net.fig_dir)
    else:
        print("   Skipping (no network metrics).")

    print("\n✓ Pipeline complete.")


if __name__ == "__main__":
    run()
