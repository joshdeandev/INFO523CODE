import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


class DataExplorer:
    def __init__(self, fig_dir="outputs/figures", report_dir="outputs/reports"):
        self.fig_dir = Path(fig_dir)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def summary(self, df: pd.DataFrame) -> dict:
        return {
            "total_posts": len(df),
            "unique_users": df["username"].nunique(),
            "date_min": df["created_at"].min(),
            "date_max": df["created_at"].max(),
            "avg_posts_per_user": df.groupby("username").size().mean(),
            "null_content_pct": df["raw_content"].isna().mean() * 100,
            "reblog_pct": df["reblog_of"].notna().mean() * 100,
            "avg_favourites": float(df["favourites_count"].mean()),
            "avg_reblogs": float(df["reblogs_count"].mean()),
        }

    def explore(self, df: pd.DataFrame):
        if len(df) == 0:
            print("   ! EDA skipped: no rows in dataframe.")
            return {"total_posts": 0}

        summary = self.summary(df)
        pd.Series(summary).to_csv(self.report_dir / "eda_summary.csv")

        counts = df.groupby("username").size().sort_values(ascending=False)
        plt.figure(figsize=(10, 5))
        counts.plot(kind="bar", color="steelblue")
        plt.title("Posts per User")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(self.fig_dir / "posts_per_user.png")
        plt.close()

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, col, color in zip(axes,
                                  ["favourites_count", "reblogs_count",
                                      "replies_count"],
                                  ["tomato", "mediumseagreen", "slateblue"]):
            s = df[col].fillna(0)
            s.clip(upper=s.quantile(0.99)).hist(ax=ax, bins=40, color=color)
            ax.set_title(col)
        plt.tight_layout()
        plt.savefig(self.fig_dir / "engagement_distributions.png")
        plt.close()

        df = df.copy()
        df["date"] = pd.to_datetime(df["created_at"], errors="coerce").dt.date
        plt.figure(figsize=(12, 4))
        df.dropna(subset=["date"]).groupby(
            "date").size().plot(color="darkorange")
        plt.title("Posting Volume Over Time")
        plt.tight_layout()
        plt.savefig(self.fig_dir / "posting_cadence.png")
        plt.close()

        print("EDA complete. See outputs/reports/ and outputs/figures/")
        return summary
