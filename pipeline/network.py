import ast
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path
from networkx.algorithms.community import greedy_modularity_communities


def _mentions_cell(cell) -> list[str]:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    if isinstance(cell, list):
        return [str(x) for x in cell if x is not None]
    if isinstance(cell, str):
        try:
            v = ast.literal_eval(cell)
            return v if isinstance(v, list) else []
        except (ValueError, SyntaxError):
            return []


def _to_float(value, default: float = 0.0) -> float:
    """Coerce possibly-messy scalar/Series sentiment values to float."""
    if isinstance(value, pd.Series):
        if value.empty:
            return default
        value = value.iloc[0]
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class NetworkAnalyzer:
    def __init__(self, fig_dir="outputs/figures", report_dir="outputs/reports"):
        self.fig_dir = Path(fig_dir)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def build_graph(self, df: pd.DataFrame) -> nx.DiGraph:
        col = "vader_compound"
        if col not in df.columns:
            raise KeyError(
                "Expected a sentiment column; main.py maps tfidf_polarity to vader_compound for this stage")

        G = nx.DiGraph()
        for _, row in df.iterrows():
            src = row["username"]
            if not src:
                continue
            G.add_node(src)
            targets = _mentions_cell(row.get("mentions"))
            if row.get("reblog_of"):
                targets.append(row["reblog_of"])
            for tgt in targets:
                if not tgt or tgt == src:
                    continue
                if G.has_edge(src, tgt):
                    G[src][tgt]["weight"] += 1
                    G[src][tgt]["sentiments"].append(_to_float(row[col]))
                else:
                    G.add_edge(src, tgt, weight=1, sentiments=[
                               _to_float(row[col])])

        for _, _, d in G.edges(data=True):
            sents = d.get("sentiments") or [0.0]
            d["avg_sentiment"] = float(sum(sents) / max(len(sents), 1))

        node_sent = df.groupby("username")[col].mean().to_dict()
        post_count = df.groupby("username").size().to_dict()
        nx.set_node_attributes(G, node_sent, "avg_sentiment")
        nx.set_node_attributes(G, post_count, "post_count")
        return G

    def analyze(self, G: nx.DiGraph) -> pd.DataFrame:
        if G.number_of_nodes() == 0:
            print("   ! Network: graph has no nodes; skipping metrics export.")
            return pd.DataFrame()

        metrics = pd.DataFrame({
            "in_degree": dict(G.in_degree(weight="weight")),
            "out_degree": dict(G.out_degree(weight="weight")),
            "pagerank": nx.pagerank(G, weight="weight"),
            "avg_sentiment": nx.get_node_attributes(G, "avg_sentiment"),
            "post_count": nx.get_node_attributes(G, "post_count"),
        }).fillna(0)

        try:
            bc = nx.betweenness_centrality(G, weight="weight", normalized=True)
            metrics["betweenness"] = metrics.index.map(
                lambda n: float(bc.get(n, 0.0)))
        except Exception as e:
            print(f"   [warn: betweenness not computed: {e}]")
            metrics["betweenness"] = 0.0

        UG = G.to_undirected()
        membership = {}
        try:
            communities = list(
                greedy_modularity_communities(UG, weight="weight"))
            membership = {n: i for i, c in enumerate(communities) for n in c}
        except Exception as e:  # noqa: BLE001
            print(
                f"   [warn: community detection failed, retrying with relabeled graph: {e}]")
            try:
                orig_nodes = list(UG.nodes())
                forward = {n: f"node_{i}" for i, n in enumerate(orig_nodes)}
                reverse = {v: k for k, v in forward.items()}
                UG_relabeled = nx.relabel_nodes(UG, forward, copy=True)
                communities = list(greedy_modularity_communities(
                    UG_relabeled, weight="weight"))
                membership = {
                    reverse[n_relabeled]: i
                    for i, c in enumerate(communities)
                    for n_relabeled in c
                }
            except Exception as e2:
                print(
                    f"   [warn: community detection failed after relabel retry: {e2}]")
                membership = {}
        metrics["community"] = metrics.index.map(
            membership).fillna(-1).astype(int)

        metrics.to_csv(self.report_dir / "network_metrics.csv")

        if len(metrics) and "community" in metrics.columns:
            community_sent = metrics.groupby(
                "community")["avg_sentiment"].mean()
            community_sent.to_csv(
                self.report_dir / "sentiment_by_community.csv")

        if G.number_of_nodes() > 0:
            self._plot(G, metrics)
        return metrics

    def _plot(self, G, metrics):
        # Presentation-ready view: keep stronger edges and label only top PageRank nodes.
        edge_weights = [d.get("weight", 1) for _, _, d in G.edges(data=True)]
        if edge_weights:
            threshold = max(2, int(np.percentile(edge_weights, 75)))
            edges_to_keep = [(u, v) for u, v, d in G.edges(data=True) if d.get("weight", 1) >= threshold]
        else:
            edges_to_keep = []

        H = nx.DiGraph()
        H.add_nodes_from(G.nodes(data=True))
        H.add_edges_from((u, v, G[u][v]) for u, v in edges_to_keep)

        # If filtering is too aggressive, fall back to full graph.
        G_plot = H if H.number_of_edges() >= 5 else G

        pos = nx.spring_layout(G_plot, seed=42, k=0.9, iterations=100)
        nodes = list(G_plot.nodes())
        colors = [G_plot.nodes[n].get("avg_sentiment", 0) for n in nodes]
        sizes = [150 + 5000 * metrics.loc[n, "pagerank"] if n in metrics.index else 150 for n in nodes]

        fig, ax = plt.subplots(figsize=(14, 10), constrained_layout=True)
        nx.draw_networkx_edges(
            G_plot, pos, ax=ax, edge_color="gray", alpha=0.25, arrows=True, arrowsize=10, width=0.8
        )
        nx.draw_networkx_nodes(
            G_plot, pos, ax=ax, node_color=colors, cmap=plt.cm.RdYlGn, vmin=-1, vmax=1,
            node_size=sizes, linewidths=0.3, edgecolors="black"
        )

        label_nodes = []
        if "pagerank" in metrics.columns and len(metrics):
            label_nodes = metrics.sort_values("pagerank", ascending=False).head(20).index.tolist()
        labels = {n: n for n in label_nodes if n in G_plot}
        nx.draw_networkx_labels(G_plot, pos, labels=labels, font_size=8, ax=ax)

        ax.set_title("Truth Social Interaction Network (Filtered)\n(size = PageRank, color = sentiment)")
        ax.set_axis_off()
        fig.savefig(self.fig_dir / "interaction_network.png", dpi=200)
        plt.close(fig)

        # Keep a full-graph export too for reference/appendix.
        pos_full = nx.spring_layout(G, seed=42, k=0.6, iterations=80)
        fig2, ax2 = plt.subplots(figsize=(16, 12), constrained_layout=True)
        nx.draw_networkx_edges(G, pos_full, ax=ax2, edge_color="gray", alpha=0.12, arrows=False, width=0.5)
        nx.draw_networkx_nodes(
            G, pos_full, ax=ax2,
            node_color=[G.nodes[n].get("avg_sentiment", 0) for n in G.nodes],
            cmap=plt.cm.RdYlGn, vmin=-1, vmax=1,
            node_size=[100 + 2500 * metrics.loc[n, "pagerank"] if n in metrics.index else 100 for n in G.nodes],
            linewidths=0.2, edgecolors="black",
        )
        ax2.set_title("Truth Social Interaction Network (Full)")
        ax2.set_axis_off()
        fig2.savefig(self.fig_dir / "interaction_network_full.png", dpi=180)
        plt.close(fig2)
