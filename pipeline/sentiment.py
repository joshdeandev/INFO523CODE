import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.sparse import hstack, csr_matrix
import warnings

from sklearn.feature_extraction.text import TfidfVectorizer

from .nltk_support import build_vader_analyzer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import KFold, train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning


class TfidfSentimentPipeline:

    META_FEATURES = [
        "token_count", "vocab_size", "avg_word_len",
        "hashtag_count", "mention_count", "has_url",
        "favourites_count", "reblogs_count", "replies_count",
    ]

    LABELS = ["Negative", "Neutral", "Positive"]

    def __init__(self,
                 out_dir="outputs/reports",
                 fig_dir="outputs/figures",
                 max_features=8000,
                 ngram_range=(1, 2),
                 min_df=3):
        self.vader = build_vader_analyzer()
        self._max_features = max_features
        self._ngram_range = ngram_range
        self._min_df_default = min_df
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.scaler = StandardScaler()
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fig_dir = Path(fig_dir)
        self.fig_dir.mkdir(parents=True, exist_ok=True)

    def _rebuild_vectorizer(self, n_docs: int) -> None:
        min_df = self._min_df_default
        if n_docs < 30:
            min_df = 1
        elif n_docs < 100:
            min_df = min(2, self._min_df_default)
        self.vectorizer = TfidfVectorizer(
            max_features=self._max_features,
            ngram_range=self._ngram_range,
            min_df=min_df,
            sublinear_tf=True,
            strip_accents="unicode",
        )

    def _bootstrap_vader(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["vader_compound"] = df["clean_content"].apply(
            lambda t: self.vader.polarity_scores(t)["compound"]
        )
        df["vader_label"] = pd.cut(
            df["vader_compound"],
            bins=[-1.01, -0.05, 0.05, 1.01],
            labels=self.LABELS,
        ).astype(str)
        return df

    def _build_tfidf_lexicon(self, df: pd.DataFrame, X_tfidf) -> pd.DataFrame:
        sign = np.sign(df["vader_compound"].values)  # -1, 0, +1
        weights = X_tfidf.multiply(sign.reshape(-1, 1))  # signed TF-IDF
        term_numer = np.asarray(weights.sum(axis=0)).flatten()
        term_denom = np.asarray(X_tfidf.sum(axis=0)).flatten()
        term_denom[term_denom == 0] = 1e-9

        lexicon = pd.DataFrame({
            "term": self.vectorizer.get_feature_names_out(),
            "polarity": term_numer / term_denom,
            "mass": term_denom,
        })
        subset = lexicon[lexicon["mass"] > lexicon["mass"].quantile(0.25)]
        if len(subset) > 0:
            lexicon = subset
        lexicon.sort_values("polarity", inplace=True)
        lexicon.to_csv(
            self.out_dir / "tfidf_sentiment_lexicon.csv", index=False)
        return lexicon

    def _refine_labels_with_tfidf(self, df: pd.DataFrame, X_tfidf, lexicon: pd.DataFrame) -> pd.DataFrame:
        vocab = self.vectorizer.vocabulary_
        polarity_vec = np.zeros(len(vocab))
        for _, row in lexicon.iterrows():
            idx = vocab.get(row["term"])
            if idx is not None:
                polarity_vec[idx] = row["polarity"]

        doc_polarity = np.asarray(X_tfidf.dot(polarity_vec)).flatten()
        df = df.copy()
        df["tfidf_polarity"] = doc_polarity

        neg_th = np.quantile(doc_polarity, 0.33)
        pos_th = np.quantile(doc_polarity, 0.66)
        df["tfidf_label"] = np.where(
            doc_polarity <= neg_th, "Negative",
            np.where(doc_polarity >= pos_th, "Positive", "Neutral"),
        )
        return df

    def _select_best_model(self, X, y):
        candidates = {
            "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "LinearSVC": LinearSVC(class_weight="balanced", max_iter=10000),
            "MultinomialNB": MultinomialNB(),
        }
        n = len(y)
        _, counts = np.unique(y, return_counts=True)
        min_count = int(counts.min()) if len(counts) else 0
        if n >= 10 and min_count >= 2:
            n_splits = min(5, min_count, max(n // 3, 2))
            n_splits = max(2, n_splits)
            cv = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=42)
        else:
            kf = min(3, n - 1) if n > 2 else 2
            kf = max(2, kf)
            cv = KFold(n_splits=kf, shuffle=True, random_state=42)
        n_tfidf = len(self.vectorizer.get_feature_names_out())
        scores: dict = {}
        convergence_flags: dict[str, bool] = {}
        for name, model in candidates.items():
            try:
                X_use = X if name != "MultinomialNB" else X[:, :n_tfidf]
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", ConvergenceWarning)
                    s = cross_val_score(
                        model, X_use, y, cv=cv, scoring="f1_macro").mean()
                    convergence_flags[name] = any(
                        isinstance(wi.message, ConvergenceWarning) for wi in w
                    )
                scores[name] = s
            except Exception as e:
                print(f"   [skip {name}: {e}]")
                convergence_flags[name] = False
        if not scores:
            raise RuntimeError(
                "All classifiers failed during cross-validation. Add more data or check features.")
        best_name = max(scores, key=scores.get)

        if (
            "LinearSVC" in scores
            and "LogReg" in scores
            and convergence_flags.get("LinearSVC", False)
            and (scores["LinearSVC"] - scores["LogReg"]) <= 0.005
        ):
            print(
                "   [info] LinearSVC had convergence warnings and was near-tied with "
                "LogReg; using LogReg for stability."
            )
            best_name = "LogReg"

        print(f"   Model CV macro-F1 scores: {scores}")
        print(f"   Selected: {best_name}")
        best = candidates[best_name]
        if best_name == "MultinomialNB":
            return best.fit(X[:, :n_tfidf], y), best_name, scores
        return best.fit(X, y), best_name, scores

    def fit_transform(self, df: pd.DataFrame) -> dict:
        if len(df) < 3:
            raise ValueError(
                "Need at least a few posts after cleaning to run the sentiment model.")

        self._rebuild_vectorizer(len(df))

        df = self._bootstrap_vader(df)

        try:
            X_tfidf = self.vectorizer.fit_transform(
                df["clean_content"].fillna(""))
        except ValueError as e:
            raise ValueError(
                "TF-IDF could not be fit (empty or degenerate text).") from e
        if X_tfidf.shape[1] == 0:
            raise ValueError(
                "TF-IDF returned zero features; lower min_df or add more text.")

        lexicon = self._build_tfidf_lexicon(df, X_tfidf)
        df = self._refine_labels_with_tfidf(df, X_tfidf, lexicon)

        for c in self.META_FEATURES:
            if c not in df.columns:
                df[c] = 0

        X_meta = self.scaler.fit_transform(df[self.META_FEATURES].fillna(0))
        X_meta_nn = X_meta - X_meta.min(axis=0)
        X_full = hstack([X_tfidf, csr_matrix(X_meta_nn)])

        y = df["tfidf_label"].values
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_full, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X_full, y, test_size=0.2, random_state=42, stratify=None
            )

        if len(y_train) < 3:
            raise ValueError("Training split too small; collect more posts.")

        model, model_name, cv_scores = self._select_best_model(
            X_train, y_train)
        y_pred = model.predict(
            X_test if model_name != "MultinomialNB" else X_test[:, : len(
                self.vectorizer.get_feature_names_out())]
        )

        report = classification_report(y_test, y_pred)
        with open(self.out_dir / "tfidf_classifier_report.txt", "w") as f:
            f.write(
                f"Classifier: {model_name} on TF-IDF(1-2grams) + metadata\n")
            f.write("Label source: TF-IDF lexicon refinement of VADER bootstrap\n")
            f.write(f"CV macro-F1 scores: {cv_scores}\n\n")
            f.write(report)

        self._plot_top_terms(lexicon)
        self._plot_confusion(y_test, y_pred)
        self._plot_label_agreement(df)

        df.to_csv(self.out_dir / "labeled_posts.csv", index=False)

        return {
            "df": df,
            "vectorizer": self.vectorizer,
            "scaler": self.scaler,
            "model": model,
            "model_name": model_name,
            "cv_scores": cv_scores,
            "lexicon": lexicon,
        }

    def _plot_top_terms(self, lexicon: pd.DataFrame, top_n=20):
        if len(lexicon) == 0:
            return
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        top_n = min(top_n, len(lexicon))
        top_pos = lexicon.nlargest(top_n, "polarity")
        top_neg = lexicon.nsmallest(top_n, "polarity")
        axes[0].barh(top_neg["term"], top_neg["polarity"], color="tomato")
        axes[0].set_title("Most Negative TF-IDF Terms")
        axes[0].invert_yaxis()
        axes[1].barh(top_pos["term"], top_pos["polarity"],
                     color="mediumseagreen")
        axes[1].set_title("Most Positive TF-IDF Terms")
        axes[1].invert_yaxis()
        plt.tight_layout()
        plt.savefig(self.fig_dir / "tfidf_top_polar_terms.png", dpi=150)
        plt.close()

    def _plot_confusion(self, y_true, y_pred):
        labels = self.LABELS
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        plt.figure(figsize=(6, 5))
        plt.imshow(cm, cmap="Blues")
        plt.xticks(range(len(labels)), labels)
        plt.yticks(range(len(labels)), labels)
        cm_max = max(cm.max(), 1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                plt.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm_max / 2 else "black")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix — TF-IDF Classifier")
        plt.tight_layout()
        plt.savefig(self.fig_dir / "tfidf_confusion_matrix.png", dpi=150)
        plt.close()

    def _plot_label_agreement(self, df: pd.DataFrame):
        ct = pd.crosstab(df["vader_label"],
                         df["tfidf_label"], normalize="index")
        ct = ct.reindex(index=self.LABELS, columns=self.LABELS).fillna(0)
        plt.figure(figsize=(6, 5))
        plt.imshow(ct, cmap="Purples", vmin=0, vmax=1)
        plt.xticks(range(3), self.LABELS)
        plt.yticks(range(3), self.LABELS)
        for i in range(3):
            for j in range(3):
                plt.text(j, i, f"{ct.iloc[i, j]:.2f}",
                         ha="center", va="center")
        plt.xlabel("TF-IDF Label")
        plt.ylabel("VADER Bootstrap Label")
        plt.title("Label Agreement: VADER vs TF-IDF Refinement")
        plt.tight_layout()
        plt.savefig(self.fig_dir / "label_agreement.png", dpi=150)
        plt.close()
