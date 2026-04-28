import ast
import re
import pandas as pd
from pathlib import Path

from .nltk_support import cleaning_tokenizer


def _parse_list_cell(cell) -> list:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    if isinstance(cell, list):
        return cell
    if isinstance(cell, str):
        try:
            v = ast.literal_eval(cell)
            return v if isinstance(v, list) else []
        except (ValueError, SyntaxError):
            return []


class DataCleaner:
    def __init__(self, out_dir="outputs/clean"):
        _sw, self._tokenize_impl, used_nltk = cleaning_tokenizer()
        self.stopwords = _sw
        if not used_nltk:
            print(
                "   ! NLTK download failed (often SSL on macOS). Using sklearn English "
                "stopwords + regex tokenization for Stage 3 features. "
                "See pipeline/nltk_support.py and `pip install certifi`."
            )
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _strip_html(text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = re.sub(r"<[^>]+>", " ", text)       # HTML tags
        text = re.sub(r"http\S+|www\.\S+", " ", text)  # URLs
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def _normalize(text: str) -> str:
        text = re.sub(r"[^\w\s@#!?.,]", "", text)
        return text.strip()

    def _tokenize(self, text: str) -> list[str]:
        return self._tokenize_impl(text)

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) == 0:
            print("   ! Cleaning: empty input; nothing to do.")
            return df

        df = df.copy()
        if "mentions" in df.columns:
            df["mentions"] = df["mentions"].map(_parse_list_cell)
        if "reblog_of" in df.columns:
            df["reblog_of"] = df["reblog_of"].where(
                df["reblog_of"].notna(), None)

        df["clean_content"] = df["raw_content"].apply(
            self._strip_html).apply(self._normalize)

        df = df[df["clean_content"].str.len() > 5].drop_duplicates(
            subset=["post_id"])
        lang = df["language"]
        eng_or_unknown = lang.isin(["en"]) | lang.isna()
        if lang.dtype == object:
            eng_or_unknown = eng_or_unknown | (lang == "")
        df = df[eng_or_unknown]

        df["tokens"] = df["clean_content"].apply(self._tokenize)
        df["token_count"] = df["tokens"].apply(len)
        df["vocab_size"] = df["tokens"].apply(lambda t: len(set(t)))
        df["avg_word_len"] = df["tokens"].apply(
            lambda t: sum(len(w) for w in t) / len(t) if t else 0
        )
        df["hashtag_count"] = df["raw_content"].str.count(r"#\w+")
        df["mention_count"] = df["raw_content"].str.count(r"@\w+")
        df["has_url"] = df["raw_content"].str.contains(
            r"http\S+", na=False).astype(int)

        out = self.out_dir / "clean_posts.csv"
        df.to_csv(out, index=False)
        print(f"Cleaned dataset: {len(df)} rows retained (written to {out})")
        return df
