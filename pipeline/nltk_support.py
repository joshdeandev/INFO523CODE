from __future__ import annotations

import os
import re
import ssl
from collections.abc import Callable


def configure_nltk_download_ssl() -> None:
    try:
        import certifi
        ca = certifi.where()
    except ImportError:
        return

    for key in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        os.environ.setdefault(key, ca)

    def _https_context() -> ssl.SSLContext:
        return ssl.create_default_context(cafile=ca)

    try:
        ssl._create_default_https_context = _https_context
    except (AttributeError, TypeError):
        pass


def _try_nltk_downloads() -> bool:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    configure_nltk_download_ssl()
    for pkg in ("stopwords", "punkt", "vader_lexicon", "punkt_tab"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:  # noqa: BLE001
            pass
    try:
        stopwords.words("english")
        word_tokenize("Sanity check.")
    except (LookupError, OSError, ValueError):
        return False
    return True


def _sklearn_stopwords() -> set[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return set(ENGLISH_STOP_WORDS)


def _tokenize_simple(text: str, sw: set[str]) -> list[str]:
    bare = re.sub(r"[^A-Za-z\s]", " ", text)
    return [t for t in re.findall(r"[a-z]+", bare.lower()) if t not in sw and len(t) > 1]


_CLEANING_CACHE: tuple[set[str],
                       Callable[[str], list[str]], bool] | None = None


def cleaning_tokenizer() -> tuple[set[str], Callable[[str], list[str]], bool]:
    global _CLEANING_CACHE
    if _CLEANING_CACHE is not None:
        return _CLEANING_CACHE

    if _try_nltk_downloads():
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize

        sw = set(stopwords.words("english"))

        def _tok(t: str) -> list[str]:
            return [w for w in word_tokenize(t.lower()) if w not in sw and w.isalpha()]

        _CLEANING_CACHE = (sw, _tok, True)
        return _CLEANING_CACHE

    sw = _sklearn_stopwords()

    def _tok(t: str) -> list[str]:
        return _tokenize_simple(t, sw)

    _CLEANING_CACHE = (sw, _tok, False)
    return _CLEANING_CACHE


def build_vader_analyzer():
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer

    configure_nltk_download_ssl()
    nltk.download("vader_lexicon", quiet=True)
    try:
        return SentimentIntensityAnalyzer()
    except LookupError as e:
        raise RuntimeError(
            "NLTK could not load VADER (vader_lexicon). This is often an SSL or "
            "network issue on macOS. Try:\n"
            "  1) python -m pip install --upgrade certifi\n"
            "  2) Run: /Applications/Python\\ 3.14/Install\\ Certificates.command "
            "(adjust version; use this if you installed from python.org)\n"
            "  3) Manually: python -m nltk.downloader vader_lexicon"
        ) from e
