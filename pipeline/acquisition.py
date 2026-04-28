from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

try:
    from truthbrush.api import (
        CFBlockException,
        GeoblockException,
        LoginErrorException,
    )
except ImportError:
    CFBlockException = GeoblockException = LoginErrorException = Exception


def _row_from_status(st: dict, default_username: str) -> dict:
    reblog = st.get("reblog")
    if reblog:
        author = (st.get("account") or {}).get("username") or default_username
        body = reblog
        reblog_of = (reblog.get("account") or {}).get("username")
    else:
        author = (st.get("account") or {}).get("username") or default_username
        body = st
        reblog_of = None

    mentions: list = []
    for m in (body.get("mentions") or []):
        if isinstance(m, dict) and m.get("username"):
            mentions.append(m["username"])

    tags: list = []
    for t in (body.get("tags") or []):
        if isinstance(t, dict) and t.get("name"):
            tags.append(t["name"])
        elif isinstance(t, str):
            tags.append(t)

    return {
        "username": author,
        "post_id": str(body.get("id", st.get("id", ""))),
        "created_at": body.get("created_at") or st.get("created_at"),
        "raw_content": body.get("content") or "",
        "replies_count": int(body.get("replies_count") or 0),
        "reblogs_count": int(body.get("reblogs_count") or 0),
        "favourites_count": int(body.get("favourites_count") or 0),
        "reblog_of": reblog_of,
        "mentions": str(mentions),
        "tags": str(tags),
        "language": body.get("language"),
    }


def _configure_truthbrush_logging() -> None:
    """
    truthbrush uses Loguru and logs at ERROR from `_get` whenever a response
    is not valid JSON (common with Cloudflare challenges, 403, or HTML error pages).
    That can flood the console while the client still retried or returned empty.
    Suppress by default; set TRUTHBRUSH_VERBOSE=1 to see full client logs.
    """
    if os.getenv("TRUTHBRUSH_VERBOSE", "").lower() in ("1", "true", "yes"):
        return
    try:
        from loguru import logger

        logger.disable("truthbrush")
    except ImportError:
        pass


class TruthSocialAcquirer:
    def __init__(self, raw_dir: str = "outputs/raw", delay_sec: float = 5.0):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.delay_sec = delay_sec
        load_dotenv()

    def acquire(self, users: list[str], posts_per_user: int = 200) -> pd.DataFrame:
        os.environ.setdefault("DEBUG", "false")
        _configure_truthbrush_logging()
        from truthbrush.api import Api

        user = os.getenv("TRUTHSOCIAL_USERNAME")
        password = os.getenv("TRUTHSOCIAL_PASSWORD")
        if not user or not password:
            raise RuntimeError(
                "Missing TRUTHSOCIAL_USERNAME or TRUTHSOCIAL_PASSWORD in the environment. "
                "Set them in a .env file in the project root, or use an alternate workflow."
            )

        try:
            api = Api(username=user, password=password)
        except Exception as e:
            raise RuntimeError(
                "Could not create Truth Social API client.") from e

        rows: list[dict] = []
        for u in users:
            try:
                n = 0
                for post in api.pull_statuses(u, replies=False):
                    rows.append(_row_from_status(post, u))
                    n += 1
                    if n >= posts_per_user:
                        break
                if n == 0:
                    print(
                        f"   [skip {u}: no posts returned (private, suspended, or empty)]")
            except (LoginErrorException, GeoblockException, CFBlockException) as e:
                print(f"   [skip {u}: auth or access error: {e}]")
            except Exception as e:
                user
                print(f"   [skip {u}: {e}]")
            time.sleep(self.delay_sec)

        if not rows:
            raise RuntimeError(
                "No posts were acquired. Check credentials, usernames, and that accounts have public posts."
            )

        df = pd.DataFrame(rows)
        out = self.raw_dir / "raw_posts.csv"
        df.to_csv(out, index=False)
        print(f"   Wrote {len(df)} posts to {out}")
        return df
