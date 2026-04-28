import ast
import hashlib
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
USERS_FILE = PROJECT_ROOT / "users.txt"
RAW_POSTS = PROJECT_ROOT / "outputs" / "raw" / "raw_posts.csv"
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)

DRY_RUN = False


class GoBack(Exception):
    """Raised to return to the previous menu."""


class QuitUtility(Exception):
    """Raised to exit the utility entirely."""


def prompt(msg: str, default: Optional[str] = None) -> str:
    suffix = f" [{default}]" if default else ""
    try:
        raw = input(f"{msg}{suffix} > ").strip()
    except (KeyboardInterrupt, EOFError):
        raise QuitUtility()
    low = raw.lower()
    if low in {"q", "quit", "exit"}:
        raise QuitUtility()
    if low in {"b", "back"}:
        raise GoBack()
    return raw or (default or "")


def prompt_int(msg: str, default: int, min_val: int = 1) -> int:
    while True:
        raw = prompt(msg, str(default))
        try:
            val = int(raw)
            if val < min_val:
                print(f"   ! Must be >= {min_val}")
                continue
            return val
        except ValueError:
            print("   ! Please enter an integer (or 'b' / 'q').")


def prompt_yes_no(msg: str, default: bool = True) -> bool:
    d = "y" if default else "n"
    while True:
        raw = prompt(f"{msg} (y/n)", d).lower()
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("   ! Please answer y or n.")


def pause(msg: str = "Press Enter to continue..."):
    try:
        input(msg)
    except (KeyboardInterrupt, EOFError):
        raise QuitUtility()


def banner(title: str):
    mode = "[DRY-RUN]" if DRY_RUN else "[LIVE]"
    print("\n" + "=" * 60)
    print(f"  {title}  {mode}")
    print("=" * 60)


def load_existing_users() -> set[str]:
    if not USERS_FILE.exists():
        return set()
    return {
        line.strip() for line in USERS_FILE.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def save_users(users: set[str], header: Optional[str] = None, append: bool = False):
    if DRY_RUN:
        print(f"\n[DRY-RUN] Would write {len(users)} users to {USERS_FILE}")
        print(f"[DRY-RUN] Sample: {sorted(users)[:10]}")
        return
    existing = load_existing_users() if append else set()
    merged = sorted(existing | users)
    lines = []
    if header:
        lines.append(f"# {header}")
        lines.append(
            f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
        lines.append("")
    lines.extend(merged)
    USERS_FILE.write_text("\n".join(lines) + "\n")
    print(f"\n✓ Wrote {len(merged)} users to {USERS_FILE}")
    if append and existing:
        added = len(users - existing)
        print(
            f"  ({added} new, {len(users & existing)} already present, {len(existing)} preserved)")


class MockApi:

    _MOCK_NAMES = [
        "patriotVoice", "libertyBell", "freedomFirst", "weThePeople",
        "truthSeeker", "redDawn", "eagleEye", "nightWatch",
        "civicMind", "plainTalk", "frontPorch", "heartland",
        "oldGlory", "newDawn", "silentMajority", "mainStreet",
        "steadfast", "clearSkies", "openRoad", "quietStorm",
        "ironWill", "brightLine", "trueNorth", "keystoneX",
        "mapleLeaf", "riverRun", "canyonEcho", "meadowLark",
        "harborLight", "stoneBridge", "oakRidge", "pineValley",
    ]

    def __init__(self):
        self.rng = random.Random(42)

    @staticmethod
    def _seeded_rng(key: str, salt: str = "") -> random.Random:
        h = hashlib.sha1(f"{key}::{salt}".encode()).hexdigest()
        return random.Random(int(h[:16], 16))

    def lookup(self, username: str) -> dict:
        r = self._seeded_rng(username, "lookup")
        return {
            "username": username,
            "id": r.randint(10_000, 999_999),
            "followers_count": int(10 ** r.uniform(2.5, 6.5)),
            "following_count": r.randint(50, 2000),
            "statuses_count": r.randint(10, 50_000),
        }

    def tag_timeline(self, tag: str):
        r = self._seeded_rng(tag, "tag")
        for i in range(300):
            author = r.choice(self._MOCK_NAMES +
                              [f"user_{tag}_{r.randint(1, 99)}"])
            yield {
                "id": f"mock_{tag}_{i}",
                "account": {"username": author},
                "content": f"mock post about #{tag}",
            }

    def _followers_or_following(self, username: str, salt: str, count: int):
        r = self._seeded_rng(username, salt)
        pool_size = r.randint(40, 120)
        pool = [f"{username[:3]}_{salt[0]}_{i}" for i in range(pool_size)]
        pool += r.sample(self._MOCK_NAMES, k=min(8, len(self._MOCK_NAMES)))
        r.shuffle(pool)
        for u in pool[:count]:
            yield {"username": u, "followers_count": r.randint(100, 500_000)}

    def user_followers(self, username: str, limit: int = 50):
        yield from self._followers_or_following(username, "followers", limit)

    def user_following(self, username: str, limit: int = 50):
        yield from self._followers_or_following(username, "following", limit)

    def hashtag(self, tag: str, limit: int = 100):
        n = 0
        batch: list = []
        for post in self.tag_timeline(tag):
            batch.append(post)
            if len(batch) >= 40:
                yield batch
                n += len(batch)
                batch = []
                if n >= limit:
                    return
        if batch:
            yield batch


def get_api():
    if DRY_RUN:
        print("  [dry-run] using MockApi — no network calls")
        return MockApi()
    from truthbrush.api import Api
    return Api(
        username=os.getenv("TRUTHSOCIAL_USERNAME"),
        password=os.getenv("TRUTHSOCIAL_PASSWORD"),
    )


def iter_tag_posts(api, tag: str, max_posts: int):
    if hasattr(api, "tag_timeline") and not hasattr(api, "hashtag"):
        for i, post in enumerate(api.tag_timeline(tag)):
            if i >= max_posts:
                return
            yield post
        return
    if not hasattr(api, "hashtag"):
        raise TypeError(
            "API object has no hashtag() or tag_timeline() for topic discovery.")
    n = 0
    for batch in api.hashtag(tag, limit=max_posts):
        for post in batch:
            yield post
            n += 1
            if n >= max_posts:
                return


def confirm_credentials() -> bool:
    if DRY_RUN:
        return True
    user = os.getenv("TRUTHSOCIAL_USERNAME")
    pw = os.getenv("TRUTHSOCIAL_PASSWORD")
    if user and pw:
        return True
    print("\n✗ Missing credentials.")
    print(
        f"   Expected TRUTHSOCIAL_USERNAME and TRUTHSOCIAL_PASSWORD in {ENV_FILE}")
    print("   (Tip: enable Dry-Run mode from the main menu to test without creds.)")
    return False


def _parse_mentions(cell) -> list[str]:
    if pd.isna(cell):
        return []
    if isinstance(cell, list):
        return cell
    try:
        val = ast.literal_eval(cell)
        return val if isinstance(val, list) else []
    except (ValueError, SyntaxError):
        return []


def strategy_manual():
    banner("Strategy 1: Manual Seed List")
    print("Enter usernames one per line. No '@' prefix needed.")
    print("Type 'done' or submit empty line to finish.")
    print("Navigation: 'b' = back, 'q' = quit\n")

    collected: set[str] = set()
    while True:
        try:
            raw = input(f"  [{len(collected):>3}] username > ").strip()
        except (KeyboardInterrupt, EOFError):
            raise QuitUtility()
        low = raw.lower()
        if low in {"q", "quit", "exit"}:
            raise QuitUtility()
        if low in {"b", "back"}:
            raise GoBack()
        if low in {"done", ""}:
            break
        cleaned = raw.lstrip("@").strip()
        if not cleaned.replace("_", "").isalnum():
            print("   ! Usernames may contain only letters, digits, and underscores.")
            continue
        if cleaned in collected:
            print(f"   ! {cleaned} already added.")
            continue
        collected.add(cleaned)

    if not collected:
        print("\nNo users entered. Returning to main menu.")
        return

    print(f"\nCollected {len(collected)} user(s):")
    for u in sorted(collected):
        print(f"  - {u}")
    append = prompt_yes_no(
        "Append to existing users.txt? (no = overwrite)", default=True)
    save_users(collected, header="Manual seed list", append=append)


def strategy_snowball():
    banner("Strategy 2: Snowball From Existing Scrape")
    print("Extracts all @mentioned and reblogged usernames from a prior run.")
    print(f"Expected at: {RAW_POSTS}\n")

    if not RAW_POSTS.exists():
        if DRY_RUN:
            print("[DRY-RUN] Simulating a scrape with synthetic data...")
            df = _fake_raw_posts_df()
        else:
            print(f"✗ No scrape found at {RAW_POSTS}")
            print("\nSetup required:")
            print("  1. Populate users.txt (try Strategy 1 first)")
            print("  2. Run: python main.py")
            print("  3. Return here once outputs/raw/raw_posts.csv exists")
            print("\n(Tip: enable Dry-Run mode from main menu to preview this strategy.)")
            pause()
            return
    else:
        print(f"Loading {RAW_POSTS}...")
        df = pd.read_csv(RAW_POSTS)

    print(
        f"  Loaded {len(df)} posts from {df['username'].nunique()} seed users")

    min_mentions = prompt_int(
        "Minimum times a user must appear", default=2, min_val=1)
    include_reblogs = prompt_yes_no(
        "Include reblogged accounts?", default=True)
    include_mentions = prompt_yes_no(
        "Include @mentioned accounts?", default=True)

    counts: dict[str, int] = {}
    if include_mentions:
        for cell in df["mentions"]:
            for u in _parse_mentions(cell):
                counts[u] = counts.get(u, 0) + 1
    if include_reblogs:
        for u in df["reblog_of"].dropna():
            counts[u] = counts.get(u, 0) + 1

    discovered = {u for u, c in counts.items() if c >= min_mentions}
    existing = load_existing_users()
    new_only = discovered - existing

    print(f"\nFound {len(discovered)} candidates meeting threshold.")
    print(f"  {len(new_only)} are new (not already in users.txt)")
    if not new_only:
        pause()
        return

    top = sorted(new_only, key=lambda u: counts[u], reverse=True)[:20]
    print("\nTop 20 new candidates by interaction count:")
    for u in top:
        print(f"  {counts[u]:>4}x  {u}")

    max_add = prompt_int(
        f"How many of the {len(new_only)} new users to add? (0 = all)",
        default=min(50, len(new_only)), min_val=0,
    )
    to_add = new_only if max_add == 0 or max_add >= len(new_only) else \
        set(sorted(new_only, key=lambda u: counts[u], reverse=True)[:max_add])

    save_users(
        to_add, header=f"Snowball expansion (min_mentions={min_mentions})", append=True)


def _fake_raw_posts_df() -> pd.DataFrame:
    """Synthetic raw_posts.csv for dry-run testing of Strategy 2."""
    rng = random.Random(7)
    rows = []
    seeds = sorted(load_existing_users()) or ["seedA", "seedB", "seedC"]
    pool = MockApi._MOCK_NAMES
    for i in range(200):
        rows.append({
            "username": rng.choice(seeds),
            "post_id": f"mock_{i}",
            "mentions": str(rng.sample(pool, k=rng.randint(0, 3))),
            "reblog_of": rng.choice([None] + rng.sample(pool, k=4)),
        })
    return pd.DataFrame(rows)


def strategy_hashtag():
    banner("Strategy 3: Hashtag / Topic Timeline")
    print("Pulls recent posts under a hashtag and collects their authors.\n")

    if not confirm_credentials():
        pause()
        return

    tag = prompt("Hashtag to sample (without the '#')")
    if not tag:
        return
    tag = tag.lstrip("#")

    max_users = prompt_int("Max unique users to collect",
                           default=100, min_val=5)
    max_posts = prompt_int(
        "Max posts to scan (safety cap)", default=500, min_val=10)

    print(f"\nPulling #{tag}...")
    try:
        api = get_api()
    except Exception as e:
        print(f"✗ Could not initialize API: {e}")
        pause()
        return

    collected: set[str] = set()
    scanned = 0
    try:
        for post in iter_tag_posts(api, tag, max_posts):
            scanned += 1
            acct = (post.get("account") or {}).get("username")
            if acct:
                collected.add(acct)
            if len(collected) >= max_users or scanned >= max_posts:
                break
            if scanned % 50 == 0:
                print(
                    f"  ...scanned {scanned} posts, {len(collected)} unique users")
    except Exception as e:
        print(f"\n! API error after {scanned} posts: {e}")
        if not collected:
            pause()
            return

    print(
        f"\nCollected {len(collected)} users from {scanned} posts under #{tag}.")
    if not collected:
        pause()
        return

    append = prompt_yes_no("Append to existing users.txt?", default=True)
    save_users(collected, header=f"Hashtag sampling: #{tag}", append=append)


def strategy_stratified():
    banner("Strategy 4: Stratified Sampling by Follower Tier")
    print("Looks up each candidate's follower count and slots into tiers.\n")

    if not confirm_credentials():
        pause()
        return

    print("Candidate pool source:")
    print("  1) Existing users.txt")
    print("  2) Paste a list now")
    print("  3) From outputs/raw/raw_posts.csv")
    choice = prompt("Choose 1/2/3")

    candidates: set[str] = set()
    if choice == "1":
        candidates = load_existing_users()
        if not candidates:
            print("✗ users.txt is empty.")
            pause()
            return
    elif choice == "2":
        print("\nPaste usernames (empty line to finish):")
        while True:
            try:
                raw = input("  > ").strip()
            except (KeyboardInterrupt, EOFError):
                raise QuitUtility()
            if not raw:
                break
            candidates.add(raw.lstrip("@"))
    elif choice == "3":
        if not RAW_POSTS.exists() and not DRY_RUN:
            print(f"✗ {RAW_POSTS} not found. Run the pipeline first.")
            pause()
            return
        df = _fake_raw_posts_df() if DRY_RUN and not RAW_POSTS.exists() else pd.read_csv(RAW_POSTS)
        for cell in df["mentions"]:
            candidates.update(_parse_mentions(cell))
        candidates.update(df["reblog_of"].dropna().unique())
        candidates.update(df["username"].unique())
    else:
        print("Invalid choice.")
        return

    print(f"\nCandidate pool: {len(candidates)} users")

    high_min = prompt_int("High-tier minimum followers", default=100_000)
    mid_min = prompt_int("Mid-tier minimum followers", default=10_000)
    target_per_tier = prompt_int("Target users per tier", default=20)
    max_lookups = prompt_int(
        "Max API lookups (safety cap)",
        default=min(300, len(candidates)), min_val=1,
    )

    print(f"\nLooking up up to {max_lookups} users...")
    api = get_api()
    tiers: dict[str, list[tuple[str, int]]] = {
        "high": [], "mid": [], "low": []}
    processed = 0

    for username in sorted(candidates):
        if processed >= max_lookups:
            break
        if all(len(tiers[t]) >= target_per_tier for t in tiers):
            print("  All tiers filled — stopping early.")
            break
        try:
            info = api.lookup(username)
            if not info:
                continue
            followers = info.get("followers_count", 0)
            if followers >= high_min and len(tiers["high"]) < target_per_tier:
                tiers["high"].append((username, followers))
            elif followers >= mid_min and len(tiers["mid"]) < target_per_tier:
                tiers["mid"].append((username, followers))
            elif followers < mid_min and len(tiers["low"]) < target_per_tier:
                tiers["low"].append((username, followers))
        except Exception as e:
            print(f"  [skip {username}: {e}]")
        processed += 1
        if processed % 10 == 0:
            print(f"  ...{processed} looked up "
                  f"(H:{len(tiers['high'])} M:{len(tiers['mid'])} L:{len(tiers['low'])})")
        if not DRY_RUN:
            time.sleep(0.5)

    print(f"\nFinal tier assignment after {processed} lookups:")
    for tier_name, members in tiers.items():
        print(f"\n  --- {tier_name.upper()} ({len(members)} users) ---")
        for u, f in sorted(members, key=lambda x: -x[1]):
            print(f"    {f:>9,}  {u}")

    selected = {u for members in tiers.values() for u, _ in members}
    if not selected:
        pause()
        return

    if prompt_yes_no(f"\nSave {len(selected)} stratified users to users.txt?", default=True):
        save_users(
            selected, header="Stratified sample (H/M/L tiers)", append=True)


def strategy_fof():
    banner("Strategy 5: Follower-of-Follower Expansion")
    print("For each user in users.txt (the 'seeds'), pulls their followers or")
    print("followings, counts how often each candidate appears across seeds,")
    print("and surfaces accounts that overlap in MULTIPLE seeds' networks.")
    print("This tends to find coherent communities around your existing list.\n")

    if not confirm_credentials():
        pause()
        return

    seeds = sorted(load_existing_users())
    if not seeds:
        print("✗ users.txt is empty — need at least 1 seed user.")
        print("  Run Strategy 1 first to add seeds.")
        pause()
        return

    print(f"Loaded {len(seeds)} seed(s): {', '.join(seeds[:5])}"
          + ("..." if len(seeds) > 5 else ""))

    print("\nExpand from:")
    print("  f) Followers-of-seeds  (who follows your seed users)")
    print("  g) Following-of-seeds  (who your seeds follow)")
    direction = prompt("Choose f/g", default="f").lower()
    if direction not in {"f", "g"}:
        print("Invalid choice.")
        return
    fetch_fn_name = "user_followers" if direction == "f" else "user_following"

    max_seeds = prompt_int(
        "Max seeds to expand from (0 = all)",
        default=min(20, len(seeds)), min_val=0,
    )
    if max_seeds > 0 and max_seeds < len(seeds):
        seeds = seeds[:max_seeds]

    per_seed_limit = prompt_int(
        "Max accounts to pull per seed", default=100, min_val=10)
    min_overlap = prompt_int(
        "Min number of seeds a candidate must appear in",
        default=max(2, len(seeds) // 5), min_val=1,
    )
    max_add = prompt_int(
        "Max new users to add (0 = all qualifying)", default=50, min_val=0)

    api = get_api()
    if not hasattr(api, fetch_fn_name):
        print(f"✗ API has no method '{fetch_fn_name}'. "
              f"Check your truthbrush version or switch to dry-run mode.")
        pause()
        return

    fetch_fn = getattr(api, fetch_fn_name)
    appearances: dict[str, set[str]] = {}
    follower_counts: dict[str, int] = {}

    print(f"\nExpanding from {len(seeds)} seed(s)...\n")
    for i, seed in enumerate(seeds, 1):
        print(f"  [{i}/{len(seeds)}] fetching {fetch_fn_name} for {seed}...")
        pulled = 0
        try:
            for account in fetch_fn(seed, limit=per_seed_limit):
                uname = account.get("username")
                if not uname or uname == seed:
                    continue
                appearances.setdefault(uname, set()).add(seed)
                if "followers_count" in account:
                    follower_counts[uname] = account["followers_count"]
                pulled += 1
                if pulled >= per_seed_limit:
                    break
        except Exception as e:
            print(f"      ! error: {e}")
            continue
        print(f"      pulled {pulled} accounts")
        if not DRY_RUN:
            time.sleep(0.7)

    existing = load_existing_users()
    qualifying = {
        u: seeds_set for u, seeds_set in appearances.items()
        if len(seeds_set) >= min_overlap and u not in existing
    }

    print(f"\n{len(appearances)} unique candidates discovered across seeds.")
    print(f"{len(qualifying)} appear in >= {min_overlap} seed networks AND aren't already in users.txt.")

    if not qualifying:
        pause()
        return

    ranked = sorted(
        qualifying.items(),
        key=lambda kv: (len(kv[1]), follower_counts.get(kv[0], 0)),
        reverse=True,
    )

    print("\nTop 20 candidates (overlap × followers):")
    print(f"  {'overlap':>8}  {'followers':>10}  username")
    for u, seeds_set in ranked[:20]:
        print(f"  {len(seeds_set):>8}  {follower_counts.get(u, 0):>10,}  {u}")

    to_add = {u for u, _ in ranked[:max_add]
              } if max_add > 0 else set(qualifying.keys())
    if prompt_yes_no(f"\nAdd {len(to_add)} users to users.txt?", default=True):
        save_users(to_add,
                   header=f"Follower-of-follower expansion "
                   f"({fetch_fn_name}, min_overlap={min_overlap})",
                   append=True)


STRATEGIES = {
    "1": ("Manual seed list",                   strategy_manual),
    "2": ("Snowball from existing scrape",      strategy_snowball),
    "3": ("Hashtag / topic timeline",           strategy_hashtag),
    "4": ("Stratified by follower-count tier",  strategy_stratified),
    "5": ("Follower-of-follower expansion",     strategy_fof),
}


def show_current_state():
    existing = load_existing_users()
    mode = "DRY-RUN (no API calls, no writes)" if DRY_RUN else "LIVE"
    print(f"\nMode: {mode}")
    print(f"Current users.txt: {len(existing)} users"
          + (f" (sample: {', '.join(sorted(existing)[:5])}...)" if existing else " (empty)"))


def toggle_dry_run():
    global DRY_RUN
    DRY_RUN = not DRY_RUN
    state = "ENABLED" if DRY_RUN else "DISABLED"
    print(f"\n✓ Dry-run mode {state}")
    if DRY_RUN:
        print("  • API calls are replaced with a deterministic mock")
        print("  • users.txt will NOT be modified")
        print("  • Credentials in .env are not required")
    pause()


def main_menu():
    while True:
        banner("Truth Social users.txt Builder")
        show_current_state()
        print("\nChoose a strategy:")
        for key, (label, _) in STRATEGIES.items():
            print(f"  {key}) {label}")
        print("  v) View current users.txt")
        print("  c) Clear users.txt")
        print(
            f"  d) Toggle dry-run mode (currently: {'ON' if DRY_RUN else 'OFF'})")
        print("  q) Quit")

        try:
            choice = prompt("\nYour choice")
        except GoBack:
            continue
        except QuitUtility:
            print("\nExiting. Goodbye.")
            return

        if choice in STRATEGIES:
            _, fn = STRATEGIES[choice]
            try:
                fn()
            except GoBack:
                print("↩ Returning to main menu.")
                continue
            except QuitUtility:
                print("\nExiting. Goodbye.")
                return
        elif choice == "v":
            users = sorted(load_existing_users())
            print(f"\n{len(users)} users in users.txt:")
            for u in users:
                print(f"  {u}")
            pause()
        elif choice == "c":
            if prompt_yes_no("Really clear users.txt?", default=False):
                if DRY_RUN:
                    print("[DRY-RUN] Would clear users.txt")
                else:
                    USERS_FILE.write_text("")
                    print("✓ Cleared.")
        elif choice == "d":
            toggle_dry_run()
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    try:
        main_menu()
    except QuitUtility:
        print("\nExiting. Goodbye.")
        sys.exit(0)
