"""
Tavily Deal News Gatherer
=========================
Fetches deal-related news for the current month using Tavily Search API.
topic="news" + start_date/end_date for month window.
Deduplicates, outputs CSV: date, headline, source.

Run:
    pip install tavily-python rapidfuzz python-dateutil
    python tavily_gatherer.py --apikey tvly-YOUR_KEY --output raw_deals.csv

Get a free API key at: https://tavily.com
Free tier: 1,000 credits/month · 1 credit per basic search
"""

import csv
import time
import argparse
import hashlib
import logging
import asyncio
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional

from tavily import TavilyClient
from rapidfuzz import fuzz
from dateutil import parser as dateparser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# 1. SEARCH QUERIES
#    Tavily is semantic — shorter, intent-driven queries work
#    better than long keyword strings. We run many focused
#    queries and merge results.
# ─────────────────────────────────────────────────────────────

QUERIES = [
    # M&A
    "company acquisition deal signed",
    "merger agreement announced",
    "takeover bid corporate deal",
    "leveraged buyout LBO deal",
    "management buyout MBO",
    "company acquired for billion",
    "company acquired for million",
    "definitive agreement to acquire",

    # Divestitures
    "company divests sells unit",
    "spin-off carve-out announced",
    "asset sale divestiture",

    # Take-Private
    "company going private deal",
    "take private leveraged buyout",

    # Funding Rounds
    "startup raises Series A funding",
    "startup raises Series B funding",
    "startup raises Series C funding",
    "startup raises Series D funding",
    "seed funding round closed",
    "pre-IPO funding round",
    "growth equity round closed",
    "bridge funding round startup",

    # PE / VC
    "private equity firm acquires",
    "venture capital investment round",
    "PE backed acquisition deal",
    "VC firm leads funding round",
    "KKR Blackstone Carlyle deal",
    "Sequoia Accel Lightspeed investment",

    # Stake deals
    "acquires minority stake company",
    "acquires majority stake company",
    "strategic equity stake deal",

    # JV
    "joint venture formed companies",
    "strategic partnership investment deal",

    # IPO
    "company IPO filing plans",
    "initial public offering announced",
    "DRHP filed SEBI listing",

    # India-specific
    "India startup funding acquisition",
    "D2C brand acquired India",
    "FMCG deal acquisition India",
    "Indian company merger deal",

    # Value signals
    "billion dollar acquisition deal",
    "hundred million funding round",
]

CALL_DELAY = 1.0   # seconds between API calls


# ─────────────────────────────────────────────────────────────
# 2. DATA MODEL
# ─────────────────────────────────────────────────────────────

@dataclass
class Article:
    headline:    str
    source:      str
    date:        str        # YYYY-MM-DD
    url:         str
    score:       float = 0.0
    fingerprint: str = field(default="", repr=False)

    def __post_init__(self):
        self.fingerprint = hashlib.md5(
            self.headline.lower().strip().encode()
        ).hexdigest()


# ─────────────────────────────────────────────────────────────
# 3. HELPERS
# ─────────────────────────────────────────────────────────────

def month_bounds() -> tuple[str, str]:
    """Return (start_date, end_date) as YYYY-MM-DD for current month."""
    today     = datetime.now(timezone.utc)
    start     = today.replace(day=1).strftime("%Y-%m-%d")
    end       = today.strftime("%Y-%m-%d")
    return start, end


def days_this_month() -> int:
    today = datetime.now(timezone.utc)
    return (today - today.replace(day=1)).days + 1


def extract_source(url: str) -> str:
    """Pull readable domain name from URL."""
    import re
    m = re.search(r"https?://(?:www\.)?([^/]+)", url or "")
    if not m:
        return "Unknown"
    domain = m.group(1)
    # Clean up common domains to readable names
    name_map = {
        "reuters.com":           "Reuters",
        "bloomberg.com":         "Bloomberg",
        "ft.com":                "Financial Times",
        "wsj.com":               "Wall Street Journal",
        "cnbc.com":              "CNBC",
        "economictimes.indiatimes.com": "Economic Times",
        "business-standard.com": "Business Standard",
        "livemint.com":          "Livemint",
        "moneycontrol.com":      "Moneycontrol",
        "techcrunch.com":        "TechCrunch",
        "fortune.com":           "Fortune",
        "forbes.com":            "Forbes",
        "businessinsider.com":   "Business Insider",
        "financialexpress.com":  "Financial Express",
        "thehindu.com":          "The Hindu",
        "businesstoday.in":      "Business Today",
        "inc42.com":             "Inc42",
        "yourstory.com":         "YourStory",
        "dealstreetasia.com":    "DealStreet Asia",
        "pehub.com":             "PE Hub",
        "axios.com":             "Axios",
        "theinformation.com":    "The Information",
        "morningstar.com":       "Morningstar",
    }
    for key, val in name_map.items():
        if key in domain:
            return val
    # Fallback: capitalise first segment
    return domain.split(".")[0].capitalize()


def parse_date(raw: Optional[str]) -> str:
    """Parse any date string → YYYY-MM-DD. Falls back to today."""
    if not raw:
        return datetime.now().strftime("%Y-%m-%d")
    try:
        dt = dateparser.parse(raw)
        return dt.strftime("%Y-%m-%d") if dt else raw[:10]
    except Exception:
        return raw[:10]


def fuzzy_is_duplicate(headline: str, seen: list[str], threshold: int = 82) -> bool:
    for s in seen:
        if fuzz.token_sort_ratio(headline.lower(), s.lower()) >= threshold:
            return True
    return False


def articles_from_response(response: dict) -> list[Article]:
    """Extract Article objects from a Tavily search response."""
    results = response.get("results") or []
    articles = []
    for item in results:
        title = (item.get("title") or "").strip()
        if not title:
            continue
        url        = item.get("url") or ""
        # Tavily returns published_date on news results
        raw_date   = item.get("published_date") or item.get("date") or ""
        score      = float(item.get("score") or 0.0)

        articles.append(Article(
            headline=title,
            source=extract_source(url),
            date=parse_date(raw_date),
            url=url,
            score=score,
        ))
    return articles


# ─────────────────────────────────────────────────────────────
# 4. GATHER
# ─────────────────────────────────────────────────────────────

def gather(apikey: str) -> list[Article]:
    client = TavilyClient(api_key=apikey)
    start_date, end_date = month_bounds()
    today = datetime.now(timezone.utc)

    log.info(f"Window     : {start_date} → {end_date}  ({today.strftime('%B %Y')})")
    log.info(f"Queries    : {len(QUERIES)}")

    all_articles: list[Article] = []
    failed = 0

    for i, query in enumerate(QUERIES):
        log.info(f"[{i+1}/{len(QUERIES)}] {query}")

        try:
            response = client.search(
                query=query,
                topic="news",
                start_date=start_date,
                end_date=end_date,
                max_results=10,
                search_depth="basic",    # 1 credit each
                include_answer=False,
                include_raw_content=False,
            )
        except Exception as e:
            log.warning(f"  ERROR — {type(e).__name__}: {e}")
            failed += 1
            time.sleep(CALL_DELAY * 2)
            continue

        batch = articles_from_response(response)
        log.info(f"  → {len(batch)} results")
        all_articles.extend(batch)
        time.sleep(CALL_DELAY)

    log.info(f"Raw total  : {len(all_articles)}  ({failed} queries failed)")
    return all_articles


async def async_gather_stream(apikey: str, start_date: str = None, end_date: str = None):
    """Async generator to yield progress logs and final articles back to FastAPI SSE."""
    client = TavilyClient(api_key=apikey)
    
    # Use custom dates if provided, otherwise default to current month
    if not start_date or not end_date:
        start_date, end_date = month_bounds()
    
    today = datetime.now(timezone.utc)

    yield {"type": "log", "msg": f"Window: {start_date} → {end_date} ({today.strftime('%B %Y')})"}
    yield {"type": "log", "msg": f"Executing {len(QUERIES)} semantic Tavily queries"}

    all_articles: list[Article] = []
    failed = 0

    for i, query in enumerate(QUERIES):
        yield {"type": "log", "msg": f"[~] [{i+1}/{len(QUERIES)}] {query}"}

        try:
            response = await asyncio.to_thread(
                client.search,
                query=query,
                topic="news",
                start_date=start_date,
                end_date=end_date,
                max_results=10,
                search_depth="basic",
                include_answer=False,
                include_raw_content=False,
            )
        except Exception as e:
            yield {"type": "log", "msg": f"  [ERROR] {type(e).__name__}: {str(e)[:50]}"}
            failed += 1
            await asyncio.sleep(CALL_DELAY * 2)
            continue

        batch = articles_from_response(response)
        yield {"type": "log", "msg": f"  [+] {len(batch)} results found"}
        all_articles.extend(batch)
        await asyncio.sleep(CALL_DELAY)

    yield {"type": "log", "msg": f"[✓] Gathered {len(all_articles)} raw headlines. ({failed} failed)"}
    yield {"type": "result", "articles": all_articles}

# ─────────────────────────────────────────────────────────────
# 5. DEDUPLICATE
# ─────────────────────────────────────────────────────────────

def deduplicate(articles: list[Article], threshold: int = 82) -> list[Article]:
    """
    Pass 1 — exact MD5 fingerprint
    Pass 2 — fuzzy token_sort_ratio >= threshold
    Sort by Tavily relevance score descending so best version wins.
    """
    articles.sort(key=lambda a: a.score, reverse=True)

    seen_fps:   set[str]      = set()
    seen_heads: list[str]     = []
    kept:       list[Article] = []

    for a in articles:
        if a.fingerprint in seen_fps:
            continue
        if fuzzy_is_duplicate(a.headline, seen_heads, threshold):
            continue
        seen_fps.add(a.fingerprint)
        seen_heads.append(a.headline)
        kept.append(a)

    log.info(f"Dedup      : {len(articles)} → {len(kept)}  (removed {len(articles)-len(kept)})")
    return kept


# ─────────────────────────────────────────────────────────────
# 6. OUTPUT
# ─────────────────────────────────────────────────────────────

def write_csv(articles: list[Article], path: str):
    # Final sort: date descending
    articles.sort(key=lambda a: a.date, reverse=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "headline", "source", "url"])
        for a in articles:
            writer.writerow([a.date, a.headline, a.source, a.url])
    log.info(f"Written    : {len(articles)} articles → {path}")


# ─────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────

def main():
    import os

    ap = argparse.ArgumentParser(description="Tavily Deal News Gatherer")
    ap.add_argument("--apikey", default=None,              help="Tavily API key — overrides TAVILY_API_KEY env var")
    ap.add_argument("--output", default="raw_deals.csv",   help="Output CSV path")
    ap.add_argument("--fuzzy",  type=int, default=82,      help="Fuzzy dedup threshold 0-100")
    args = ap.parse_args()

    # ── Resolve API key: flag → env → error ──────────────────
    apikey = args.apikey or os.environ.get("TAVILY_API_KEY")
    if not apikey:
        ap.error(
            "No API key found. Set TAVILY_API_KEY in your environment:\n"
            "  export TAVILY_API_KEY=tvly-...\n"
            "or pass it directly:\n"
            "  python tavily_gatherer.py --apikey tvly-..."
        )

    start_date, end_date = month_bounds()
    today = datetime.now(timezone.utc)

    print(f"\n── Tavily Deal News Gatherer ─────────────")
    print(f"  API key         : {apikey[:8]}{'*' * (len(apikey)-8)}")
    print(f"  Window          : {start_date} → {end_date}  ({today.strftime('%B %Y')})")
    print(f"  Queries         : {len(QUERIES)}")
    print(f"  Credits est.    : ~{len(QUERIES)} (1 per query, basic depth)")
    print(f"  Fuzzy threshold : {args.fuzzy}%")
    print(f"  Output          : {args.output}")
    print()

    raw    = gather(apikey=apikey)
    unique = deduplicate(raw, threshold=args.fuzzy)
    write_csv(unique, args.output)

    print(f"\n── Done ──────────────────────────────────")
    print(f"  Queries run     : {len(QUERIES)}")
    print(f"  Raw articles    : {len(raw)}")
    print(f"  After dedup     : {len(unique)}")
    print(f"  Output          : {args.output}")
    print(f"  Next step       : python pipeline.py --input {args.output}")


if __name__ == "__main__":
    main()