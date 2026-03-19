"""
FMCG Deal Intelligence Pipeline
================================
Agent 1  →  Bulk LLM pre-processor  (filter + dedupe + club)
Agent 2  →  Per-deal LLM enrichment (structured output via Pydantic)
Agent 3  →  Pure-Python JSON assembler → newsletter_data.json

Run:
    pip install openai pydantic pandas python-dateutil rapidfuzz
    python pipeline.py --input data.csv --output newsletter_data.json
"""

import json
import csv
import os
import argparse
import asyncio
import logging
import glob
import re
import time
from datetime import datetime, date
from typing import Optional
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field
from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv
import httpx
from bs4 import BeautifulSoup

load_dotenv()

GOOGLE_API_KEY = os.getenv("google_key")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-5.4-mini"
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT", "no").strip().lower() == "yes"

# ─────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    """Create a logger that writes to logs/run_NNN.log with incremental numbering."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    existing = sorted(glob.glob(str(log_dir / "run_*.log")))
    if existing:
        last_num = int(Path(existing[-1]).stem.split("_")[1])
        run_num = last_num + 1
    else:
        run_num = 1

    log_file = log_dir / f"run_{run_num:03d}.log"

    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(fh)

    # Also log to console at INFO level
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    logger.info(f"Logging to {log_file}")
    return logger


# ─────────────────────────────────────────────
# Rate limiter (configurable via RATE_LIMIT env)
# ─────────────────────────────────────────────

class RateLimiter:
    """
    Async-aware sliding-window rate limiter.
    Enforces RPM (requests per minute) across sync and async calls.
    Set RATE_LIMIT=yes in .env to enable.
    """

    def __init__(self, rpm: int = 10, enabled: bool = True):
        self.rpm = rpm
        self.enabled = enabled
        self.interval = 60.0 / rpm  # seconds between requests
        self._lock = asyncio.Lock()
        self._timestamps: list[float] = []

    async def wait(self):
        """Async wait — call before each async API request."""
        if not self.enabled:
            return
        async with self._lock:
            now = time.monotonic()
            # Purge timestamps older than 60s
            self._timestamps = [t for t in self._timestamps if now - t < 60.0]
            if len(self._timestamps) >= self.rpm:
                sleep_for = 60.0 - (now - self._timestamps[0]) + 0.1
                if sleep_for > 0:
                    logging.getLogger("pipeline").debug(
                        f"Rate limiter: sleeping {sleep_for:.1f}s (hit {self.rpm} RPM)"
                    )
                    await asyncio.sleep(sleep_for)
            self._timestamps.append(time.monotonic())

    def wait_sync(self):
        """Sync wait — call before each sync API request."""
        if not self.enabled:
            return
        now = time.monotonic()
        self._timestamps = [t for t in self._timestamps if now - t < 60.0]
        if len(self._timestamps) >= self.rpm:
            sleep_for = 60.0 - (now - self._timestamps[0]) + 0.1
            if sleep_for > 0:
                logging.getLogger("pipeline").debug(
                    f"Rate limiter: sleeping {sleep_for:.1f}s (hit {self.rpm} RPM)"
                )
                time.sleep(sleep_for)
        self._timestamps.append(time.monotonic())

# ─────────────────────────────────────────────
# Pydantic models — typed contracts between agents
# ─────────────────────────────────────────────

class RawRow(BaseModel):
    """Simplified CSV row — only headline, date, and source link."""
    date: Optional[str]
    headline: str
    source_link: Optional[str]


class CleanDealMeta(BaseModel):
    """
    Output of Agent 1.
    One entry per unique FMCG deal after filtering, deduplication and clubbing.
    'row_indices' links back to the original CSV rows that were merged.
    Structured deal info (acquirer, target, value etc.) is NOT extracted here —
    that's Agent 2's job using scraped article content.
    """
    row_indices: list[int] = Field(description="Original CSV row indices that make up this deal")
    headline_raw: str       = Field(description="Best single headline from source rows")
    source_name: str
    source_url: Optional[str]
    source_date: Optional[str]
    fmcg_score: float       = Field(description="0.0–1.0 FMCG relevance score")
    confidence: str         = Field(description="confirmed | watch")
    club_note: Optional[str]= Field(description="If rows were clubbed, brief note on why")


class EnrichedDeal(BaseModel):
    """
    Output of Agent 2.
    One entry per CleanDealMeta, fully enriched for the newsletter.
    All deal details extracted from scraped article content.
    """
    headline: str           = Field(description="Punchy, specific newsletter headline — max 15 words")
    body: str               = Field(description="2-sentence summary — context + significance")
    deal_value: str         = Field(description="Human-readable e.g. '$620M' or 'Undisclosed'")
    deal_type: str          = Field(description="M&A | Investment | Divestiture | Take-Private")
    tags: list[str]         = Field(description="3 tags max: deal subtype, sub-sector, region")
    region: str             = Field(description="North America | Europe | Asia-Pacific | Latin America | Middle East | Africa | Global")
    sector: str             = Field(description="Normalised sub-sector e.g. 'Health & Wellness', 'Beverages'")
    credibility: str        = Field(description="high | medium | low")
    verified_sources: int   = Field(description="Number of independent sources confirming this deal")
    source_name: str
    source_url: str
    source_date: str
    confidence: str         = Field(description="confirmed | watch")
    watch_tag: Optional[str]= Field(description="If watch: 'Unconfirmed' | 'Rumour' | 'Developing'")


class NewsletterJSON(BaseModel):
    """Final output — exact schema expected by newsletter.html."""
    meta: dict
    snapshot: dict
    confirmed_deals: list[dict]
    regions: list[dict]
    sectors: list[dict]
    analyst_note: str
    watch_deals: list[dict]


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def load_csv(path: str) -> list[RawRow]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(RawRow(
                date=r.get("Date") or None,
                headline=r.get("Headline", "").strip(),
                source_link=r.get("Source_Link") or None,
            ))
    return rows


# FMCG keyword sets for pre-filtering
FMCG_KEYWORDS = re.compile(
    r"\b(fmcg|food|beverage|snack|dairy|cereal|nutrition|personal care|skincare"
    r"|beauty|cosmetic|grooming|household|detergent|soap|shampoo|toothpaste"
    r"|pet food|baby food|infant|diaper|tissue|cleaning|condiment|spice"
    r"|sauce|confection|chocolate|candy|ice cream|frozen|bakery|meat"
    r"|poultry|seafood|organic|plant.based|vegan|protein|supplement"
    r"|vitamin|wellness|health.food|probiotic|prebiotic|soda|juice"
    r"|coffee|tea|water|energy drink|alcohol|beer|wine|spirit|liquor"
    r"|whisky|vodka|rum|gin|d2c|direct.to.consumer|quick commerce"
    r"|grocery|food delivery|meal kit|packaged food|consumer.brand"
    r"|unilever|nestl|p&g|procter|colgate|henkel|reckitt|mars|mondelez"
    r"|pepsico|coca.cola|danone|kraft|heinz|kellogg|general mills"
    r"|ferrero|campari|diageo|hindustan unilever|itc|marico|dabur"
    r"|emami|godrej|britannia|amul|parle|haldiram|yoga bar|minimalist"
    r"|lenskart|zepto|swish|country delight|farmley|foxtale|plix)\b",
    re.IGNORECASE,
)

NOT_FMCG_KEYWORDS = re.compile(
    r"\b(automotive|real estate|gaming|entertainment|smart home"
    r"|commercial vehicle|financial service|insurance|banking"
    r"|semiconductor|telecom|aerospace|defense|mining|oil|gas"
    r"|construction|infrastructure|pharma.infra|retail pharmacy)\b",
    re.IGNORECASE,
)


def keyword_prefilter(rows: list[RawRow]) -> list[RawRow]:
    """Fast regex pre-filter: keep rows whose headlines match FMCG terms."""
    log = logging.getLogger("pipeline")
    filtered = []
    for r in rows:
        if NOT_FMCG_KEYWORDS.search(r.headline):
            log.debug(f"Keyword filter REJECT (not-FMCG): {r.headline[:80]}")
            continue
        if FMCG_KEYWORDS.search(r.headline):
            filtered.append(r)
        else:
            # Ambiguous — let through for LLM to decide
            log.debug(f"Keyword filter PASS (ambiguous): {r.headline[:80]}")
            filtered.append(r)
    log.info(f"Keyword pre-filter: {len(rows)} → {len(filtered)} rows")
    return filtered


def format_value(v: Optional[float]) -> str:
    if v is None:
        return "Undisclosed"
    if v >= 1_000_000_000:
        return f"${v/1_000_000_000:.1f}B"
    if v >= 1_000_000:
        return f"${v/1_000_000:.0f}M"
    return f"${v:,.0f}"


def domain_from_url(url: Optional[str]) -> str:
    if not url:
        return "Unknown"
    m = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return m.group(1) if m else url[:40]


def parse_iso_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def infer_week_label(deals: list[EnrichedDeal]) -> str:
    dates = [parse_iso_date(d.source_date) for d in deals if d.source_date]
    dates = [d for d in dates if d]
    if not dates:
        return datetime.now().strftime("%d %B %Y")
    lo, hi = min(dates), max(dates)
    if lo == hi:
        return lo.strftime("%-d %B %Y")
    return f"{lo.strftime('%-d')}–{hi.strftime('%-d %B %Y')}"


# ─────────────────────────────────────────────
# Agent 1 — Bulk LLM pre-processor
# ─────────────────────────────────────────────

def agent1_bulk_preprocess(rows: list[RawRow], client: OpenAI, rate_limiter: RateLimiter) -> list[CleanDealMeta]:
    """
    Single LLM call with all rows (headline + date + source only).
    Returns filtered, deduped, clubbed list of FMCG deals.
    """
    # Build a compact row dump for the prompt — NO structured columns
    rows_text = []
    for i, r in enumerate(rows):
        rows_text.append(
            f"[{i}] {r.headline} | "
            f"Date: {r.date} | "
            f"Source: {domain_from_url(r.source_link)}"
        )

    rows_block = "\n".join(rows_text)

    system = """You are a senior FMCG deals analyst. You receive a batch of deal headlines (with date and source domain only — no structured metadata). Your job is to filter, deduplicate, and club them.

FMCG scope: food & beverages, personal care, household products, beauty, nutrition, pet food, dairy, snacks, D2C consumer brands, quick commerce (grocery/food delivery), consumer health. 

NOT FMCG: automotive, real estate, gaming/entertainment, smart home tech, luxury fashion (unless cosmetics), retail pharmacy infrastructure, commercial vehicles, financial services.

TASKS:
1. FILTER — assign each headline an fmcg_score (0.0–1.0). Remove rows with fmcg_score < 0.5.
2. DEDUPE — if two headlines clearly describe the same deal, keep the more informative one.
3. CLUB — if headlines describe different stages of the same deal (e.g. "Company X raises Series B" and "Company X closes Series B extension"), merge them into one entry with a club_note.

Return a JSON array. Each element must match this schema exactly:
{
  "row_indices": [int, ...],
  "headline_raw": "best single headline from source rows",
  "source_name": "domain name of source",
  "source_url": "string or null",
  "source_date": "string or null",
  "fmcg_score": float,
  "confidence": "confirmed | watch",
  "club_note": "string or null"
}

confidence = "watch" if the deal is unconfirmed, rumoured, or only sourced from one low-tier outlet.
Return ONLY the JSON array. No preamble, no markdown fences."""

    user = f"Here are the deal headlines:\n\n{rows_block}\n\nReturn the cleaned FMCG deal list as a JSON array."

    rate_limiter.wait_sync()
    log = logging.getLogger("pipeline")
    log.info("Agent 1: sending headline-only bulk pre-processing request to LLM")
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=4000,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    log.debug(f"Agent 1: received response, usage={response.usage}")

    raw_text = response.choices[0].message.content.strip()
    # Strip accidental markdown fences
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    raw_list = json.loads(raw_text)

    # Hydrate with original row data for fields the LLM might not have
    results = []
    for item in raw_list:
        indices = item.get("row_indices", [])
        # Fallback source URL from original row if LLM left it null
        if not item.get("source_url") and indices:
            item["source_url"] = rows[indices[0]].source_link
        if not item.get("source_date") and indices:
            item["source_date"] = rows[indices[0]].date
        results.append(CleanDealMeta(**item))

    return results


# ─────────────────────────────────────────────
# Agent 2 — Per-deal LLM enrichment
# ─────────────────────────────────────────────

async def scrape_url(url: str, timeout: float = 10.0) -> str:
    """Fetch a URL and return extracted text content (max 3000 chars)."""
    if not url or url == "#":
        return ""
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as http:
            resp = await http.get(url, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove script/style tags
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return text[:3000]
    except Exception:
        return ""


async def agent2_enrich_deal(deal: CleanDealMeta, article_content: str, aclient: AsyncOpenAI, rate_limiter: RateLimiter) -> EnrichedDeal:
    """
    Takes a headline + scraped article content and extracts ALL deal details
    (acquirer, target, value, sector, deal type, region) from the article.
    Returns fully enriched EnrichedDeal.
    """
    log = logging.getLogger("pipeline")

    system = """You are a concise financial journalist writing for an FMCG deal intelligence newsletter.
You receive a deal headline and the scraped article content from the source URL.
Your job is to EXTRACT all deal details from the article and return a structured JSON object.

You must extract:
- Who is acquiring/investing (acquirer/investor)
- What company is being acquired/invested in (target)
- Deal value
- Deal type
- Sector/sub-sector
- Region
- Source credibility

Schema (return ONLY valid JSON, no fences):
{
  "headline": "max 15 words, punchy, specific — rewrite from the article",
  "body": "exactly 2 sentences: first gives the what/who/how-much, second gives market context or significance",
  "deal_value": "human-readable e.g. $620M or $1.2B or Undisclosed",
  "deal_type": "M&A | Investment | Divestiture | Take-Private",
  "tags": ["max 3 tags: deal subtype, sub-sector, region"],
  "region": "North America | Europe | Asia-Pacific | Latin America | Middle East | Africa | Global",
  "sector": "clean sub-sector name e.g. Health & Wellness, Beverages, Personal Care",
  "credibility": "high | medium | low",
  "verified_sources": int,
  "source_name": "publication name",
  "source_url": "url string",
  "source_date": "DD Mon YYYY",
  "confidence": "confirmed | watch",
  "watch_tag": "Unconfirmed | Rumour | Developing | null"
}

credibility rules:
- high: Reuters, Bloomberg, FT, WSJ, Nikkei — confirmed deal
- medium: ET, Business Standard, Mint, regional press — or unconfirmed from Tier 1
- low: blogs, press releases only, social media

watch_tag is non-null only when confidence = "watch".
If the article content is empty or unhelpful, do your best with the headline alone."""

    user = f"Headline: {deal.headline_raw}\nSource: {deal.source_name}\nSource URL: {deal.source_url}\nDate: {deal.source_date}"
    if article_content:
        user += f"\n\nScraped article content:\n{article_content}"
    else:
        user += "\n\n(Article content could not be scraped — extract what you can from the headline)"

    await rate_limiter.wait()
    log.info(f"Agent 2: enriching '{deal.headline_raw[:60]}'")
    response = await aclient.chat.completions.create(
        model=MODEL,
        max_tokens=1000,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    log.debug(f"Agent 2: response for '{deal.headline_raw[:30]}', usage={response.usage}")

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    data = json.loads(raw)
    return EnrichedDeal(**data)


# ─────────────────────────────────────────────
# Agent 3 — Pure Python JSON assembler
# ─────────────────────────────────────────────

def agent3_assemble_json(
    deals: list[EnrichedDeal],
    client: OpenAI,
    rate_limiter: RateLimiter,
    issue_number: int = 1,
) -> NewsletterJSON:
    """
    No LLM except one call for the analyst_note.
    Sorts, splits, computes stats, builds the final NewsletterJSON.
    """

    # ── Split confirmed vs watch ──
    confirmed = [d for d in deals if d.confidence == "confirmed"]
    watch     = [d for d in deals if d.confidence == "watch"]

    # ── Sort confirmed by raw deal value descending ──
    def val_sort(d: EnrichedDeal) -> float:
        m = re.search(r"[\d.]+", d.deal_value.replace(",", ""))
        if not m:
            return 0.0
        v = float(m.group())
        if "B" in d.deal_value:
            v *= 1_000
        return v

    confirmed.sort(key=val_sort, reverse=True)

    # ── Snapshot stats ──
    ma_types     = {"M&A", "Divestiture", "Take-Private", "Acquisition", "Merger"}
    invest_types = {"Investment", "Venture Capital", "Private Equity"}

    ma_count  = sum(1 for d in confirmed if d.deal_type in ma_types)
    inv_count = sum(1 for d in confirmed if d.deal_type in invest_types)

    disclosed_values = []
    for d in confirmed:
        m = re.search(r"[\d.]+", d.deal_value.replace(",", ""))
        if m and d.deal_value != "Undisclosed":
            v = float(m.group())
            if "B" in d.deal_value:
                v *= 1000
            disclosed_values.append(v)

    avg_val = format_value(sum(disclosed_values)/len(disclosed_values) * 1_000_000) if disclosed_values else "N/A"

    # ── Region breakdown ──
    region_counts = Counter(d.region for d in confirmed)
    max_count = max(region_counts.values()) if region_counts else 1
    regions = [
        {
            "name": r,
            "count": c,
            "pct": round(c / max_count * 100),
        }
        for r, c in region_counts.most_common()
    ]

    # ── Sector breakdown ──
    sector_counts = Counter(d.sector for d in confirmed)
    sectors = [
        {"name": s, "count": c}
        for s, c in sector_counts.most_common()
    ]

    # ── Analyst note — one small LLM call ──
    deal_summaries = "\n".join(
        f"- {d.headline} ({d.deal_value}, {d.sector})"
        for d in confirmed[:8]
    )
    rate_limiter.wait_sync()
    log = logging.getLogger("pipeline")
    log.info("Agent 3: generating analyst note")
    note_resp = client.chat.completions.create(
        model=MODEL,
        max_tokens=200,
        messages=[{
            "role": "user",
            "content": (
                f"Write a 2-sentence editorial analyst note for an FMCG deals newsletter. "
                f"Identify the dominant theme and forward-looking implication. "
                f"Tone: FT editorial, no fluff.\n\nDeals this week:\n{deal_summaries}"
            ),
        }],
    )
    analyst_note = note_resp.choices[0].message.content.strip().strip('"')

    # ── Serialise confirmed deals ──
    def deal_to_dict(d: EnrichedDeal) -> dict:
        return {
            "headline":         d.headline,
            "body":             d.body,
            "tags":             d.tags,
            "deal_value":       d.deal_value,
            "deal_type":        d.deal_type,
            "source_name":      d.source_name,
            "source_url":       d.source_url or "#",
            "source_date":      d.source_date,
            "credibility":      d.credibility,
            "verified_sources": d.verified_sources,
        }

    def watch_to_dict(d: EnrichedDeal) -> dict:
        return {
            "headline":    d.headline,
            "note":        d.body,
            "tag":         d.watch_tag or "Developing",
            "source_name": d.source_name,
            "source_url":  d.source_url or "#",
            "source_date": d.source_date,
        }

    week_label = infer_week_label(deals)

    return NewsletterJSON(
        meta={
            "title":    "FMCG Deal Intelligence",
            "subtitle": "M&A & Investments · Benori Research",
            "week":     week_label,
            "issue":    issue_number,
        },
        snapshot={
            "total_deals":       len(confirmed) + len(watch),
            "ma_count":          ma_count,
            "investment_count":  inv_count,
            "avg_deal_size":     avg_val,
            "confirmed":         len(confirmed),
            "watch":             len(watch),
        },
        confirmed_deals=[deal_to_dict(d) for d in confirmed],
        regions=regions,
        sectors=sectors,
        analyst_note=analyst_note,
        watch_deals=[watch_to_dict(d) for d in watch],
    )


# ─────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────

async def run_pipeline(input_path: str, output_path: str, issue: int = 1):
    log = setup_logging()
    log.info(f"Pipeline started — input={input_path}, output={output_path}, issue={issue}")
    log.info(f"Model={MODEL}, Rate limiting={'ON (10 RPM)' if RATE_LIMIT_ENABLED else 'OFF'}")

    client = OpenAI(base_url=BASE_URL, api_key=OPENROUTER_API_KEY)
    aclient = AsyncOpenAI(base_url=BASE_URL, api_key=OPENROUTER_API_KEY)
    rate_limiter = RateLimiter(rpm=10, enabled=RATE_LIMIT_ENABLED)

    log.info(f"[1/6] Loading CSV: {input_path}")
    rows = load_csv(input_path)
    log.info(f"      {len(rows)} rows loaded")

    log.info("[2/6] Keyword pre-filter...")
    rows = keyword_prefilter(rows)

    log.info("[3/6] Agent 1 — headline-only LLM filtering (dedupe + club)...")
    clean_deals = agent1_bulk_preprocess(rows, client, rate_limiter)
    log.info(f"      {len(clean_deals)} FMCG deals after LLM filtering")

    log.info(f"[4/6] Batch scraping {len(clean_deals)} source URLs...")
    scrape_tasks = [scrape_url(deal.source_url) for deal in clean_deals]
    scraped_contents = await asyncio.gather(*scrape_tasks)
    scraped_contents = list(scraped_contents)
    scraped_count = sum(1 for s in scraped_contents if s)
    log.info(f"      {scraped_count}/{len(clean_deals)} URLs scraped successfully")

    log.info(f"[5/6] Agent 2 — per-deal enrichment from articles ({len(clean_deals)} deals in parallel)...")
    enrich_tasks = [
        agent2_enrich_deal(deal, content, aclient, rate_limiter)
        for deal, content in zip(clean_deals, scraped_contents)
    ]
    enriched = await asyncio.gather(*enrich_tasks)
    enriched = list(enriched)
    log.info(f"      {len(enriched)} deals enriched")

    log.info("[6/6] Agent 3 — assembling newsletter JSON...")
    newsletter = agent3_assemble_json(enriched, client, rate_limiter, issue_number=issue)

    log.info(f"Writing output: {output_path}")
    data_dict = newsletter.model_dump()
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data_dict, f, indent=2, ensure_ascii=False)
    
    js_path = str(output_path).replace(".json", ".js")
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("window.__NEWSLETTER_DATA__ = ")
        json.dump(data_dict, f, indent=2, ensure_ascii=False)
        f.write(";\n")

    # Stats summary
    snap = newsletter.snapshot
    log.info(f"\n── Pipeline complete ──")
    log.info(f"   Total deals : {snap['total_deals']}")
    log.info(f"   Confirmed   : {snap['confirmed']}")
    log.info(f"   To watch    : {snap['watch']}")
    log.info(f"   M&A         : {snap['ma_count']}")
    log.info(f"   Investments : {snap['investment_count']}")
    log.info(f"   Avg size    : {snap['avg_deal_size']}")
    log.info(f"   Output      : {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FMCG Newsletter Pipeline")
    parser.add_argument("--input",  default="data.csv",              help="Input CSV path")
    parser.add_argument("--output", default="newsletter_data.json",  help="Output JSON path")
    parser.add_argument("--issue",  type=int, default=1,             help="Newsletter issue number")
    args = parser.parse_args()
    asyncio.run(run_pipeline(args.input, args.output, args.issue))