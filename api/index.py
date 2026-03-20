"""
FMCG Deal Intelligence — FastAPI Web App
Serves the HTMX frontend and orchestrates the pipeline.
"""

import asyncio
import csv
import io
import json
import os
import re
import time
import logging
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI

load_dotenv()

# ── Paths ──
BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
DATA_CSV = BASE_DIR / "data.csv"
OUTPUT_JSON = BASE_DIR / "newsletter_data.json"
NEWSLETTER_HTML = BASE_DIR / "newsletter.html"

# ── Import pipeline components ──
import sys
sys.path.insert(0, str(BASE_DIR))
from script import (
    RawRow, CleanDealMeta, EnrichedDeal,
    load_csv, keyword_prefilter, domain_from_url,
    agent1_bulk_preprocess, agent2_enrich_deal, agent3_assemble_json,
    scrape_url, RateLimiter, format_value,
    RATE_LIMIT_ENABLED, MODEL, BASE_URL,
)
from tavily_gatherer import async_gather_stream, deduplicate

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GOOGLE_API_KEY = os.getenv("google_key")

# ── In-memory state ──
app_state = {
    "rows": [],
    "filename": "",
    "result": None,
    "running": False,
}


# ── App ──
app = FastAPI(title="FMCG Deal Intelligence")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ── Routes ──

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    # Count sample rows
    sample_rows = 0
    if DATA_CSV.exists():
        with open(DATA_CSV) as f:
            sample_rows = sum(1 for _ in csv.reader(f)) - 1  # minus header

    return templates.TemplateResponse("ingest.html", {
        "request": request,
        "step": 1,
        "sample_rows": sample_rows,
        "data_loaded": bool(app_state["rows"]),
        "message": "",
    })


@app.post("/upload", response_class=HTMLResponse)
async def upload_csv(request: Request, file: UploadFile = File(...)):
    content = await file.read()
    text = content.decode("utf-8")

    rows = []
    reader = csv.DictReader(io.StringIO(text))
    for r in reader:
        rows.append(RawRow(
            date=r.get("Date") or None,
            headline=r.get("Headline", "").strip(),
            source_link=r.get("Source_Link") or None,
        ))

    app_state["rows"] = rows
    app_state["filename"] = file.filename
    app_state["result"] = None

    return templates.TemplateResponse("upload_result.html", {
        "request": request,
        "filename": file.filename,
        "row_count": len(rows),
    })


@app.post("/use-sample")
async def use_sample():
    rows = load_csv(str(DATA_CSV))
    app_state["rows"] = rows
    app_state["filename"] = "data.csv (sample)"
    app_state["result"] = None

    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/run", status_code=303)


@app.get("/preview", response_class=HTMLResponse)
async def preview(request: Request):
    if not app_state["rows"]:
        # Load sample if no data
        rows = load_csv(str(DATA_CSV))
        app_state["rows"] = rows
        app_state["filename"] = "data.csv (sample)"

    rows_display = []
    for r in app_state["rows"]:
        rows_display.append({
            "headline": r.headline,
            "date": r.date,
            "source_domain": domain_from_url(r.source_link),
        })

    return templates.TemplateResponse("preview.html", {
        "request": request,
        "step": 2,
        "rows": rows_display,
    })


@app.get("/run", response_class=HTMLResponse)
async def run_page(request: Request, source: Optional[str] = None, start: Optional[str] = None, end: Optional[str] = None):
    if source != "fetch" and not app_state["rows"]:
        rows = load_csv(str(DATA_CSV))
        app_state["rows"] = rows
        app_state["filename"] = "data.csv (sample)"

    return templates.TemplateResponse("running.html", {
        "request": request,
        "step": 3,
        "source": source,
        "start": start,
        "end": end,
    })


@app.get("/run/stream")
async def run_stream(source: Optional[str] = None, start: Optional[str] = None, end: Optional[str] = None):
    """SSE endpoint — runs the pipeline and streams progress events."""

    async def event_generator():
        def send(data: dict) -> str:
            return f"data: {json.dumps(data)}\n\n"

        try:
            if source == "fetch":
                apikey = os.getenv("TAVILY_API_KEY")
                if not apikey:
                    yield send({"error": "TAVILY_API_KEY is not set in environment.", "log": "[ERROR] Missing Tavily API Key", "level": "le"})
                    return
                
                date_label = f"{start} → {end}" if start and end else "current month"
                yield send({"stage": 0, "status": "running", "detail": f"Gathering live news ({date_label})…", "log": f"[~] Starting Tavily Live Gatherer ({date_label})…", "level": "lb"})
                await asyncio.sleep(0.1)
                
                fetched_articles = []
                async for event in async_gather_stream(apikey, start_date=start, end_date=end):
                    if event["type"] == "log":
                        yield send({"stage": 0, "status": "running", "detail": "Searching for recent FMCG deals…", "log": event["msg"], "level": "lw"})
                    elif event["type"] == "result":
                        fetched_articles = event["articles"]
                        
                # Deduplicate and convert to pipeline format
                unique_articles = deduplicate(fetched_articles)
                rows = [RawRow(
                    date=a.date,
                    headline=a.headline,
                    source_link=a.url
                ) for a in unique_articles]
                
                app_state["rows"] = rows
                app_state["filename"] = "Tavily Live Source"
                
                yield send({
                    "stage": 0, "status": "done",
                    "detail": f"{len(rows)} articles found",
                    "log": f"[✓] Gatherer complete: {len(rows)} unique matching articles", "level": "lg"
                })
            else:
                rows = app_state["rows"]
                if not rows:
                    rows = load_csv(str(DATA_CSV))
                    app_state["rows"] = rows

            client = OpenAI(base_url=BASE_URL, api_key=OPENROUTER_API_KEY)
            aclient = AsyncOpenAI(base_url=BASE_URL, api_key=OPENROUTER_API_KEY)
            rate_limiter = RateLimiter(rpm=10, enabled=RATE_LIMIT_ENABLED)

            # ── Stage 1: Keyword pre-filter ──
            yield send({"stage": 1, "status": "running", "detail": f"Filtering {len(rows)} headlines…", "log": f"[~] Starting keyword pre-filter on {len(rows)} rows", "level": "lb"})
            await asyncio.sleep(0.1)

            t0 = time.time()
            filtered = keyword_prefilter(rows)
            t1 = time.time()

            yield send({
                "stage": 1, "status": "done",
                "detail": f"{len(rows)} → {len(filtered)} rows",
                "time": f"{t1-t0:.1f}s",
                "log": f"[✓] Keyword filter: {len(rows)} → {len(filtered)} rows ({t1-t0:.1f}s)", "level": "lg"
            })

            # ── Stage 2: Agent 1 — LLM filter ──
            yield send({"stage": 2, "status": "running", "detail": f"Sending {len(filtered)} headlines to LLM…", "log": f"[~] Agent 1: headline-only LLM filtering ({len(filtered)} rows)", "level": "lb"})
            await asyncio.sleep(0.1)

            t0 = time.time()
            clean_deals = agent1_bulk_preprocess(filtered, client, rate_limiter)
            t1 = time.time()

            yield send({
                "stage": 2, "status": "done",
                "detail": f"{len(clean_deals)} FMCG deals after filtering",
                "time": f"{t1-t0:.1f}s",
                "log": f"[✓] Agent 1 complete: {len(clean_deals)} deals ({t1-t0:.1f}s)", "level": "lg"
            })

            # ── Stage 3: Batch scraping ──
            yield send({"stage": 3, "status": "running", "detail": f"Scraping {len(clean_deals)} URLs…", "log": f"[~] Batch scraping {len(clean_deals)} source URLs", "level": "lb"})
            await asyncio.sleep(0.1)

            t0 = time.time()
            scrape_tasks = [scrape_url(deal.source_url) for deal in clean_deals]
            scraped_contents = await asyncio.gather(*scrape_tasks)
            scraped_contents = list(scraped_contents)
            scraped_ok = sum(1 for s in scraped_contents if s)
            t1 = time.time()

            yield send({
                "stage": 3, "status": "done",
                "detail": f"{scraped_ok}/{len(clean_deals)} URLs scraped",
                "time": f"{t1-t0:.1f}s",
                "log": f"[✓] Scraped {scraped_ok}/{len(clean_deals)} URLs ({t1-t0:.1f}s)", "level": "lg"
            })

            # ── Stage 4: Agent 2 — per-deal enrichment ──
            yield send({"stage": 4, "status": "running", "detail": f"Enriching {len(clean_deals)} deals…", "progress": 0, "log": f"[~] Agent 2: enriching {len(clean_deals)} deals from articles", "level": "lb"})
            await asyncio.sleep(0.1)

            t0 = time.time()
            enriched = []
            total = len(clean_deals)

            # Process in parallel but report progress
            async def enrich_with_progress(idx, deal, content):
                result = await agent2_enrich_deal(deal, content, aclient, rate_limiter)
                return idx, result

            tasks = [
                enrich_with_progress(i, deal, content)
                for i, (deal, content) in enumerate(zip(clean_deals, scraped_contents))
            ]

            enriched_list = [None] * total
            for coro in asyncio.as_completed(tasks):
                idx, result = await coro
                enriched_list[idx] = result
                done_count = sum(1 for e in enriched_list if e is not None)
                pct = int(done_count / total * 100)
                yield send({
                    "stage": 4, "status": "running",
                    "detail": f"Enriched {done_count}/{total} deals",
                    "progress": pct,
                    "log": f"[✓] Deal {done_count}/{total}: {result.headline[:50]}", "level": "lg"
                })

            enriched = enriched_list
            t1 = time.time()

            yield send({
                "stage": 4, "status": "done",
                "detail": f"{total} deals enriched",
                "time": f"{t1-t0:.1f}s",
                "progress": 100,
                "log": f"[✓] Agent 2 complete: {total} deals ({t1-t0:.1f}s)", "level": "lg"
            })

            # ── Stage 5: Agent 3 — JSON assembler ──
            yield send({"stage": 5, "status": "running", "detail": "Assembling newsletter…", "log": "[~] Agent 3: assembling newsletter JSON + analyst note", "level": "lb"})
            await asyncio.sleep(0.1)

            t0 = time.time()
            newsletter = agent3_assemble_json(enriched, client, rate_limiter, issue_number=1)
            t1 = time.time()

            # Save result
            result_data = newsletter.model_dump()
            app_state["result"] = result_data

            try:
                with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(result_data, f, indent=2, ensure_ascii=False)
                
                # Also save as .js for static local HTML access
                js_path = str(OUTPUT_JSON).replace(".json", ".js")
                with open(js_path, "w", encoding="utf-8") as f:
                    f.write("window.__NEWSLETTER_DATA__ = ")
                    json.dump(result_data, f, indent=2, ensure_ascii=False)
                    f.write(";\n")
            except OSError as e:
                # Vercel throws Read-only file system (Errno 30)
                yield send({"log": f"[~] Skipping local file save on Vercel: {str(e)}", "level": "lw"})

            yield send({
                "stage": 5, "status": "done",
                "detail": f"Newsletter ready · {result_data['snapshot']['total_deals']} deals",
                "time": f"{t1-t0:.1f}s",
                "log": f"[✓] Pipeline complete! {result_data['snapshot']['total_deals']} deals ({t1-t0:.1f}s)", "level": "lg"
            })

            yield send({"done": True, "log": "[✓] Output written to newsletter_data.json", "level": "lg"})

        except Exception as e:
            yield send({"error": str(e), "log": f"[ERROR] {str(e)}", "level": "le"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/output", response_class=HTMLResponse)
async def output_page(request: Request):
    result = app_state.get("result")

    # Try loading from file if not in memory
    if not result and OUTPUT_JSON.exists():
        with open(OUTPUT_JSON) as f:
            result = json.load(f)
        app_state["result"] = result

    if not result:
        from fastapi.responses import RedirectResponse
        return RedirectResponse(url="/")

    return templates.TemplateResponse("output.html", {
        "request": request,
        "step": 4,
        "snapshot": result["snapshot"],
        "confirmed_deals": result["confirmed_deals"],
        "watch_deals": result["watch_deals"],
        "analyst_note": result.get("analyst_note", ""),
    })


@app.get("/download/json")
async def download_json():
    result = app_state.get("result")
    
    if result:
        return result
        
    if not OUTPUT_JSON.exists():
        return Response(content="No output yet. Run the pipeline first.", status_code=404)
        
    return FileResponse(
        str(OUTPUT_JSON),
        media_type="application/json",
        filename="newsletter_data.json"
    )


@app.get("/newsletter", response_class=HTMLResponse)
async def newsletter_page(request: Request, print: Optional[int] = None):
    if not NEWSLETTER_HTML.exists():
        return HTMLResponse(content="<h1>newsletter.html not found</h1>", status_code=404)

    html = NEWSLETTER_HTML.read_text(encoding="utf-8")

    # Inject the JSON data inline so the newsletter works standalone
    data_json = None
    if app_state.get("result"):
        data_json = json.dumps(app_state["result"])
    elif OUTPUT_JSON.exists():
        data_json = OUTPUT_JSON.read_text(encoding="utf-8")
        
    if data_json:
        inject = f'<script>window.__NEWSLETTER_DATA__ = {data_json};</script>'
        html = html.replace('</head>', f'{inject}\n</head>')

    # Remove the static js script tag to avoid 404 since it's injected above
    html = html.replace('<script src="newsletter_data.js"></script>', '')
    
    # Auto-trigger print dialog for PDF download
    if print:
        html = html.replace('</body>', '<script>window.onload=function(){window.print();}</script>\n</body>')

    return HTMLResponse(content=html)


# ── For local dev ──
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.index:app", host="0.0.0.0", port=8000, reload=True)
