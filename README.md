# FMCG Deal Intelligence Pipeline

An AI-powered pipeline to aggregate, filter, and extract intelligence on Fast-Moving Consumer Goods (FMCG) mergers, acquisitions, and funding deals.

Live Demo: [FMCG Pipeline Vercel App](https://fmcg-pipeline-abofmay-2585s-projects.vercel.app?_vercel_share=nMsuw1vFV2ES6Ws1ftZfr3G5V2DcOxZq)

## Features & Architecture

This application acts as an autonomous intelligence agent that processes raw news headlines into a structured, readable newsletter designed for business users.

The pipeline comprises four clear stages: **Ingestion → Cleaning (De-duplication) → Scoring (Relevance & Extraction) → Newsletter Generation.**

### 0. Ingestion (Tavily Live Gatherer)
The `tavily_gatherer.py` script acts as the data ingestion layer. 
- It aggregates deal-related news specifically filtered by M&A, Takeovers, VC, PE, and IPO keywords.
- It leverages the Tavily Semantic Search API to quickly pull in articles over a sliding time window (current month).

### 1. Cleaning & De-duplication
De-duplication happens mathematically before hitting any LLMs to save cost and time:
1. **Pass 1 (Exact Match):** An MD5 hash fingerprint is generated for every gathered headline. Exact duplicates are dropped instantly.
2. **Pass 2 (Fuzzy Match):** We utilize `rapidfuzz` (Token Sort Ratio) to compare incoming headlines against previously processed ones. If a new headline matches an existing one with an 82% or higher similarity (e.g., "Mars acquires Kellanova" vs "Mars to acquire Kellanova for $36B"), it is flagged as a duplicate and discarded. The highest "relevance score" from the semantic search is kept.

### 2. Scoring & Relevance Check
Relevance and credibility checks are executed through a multi-agent LLM pipeline (`script.py`):
- **Agent 1 (Pre-filter):** Scans the de-duplicated headlines and assesses if the deal is strictly related to FMCG, D2C, Retail, or F&B. Irrelevant sectors (e.g., pure Tech, Pharma, Real Estate) are instantly discarded.
- **Agent 2 (Enrichment):** For verified FMCG deals, the pipeline scrapes the full article text in the background. Agent 2 then reads this full text to extract precise, structured intelligence: *Target Company, Investor/Acquirer, Sector, Deal Value, and a concise 1-sentence summary.* 
- **Credibility Check:** The gatherer heavily prioritizes tier-1 financial sources (Reuters, Bloomberg, FT, WSJ) and standardizes domain names to ensure the business user is reading credible intelligence.

### 3. Newsletter Generation
- **Agent 3 (Assembler):** Synthesizes the exact structured JSON output.
- **The Output:** A completely standalone, beautifully formatted HTML newsletter containing the synthesized data. The web app generates a responsive view of this newsletter that can immediately be exported to PDF (via the Print dialog) for easy reading by executives.

---

## Technical Stack
- **Backend:** Python, FastAPI
- **Frontend:** HTML, Vanilla CSS, HTMX, Server-Sent Events (SSE) for live streaming logs.
- **Agents:** OpenAI API (`gpt-4o-mini` for speed/cost efficiency).
- **Deployment:** Vercel (Serverless functions).

## Running Locally

1. Create a `.env` file with `OPENROUTER_API_KEY` (or `OPENAI_API_KEY`) and `TAVILY_API_KEY`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the FastAPI development server:
   ```bash
   uvicorn api.index:app --reload
   ```
4. Navigate to `http://localhost:8000` to interact with the pipeline.
