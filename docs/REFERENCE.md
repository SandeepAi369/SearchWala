# SearchWala reference

The full technical reference: every mode, engine, extractor, endpoint and
setting. The [README](../README.md) is the short version.

## Contents

- [The five modes](#the-five-modes)
- [Search engines](#search-engines)
- [Stealth layer: getting past WAFs](#stealth-layer-getting-past-wafs)
- [Extraction: reading the page](#extraction-reading-the-page)
- [Ranking and answers](#ranking-and-answers)
- [The interface](#the-interface)
- [Bring your own model](#bring-your-own-model)
- [Quick start](#quick-start)
- [Conversations and memory](#conversations-and-memory)
- [Voice typing and Improve query](#voice-typing-and-improve-query)
- [API](#api)
- [SearXNG replacement: Open WebUI, LibreChat](#searxng-replacement-open-webui-librechat)
- [Configuration](#configuration)
- [Security](#security)
- [Testing](#testing)
- [Architecture](#architecture)

---

## The five modes

Pick a mode for **how much work** to do. Each mode is a complete profile
(engines, result pages per engine, deadlines, sub-queries, pages read,
passages sent to the model, prompt style and answer length) defined in one
place, `src/modes.rs`. `GET /config` prints every profile.

| Mode | What it does | Engines | Pages read | Typical time* |
|---|---|---|---|---|
| ⚡ **Fast** | Five reliable engines, one results page each. Stops as soon as 3 independent indexes agree, but always waits for the top-ranked pages. Short, cited answer. | 5 | ~10 | ~2–4 s |
| 🤖 **Auto** | Sizes itself to the question. Lookups behave like Fast; short facts read ~20 pages; complex, comparative or explanatory questions get sub-queries and ~55 pages. Time-sensitive questions add news engines. | 5–17 | 8–55 | 2–6 s |
| 🔬 **Deep Research** | All 17 engines plus news and (for research questions) OpenAlex. Up to 5 sub-queries, planned by the LLM when one is configured. Reads ~150 pages. The report is written map-reduce: cited evidence notes per batch of sources, then one report from all the notes. | 17–18 | ~150 | 15–25 s |
| 📘 **Study** | Prefers educational sources (Wikipedia, Britannica, Khan Academy, OpenStax, LibreTexts, NCERT, `.edu`…) with "explained simply" and "examples" sub-queries and no recency bias. Writes study notes: overview, key concepts, worked example, common misconceptions, quick revision and a self-test. | 6 | ~35 | ~6 s |
| 🎓 **Academic** | Queries **OpenAlex** and **arXiv** directly and reads paper abstracts without fetching paywalled publisher pages. Writes a literature review; arXiv preprints are labelled as not peer-reviewed. | 6 | ~40 | ~4–6 s |

\* Search and reading only, on one home connection; the LLM's time comes on
top.

Also available: **Reddit** and **YouTube** modes, which run site-restricted
searches through the engines that support `site:`. Reddit threads are often
behind a CAPTCHA, so the search snippet is used when a page can't be read;
YouTube uses video descriptions, since transcripts aren't accessible.

**Domains** (`tech`, `science`, `finance`, `health`, `news`) combine with any
mode, so "Deep + Health" is valid. A domain adds relevant engines and prefers
that field's authorities when choosing and ranking sources: WHO/NIH/CDC/NHS
for health, regulators and market sources for finance. It also adds field
rules to the answer: disclaimers for health and finance, a dated timeline for
news.

Measured on 20 hand-labelled queries (search only, live engines):

| | nDCG@10 | MRR | Recall@20 | median time |
|---|---|---|---|---|
| Fast | 0.466 | 0.640 | 0.467 | 2.4 s |
| Auto | 0.478 | 0.690 | 0.558 | 5.3 s |
| Deep | **0.524** | **0.744** | **0.621** | 17.2 s |

---

## Search engines

**17 general web engines** plus 2 scholarly indexes:

| Group | Engines | Notes |
|---|---|---|
| Bing family | `bing`, `bing_uk`, `bing_in`, `bing_de`, `bing_news`, `duckduckgo`, `yahoo` | DuckDuckGo and Yahoo are Bing-derived |
| Brave | `brave`, `brave_news` | own index |
| Open / indie | `wikipedia`, `marginalia_api`, `wiby`, `mwmbl`, `yacy` | JSON APIs and independent indexes |
| Other indexes | `mojeek`, `yandex`, `ecosia` | Ecosia proxies Google; Mojeek and Yandex are their own |
| Scholarly | `openalex`, `arxiv` | Academic mode, and Deep for research questions |
| Optional | `searxng` | your self-hosted SearXNG instance (`SEARXNG_BASE_URL`) |

The engine list was cleaned up in v8.0. The old "90+ engines" claim counted
dead instances, JS-only sites and regional aliases of the same index.
Google, Startpage and Qwant were dropped: Google serves a JS interstitial with
no result links, Startpage a consent page, and Qwant a JS single-page app.

**Why the groups matter: consensus is counted by index family.** The 17
engines come from about 10 independent indexes, and RRF fusion collapses each
family to one vote. Seven Bing-derived engines agreeing count as **one** vote,
not seven. `found_by_families: 3` means three genuinely independent indexes
agreed, and the UI shows it as a "3× agree" badge.

**Availability depends on your IP.** Mojeek, Yandex, Ecosia, Mwmbl and YaCy
often refuse datacenter addresses. Check your own install:

```bash
curl localhost:8000/health/engines
```

It reports, per engine, attempts, HTTP successes, blocks, transport errors and
**zero-result responses**, with a verdict of `healthy`, `degraded`,
`selector_rot`, `blocked`, `dead_host` or `unproven`. Engines that produce
nothing are quarantined automatically.

---

## Stealth layer: getting past WAFs

Bing, Brave, DuckDuckGo, Yahoo, Yandex and Ecosia sit behind bot defences
that fingerprint the **TLS handshake and HTTP/2 framing**, not just the
User-Agent. A stock Rust HTTP client is blocked on sight: Bing serves its
homepage, Brave returns 429, DuckDuckGo a CAPTCHA.

SearchWala sends those requests through **[wreq](https://crates.io/crates/wreq)**,
a BoringSSL-based client, with `wreq-util` browser emulation:

- **Real browser fingerprints.** Each client takes a weighted-random real
  Chrome / Firefox / Safari / Edge profile. It reproduces that browser's JA4
  TLS fingerprint (cipher order, extensions, ALPN), HTTP/2 SETTINGS and
  pseudo-header order, User-Agent and client hints, all consistent with each
  other.
- **No mismatched headers.** v7.0 overrode the emulated User-Agent with
  hand-written strings claiming browser versions the TLS layer couldn't
  fingerprint. A UA/TLS mismatch is a stronger bot signal than no spoofing at
  all, so v8.0 lets wreq own the browser identity.
- **Polite pacing.** Requests to the same registrable host are spaced out
  (`HOST_MIN_INTERVAL_MS`), with jitter, so regional variants of one engine
  don't hit it simultaneously.
- **Honest failure handling.** Non-200 responses and challenge pages
  (Cloudflare, DataDome, PerimeterX, Yandex SmartCaptcha) are detected and
  never parsed as results.
- **Soft-block screening.** Engines that decide you're a bot sometimes return
  a normal-looking page of *unrelated* results instead of a CAPTCHA. We
  measured Bing answering "mRNA vaccine mechanism" with adult sites, and
  "capital of France" with pages about Odisha. Every results page is screened
  for query relevance: mostly-filler pages are discarded and mixed pages are
  trimmed.
- **Optional proxies.** `PROXY_POOL`, `PROXY_POOL_FILE` or `TOR_PROXY_PORTS`
  route traffic through a pool, with cooldown on failure.

Engines that don't need impersonation (Wikipedia, Marginalia, OpenAlex,
arXiv…) use a plain `reqwest` client. `STEALTH_MODE=on|off|auto` and
`STEALTH_ENGINES` override the choice.

### Optional proxies and high-volume scaling

> [!NOTE]
> **No proxies are required for individual local use.** SearchWala is completely free and works out of the box on a normal home connection using its built-in BoringSSL stealth layer—no proxy subscription, account, or API key needed.

Proxies are only needed when running from shared cloud/VPS datacenter IPs (which some engines rate-limit or serve CAPTCHAs to) or operating high-volume automated and production MCP/API workloads. SearchWala supports rotating pools with automatic per-proxy cooldown on failure:

```bash
# Comma-separated proxy list (HTTP, HTTPS, or SOCKS5)
PROXY_POOL="http://user:pass@proxy-host:port,socks5h://user:pass@proxy-host:port" searchwala

# Or load one proxy URL per line from a file (lines starting with # are ignored)
PROXY_POOL_FILE=/path/to/proxies.txt searchwala
```

> [!TIP]
> **Official Proxy Partner**
>
> <a href="https://byteful.com/?utm_source=github&utm_medium=github-sponsor&utm_campaign=searchwala_github_sponsorship" target="_blank" rel="noopener noreferrer"><img src="../assets/sponsors/byteful-logo.png" alt="Byteful" width="149" height="47" /></a>
>
> For high-volume pipelines and production workloads, we recommend **[Byteful](https://byteful.com/?utm_source=github&utm_medium=github-sponsor&utm_campaign=searchwala_github_sponsorship)**:
>
> Byteful supplies ethical residential, mobile, ISP, and datacenter proxies, plus scraping and AI automation tools. Use code `SEARCHWALA10`: 10% off residential proxies.

---

## Extraction: reading the page

Choosing an extractor was a benchmark decision, run on a 10-page corpus
committed under `tests/fixtures/articles/` (Hindi and English news, docs,
wiki, blog):

| extractor | chars extracted | time |
|---|---|---|
| v7.0 hand-rolled | 76,462 | 55 ms |
| rs-trafilatura | 117,032 | 374 ms |
| Readability (`dom_smoothie`) | 102,248 | 78 ms |
| **rs-trafilatura + conditional `dom_smoothie`** | **120,898** | **416 ms** |

- **[rs-trafilatura](https://crates.io/crates/rs-trafilatura)** is the primary
  extractor. It also returns the publication date (used for freshness
  ranking), the language and an extraction-quality score.
- **[dom_smoothie](https://crates.io/crates/dom_smoothie)**, a Rust port of
  Mozilla Readability, runs as a **second opinion** when the primary result
  looks thin for the page (short, low quality, or a low text-to-markup
  ratio). The longer text wins; trafilatura's metadata is kept. On one NIH
  page this recovered 55% more text.
- **Charset-aware decoding.** windows-1252, GBK, Shift_JIS and other legacy
  encodings decode correctly, not as replacement characters.

**Deep reader** (`src/deep_reader.rs`) handles pages whose text isn't in the
ordinary DOM. Both extractors returned nothing for these shapes:

| page shape | how it's read |
|---|---|
| Declarative Shadow DOM (`<template shadowrootmode>`) | shadow roots unwrapped before extraction |
| Next.js `__NEXT_DATA__`, Next.js App Router (RSC `self.__next_f`), Nuxt, Remix, Redux/Apollo state, Astro islands | prose harvested from the hydration data, with nested payloads decoded and URLs/CSS/code filtered out |
| Paywall teaser in the DOM, full text in JSON-LD or microdata | `articleBody` wins when it's clearly longer |
| Everything thin | text-density / link-density block scoring |
| Canonical page unreadable (all modes except Fast) | one fetch of the page's AMP version |

Bot walls served with HTTP 200 (Reddit's "Welcome to Reddit", Cloudflare
interstitials) are detected and never extracted. Text extraction runs on a
blocking thread pool so it can't stall network I/O.

---

## Ranking and answers

```
query
  ├─ 1. intent analysis        factual / temporal / person / comparison / how-to /
  │                            navigational / research — 100% on a 50-query set
  ├─ 2. mode profile           engines, depth and budgets for this mode + tier
  ├─ 3. parallel dispatch      stealth where needed, per-host pacing, early exit
  │                            once enough independent families agree
  ├─ 4. consensus ranking      reciprocal-rank fusion by engine FAMILY, weighted
  │                            across sub-queries (original query counts 2×)
  ├─ 5. source selection       top-N by consensus × source authority for the mode
  ├─ 6. extraction             trafilatura → Readability → deep reader
  ├─ 7. passage ranking        BM25+ → consensus → trust → extraction confidence
  │                            → freshness → MMR diversity
  ├─ 8. quick answer           best verbatim sentence(s), streamed immediately
  └─ 9. synthesis (optional)   mode-specific prompt, context sized to the model,
                               citations that resolve to the right source
```

- **Quick answer.** A sentence or two quoted from the sources, chosen by
  query-term coverage, page leads, and agreement across sources (the name or
  number most pages share). It penalises filler, restated questions and
  navigation debris. Because it's a quotation it can't be hallucinated, but
  it can be the wrong sentence, so treat it like a featured snippet.
- **Citations.** `[n]` in an answer links to the exact source the model saw
  as `[n]`. Each citation is checked against the cited text.
- **Context budgeting.** The prompt and answer are sized to the model's
  window. Local servers (Ollama, LM Studio, llama.cpp) are assumed to have
  4,096 tokens, because they silently drop the start of a longer prompt, and
  that's where the instructions are. Answers cut off at the output limit are
  flagged as partial.
- **Languages.** Hindi and other Indic scripts are tokenised correctly (a
  virama doesn't split words). The query's script picks the Wikipedia
  edition. Answers come back in the language of the question.

---

## The interface

Open `http://127.0.0.1:8000`. The UI is one self-contained HTML file built
into the binary.

- **Live progress.** Results stream over Server-Sent Events, with real stages
  (Search → Read → Rank → Write) and live counts. Sources and the quick answer
  appear before the AI answer is finished.
- **Growing query box.** The box expands as you type (up to a limit, then
  scrolls). Enter searches, Shift+Enter adds a line, and the box clears once
  the query is sent.
- **Mode pills and domain picker** right in the search box.
- **Sources sidebar.** Favicons, snippets and "N× agree" consensus badges; on
  phones it becomes a swipeable strip above the answer.
- **Answer view.** Rendered Markdown (tables, lists, code), numbered citation
  chips that link to the source, copy (with links) and listen (neural TTS).
- **Chats.** A sidebar of saved conversations (New chat, search, delete),
  grouped by date. Reopening a chat shows every question and answer as it
  was, sources included, without searching again. Ctrl+B toggles the sidebar.
- **Panels.** A settings
  drawer with presets for 14 providers and "Fetch list" model discovery.
- **Look and feel.** Light, dark or system theme; `/` or Ctrl+K to search,
  Esc to stop; mobile layout; reduced-motion support.

---

## Bring your own model

Settings → choose a provider → paste a key → pick a model. Supported:
OpenAI, Anthropic, Gemini, Groq, Cerebras, DeepSeek, xAI, OpenRouter,
Together, Fireworks, SambaNova, NVIDIA NIM, AI API (aiapi.network),
**Ollama** (local, no key) and any
**OpenAI-compatible** server.

**Key handling:**

- Keys are stored only in your browser.
- Keys are never logged, and are redacted if a provider echoes them in an
  error.
- Pasted keys are cleaned up: whitespace and a "Bearer " prefix are removed.
  Keys with hidden characters are rejected with a reason.
- A custom endpoint that fails validation is an error. Your key is never
  re-routed to another provider.

**Using a local model:**

```bash
ALLOW_LOCAL_LLM=1 ./target/release/searchwala
# Settings → Ollama → base URL http://localhost:11434/v1 → Fetch list
```

For longer answers, raise Ollama's window (`OLLAMA_CONTEXT_LENGTH=16384`) and
set `CONTEXT_MAX_TOKENS` to the same value.

---

## Quick start

```bash
cargo build --release
./target/release/searchwala            # http://127.0.0.1:8000
```

```bash
curl -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"how does mRNA vaccine technology work","focus_mode":"study"}'
```

Docker (listens on 7860, binds `0.0.0.0` inside the container):

```bash
docker build -t searchwala .
docker run -p 7860:7860 -v searchwala-data:/home/searchwala/.searchwala searchwala
```

---

## Conversations and memory

In the web UI, every question is saved the moment it is asked and completed when its answer
is ready, so closing the tab mid-search loses nothing: the server finishes the
search and stores the answer. Only **Stop** cancels a search.

**Memory** (Settings → Conversations) decides what the AI sees from earlier
in the same chat:

- **Off:** each question is answered on its own. Chats are still saved.
- **On, last N answers** (default 10, no upper limit): the earlier questions
  and shortened answers of this chat are given to the model, newest first,
  and only as much as fits about a fifth of the model's context window. Set
  the window in Settings if the built-in guess for your model is wrong.

Two rules keep memory from causing hallucinations:

- **Engines never see the conversation.** A follow-up ("when was he born?")
  is first rewritten into a standalone query ("Alexander Graham Bell date of
  birth"), and the UI shows what was searched.
- **Memory is context, not evidence.** The prompt tells the model to use the
  conversation only to understand the question, to cite only this turn's
  sources, and to correct an earlier answer when the sources disagree.

**API calls are not saved by default.** A script or tool calling `/search`
or `/search/stream` gets a plain search and nothing is written to disk. Add
`"save": true` to keep it as a conversation (and `"conversation_id"` plus
`"memory_turns"` to continue one with memory).

**Listen.** Every answer, including earlier ones in a chat, can be read aloud
by a neural voice; Hindi answers get a Hindi voice. The voice comes from
[edge-tts](https://pypi.org/project/edge-tts/) (`pip install edge-tts`). If it
isn't available, the browser's built-in voice takes over.

Old `history.json` / `history.jsonl` files are imported into the database on
first start and then removed.

---

## Voice typing and Improve query

Click the microphone button beside Send (or press `Ctrl+Shift+Space`) to dictate
into the query box. Dictated text waits for **Enter** by default; auto-search on
stop is optional in Voice Settings. **Esc** cancels and restores the previous
text.

Three interchangeable backends sit behind the same button, with **no automatic
fallback** between them (audio never moves to a less private backend on its own):

| Backend | Default | Where audio goes | Download |
|---|---|---|---|
| **Browser** | Yes | On-device where supported, otherwise the browser vendor (asks once before sending audio online) | None, or an optional browser language pack |
| **Local** | Opt-in | Never leaves this machine (pure-Rust CPU engine running Nemotron 3.5 ASR Streaming 0.6B, OpenMDW-1.1) | 560 MB (`Q5_K_M`, pinned revision and SHA-256) |
| **Custom service** | Opt-in | Any OpenAI-compatible `/audio/transcriptions` endpoint you enter (OpenAI, Groq, or self-hosted) | None |

- **Languages and Auto mode.** `Auto` (default) detects Hindi (Devanagari) and
  English (Latin) as you speak. Choose any supported locale explicitly, or add
  a custom BCP 47 language code from the language picker.
- **Added models.** In Voice Settings, paste a Hugging Face `.gguf` link for a
  Nemotron 3.5 speech model or drop a `.gguf` file into
  `~/.searchwala/models/`. Added files are checked before downloading (header
  inspection, size cap, and SHA-256 verification).
- **Memory and idle unload.** The Local engine runs `Q5_K` and `Q4_K` weights
  natively (~500 MB peak RSS on Linux x86-64, ~0.2 s warm load) and unloads
  after 5 minutes of inactivity. Search-only users pay zero memory cost.
  Nothing is downloaded until you click **Download**.
- **Microphone context.** Browsers allow microphone access only on `localhost`
  or HTTPS.

**Improve query** (wand button below the box) sends the current text to your
configured main AI model via `POST /api/improve` and places the improved
question in the box for review — it never searches automatically. Short queries
(1–6 words) are completed into a clear question, medium queries (7–25 words) are
sharpened, and long dictations (26+ words) are tightened. Replies that change
the language/script, drop a number, or stray outside the length bounds are
retried once with the reason and otherwise rejected so your text is kept.
Press **Undo**, **Esc**, or **Ctrl+Z** to restore the original text.

---

## API

| Endpoint | Purpose |
|---|---|
| `GET /search?q=<query>&format=json` | Stateless SearXNG-compatible JSON search for **Open WebUI**, **LibreChat**, **Dify**, and **Perplexica** (no LLM call, no chat DB writes). Accepts optional `categories` (`general`, `news`, `science`, `it`, `videos`, `social media`), `pageno`, `language`, `time_range`, and `safesearch`. Without `format=json`, `GET /search` continues serving the Web UI. See [setup](#searxng-replacement-open-webui-librechat). |
| `POST /search` | Search, extract, and synthesize when `llm` is given. Nothing is saved unless the body has `"save": true` (the web UI sends it; scripts don't). Body: `query`, `focus_mode` (`fast` / `auto` / `deep` / `study` / `academic` / `reddit` / `youtube`), optional `domain`, `max_results` (clamped to the mode's range), `llm` `{provider, api_key, model, base_url?, timeout_ms?}` |
| `POST /search/stream` | The same pipeline as Server-Sent Events: `plan`, `engines`, `sources`, `extracted`, `highlight`, `synthesizing`, then `result` (the full response) and `done` |
| `POST /mcp` · `DELETE /mcp` | Model Context Protocol (Streamable HTTP) exposing `search_web`, `search_passages`, `extract_url`, `search_status`, and `searchwala://` resources (disable via `--no-mcp`, or run headless via `searchwala mcp --http`). See [MCP.md](MCP.md) |
| `POST /search/auto-llm`, `POST /search/research-llm` | legacy aliases (`research-llm` forces Deep) |
| `GET /health` · `GET /health/engines` · `GET /health/cache` | liveness, per-engine verdicts, cache hit ratios |
| `GET /config` | version, engine roster, and every mode's profile |
| `POST /api/models` | list a provider's models (`provider`, `api_key`, optional `base_url`) |
| `GET /api/chats` · `GET/PATCH/DELETE /api/chats/{id}` · `DELETE /api/chats` | saved conversations: list (`?q=` searches), one with every turn, rename, delete, delete all |
| `GET/PUT /api/chats/settings` · `POST /api/chats/turns/{id}/stop` | pause or resume saving; stop a running turn |
| `GET /api/tts?text=…` | neural voice readback (needs `edge-tts`) |
| `GET /api/voice` | WebSocket for one live Local or Custom dictation session (own page only; requires `Origin`) |
| `GET /api/voice/status` | local model state, supported languages, added models, and models folder path |
| `POST /api/voice/model` · `POST /api/voice/model/cancel` · `DELETE /api/voice/model` | download (resumable, SHA-256 verified), pause, or delete the standard local speech model |
| `POST /api/voice/files` · `DELETE /api/voice/files` | add a Nemotron `.gguf` model by Hugging Face link, or cancel/delete an added model |
| `POST /api/improve` | improve a dictated or typed question using your configured AI model (`query`, `llm`) |

A response includes `search_results` (consensus-ranked hits with
`found_by_families`), `results` (ranked passages), `highlight`, `llm_answer`
with `citation_map` and `citation_checks`, and `mode`, `tier`, `sub_queries`,
`sources_extracted` and timing.

---

## SearXNG replacement: Open WebUI, LibreChat

SearchWala exposes a stateless, SearXNG-compatible JSON endpoint at
`GET /search?q=<query>&format=json`. It needs no `settings.yml`, secret key or
API key. Point **Open WebUI**, **LibreChat**, **Dify** or **Perplexica** at it:

```text
SEARXNG_QUERY_URL=http://127.0.0.1:8000/search?q=<query>&format=json
```

Or start **Open WebUI and SearchWala** together with the bundled
[docker-compose.open-webui.yml](../docker-compose.open-webui.yml):

```bash
docker compose -f docker-compose.open-webui.yml up --build
```

Open WebUI is then at `http://localhost:3000`, with SearchWala already set as
its web search backend (`http://searchwala:7860/search?q=<query>&format=json`).

---

## Configuration

All optional; the modes choose sensible budgets on their own.

| Variable | Default | Effect |
|---|---|---|
| `PORT` / `BIND` | `8000` / `127.0.0.1` | listen address; set `BIND=0.0.0.0` only behind auth |
| `ALLOW_LOCAL_LLM` | `0` | `1` allows a loopback/private LLM `base_url` (local models) |
| `ENGINES` | built-in roster | replace the general engine pool used by Auto and Deep |
| `STEALTH_MODE` / `STEALTH_ENGINES` | `auto` / built-in | force TLS impersonation on/off, or choose which engines use it |
| `PROXY_POOL` / `PROXY_POOL_FILE` / `TOR_PROXY_PORTS` | unset | outbound proxies for engine requests (see [Optional proxies and high-volume scaling](#optional-proxies-and-high-volume-scaling)) |
| `HOST_MIN_INTERVAL_MS` | `400` | spacing between requests to one host |
| `ENGINE_REQUEST_TIMEOUT_MS` | `4000` | per-request engine timeout (keep it below the mode's deadline) |
| `ENGINE_QUARANTINE` | on | `off` keeps dispatching engines that return nothing |
| `CONCURRENCY` / `ENGINE_CONCURRENCY` | `32` / `20` | concurrent scrapes / engine requests |
| `SCRAPE_STAGE_DEADLINE`, `SCRAPE_MIN_SOURCES`, `SCRAPE_MIN_CHARS` | per mode | global overrides of the modes' reading budgets |
| `MAX_HTML_BYTES` / `MIN_TEXT_CHARS` | built-in | page size cap / minimum usable text |
| `MULTI_QUERY` / `MAX_SUB_QUERIES` | on / per mode | sub-query decomposition |
| `CACHE` | on | `off` disables the SERP and page caches |
| `SERP_CACHE_TTL_SECS` / `PAGE_CACHE_TTL_SECS` | `600` / `21600` | cache lifetimes |
| `CONTEXT_MAX_TOKENS` / `OLLAMA_CONTEXT_LENGTH` | per model / unset | the model's whole window (prompt + answer) |
| `WIKIPEDIA_LANGS` | auto | unset: the query's script picks the edition; or force a list, e.g. `en,hi` |
| `OPENALEX_MAILTO` | unset | your email, for OpenAlex's polite pool |
| `SEARXNG_BASE_URL` | unset | federate a self-hosted SearXNG |
| `MARGINALIA_API_KEY` | `public` | a dedicated Marginalia key |
| `SEARCHWALA_DATA_DIR` | `~/.searchwala` | where the conversation database (`searchwala.db`) lives |
| `MCP_STRICT_DOMAINS` | `0` (`false`) | `1` sets `strict_domains` default to `true` for MCP searches |
| `DUMP_SERP_DIR` | unset | save zero-result engine responses for parser debugging |

---

## Security

The server relays your LLM key and fetches URLs taken from search results, so
both directions are guarded:

- **Localhost only by default.** It binds `127.0.0.1`.
- **LLM endpoints are validated.**
  - Cloud metadata addresses are always refused.
  - Private and loopback addresses need `ALLOW_LOCAL_LLM=1`.
  - Redirects are not followed.
  - A rejected endpoint is an error and never falls back to another provider.
- **Scraping never reaches local addresses.** Page fetches use a resolver that
  drops private, loopback, link-local and metadata addresses (which also
  defeats DNS rebinding), and every redirect hop is re-checked.
- **Keys are never logged.** The config's `Debug` output redacts them, and
  provider errors are scrubbed.
- **Conversations stay on your disk** (`~/.searchwala/searchwala.db`). The
  `/api/chats` and `/api/voice/*` endpoints answer only the SearchWala page on
  this machine: requests from other origins, or with a non-local Host header
  (DNS rebinding), get 403 even though the search API's CORS is permissive. The
  origin check uses the actual `--bind` address rather than reading `BIND`
  alone, and `GET /api/voice` additionally requires an `Origin` header.
  Deleted chats are overwritten on disk (`secure_delete`).
- **Voice model and custom service guards.** The standard local model downloads
  only on explicit click from a pinned Hugging Face revision and is verified
  against its SHA-256 before activation. Added GGUF files are parsed with
  strict header, metadata, array, dimension, and alignment bounds. Custom
  speech service URLs are validated with `FilteredResolver` (preventing DNS
  rebinding and unconditionally blocking cloud-metadata IPs), reject control
  characters in API keys, disable redirects, and cap responses at 1 MiB.
- **TTS is capped.** `/api/tts` is concurrency-limited.

CORS is permissive for local use. If you expose the service, put it behind a
reverse proxy with authentication.

---

## Testing

```bash
cargo test --release
cargo run --release --bin intent_probe      # intent accuracy: 50/50
cargo run --release --bin highlight_probe   # quick answers on 45 saved real queries
cargo run --release --bin eval -- --limit 20 --focus fast   # retrieval quality (live engines)
```

Parser tests run against **real search results HTML** committed under
`tests/fixtures/`, so a selector that stops matching fails the test suite
instead of silently returning nothing. The extraction tests use real Hindi and
English articles, plus synthetic Shadow-DOM, Next.js and RSC pages. CI builds
with `-D warnings`.

---

## Architecture

```
src/
  main.rs             CLI router (serve / mcp), axum server, routes, SSE stream, TTS
  mcp/                zero-dependency MCP server: protocol, tools, stdio, Streamable HTTP
  modes.rs            Mode × Domain → ModeProfile (every per-mode budget)
  search.rs           orchestration: dispatch → select → scrape → rank → answer
  synthesis.rs        per-mode prompts, Deep map-reduce, LLM query planning
  highlight.rs        verbatim quick answer
  llm.rs              providers, key/config validation, context budget, citations
  extractor.rs        rs-trafilatura + conditional dom_smoothie
  deep_reader.rs      shadow DOM, hydration data, microdata, density, AMP
  ranking.rs          family-aware RRF, BM25+, freshness, MMR
  query_intel.rs      intent, time sensitivity, decomposition
  fetcher.rs          Fetcher {Plain (reqwest), Stealth (wreq + BoringSSL)}
  host_gate.rs        per-host request spacing
  ssrf.rs             LLM endpoint validation, public-only scraping resolver
  cache_layer.rs      SERP + page caches        cache.rs   live sessions
  chats.rs            saved conversations (SQLite), memory for follow-ups
  polish.rs           Improve query (intent rewriting with length/script/number checks)
  voice/              shared speech backend contract, HTTP/WS endpoints, model
                      downloader, Custom service client, and pure-Rust Nemotron
                      3.5 ASR streaming engine (GGUF, mel, gain, FastConformer,
                      RNN-T decoder, dual-language listener, SIMD kernels, pool)
  engines/            bing, brave, duckduckgo, yahoo, mojeek, wikipedia, wiby,
                      marginalia_api, openalex, arxiv, searxng, generic (template
                      engines), health (verdicts, challenge and soft-block detection)
  bin/eval.rs         nDCG / MRR / Recall harness   bin/intent_probe.rs
  bin/voice_probe.rs  WAV transcription, WER and speed harness
ui.html               the single-file web interface
```

[`IMPLEMENTATION_BLUEPRINT.md`](IMPLEMENTATION_BLUEPRINT.md) is the
full engineering log of the v7 → v8.1 rebuild: every bug found, how it was
measured, and what changed.
