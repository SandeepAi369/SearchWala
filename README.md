<div align="center">

# ⚡ SearchWala

### A private meta-search, web scraper, and MCP server — in one Rust binary

Ask a question or connect an AI agent. SearchWala searches 19 engines at once,
reads the pages they agree on, and answers with citations you can click — using
any LLM or none.

[![CI](https://github.com/SandeepAi369/SearchWala/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SandeepAi369/SearchWala/actions/workflows/ci.yml)
[![CodeQL](https://github.com/SandeepAi369/SearchWala/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/SandeepAi369/SearchWala/actions/workflows/codeql.yml)
[![Security audit](https://github.com/SandeepAi369/SearchWala/actions/workflows/security-audit.yml/badge.svg?branch=main)](https://github.com/SandeepAi369/SearchWala/actions/workflows/security-audit.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/SandeepAi369/SearchWala/badge)](https://scorecard.dev/viewer/?uri=github.com/SandeepAi369/SearchWala)
[![Dependabot](https://img.shields.io/badge/dependabot-enabled-025E8C?logo=dependabot&logoColor=white)](.github/dependabot.yml)

[![Crates.io](https://img.shields.io/crates/v/searchwala?color=orange&logo=rust)](https://crates.io/crates/searchwala)
[![Glama MCP Server](https://glama.ai/mcp/servers/SandeepAi369/SearchWala/badges/score.svg)](https://glama.ai/mcp/servers/SandeepAi369/SearchWala)
[![Release](https://img.shields.io/github/v/release/SandeepAi369/SearchWala?label=release&color=blue)](https://github.com/SandeepAi369/SearchWala/releases/latest)
[![Rust](https://img.shields.io/badge/rust-100%25-orange?logo=rust)](https://www.rust-lang.org/)
[![Tests](https://img.shields.io/badge/tests-360_passing-brightgreen)](#development)
[![License](https://img.shields.io/badge/license-Apache%202.0-purple)](./LICENSE)
[![Author](https://img.shields.io/badge/author-SandeepCH-0A7CFF?logo=github)](https://github.com/SandeepAi369)
[![Stars](https://img.shields.io/github/stars/SandeepAi369/SearchWala?style=social)](https://github.com/SandeepAi369/SearchWala/stargazers)

<img src="assets/demo.webp" alt="SearchWala demo: typing a query, live multi-engine consensus search, streaming cited answer, and ranked sources sidebar" width="100%">

</div>

---

## Why SearchWala

- **Consensus, not one index.** Pages rank by how many *independent* search
  indexes agree on them. Seven Bing-derived engines count as one vote.
- **It reads the pages.** Full articles, Markdown tables, LaTeX math, and publish dates are extracted cleanly (`dom_smoothie` + `rs-trafilatura`, plus a deep reader for Next.js, Sandpack, and hydration payloads), while off-topic or stale URLs are filtered out before fetching.
- **Answers you can check.** Semantic query planning, automatic official-domain ranking (zero hardcoded site lists), and smart deduplication pack more verified facts into fewer tokens. Every `[n]` links directly to the exact source text the model saw.
- **Works without an LLM.** You still get ranked sources and a quick answer
  quoted word for word from them.
- **Your chats, saved on your machine.** Every conversation is kept locally
  and reopens exactly as it was. Follow-ups can remember the last 10 answers
  (or any number, or none). Search engines never see your history.
- **Listen to any answer.** A natural neural voice reads answers aloud, in
  Hindi or English.
- **Built-in MCP server (zero dependencies).** Plug SearchWala into Claude, Cursor, VS Code, Antigravity, Gemini CLI, or Codex with one command (`searchwala mcp`) or Streamable HTTP (`/mcp`)—giving any AI agent multi-engine consensus search, domain-level drill-down, and on-demand webpage extraction with zero API keys.
- **Private by default.** One binary on `127.0.0.1`. No account, no telemetry,
  and search needs no API key. Your LLM key stays in your browser.

## See it in action screenshot

<table>
  <tr>
    <td width="33%"><img src="assets/screenshots/1-home.png" alt="Home screen with the mode picker"></td>
    <td width="33%"><img src="assets/screenshots/2-query.png" alt="A question typed into the growing query box"></td>
    <td width="33%"><img src="assets/screenshots/3-answer.png" alt="Cited answer with ranked sources"></td>
  </tr>
  <tr>
    <td align="center"><b>1. Pick a mode</b><br><sub>Auto, Fast, Deep, Study, Academic</sub></td>
    <td align="center"><b>2. Ask anything</b><br><sub>the box grows with your question</sub></td>
    <td align="center"><b>3. Get a cited answer</b><br><sub>sources ranked by agreement</sub></td>
  </tr>
</table>

## How it works

```mermaid
flowchart LR
    Q([Your question]) --> I[Intent and<br/>mode profile]
    I --> D{{17 engines<br/>in parallel}}
    D --> R[Consensus ranking<br/>one vote per index family]
    R --> X[Read the top pages<br/>trafilatura · Readability · deep reader]
    X --> P[Rank passages<br/>BM25+ · trust · freshness · diversity]
    P --> H[/Quick answer<br/>verbatim, instant/]
    P --> L[/AI answer<br/>any LLM, cited/]
    H --> U([Live UI over SSE])
    L --> U
```

Results stream to the browser as they arrive. Sources and the quick answer
show up before the AI answer is finished.

## Chats, memory and voice

**Everything stays on your machine.** Chats live in one local SQLite file,
`~/.searchwala/searchwala.db`. Nothing is uploaded, and no account is
needed.

- **A sidebar like your favourite AI chat app.** It has New chat, search, and
  chats grouped by date. Reopening a chat shows every question, answer, source
  and citation as it was, without searching again.
- **Nothing gets lost.** The question is saved the moment you ask it. If you
  close the tab mid-search, the server finishes and saves the answer, and a
  refresh brings you back to the same chat.
- **You decide what the AI remembers** (Settings → Conversations):
  - **Memory 10 (default):** follow-ups like *"when was he born?"* understand
    the earlier answers in that chat.
  - **Any number:** raise it to suit your model's context window.
  - **Off:** each question is answered on its own; chats are still saved for
    you to read.
- **Memory can't leak or mislead.** Search engines get a rewritten standalone
  query, never your history, and the AI must cite this turn's sources rather
  than its own earlier answers.
- **Delete anytime:** one chat, or all of them. Deleted chats are overwritten
  on disk. Only the SearchWala page can read your chats; other websites
  can't.
- **Scripts stay stateless.** API calls are not saved unless the request sets
  `"save": true`.

**🔊 Listen.** Press **Listen** on any answer, including earlier ones in a
chat, and a neural voice reads it aloud. Hindi answers get a Hindi voice. If
the online voice is unavailable, your browser's built-in voice takes over, so
Listen never fails silently. The neural voice uses
[edge-tts](https://pypi.org/project/edge-tts/): `pip install edge-tts`.

## The five modes

| Mode | Best for | Engines | Pages read | Search time* |
|---|---|---|---|---|
| ⚡ **Fast** | quick facts; stops once 3 independent indexes agree | 5 | ~10 | 2–4 s |
| 🤖 **Auto** | everyday questions; sizes itself to the question | 5–17 | 8–55 | 2–6 s |
| 🔬 **Deep Research** | reports; sub-queries plus a map-reduce write-up | 17–18 | ~150 | 15–25 s |
| 📘 **Study** | learning; educational sources, study notes and a self-test | 6 | ~35 | ~6 s |
| 🎓 **Academic** | literature reviews from OpenAlex and arXiv | 6 | ~40 | 4–6 s |

\* Search and reading only, on a home connection; the LLM's time comes on top.
Reddit and YouTube modes and five domains (`tech`, `science`, `finance`,
`health`, `news`) combine with any mode.

Measured on 20 hand-labelled queries against live engines, Deep reaches
**nDCG@10 0.524** and **MRR 0.744**.

## Quick start

### Install via Homebrew (macOS & Linux)

```bash
brew install SandeepAi369/tap/searchwala
searchwala              # open http://127.0.0.1:8000 (web UI + /mcp)
searchwala mcp          # or run as a zero-dependency stdio MCP server
```

### Install prebuilt binary with cargo-binstall

```bash
cargo binstall searchwala
```

### Install from crates.io

```bash
cargo install searchwala
searchwala              # open http://127.0.0.1:8000 (web UI + /mcp)
searchwala mcp          # or run as a zero-dependency stdio MCP server
```

### Build from source

```bash
git clone https://github.com/SandeepAi369/SearchWala && cd SearchWala
cargo build --release
./target/release/searchwala        # open http://127.0.0.1:8000
```

Or download a prebuilt Linux binary from
[Releases](https://github.com/SandeepAi369/SearchWala/releases/latest), or use
Docker:

```bash
docker build -t searchwala .
docker run -p 7860:7860 -v searchwala-data:/home/searchwala/.searchwala searchwala
```

The `-v` volume keeps your saved chats when the container is replaced.

**Add an AI model (optional):** Settings → choose a provider → paste a key →
pick a model. Supported: OpenAI, Anthropic, Gemini, Groq, Cerebras, DeepSeek,
xAI, OpenRouter, Together, Fireworks, SambaNova, NVIDIA NIM, **Ollama** (local,
no key) and any OpenAI-compatible server.

**Use it from code:**

```bash
curl -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"how does mRNA vaccine technology work","focus_mode":"study"}'
```

## Built-in MCP Server (Zero Dependencies)

SearchWala ships a native, zero-dependency **Model Context Protocol (MCP)** server in the same single Rust binary—**no search API key, no LLM API key, and no extra runtime required.**

### One-Click Install for AI Agents

> Install the `searchwala` binary first (`brew install SandeepAi369/tap/searchwala` or `cargo binstall searchwala`) — zero API keys needed.

<p class="mcp-install-badges">
  <a href="https://cursor.com/en/install-mcp?name=searchwala&config=eyJjb21tYW5kIjoic2VhcmNod2FsYSIsImFyZ3MiOlsibWNwIl19" target="_blank" rel="noopener noreferrer"><img src="https://cursor.com/deeplink/mcp-install-dark.svg" alt="Add SearchWala MCP server to Cursor" height="32"></a>
  <a href="https://vscode.dev/redirect/mcp/install?name=searchwala&config=%7B%22name%22%3A%22searchwala%22%2C%22command%22%3A%22searchwala%22%2C%22args%22%3A%5B%22mcp%22%5D%7D" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/VS_Code-Install_SearchWala_MCP-0098FF?style=for-the-badge&logo=visualstudiocode&logoColor=white" alt="Install SearchWala MCP in VS Code" height="32"></a>
  <a href="https://insiders.vscode.dev/redirect/mcp/install?name=searchwala&config=%7B%22name%22%3A%22searchwala%22%2C%22command%22%3A%22searchwala%22%2C%22args%22%3A%5B%22mcp%22%5D%7D&quality=insiders" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/VS_Code_Insiders-Install_SearchWala_MCP-24bfa5?style=for-the-badge&logo=visualstudiocode&logoColor=white" alt="Install SearchWala MCP in VS Code Insiders" height="32"></a>
</p>

Prefer a terminal? Add SearchWala in one command:

```bash
# Claude Code
claude mcp add searchwala -- searchwala mcp

# OpenAI Codex CLI
codex mcp add searchwala -- searchwala mcp

# Gemini CLI (or install as a Gemini CLI extension)
gemini mcp add searchwala searchwala mcp
gemini extensions install https://github.com/SandeepAi369/SearchWala
```

All 1-click links and commands above use local `stdio` (`searchwala mcp`). For a shared/persistent server, connect any MCP client over **Streamable HTTP** at `http://127.0.0.1:8000/mcp` (mounted automatically on `searchwala` / `searchwala serve`, or headless via `searchwala mcp --http`).

Or paste into any MCP client config (Claude Desktop, Windsurf, Antigravity, Cline):

```json
{
  "mcpServers": {
    "searchwala": {
      "command": "searchwala",
      "args": ["mcp"]
    }
  }
}
```

- **On-Demand Webpage Scraping & Focused Extraction (`extract_url`):** Any connected AI agent can directly scrape and extract clean readable text, Markdown, and metadata from any specific public webpage (SSRF-guarded, 6-hour cache)—or pass an optional `query` to return only the top BM25+/MMR-ranked passages relevant to that question, keeping context lean.
- **Full Multi-Source & Domain Control (`include_domains`, `exclude_domains`, `strict_domains`, `discovered_domains`):** `search_web` and `search_passages` gather consensus across 17+ independent engines and return a clean list of all discovered domains (`discovered_domains`). Agents can answer directly from SearchWala's consensus, drop noisy sites before scraping (`exclude_domains`), prioritize preferred domains while keeping organic answers intact (`strict_domains: false`, default), or drill strictly into chosen domains (`strict_domains: true`).

Also exposes `search_status` and three read-only `searchwala://` resources (`modes`, `engines`, `cache`). See **[docs/MCP.md](docs/MCP.md)** for full schemas, SSE progress streaming, and configs for every client.

For high-volume or cloud deployments, optional proxy pooling (`PROXY_POOL` / `PROXY_POOL_FILE`) is documented in **[docs/REFERENCE.md](docs/REFERENCE.md#optional-proxies-and-high-volume-scaling)**.

## Drop-In SearXNG Replacement (Open WebUI / LibreChat)

SearchWala exposes a stateless, zero-config SearXNG-compatible JSON endpoint at `GET /search?q=<query>&format=json`—no `settings.yml`, no secret key, and no API keys required. Point **Open WebUI**, **LibreChat**, **Dify**, or **Perplexica** directly at it:

```text
SEARXNG_QUERY_URL=http://127.0.0.1:8000/search?q=<query>&format=json
```

Or launch **Open WebUI + SearchWala** together in one command with the bundled Compose file ([docker-compose.open-webui.yml](docker-compose.open-webui.yml)):

```bash
docker compose -f docker-compose.open-webui.yml up --build
```

Open WebUI is then available at `http://localhost:3000` with SearchWala pre-wired as its web search backend (`http://searchwala:7860/search?q=<query>&format=json`).

## Security

SearchWala relays your LLM key and fetches URLs from search results, so both
directions are guarded:

- **Localhost only** by default (`127.0.0.1`).
- **No SSRF.** Page fetches can't reach private, loopback, link-local or
  cloud-metadata addresses. DNS rebinding is blocked and every redirect hop
  is re-checked.
- **Keys stay yours.** They're stored only in your browser, never logged, and
  redacted from provider errors. They're never re-routed to another provider.
- **Your chats stay on your machine.** Every conversation is saved to a local
  SQLite file and can be deleted one by one or all at once. Only the
  SearchWala page itself can read them, not other websites.

The repository is guarded the same way: CodeQL, a daily RustSec audit,
Dependabot, OpenSSF Scorecard, SHA-pinned Actions and a protected `main`
branch. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Documentation

- **[MCP Server Guide](docs/MCP.md):** connect AI agents via `searchwala mcp` (stdio) or `/mcp` (Streamable HTTP), tool schemas, domain filtering, and client configs
- **MCP Registry:** `mcp-name: io.github.SandeepAi369/searchwala`
- **Glama Directory:** [glama.ai/mcp/servers/SandeepAi369/SearchWala](https://glama.ai/mcp/servers/SandeepAi369/SearchWala)
- **[Full reference](docs/REFERENCE.md):** all 19 engines, the stealth TLS
  layer, extraction benchmarks, ranking, every API endpoint and every setting
- **[Engineering log](docs/ENGINEERING_LOG.md):** the v7 → v8.3
  rebuild in Rust, bug by bug ([web version](https://sandeepai369.github.io/SearchWala/engineering-log/))

## Development

```bash
cargo test --release                          # 360 tests
cargo run --release --bin intent_probe        # intent accuracy: 50/50
cargo run --release --bin eval -- --limit 20 --focus fast   # retrieval quality
cargo run --release --bin highlight_probe     # quick answers on 45 saved real queries
```

Parser tests run against real search-results HTML in `tests/fixtures/`, so a
selector that stops matching fails CI instead of silently returning nothing.
CI builds with `-D warnings`.

## License

Apache-2.0 © 2026 [SandeepCH](https://github.com/SandeepAi369). See [LICENSE](./LICENSE).

<div align="center"><sub>If SearchWala is useful to you, a ⭐ helps other people find it.</sub></div>

---

## Sponsors

<div align="center">
  <a href="https://byteful.com/?utm_source=github&utm_medium=github-sponsor&utm_campaign=searchwala_github_sponsorship" target="_blank" rel="noopener noreferrer">
    <img src="assets/sponsors/byteful-banner-wide.png" alt="Byteful — Official Proxy Sponsor of SearchWala" width="840" />
  </a>
  <p>
    Official Proxy Partner: <a href="https://byteful.com/?utm_source=github&utm_medium=github-sponsor&utm_campaign=searchwala_github_sponsorship" target="_blank" rel="noopener noreferrer"><strong>Byteful</strong></a> — Use code <code>SEARCHWALA10</code> for 10% off residential proxies.
  </p>
  <p>
    <sub>If you find this project useful, you can also support my open-source work and systems research individually via <a href="https://github.com/sponsors/SandeepAi369">GitHub Sponsors</a>.</sub>
  </p>
</div>
