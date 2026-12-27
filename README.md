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
[![Tests](https://img.shields.io/badge/tests-410_passing-brightgreen)](docs/REFERENCE.md#testing)
[![License](https://img.shields.io/badge/license-Apache%202.0-purple)](./LICENSE)
[![Author](https://img.shields.io/badge/author-SandeepCH-0A7CFF?logo=github)](https://github.com/SandeepAi369)
[![Stars](https://img.shields.io/github/stars/SandeepAi369/SearchWala?style=social)](https://github.com/SandeepAi369/SearchWala/stargazers)

<img src="assets/demo.webp" alt="SearchWala demo: typing a query, live multi-engine consensus search, streaming cited answer, and ranked sources sidebar" width="100%">

</div>

---

## Why SearchWala

- **Consensus, not one index.** Pages rank by how many *independent* search
  indexes agree on them. Seven Bing-derived engines count as one vote.
- **Answers you can check.** It reads the full pages, and every `[n]` links to
  the exact source text the model saw.
- **Works without an LLM.** You still get ranked sources and a quick answer
  quoted word for word from them.
- **Built for AI agents.** The same binary is an MCP server for Claude, Cursor,
  VS Code, Gemini CLI, Codex and more.
- **Private by default.** It runs on your machine with no account, telemetry or
  search API key. Chats are saved locally and your LLM key stays in your browser.
- **Voice typing and Improve query.** Dictate into the search box using your
  browser (default; asks before sending audio online), an opt-in private local
  pure-Rust engine (Nemotron 3.5 ASR 0.6B, 560 MB download, ~500 MB RAM while
  active), or your own `/audio/transcriptions` service (OpenAI, Groq, or
  self-hosted). **Improve query** rewrites rough questions with your configured
  AI model while preserving your language, script, and numbers. See the
  [voice typing reference](docs/REFERENCE.md#voice-typing-and-improve-query).

## Screenshots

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

Five modes set how much work a search does, from **Fast** (2–4 s) to **Deep
Research** (~150 pages, 15–25 s). See the [reference](docs/REFERENCE.md#the-five-modes)
for each mode, its benchmarks, and how [chats and memory](docs/REFERENCE.md#conversations-and-memory) work.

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

## Sponsors

<div align="center">
  <a href="https://byteful.com/?utm_source=github&utm_medium=github-sponsor&utm_campaign=searchwala_github_sponsorship" target="_blank" rel="noopener noreferrer">
    <img src="assets/sponsors/byteful-banner-wide.png" alt="Byteful — Official Proxy Sponsor of SearchWala" width="840" />
  </a>
  <p>
    Official Proxy Partner: <a href="https://byteful.com/?utm_source=github&utm_medium=github-sponsor&utm_campaign=searchwala_github_sponsorship" target="_blank" rel="noopener noreferrer"><strong>Byteful</strong></a> — Use code <code>SEARCHWALA10</code> for 10% off residential proxies.
  </p>
  <p>
    <sub>If you find this project useful, a ⭐ helps other people find it. You can also support my open-source work and systems research individually via <a href="https://github.com/sponsors/SandeepAi369">GitHub Sponsors</a>.</sub>
  </p>
</div>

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

For any other client (Claude Desktop, Windsurf, Antigravity, Cline), paste this into its MCP config:

```json
{ "mcpServers": { "searchwala": { "command": "searchwala", "args": ["mcp"] } } }
```

Agents get four read-only tools: `search_web`, `search_passages`, `extract_url` and `search_status`. The **[MCP guide](docs/MCP.md)** covers tool parameters, domain filters, Streamable HTTP and per-client setup.

## Security

By default SearchWala listens only on `127.0.0.1`. It blocks page fetches to private and
cloud-metadata addresses (SSRF), and never logs your LLM key. If you expose it
beyond your machine, put it behind a reverse proxy with authentication.

See the [security details](docs/REFERENCE.md#security), or
[report a vulnerability](SECURITY.md).

## Documentation

- **[Full reference](docs/REFERENCE.md):** modes, engines, ranking, API endpoints and every setting
- **[MCP server guide](docs/MCP.md):** tools, transports and client configs
- **[Open WebUI and LibreChat](docs/REFERENCE.md#searxng-replacement-open-webui-librechat):** use SearchWala as a drop-in SearXNG replacement
- **[Proxies and high-volume use](docs/REFERENCE.md#optional-proxies-and-high-volume-scaling):** optional, for cloud servers
- **[Testing](docs/REFERENCE.md#testing):** run the tests and the retrieval benchmarks
- **[Engineering log](docs/ENGINEERING_LOG.md):** the v7 → v8.3 rebuild in Rust, bug by bug ([web version](https://sandeepai369.github.io/SearchWala/engineering-log/))
- **MCP Registry:** `mcp-name: io.github.SandeepAi369/searchwala`
- **Glama directory:** [glama.ai/mcp/servers/SandeepAi369/SearchWala](https://glama.ai/mcp/servers/SandeepAi369/SearchWala)

## License

Apache-2.0 © 2026 [SandeepCH](https://github.com/SandeepAi369). See [LICENSE](./LICENSE).
