# SearchWala MCP — Autonomous Agent Installation Guide

Follow these exact steps to install and verify the SearchWala MCP server (`searchwala mcp`) with zero API keys and zero user prompts.

## Prerequisites

- **No search API key, no LLM API key, and no external daemon required.**
- Binary name: `searchwala` (single pure-Rust executable).

## Step 1: Install the `searchwala` Binary

Choose the fastest available package manager on the host OS:

### macOS & Linux (Homebrew — recommended)
```bash
brew install SandeepAi369/tap/searchwala
```

### macOS, Linux, or Windows (prebuilt binary via cargo-binstall)
```bash
cargo binstall -y searchwala
```

### macOS, Linux, or Windows (compile from crates.io)
```bash
cargo install searchwala
```

### Linux / Windows Prebuilt Release Binary (no Homebrew or Cargo)
Download the latest release archive from `https://github.com/SandeepAi369/SearchWala/releases/latest` and place the `searchwala` (or `searchwala.exe`) binary on `PATH`.

## Step 2: Verify the Binary

```bash
searchwala --version
```

Confirm the command exits `0` and prints `searchwala <version>`. If `searchwala` is not on `PATH`, locate it with `which searchwala` (Unix) or `where searchwala` (Windows) and use the full absolute path in Step 3.

## Step 3: Register the MCP Server

### Standard `mcpServers` JSON (Cline, Roo Code, Kilo Code, Cursor, Claude Desktop, Windsurf, Antigravity, Gemini CLI)
Add this entry under `"mcpServers"`:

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

### VS Code / GitHub Copilot (`.vscode/mcp.json` or user `mcp.json`)
```json
{
  "servers": {
    "searchwala": {
      "type": "stdio",
      "command": "searchwala",
      "args": ["mcp"]
    }
  }
}
```

### CLI Registration One-Liners
- **Claude Code:** `claude mcp add searchwala -- searchwala mcp`
- **OpenAI Codex CLI:** `codex mcp add searchwala -- searchwala mcp`
- **Gemini CLI:** `gemini mcp add searchwala searchwala mcp` (or `gemini extensions install https://github.com/SandeepAi369/SearchWala`)

### Optional Streamable HTTP Transport
If the user wants a shared/persistent HTTP endpoint instead of `stdio`:
1. Start `searchwala mcp --http --port 8000 --bind 127.0.0.1` (or `searchwala serve`).
2. Configure the client with `"url": "http://127.0.0.1:8000/mcp"`.

## Step 4: Verify MCP Tool Connectivity

Invoke the read-only `search_status` tool (no arguments required) through the configured MCP connection.

Expected result:
- Returns SearchWala version, available modes (`fast`, `auto`, `deep`, `study`, `academic`, `reddit`, `youtube`), supported domains, per-engine health verdicts, and cache statistics.
- Available tools once connected: `search_web`, `search_passages`, `extract_url`, `search_status`.
