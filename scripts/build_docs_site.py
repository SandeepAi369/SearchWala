#!/usr/bin/env python3
"""Build static HTML documentation for GitHub Pages from README.md and docs/.

Runs automatically in .github/workflows/pages.yml on every push to main so
https://sandeepai369.github.io/SearchWala/ stays synced with repository docs.
"""

from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path

import markdown

REPO_URL = "https://github.com/SandeepAi369/SearchWala"
SITE_BASE = "/SearchWala"

PAGES = [
    {
        "src": "README.md",
        "out": "index.html",
        "nav_id": "home",
        "title": "SearchWala — Private Rust Meta-Search Engine & MCP Server",
        "description": "Single-binary pure Rust local meta-search engine, web extractor, and zero-dependency MCP server across 19 engines.",
        "canonical": f"https://sandeepai369.github.io{SITE_BASE}/",
    },
    {
        "src": "docs/ENGINEERING_LOG.md",
        "out": "engineering-log/index.html",
        "nav_id": "engineering-log",
        "title": "SearchWala Engineering Log: The v7 to v8.3 Rebuild in Rust, Bug by Bug",
        "description": "Technical post-mortem and rebuild log of SearchWala from v7.0 to v8.3.1 in Rust: BoringSSL stealth retrieval, index-family consensus, dom_smoothie extraction, and native MCP.",
        "canonical": f"https://sandeepai369.github.io{SITE_BASE}/engineering-log/",
    },
    {
        "src": "docs/MCP.md",
        "out": "mcp/index.html",
        "nav_id": "mcp",
        "title": "SearchWala MCP Server Guide",
        "description": "Connect Claude Code, Cursor, VS Code, Gemini CLI, or Codex to SearchWala over stdio or Streamable HTTP with zero API keys.",
        "canonical": f"https://sandeepai369.github.io{SITE_BASE}/mcp/",
    },
    {
        "src": "docs/REFERENCE.md",
        "out": "reference/index.html",
        "nav_id": "reference",
        "title": "SearchWala Technical Reference",
        "description": "Complete technical reference for SearchWala modes, 19 search engines, stealth TLS fetching, extractors, ranking, API endpoints, and settings.",
        "canonical": f"https://sandeepai369.github.io{SITE_BASE}/reference/",
    },
    {
        "src": "docs/IMPLEMENTATION_BLUEPRINT.md",
        "out": "blueprint/index.html",
        "nav_id": "blueprint",
        "title": "SearchWala v8.0 Implementation Blueprint & Audit",
        "description": "Original measured v7.0 audit and v8.0 implementation blueprint for SearchWala.",
        "canonical": f"https://sandeepai369.github.io{SITE_BASE}/blueprint/",
    },
]

INTERNAL_MAP = {
    "README.md": f"{SITE_BASE}/",
    "docs/ENGINEERING_LOG.md": f"{SITE_BASE}/engineering-log/",
    "docs/MCP.md": f"{SITE_BASE}/mcp/",
    "docs/REFERENCE.md": f"{SITE_BASE}/reference/",
    "docs/IMPLEMENTATION_BLUEPRINT.md": f"{SITE_BASE}/blueprint/",
}

NAV_ITEMS = [
    ("home", "Home", f"{SITE_BASE}/"),
    ("engineering-log", "Engineering Log", f"{SITE_BASE}/engineering-log/"),
    ("mcp", "MCP Server", f"{SITE_BASE}/mcp/"),
    ("reference", "Reference", f"{SITE_BASE}/reference/"),
    ("blueprint", "v8 Audit Blueprint", f"{SITE_BASE}/blueprint/"),
]

CSS = """
:root {
  --bg: #0d1117;
  --surface: #161b22;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #58a6ff;
  --accent-soft: rgba(88, 166, 255, 0.14);
  --code-bg: #161b22;
  --tip-border: #3fb950;
  --tip-bg: rgba(63, 185, 80, 0.08);
  --btn-primary-bg: #f0f6fc;
  --btn-primary-text: #0d1117;
  --btn-primary-hover: #ffffff;
  --btn-primary-shadow: 0 4px 14px rgba(240, 246, 252, 0.16);
}
@media (prefers-color-scheme: light) {
  :root {
    --bg: #ffffff;
    --surface: #f6f8fa;
    --border: #d0d7de;
    --text: #1f2328;
    --muted: #59636e;
    --accent: #0969da;
    --accent-soft: rgba(9, 105, 218, 0.1);
    --code-bg: #f6f8fa;
    --tip-border: #1a7f37;
    --tip-bg: rgba(26, 127, 55, 0.06);
    --btn-primary-bg: #1f2328;
    --btn-primary-text: #ffffff;
    --btn-primary-hover: #2f353d;
    --btn-primary-shadow: 0 4px 14px rgba(31, 35, 40, 0.18);
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
  font-size: 16px;
  line-height: 1.65;
}
header.topbar {
  position: sticky;
  top: 0;
  z-index: 10;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}
.topbar-inner {
  max-width: 960px;
  margin: 0 auto;
  padding: 0.75rem 1.25rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}
.brand {
  font-weight: 700;
  font-size: 1.05rem;
  color: var(--text);
  text-decoration: none;
}
nav.nav-links {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  align-items: center;
}
nav.nav-links a {
  color: var(--muted);
  text-decoration: none;
  padding: 0.3rem 0.65rem;
  border-radius: 6px;
  font-size: 0.92rem;
}
nav.nav-links a:hover {
  color: var(--text);
  background: var(--accent-soft);
}
nav.nav-links a.active {
  color: var(--accent);
  background: var(--accent-soft);
  font-weight: 600;
}
main.content {
  max-width: 960px;
  margin: 0 auto;
  padding: 1.5rem 1.25rem 4rem;
}
main.content > div[align="center"]:first-child h1 {
  margin-top: 0.25rem;
}
.hero-cta {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  align-items: center;
  gap: 0.75rem;
  margin: 1.25rem 0 1.4rem;
}
.btn-github-primary,
.btn-hero-secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.55rem;
  min-height: 44px;
  padding: 0.7rem 1.35rem;
  border-radius: 8px;
  font-size: 1rem;
  font-weight: 600;
  line-height: 1.2;
  text-decoration: none;
  transition: transform 0.14s ease, background-color 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease;
}
.btn-github-primary {
  background: var(--btn-primary-bg);
  color: var(--btn-primary-text);
  border: 1px solid transparent;
  box-shadow: var(--btn-primary-shadow);
}
.btn-github-primary:hover {
  background: var(--btn-primary-hover);
  color: var(--btn-primary-text);
  text-decoration: none;
  transform: translateY(-1px);
}
.btn-hero-secondary {
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
}
.btn-hero-secondary:hover {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--text);
  text-decoration: none;
  transform: translateY(-1px);
}
.btn-github-primary:focus-visible,
.btn-hero-secondary:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.btn-github-primary svg {
  width: 20px;
  height: 20px;
  flex-shrink: 0;
  fill: currentColor;
}
.mcp-install-badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem;
  margin: 1rem 0 1.15rem;
}
.mcp-install-badges a {
  display: inline-flex;
  align-items: center;
  line-height: 0;
  border-radius: 6px;
  transition: transform 0.14s ease, opacity 0.14s ease;
}
.mcp-install-badges a:hover {
  transform: translateY(-1px);
  opacity: 0.92;
  text-decoration: none;
}
.mcp-install-badges img {
  height: 32px;
  width: auto;
  border-radius: 6px;
}
@media (max-width: 640px) {
  .topbar-inner {
    padding: 0.55rem 1rem;
    gap: 0.45rem;
  }
  nav.nav-links a {
    padding: 0.22rem 0.5rem;
    font-size: 0.85rem;
  }
  main.content {
    padding: 1rem 1rem 3rem;
  }
  main.content > div[align="center"]:first-child h1 {
    font-size: 1.7rem;
    margin-bottom: 0.5rem;
  }
  main.content > div[align="center"]:first-child h3 {
    font-size: 1.05rem;
    margin-top: 0.5rem;
  }
  .hero-cta {
    margin: 1rem 0 1.15rem;
  }
}
@media (max-width: 480px) {
  .hero-cta {
    flex-direction: column;
    align-items: stretch;
  }
  .btn-github-primary,
  .btn-hero-secondary {
    width: 100%;
  }
}
h1, h2, h3, h4 {
  line-height: 1.25;
  margin-top: 1.8rem;
  margin-bottom: 0.75rem;
}
h1 { font-size: 2rem; border-bottom: 1px solid var(--border); padding-bottom: 0.45rem; }
h2 { font-size: 1.45rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }
h3 { font-size: 1.15rem; }
a { color: var(--accent); text-decoration: none; overflow-wrap: anywhere; }
a:hover { text-decoration: underline; }
p, ul, ol { margin: 0.85rem 0; }
li { margin: 0.3rem 0; }
img { max-width: 100%; height: auto; border-radius: 6px; }
hr { border: 0; border-top: 1px solid var(--border); margin: 2rem 0; }
code {
  font-family: ui-monospace, SFMono-Regular, SF Mono, Menlo, Consolas, monospace;
  font-size: 0.88em;
  background: var(--code-bg);
  padding: 0.15em 0.38em;
  border-radius: 4px;
}
pre {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem;
  overflow-x: auto;
  line-height: 1.45;
}
pre code {
  background: transparent;
  padding: 0;
  font-size: 0.87rem;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 1.2rem 0;
  display: block;
  overflow-x: auto;
}
th, td {
  border: 1px solid var(--border);
  padding: 0.55rem 0.75rem;
  text-align: left;
  vertical-align: top;
}
th { background: var(--surface); font-weight: 600; }
blockquote {
  margin: 1rem 0;
  padding: 0.65rem 1rem;
  border-left: 4px solid var(--border);
  background: var(--surface);
  border-radius: 0 6px 6px 0;
}
footer.site-footer {
  max-width: 960px;
  margin: 0 auto;
  padding: 1.5rem 1.25rem 3rem;
  border-top: 1px solid var(--border);
  color: var(--muted);
  font-size: 0.88rem;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.75rem;
}
"""


def resolve_relative_link(href: str, src_rel: Path) -> str:
    if not href or href.startswith(("#", "http://", "https://", "mailto:", "/")):
        return href

    path_part, sep, frag = href.partition("#")
    suffix = f"#{frag}" if sep else ""

    normalized = (src_rel.parent / path_part).as_posix()
    parts: list[str] = []
    for seg in normalized.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if parts:
                parts.pop()
        else:
            parts.append(seg)
    repo_rel = "/".join(parts)

    if repo_rel in INTERNAL_MAP:
        return INTERNAL_MAP[repo_rel] + suffix
    if repo_rel.startswith("assets/"):
        return f"{SITE_BASE}/{repo_rel}{suffix}"
    return f"{REPO_URL}/blob/main/{repo_rel}{suffix}"


def preprocess_markdown(text: str, src_rel: Path) -> str:
    text = re.sub(r"<div\s+align=\"center\">", '<div align="center" markdown="1">', text)

    lines = text.splitlines(keepends=True)
    in_fence = False
    out: list[str] = []
    md_link_re = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)(\))")
    html_attr_re = re.compile(r'(\b(?:href|src)=["\'])([^"\']+)(["\'])')

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue

        def _rep_md(m: re.Match[str]) -> str:
            return f"{m.group(1)}{resolve_relative_link(m.group(2), src_rel)}{m.group(3)}"

        def _rep_html(m: re.Match[str]) -> str:
            return f"{m.group(1)}{resolve_relative_link(m.group(2), src_rel)}{m.group(3)}"

        line = md_link_re.sub(_rep_md, line)
        line = html_attr_re.sub(_rep_html, line)
        out.append(line)

    result = "".join(out)
    result = re.sub(r"^>\s*\[!TIP\]\s*$", "> **Tip**", result, flags=re.MULTILINE)
    result = re.sub(r"^>\s*\[!NOTE\]\s*$", "> **Note**", result, flags=re.MULTILINE)
    return result


GITHUB_ICON_SVG = (
    '<svg viewBox="0 0 16 16" width="20" height="20" aria-hidden="true" focusable="false">'
    '<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
    '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 '
    '1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 '
    '0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 '
    '1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 '
    '3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 '
    '8c0-4.42-3.58-8-8-8z"/>'
    "</svg>"
)

HERO_CTA_HTML = (
    '<div class="hero-cta" role="region" aria-label="Primary actions">'
    f'<a class="btn-github-primary" href="{REPO_URL}" target="_blank" rel="noopener noreferrer">'
    f"{GITHUB_ICON_SVG}<span>View Source Code</span>"
    "</a>"
    '<a class="btn-hero-secondary" href="#quick-start">Quick Start</a>'
    "</div>"
)


def inject_home_hero_cta(body_html: str) -> str:
    """Insert the prominent GitHub source CTA directly below the hero headline/subtitle."""
    # Place right after the first lead paragraph following the hero heading(s).
    pattern = re.compile(r"(<h1\b[^>]*>.*?</h1>(?:\s*<h[23]\b[^>]*>.*?</h[23]>)?\s*<p>.*?</p>)", re.DOTALL)
    updated, count = pattern.subn(rf"\1\n{HERO_CTA_HTML}", body_html, count=1)
    if count:
        return updated
    # Fallback: place right after the first <h1> if the lead paragraph structure changes.
    updated, count = re.subn(r"(</h1>)", rf"\1\n{HERO_CTA_HTML}", body_html, count=1)
    if count:
        return updated
    return f"{HERO_CTA_HTML}\n{body_html}"


def render_page(page: dict[str, str], repo_root: Path) -> str:
    src_rel = Path(page["src"])
    raw = (repo_root / src_rel).read_text(encoding="utf-8")
    prepared = preprocess_markdown(raw, src_rel)

    md = markdown.Markdown(
        extensions=[
            "fenced_code",
            "tables",
            "toc",
            "md_in_html",
            "sane_lists",
        ]
    )
    body_html = md.convert(prepared)
    if page["nav_id"] == "home":
        body_html = inject_home_hero_cta(body_html)

    has_mermaid = 'class="language-mermaid"' in body_html
    if has_mermaid:
        body_html = re.sub(
            r'<pre><code class="language-mermaid">(.*?)</code></pre>',
            lambda m: f'<div class="mermaid">{m.group(1)}</div>',
            body_html,
            flags=re.DOTALL,
        )

    mermaid_script = ""
    if has_mermaid:
        mermaid_script = (
            '<script type="module">'
            'import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";'
            'const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;'
            'mermaid.initialize({ startOnLoad: true, theme: dark ? "dark" : "default" });'
            "</script>"
        )

    nav_html = "\n".join(
        f'<a href="{href}" class="{"active" if nid == page["nav_id"] else ""}">{html.escape(label)}</a>'
        for nid, label, href in NAV_ITEMS
    )
    nav_html += f'\n<a href="{REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub</a>'

    title = html.escape(page["title"])
    desc = html.escape(page["description"])
    canonical = html.escape(page["canonical"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <meta name="description" content="{desc}">
  <link rel="canonical" href="{canonical}">
  <meta property="og:title" content="{title}">
  <meta property="og:description" content="{desc}">
  <meta property="og:type" content="article">
  <meta property="og:url" content="{canonical}">
  <style>{CSS}</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="{SITE_BASE}/">SearchWala</a>
      <nav class="nav-links" aria-label="Primary">
        {nav_html}
      </nav>
    </div>
  </header>
  <main class="content">
    {body_html}
  </main>
  <footer class="site-footer">
    <span>SearchWala · Apache-2.0 · Built in Rust</span>
    <span><a href="{REPO_URL}">Source on GitHub</a> · <a href="https://crates.io/crates/searchwala">crates.io</a></span>
  </footer>
  {mermaid_script}
</body>
</html>
"""


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else repo_root / "_site"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    assets_src = repo_root / "assets"
    if assets_src.is_dir():
        shutil.copytree(assets_src, out_dir / "assets")

    for page in PAGES:
        target = out_dir / page["out"]
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = render_page(page, repo_root)
        target.write_text(rendered, encoding="utf-8")
        print(f"Built {target.relative_to(out_dir)} ({len(rendered):,} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
