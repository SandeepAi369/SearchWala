#!/usr/bin/env python3
"""Generate Formula/searchwala.rb and optionally sync SandeepAi369/homebrew-tap.

When prebuilt archives for macOS (arm64 + x86_64) and Linux (x86_64) are
present on the GitHub Release, this script generates a binary-install formula
with exact SHA-256 hashes. Otherwise it falls back cleanly to a source-build
formula pointing to the release tag tarball so `brew install` always succeeds.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request

DEFAULT_SOURCE_REPO = "SandeepAi369/SearchWala"
DEFAULT_TAP_REPO = "SandeepAi369/homebrew-tap"
FORMULA_PATH = "Formula/searchwala.rb"
USER_AGENT = "SearchWala-HomebrewSync/1.0 (+https://github.com/SandeepAi369/SearchWala)"


def _headers(token: str | None = None, accept: str = "application/vnd.github+json") -> dict[str, str]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": accept,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_json(url: str, token: str | None = None) -> dict:
    req = urllib.request.Request(url, headers=_headers(token))
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_url(url: str, token: str | None = None) -> str:
    req = urllib.request.Request(
        url,
        headers=_headers(token, accept="application/octet-stream"),
    )
    digest = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=120) as resp:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_version(tag: str) -> str:
    m = re.match(r"^v?(\d+\.\d+\.\d+)", tag.strip())
    if not m:
        raise ValueError(f"Cannot extract semver version from tag {tag!r}")
    return m.group(1)


def render_binary_formula(
    repo: str,
    version: str,
    darwin_arm64: tuple[str, str],
    darwin_x64: tuple[str, str],
    linux_x64: tuple[str, str],
) -> str:
    return f'''class Searchwala < Formula
  desc "Meta-search engine and zero-dependency MCP server in Rust"
  homepage "https://github.com/{repo}"
  version "{version}"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "{darwin_arm64[0]}"
      sha256 "{darwin_arm64[1]}"
    end
    on_intel do
      url "{darwin_x64[0]}"
      sha256 "{darwin_x64[1]}"
    end
  end

  on_linux do
    on_intel do
      url "{linux_x64[0]}"
      sha256 "{linux_x64[1]}"
    end
  end

  def install
    bin.install "searchwala"
  end

  test do
    assert_match "searchwala #{{version}}", shell_output("#{{bin}}/searchwala --version")
  end
end
'''


def render_source_formula(repo: str, tag: str, sha256: str) -> str:
    return f'''class Searchwala < Formula
  desc "Meta-search engine and zero-dependency MCP server in Rust"
  homepage "https://github.com/{repo}"
  url "https://github.com/{repo}/archive/refs/tags/{tag}.tar.gz"
  sha256 "{sha256}"
  license "Apache-2.0"
  head "https://github.com/{repo}.git", branch: "main"

  depends_on "cmake" => :build
  depends_on "pkgconf" => :build
  depends_on "rust" => :build

  on_linux do
    depends_on "llvm" => :build
    depends_on "perl" => :build
  end

  def install
    ENV["LIBCLANG_PATH"] = Formula["llvm"].opt_lib.to_s if OS.linux?
    system "cargo", "install", *std_cargo_args, "--bin", "searchwala"
  end

  test do
    assert_match "searchwala #{{version}}", shell_output("#{{bin}}/searchwala --version")
  end
end
'''


def build_formula(repo: str, tag: str, token: str | None = None) -> tuple[str, str, str]:
    version = parse_version(tag)
    assets_by_name: dict[str, str] = {}
    try:
        release = fetch_json(
            f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
            token=token,
        )
        for asset in release.get("assets", []):
            name = asset.get("name")
            dl = asset.get("browser_download_url")
            if name and dl:
                assets_by_name[name] = dl
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise

    expected = {
        "darwin_arm64": f"searchwala-v{version}-aarch64-apple-darwin.tar.gz",
        "darwin_x64": f"searchwala-v{version}-x86_64-apple-darwin.tar.gz",
        "linux_x64": f"searchwala-v{version}-x86_64-unknown-linux-gnu.tar.gz",
    }

    if all(fname in assets_by_name for fname in expected.values()):
        resolved = {}
        for key, fname in expected.items():
            url = assets_by_name[fname]
            resolved[key] = (url, sha256_url(url, token=token))
        formula = render_binary_formula(
            repo=repo,
            version=version,
            darwin_arm64=resolved["darwin_arm64"],
            darwin_x64=resolved["darwin_x64"],
            linux_x64=resolved["linux_x64"],
        )
        return version, "binary", formula

    source_url = f"https://github.com/{repo}/archive/refs/tags/{tag}.tar.gz"
    source_sha = sha256_url(source_url, token=token)
    formula = render_source_formula(repo=repo, tag=tag, sha256=source_sha)
    return version, "source", formula


def push_formula_to_tap(tap_repo: str, formula: str, version: str, tap_token: str) -> bool:
    api_url = f"https://api.github.com/repos/{tap_repo}/contents/{FORMULA_PATH}"
    current_sha: str | None = None
    try:
        existing = fetch_json(api_url, token=tap_token)
        current_sha = existing.get("sha")
        existing_raw = base64.b64decode(existing.get("content", "")).decode("utf-8")
        if existing_raw == formula:
            print(f"{tap_repo}/{FORMULA_PATH} is already up to date for v{version}.")
            return False
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise

    payload: dict[str, str] = {
        "message": f"Update searchwala to v{version}",
        "content": base64.b64encode(formula.encode("utf-8")).decode("ascii"),
        "branch": "main",
    }
    if current_sha:
        payload["sha"] = current_sha

    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            **_headers(tap_token),
            "Content-Type": "application/json",
        },
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        commit_sha = result.get("commit", {}).get("sha", "")
        print(f"Updated {tap_repo}/{FORMULA_PATH} to v{version} (commit {commit_sha[:12]}).")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="Release tag, e.g. v8.3.1")
    parser.add_argument("--repo", default=DEFAULT_SOURCE_REPO, help="Source GitHub repo")
    parser.add_argument("--output", help="Optional local path to write Formula/searchwala.rb")
    parser.add_argument("--push-tap", action="store_true", help="Push updated formula to Homebrew tap repo")
    parser.add_argument("--tap-repo", default=DEFAULT_TAP_REPO, help="Target Homebrew tap repo")
    args = parser.parse_args()

    read_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None
    version, mode, formula = build_formula(args.repo, args.tag, token=read_token)
    print(f"Generated {mode} formula for searchwala v{version} (tag {args.tag}).")

    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formula, encoding="utf-8")
        print(f"Wrote formula to {out_path}")

    if args.push_tap:
        tap_token = os.environ.get("HOMEBREW_TAP_TOKEN", "").strip()
        if not tap_token:
            print(
                "::warning::HOMEBREW_TAP_TOKEN secret is not configured; "
                f"skipping automatic push to {args.tap_repo}. "
                "Add a fine-grained PAT with Contents: Read and write on "
                f"{args.tap_repo} as the HOMEBREW_TAP_TOKEN repository secret."
            )
            return 0
        push_formula_to_tap(args.tap_repo, formula, version, tap_token)

    return 0


if __name__ == "__main__":
    sys.exit(main())
