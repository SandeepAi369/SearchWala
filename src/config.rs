// ============================================================================
// SearchWala v7.0.0 - Configuration
// Advanced browser fingerprinting, WAF bypass, and stealth scraping config
// ============================================================================

use rand::RngExt;

/// Canonical version string sourced from Cargo.toml at compile time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Concurrent scrape limit.
pub fn concurrency() -> usize {
    std::env::var("CONCURRENCY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32)
}

/// Concurrent engine request limit.
pub fn engine_concurrency() -> usize {
    std::env::var("ENGINE_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20)
}

/// An explicitly-set numeric env var, or None. Used where a mode profile
/// supplies the default and the environment should only override it when the
/// operator actually set something.
pub fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Server port.
pub fn port() -> u16 {
    std::env::var("PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8000)
}

/// Maximum HTML bytes to download per page.
pub fn max_html_bytes() -> usize {
    std::env::var("MAX_HTML_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_500_000)
}

pub fn jitter_min_ms() -> u64 {
    std::env::var("JITTER_MIN_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50)
}

pub fn jitter_max_ms() -> u64 {
    std::env::var("JITTER_MAX_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200)
}

/// Cooldown window for failing proxies.
pub fn proxy_cooldown_secs() -> u64 {
    std::env::var("PROXY_COOLDOWN_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120)
}

/// Default for MCP `strict_domains` when the caller omits it (`MCP_STRICT_DOMAINS`).
/// Defaults to `false` so SearchWala keeps its own organic consensus answers
/// intact while prioritizing `include_domains`.
pub fn mcp_strict_domains_default() -> bool {
    matches!(
        std::env::var("MCP_STRICT_DOMAINS")
            .ok()
            .as_deref()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1") | Some("true") | Some("yes") | Some("on")
    )
}

/// Random jitter with optional Poisson-like distribution for human realism.
/// Uniform random between lo..=hi, then applies a bias toward shorter delays
/// (most human actions are fast with occasional pauses).
pub fn random_jitter_ms(min_ms: u64, max_ms: u64) -> u64 {
    let lo = min_ms.min(max_ms);
    let hi = min_ms.max(max_ms);
    if lo == hi {
        return lo;
    }
    // Generate two random values and take the minimum for a right-skewed distribution
    // This mimics human behavior: mostly quick, occasionally slow
    let mut rng = rand::rng();
    let a: u64 = rng.random_range(lo..=hi);
    let b: u64 = rng.random_range(lo..=hi);
    a.min(b) // right-skewed: bias toward faster actions
}

// =============================================================================
// Browser Profile Identity — Backed by In-Repo `crate::emulation`
// =============================================================================
// All browser TLS (JA4), HTTP/2 SETTINGS, User-Agent, and Client Hints are
// owned coherently by `crate::emulation` + `wreq` (BoringSSL). Plain API
// requests use a single clean desktop UA without mismatched Client Hints.

pub const PLAIN_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36";

pub fn user_agents_count() -> usize {
    crate::emulation::Profile::VARIANTS.len()
}

// =============================================================================
// Engines — Full list of enabled search engines
// =============================================================================

/// Engines named in the `ENGINES` env var, if the operator set it.
///
/// v8.0 kept a hard-coded 90-name default here that nothing dispatched any
/// more, yet `/health`, `/config` and the startup banner all reported it
/// ("Engines: 90 total"). The real rosters live in `modes.rs`; this is only an
/// override for the general web pool (see `engines::all_engines`).
pub fn engines_override() -> Option<Vec<String>> {
    let raw = std::env::var("ENGINES").ok()?;
    let v: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if v.is_empty() {
        None
    } else {
        Some(v)
    }
}

// =============================================================================
// Domains to Skip
// =============================================================================

pub const SKIP_DOMAINS: &[&str] = &[
    "vimeo.com",
    "twitter.com",
    "x.com",
    "facebook.com",
    "instagram.com",
    "linkedin.com",
    "pinterest.com",
    "tiktok.com",
    "play.google.com",
    "apps.apple.com",
    "drive.google.com",
    "docs.google.com",
    "amazon.com",
    "ebay.com",
    "aliexpress.com",
];

pub const SKIP_EXTENSIONS: &[&str] = &[
    ".zip", ".rar", ".7z", ".tar", ".gz", ".mp3", ".mp4", ".avi", ".mkv", ".mov", ".exe", ".msi",
    ".dmg", ".apk",
];

// =============================================================================
// Tracking Parameters to Remove
// =============================================================================

// v8.0: `ref`, `source`, `src`, `campaign`, `partner`, `affiliate` and `amp`
// were REMOVED from this list. They are load-bearing query parameters on many
// sites (documentation portals use `?src=`, repository hosts use `?ref=`), and
// stripping them turned working URLs into 404s. Only unambiguous ad/analytics
// parameters remain.
pub const TRACKING_PARAMS: &[&str] = &[
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "utm_cid",
    "utm_reader",
    "utm_name",
    "utm_social",
    "fbclid",
    "gclid",
    "gclsrc",
    "dclid",
    "msclkid",
    "twclid",
    "igshid",
    "ttclid",
    "li_fat_id",
    "wbraid",
    "gbraid",
    "_ga",
    "_gl",
    "_gid",
    "mc_cid",
    "mc_eid",
    "mkt_tok",
    "amp_js_v",
    "usqp",
    "spm",
    "share_from",
    "scm",
    "yclid",
    "_openstat",
    "vero_id",
    "pk_campaign",
    "pk_kwd",
    "piwik_campaign",
    "hsa_acc",
    "hsa_cam",
    "hsa_grp",
    "hsa_ad",
    "hsa_src",
    "hsa_tgt",
    "hsa_kw",
    "hsa_mt",
    "hsa_net",
    "hsa_ver",
    "_hsenc",
    "_hsmi",
];

// =============================================================================
// Multi-Query Intelligence Configuration
// =============================================================================

// =============================================================================
// Stealth HTTP Client — wreq with BoringSSL TLS impersonation
// =============================================================================
// Modern WAFs (Cloudflare, Akamai, DataDome) inspect:
//   1. TLS ClientHello (JA4 fingerprint — cipher order, extensions, ML-KEM)
//   2. HTTP/2 SETTINGS frame (window size, stream priority, pseudo-headers)
//   3. User-Agent + Client Hints consistency
// Standard reqwest gets blocked because its TLS fingerprint is non-browser.
// wreq clones real Chrome/Firefox/Safari TLS+HTTP/2 fingerprints via BoringSSL.
// =============================================================================

/// Engines that require TLS impersonation (behind Cloudflare/WAFs)
pub fn stealth_engines() -> Vec<String> {
    let default = "brave,startpage,yahoo,google,google_scholar,google_news,google_images,google_videos,google_us,google_uk,google_in,google_de,google_fr,google_es,google_it,google_br,google_jp,google_ca,google_au,google_nl,google_se,google_no,google_fi,bing,bing_news,bing_images,bing_videos,bing_us,bing_uk,bing_in,bing_de,bing_fr,bing_es,bing_it,bing_jp,bing_ca,bing_au,bing_nl,bing_se,bing_no,bing_fi,ecosia,yandex";
    let raw = std::env::var("STEALTH_ENGINES").unwrap_or_else(|_| default.to_string());
    raw.split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Whether stealth mode is enabled (default: auto)
pub fn stealth_mode() -> String {
    std::env::var("STEALTH_MODE")
        .unwrap_or_else(|_| "auto".to_string())
        .to_lowercase()
}

/// Build a wreq stealth client with browser TLS + HTTP/2 impersonation.
///
/// v8.0: uses `Emulation::weighted_random()` instead of a pinned
/// `Emulation::Chrome147`.
///
/// `weighted_random()` installs a real browser profile and keeps the
/// User-Agent, client hints, JA4 TLS fingerprint and HTTP/2 SETTINGS mutually
/// consistent. v7.0 pinned a Chrome-147 TLS fingerprint while
/// `apply_browser_headers` overrode the UA with hand-written strings claiming
/// Chrome 155 / Firefox 157 / Safari 27 — versions that `wreq-util 0.2` cannot
/// fingerprint at all (its ceiling is Chrome 149). A UA/TLS mismatch is a
/// STRONGER bot signal than no spoofing, because it is exactly the
/// inconsistency WAFs test for. `Fetcher::Stealth` therefore no longer applies
/// our own UA headers.
pub fn build_stealth_client(proxy: Option<&str>) -> wreq::Client {
    use crate::emulation::Emulation;

    let mut builder = wreq::Client::builder()
        .emulation(Emulation::weighted_random())
        .cookie_store(true)
        .connect_timeout(std::time::Duration::from_secs(8))
        .timeout(std::time::Duration::from_secs(16))
        .redirect(wreq::redirect::Policy::limited(10))
        .pool_max_idle_per_host(10)
        .tcp_nodelay(true)
        .gzip(true)
        .brotli(true)
        .zstd(true)
        .deflate(true);

    if let Some(proxy_url) = proxy {
        match wreq::Proxy::all(proxy_url) {
            Ok(proxy_cfg) => {
                builder = builder.proxy(proxy_cfg);
            }
            Err(err) => {
                tracing::warn!("wreq: Invalid proxy {}: {}", proxy_url, err);
            }
        }
    }

    builder
        .build()
        .expect("Failed to build wreq stealth client")
}

// NOTE: `apply_stealth_headers` was REMOVED in v8.0.
//
// It overrode the User-Agent and Sec-CH-UA headers that `wreq-util`'s
// Emulation had already set consistently with the TLS/HTTP2 fingerprint,
// recreating the exact UA-vs-TLS mismatch that WAFs look for. The stealth
// path in `crate::fetcher::Fetcher` now sends only Accept-Language and
// per-request extras, letting wreq own the browser identity.
