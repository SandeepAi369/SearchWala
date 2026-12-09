// ============================================================================
// SearchWala — SearXNG-Compatible JSON Search Adapter
//
// Lets Open WebUI, LibreChat, Dify, Perplexica, and any SearXNG JSON client
// use SearchWala as a zero-config drop-in backend via:
//   GET /search?q=<query>&format=json
//
// Stateless, fast (SERP-only consensus search via `search::search_serp_only`),
// zero chat DB writes, zero LLM calls.
// ============================================================================

use serde::{Deserialize, Serialize};

use crate::search::{self, DomainFilter, SerpHit, SerpSearchResponse};

/// Default results per SearXNG page (`pageno`).
pub const DEFAULT_PAGE_SIZE: usize = 15;
/// Hard ceiling matching `search::search_serp_only`.
pub const MAX_SERP_RESULTS: usize = 50;

/// Standard SearXNG query parameters accepted on `GET /search`.
///
/// All fields are optional `String`s and unknown parameters are silently
/// ignored so quirky client query strings (`pageno=`, `safesearch=`,
/// `engines=...`, `autocomplete=...`) never trigger deserialization errors.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct SearxngQuery {
    #[serde(default)]
    pub q: Option<String>,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub categories: Option<String>,
    #[serde(default)]
    pub pageno: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub time_range: Option<String>,
    #[serde(default)]
    pub safesearch: Option<String>,
}

/// Resolved request dispatch for `GET /search`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GetSearchFormat {
    /// No `format` (or `format=html`): serve the embedded SearchWala Web UI.
    Html,
    /// `format=json` (case-insensitive): serve SearXNG-compatible JSON.
    Json,
    /// Any other non-empty format value.
    Unsupported(String),
}

impl SearxngQuery {
    /// Parse a raw URL query string (`a=b&c=d`) tolerantly: handles duplicate
    /// keys (joining `categories` with `,`), unknown parameters, and empty
    /// values without failing deserialization.
    pub fn from_raw_query(raw: Option<&str>) -> Self {
        let mut out = Self::default();
        let Some(qs) = raw else {
            return out;
        };
        for (k, v) in url::form_urlencoded::parse(qs.as_bytes()) {
            let val = v.into_owned();
            match k.as_ref() {
                "q" => out.q = Some(val),
                "format" => out.format = Some(val),
                "categories" => {
                    if let Some(existing) = out.categories.as_mut() {
                        if !val.trim().is_empty() {
                            if !existing.is_empty() {
                                existing.push(',');
                            }
                            existing.push_str(val.trim());
                        }
                    } else {
                        out.categories = Some(val);
                    }
                }
                "pageno" => out.pageno = Some(val),
                "language" => out.language = Some(val),
                "time_range" => out.time_range = Some(val),
                "safesearch" => out.safesearch = Some(val),
                _ => {} // Ignore any additional SearXNG params cleanly.
            }
        }
        out
    }

    pub fn requested_format(&self) -> GetSearchFormat {
        match self
            .format
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            None => GetSearchFormat::Html,
            Some(f) if f.eq_ignore_ascii_case("html") => GetSearchFormat::Html,
            Some(f) if f.eq_ignore_ascii_case("json") => GetSearchFormat::Json,
            Some(other) => GetSearchFormat::Unsupported(other.to_string()),
        }
    }

    pub fn trimmed_query(&self) -> Option<&str> {
        self.q.as_deref().map(str::trim).filter(|s| !s.is_empty())
    }

    pub fn page_number(&self) -> usize {
        self.pageno
            .as_deref()
            .map(str::trim)
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(1)
    }
}

/// Mapped SearchWala dispatch parameters derived from SearXNG `categories`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CategoryMapping {
    pub category: &'static str,
    pub mode: Option<&'static str>,
    pub domain: Option<&'static str>,
}

/// Map a SearXNG `categories` parameter (single or comma-separated) to
/// SearchWala's native mode/domain and the output `category` label.
pub fn resolve_category(categories: Option<&str>) -> CategoryMapping {
    let first = categories
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("general")
        .to_ascii_lowercase();

    match first.as_str() {
        "news" => CategoryMapping {
            category: "news",
            mode: None,
            domain: Some("news"),
        },
        "science" => CategoryMapping {
            category: "science",
            mode: Some("academic"),
            domain: Some("science"),
        },
        "it" | "tech" | "technology" => CategoryMapping {
            category: "it",
            mode: None,
            domain: Some("tech"),
        },
        "videos" | "video" => CategoryMapping {
            category: "videos",
            mode: Some("youtube"),
            domain: None,
        },
        "social media" | "social_media" | "social" => CategoryMapping {
            category: "social media",
            mode: Some("reddit"),
            domain: None,
        },
        _ => CategoryMapping {
            category: "general",
            mode: None,
            domain: None,
        },
    }
}

/// One search result item in SearXNG JSON format.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearxngResult {
    pub url: String,
    pub title: String,
    pub content: String,
    pub engine: String,
    pub engines: Vec<String>,
    pub score: f64,
    pub category: String,
    #[serde(rename = "publishedDate", skip_serializing_if = "Option::is_none")]
    pub published_date: Option<String>,
}

/// Top-level SearXNG JSON response envelope.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearxngResponse {
    pub query: String,
    pub number_of_results: usize,
    pub results: Vec<SearxngResult>,
    pub answers: Vec<String>,
    pub corrections: Vec<String>,
    pub infoboxes: Vec<serde_json::Value>,
    pub suggestions: Vec<String>,
    pub unresponsive_engines: Vec<Vec<String>>,
}

/// Convert a SearchWala [`SerpSearchResponse`] into a SearXNG-compatible JSON
/// response, applying 1-based page slicing (`pageno`, `page_size`).
pub fn from_serp_response(
    resp: &SerpSearchResponse,
    category: &str,
    pageno: usize,
    page_size: usize,
) -> SearxngResponse {
    let page = pageno.max(1);
    let size = page_size.max(1);
    let offset = page.saturating_sub(1).saturating_mul(size);

    let results: Vec<SearxngResult> = resp
        .results
        .iter()
        .skip(offset)
        .take(size)
        .map(|hit| hit_to_searxng(hit, category))
        .collect();

    SearxngResponse {
        query: resp.query.clone(),
        number_of_results: results.len(),
        results,
        answers: Vec::new(),
        corrections: Vec::new(),
        infoboxes: Vec::new(),
        suggestions: Vec::new(),
        unresponsive_engines: Vec::new(),
    }
}

fn hit_to_searxng(hit: &SerpHit, category: &str) -> SearxngResult {
    let title = if hit.title.trim().is_empty() {
        hit.url.clone()
    } else {
        hit.title.trim().to_string()
    };

    let content = if !hit.snippet.trim().is_empty() {
        hit.snippet.trim().to_string()
    } else if let Some(abs) = hit
        .abstract_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        abs.to_string()
    } else {
        String::new()
    };

    let engines = if hit.engines.is_empty() {
        vec!["searchwala".to_string()]
    } else {
        hit.engines.clone()
    };

    SearxngResult {
        url: hit.url.clone(),
        title,
        content,
        engine: "searchwala".to_string(),
        engines,
        score: hit.rrf_score,
        category: category.to_string(),
        published_date: hit.published.map(|dt| dt.to_rfc3339()),
    }
}

/// Execute a stateless SearXNG-compatible consensus search via
/// [`search::search_serp_only`].
pub async fn execute_searxng_search(params: &SearxngQuery) -> SearxngResponse {
    let query = params.trimmed_query().unwrap_or("");
    let mapping = resolve_category(params.categories.as_deref());
    let pageno = params.page_number();
    let needed = pageno
        .saturating_mul(DEFAULT_PAGE_SIZE)
        .clamp(DEFAULT_PAGE_SIZE, MAX_SERP_RESULTS);

    let serp = search::search_serp_only(
        query,
        mapping.mode,
        mapping.domain,
        Some(needed),
        &DomainFilter::default(),
        None,
    )
    .await;

    from_serp_response(&serp, mapping.category, pageno, DEFAULT_PAGE_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::EngineStats;
    use chrono::TimeZone;

    fn sample_serp(count: usize) -> SerpSearchResponse {
        let results = (1..=count)
            .map(|i| SerpHit {
                rank: i,
                url: format!("https://example.com/item-{i}"),
                title: if i == 2 {
                    "   ".to_string()
                } else {
                    format!("Result {i}")
                },
                snippet: if i == 3 {
                    String::new()
                } else {
                    format!("Snippet for item {i}")
                },
                engines: if i == 4 {
                    Vec::new()
                } else {
                    vec!["brave".to_string(), "bing".to_string()]
                },
                found_by_families: 2,
                rrf_score: 0.05 / (i as f64),
                published: if i == 1 {
                    Some(chrono::Utc.with_ymd_and_hms(2026, 5, 1, 12, 0, 0).unwrap())
                } else {
                    None
                },
                abstract_text: if i == 3 {
                    Some("Abstract fallback content".to_string())
                } else {
                    None
                },
            })
            .collect();

        SerpSearchResponse {
            query: "rust lang".to_string(),
            mode: "auto".to_string(),
            tier: "auto:lookup".to_string(),
            domain: "general".to_string(),
            intent: "Factual".to_string(),
            is_time_sensitive: false,
            sub_queries: vec!["rust lang".to_string()],
            elapsed_seconds: 0.42,
            engine_stats: EngineStats::default(),
            results,
            discovered_domains: Vec::new(),
            total_discovered_domains: 0,
        }
    }

    #[test]
    fn query_format_and_pagination_parsing() {
        let html_default = SearxngQuery::default();
        assert_eq!(html_default.requested_format(), GetSearchFormat::Html);
        assert_eq!(html_default.page_number(), 1);
        assert_eq!(html_default.trimmed_query(), None);

        let json_q = SearxngQuery {
            q: Some("  rust lang  ".to_string()),
            format: Some("JSON".to_string()),
            pageno: Some("2".to_string()),
            ..Default::default()
        };
        assert_eq!(json_q.requested_format(), GetSearchFormat::Json);
        assert_eq!(json_q.trimmed_query(), Some("rust lang"));
        assert_eq!(json_q.page_number(), 2);

        let bad_page = SearxngQuery {
            pageno: Some("0".to_string()),
            format: Some("xml".to_string()),
            ..Default::default()
        };
        assert_eq!(bad_page.page_number(), 1);
        assert_eq!(
            bad_page.requested_format(),
            GetSearchFormat::Unsupported("xml".to_string())
        );

        let empty_page = SearxngQuery {
            pageno: Some("not-a-number".to_string()),
            ..Default::default()
        };
        assert_eq!(empty_page.page_number(), 1);

        // Raw query parsing handles duplicate keys, optional params, and unknown params
        let raw = SearxngQuery::from_raw_query(Some(
            "q=rust+lang&format=json&categories=news&categories=general&pageno=2&language=en&time_range=month&safesearch=1&unknown_key=ignored",
        ));
        assert_eq!(raw.trimmed_query(), Some("rust lang"));
        assert_eq!(raw.requested_format(), GetSearchFormat::Json);
        assert_eq!(raw.categories.as_deref(), Some("news,general"));
        assert_eq!(raw.page_number(), 2);
        assert_eq!(raw.language.as_deref(), Some("en"));
        assert_eq!(raw.time_range.as_deref(), Some("month"));
        assert_eq!(raw.safesearch.as_deref(), Some("1"));
    }

    #[test]
    fn category_mapping_handles_standard_and_unknown_categories() {
        assert_eq!(
            resolve_category(None),
            CategoryMapping {
                category: "general",
                mode: None,
                domain: None,
            }
        );
        assert_eq!(
            resolve_category(Some("news,general")),
            CategoryMapping {
                category: "news",
                mode: None,
                domain: Some("news"),
            }
        );
        assert_eq!(
            resolve_category(Some("science")),
            CategoryMapping {
                category: "science",
                mode: Some("academic"),
                domain: Some("science"),
            }
        );
        assert_eq!(
            resolve_category(Some("it")),
            CategoryMapping {
                category: "it",
                mode: None,
                domain: Some("tech"),
            }
        );
        assert_eq!(
            resolve_category(Some("videos")),
            CategoryMapping {
                category: "videos",
                mode: Some("youtube"),
                domain: None,
            }
        );
        assert_eq!(
            resolve_category(Some("social media")),
            CategoryMapping {
                category: "social media",
                mode: Some("reddit"),
                domain: None,
            }
        );
        assert_eq!(
            resolve_category(Some("images")),
            CategoryMapping {
                category: "general",
                mode: None,
                domain: None,
            }
        );
    }

    #[test]
    fn conversion_matches_searxng_json_schema_and_pagination() {
        let serp = sample_serp(5);
        let page1 = from_serp_response(&serp, "general", 1, 4);

        assert_eq!(page1.query, "rust lang");
        assert_eq!(page1.number_of_results, 4);
        assert_eq!(page1.results.len(), 4);

        // Item 1: full fields + publishedDate
        assert_eq!(page1.results[0].url, "https://example.com/item-1");
        assert_eq!(page1.results[0].title, "Result 1");
        assert_eq!(page1.results[0].content, "Snippet for item 1");
        assert_eq!(page1.results[0].engine, "searchwala");
        assert_eq!(page1.results[0].engines, vec!["brave", "bing"]);
        assert_eq!(page1.results[0].category, "general");
        assert!(page1.results[0].score > 0.0);
        assert_eq!(
            page1.results[0].published_date.as_deref(),
            Some("2026-05-01T12:00:00+00:00")
        );

        // Item 2: blank title falls back to URL
        assert_eq!(page1.results[1].title, "https://example.com/item-2");
        assert_eq!(page1.results[1].published_date, None);

        // Item 3: empty snippet falls back to abstract_text
        assert_eq!(page1.results[2].content, "Abstract fallback content");

        // Item 4: empty engines falls back to ["searchwala"]
        assert_eq!(page1.results[3].engines, vec!["searchwala"]);

        // Serialized JSON contains expected top-level and item keys
        let val = serde_json::to_value(&page1).expect("serialize SearxngResponse");
        assert_eq!(val["query"], "rust lang");
        assert_eq!(val["number_of_results"], 4);
        assert_eq!(val["results"][0]["engine"], "searchwala");
        assert_eq!(val["results"][0]["category"], "general");
        assert!(val["results"][0].get("publishedDate").is_some());
        assert!(val["results"][1].get("publishedDate").is_none());

        // Page 2 returns the remaining 1 result
        let page2 = from_serp_response(&serp, "general", 2, 4);
        assert_eq!(page2.number_of_results, 1);
        assert_eq!(page2.results[0].url, "https://example.com/item-5");

        // Page past end returns empty list cleanly
        let page99 = from_serp_response(&serp, "general", 99, 4);
        assert_eq!(page99.number_of_results, 0);
        assert!(page99.results.is_empty());
    }
}
