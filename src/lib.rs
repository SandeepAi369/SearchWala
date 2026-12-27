// ============================================================================
// SearchWala v8.0 — library target
//
// Exists so `src/bin/eval.rs` can drive the real pipeline. v7.0 was a bin-only
// crate, which is part of why `eval.rs` and the 50-query golden set were never
// wired up: nothing could import them.
// ============================================================================

pub mod cache;
pub mod cache_layer;
pub mod chats;
pub mod config;
pub mod copilot;
pub mod deep_reader;
pub mod emulation;
pub mod engines;
pub mod eval;
pub mod extractor;
pub mod fetcher;
pub mod highlight;
pub mod host_gate;
pub mod llm;
pub mod mcp;
pub mod models;
pub mod modes;
pub mod polish;
pub mod proxy_pool;
pub mod query_intel;
pub mod ranking;
pub mod search;
pub mod searxng_compat;
pub mod ssrf;
pub mod synthesis;
#[cfg(test)]
pub mod testalloc;
pub mod url_utils;
pub mod util;
pub mod voice;

/// Test-only counting allocator, so leak regressions can assert on live
/// allocated bytes instead of process RSS (which is polluted by the parallel
/// test harness).
#[cfg(test)]
#[global_allocator]
static TEST_ALLOC: testalloc::Counting = testalloc::Counting;
