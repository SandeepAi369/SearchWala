// ============================================================================
// SearchWala — Voice typing: the speech model file
//
// Fetched once, on request, from a pinned revision. The file gets its real
// name only after its SHA-256 matches, so a file with that name is always
// complete. An interrupted download continues where it stopped.
// ============================================================================

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use futures::StreamExt;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tokio::task::{spawn_blocking, AbortHandle};

use super::backend::BackendStatus;
use super::engine::NOT_NEMOTRON;
use super::gguf::Gguf;

pub struct ModelFile {
    pub name: String,
    pub url: String,
    pub bytes: u64,
    pub sha256: String,
}

impl ModelFile {
    /// Nemotron 3.5 ASR Streaming 0.6B by NVIDIA (OpenMDW-1.1), 5-bit GGUF.
    /// Same Hindi accuracy as the 8-bit file in our tests, 191 MB smaller.
    pub fn nemotron_q5() -> Self {
        Self {
            name: "nemotron-3.5-asr-streaming-0.6b-Q5_K_M.gguf".into(),
            url: "https://huggingface.co/handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf/resolve/53ce288f69326b415aeef030cfcb02a08a8096dd/nemotron-3.5-asr-streaming-0.6b-Q5_K_M.gguf".into(),
            bytes: 559_647_200,
            sha256: "86429e8c4f7fdcf9b3312269ad1ca6669478ba7805331c4aea7a2e33e9910d65".into(),
        }
    }

    /// The model behind a Hugging Face link the user pasted. Its size and
    /// checksum come from Hugging Face, and the beginning is read first, so
    /// an unsuitable file is refused before hundreds of megabytes arrive.
    pub async fn from_link(link: &str) -> Result<Self, String> {
        let (url, name) = file_link(link)?;
        let failed = |e: wreq::Error| format!("Hugging Face could not be reached: {e}");
        let client = |redirects| {
            let b = wreq::Client::builder()
                .connect_timeout(Duration::from_secs(15))
                .timeout(Duration::from_secs(60))
                .redirect(redirects)
                .https_only(true);
            #[cfg(not(test))]
            let b = b.dns_resolver(Arc::new(crate::ssrf::PublicOnlyResolver));
            b.build().map_err(failed)
        };
        // The answer describing the file is itself a redirect to storage.
        let head = client(wreq::redirect::Policy::none())?
            .head(&url)
            .send()
            .await
            .map_err(failed)?;
        let header = |name: &str| Some(head.headers().get(name)?.to_str().ok()?.trim_matches('"'));
        let bytes = header("x-linked-size").and_then(|v| v.parse::<u64>().ok());
        let sha256 = header("x-linked-etag").filter(|v| v.len() == 64);
        let (Some(bytes), Some(sha256)) = (bytes, sha256) else {
            return Err(match head.status().as_u16() {
                401 | 403 => "this file is private or needs a Hugging Face login".into(),
                404 => "there is no such file on Hugging Face".into(),
                _ => "this link does not lead to a model file".into(),
            });
        };
        if bytes > MAX_CUSTOM {
            return Err("the file is larger than 3 GB".into());
        }
        let start = client(crate::ssrf::scrape_redirect_policy(5))?
            .get(&url)
            .header("Range", format!("bytes=0-{}", HEADER.min(bytes) - 1))
            .send()
            .await
            .map_err(failed)?;
        if start.status().as_u16() != 206 {
            return Err(format!("the download server answered {}", start.status()));
        }
        let mut head_bytes = Vec::new();
        let mut stream = start.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(failed)?;
            if head_bytes.len() as u64 + chunk.len() as u64 > HEADER {
                return Err("the download server sent more than requested".into());
            }
            head_bytes.extend_from_slice(&chunk);
        }
        let model = Gguf::open(std::io::Cursor::new(head_bytes));
        if !model.is_ok_and(|g| g.is_speech_model()) {
            return Err(NOT_NEMOTRON.into());
        }
        Ok(Self {
            name,
            url,
            bytes,
            sha256: sha256.to_string(),
        })
    }
}

/// Largest model file a user may add.
const MAX_CUSTOM: u64 = 3_000_000_000;
/// Enough to hold the settings and names at the start of a model file.
const HEADER: u64 = 8_000_000;

/// The download address and file name of a Hugging Face link, which people
/// copy either from the file's page (`blob`) or its button (`resolve`).
fn file_link(link: &str) -> Result<(String, String), String> {
    let hint = "paste the link of a .gguf file on huggingface.co";
    let url = url::Url::parse(link.trim()).map_err(|_| hint.to_string())?;
    let parts: Vec<&str> = url.path_segments().into_iter().flatten().collect();
    let [owner, repo, "blob" | "resolve", revision, path @ ..] = &parts[..] else {
        return Err(hint.into());
    };
    let name = path.last().copied().unwrap_or_default();
    if url.scheme() != "https" || url.host_str() != Some("huggingface.co") || !is_model_name(name) {
        return Err(hint.into());
    }
    let path = path.join("/");
    let url = format!("https://huggingface.co/{owner}/{repo}/resolve/{revision}/{path}");
    Ok((url, name.to_string()))
}

/// A plain .gguf file name: no folders, nothing hidden.
fn is_model_name(name: &str) -> bool {
    name.len() > 5
        && name.len() < 200
        && name.ends_with(".gguf")
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._-+ ()".contains(c))
}

/// A model file the user added, by link or by copying it into the folder.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CustomFile {
    pub name: String,
    pub bytes: u64,
}

/// Tries in a row that bring no new data before giving up.
const MAX_IDLE_TRIES: u32 = 4;
/// A connection that sends nothing for this long is dropped and retried.
const STALL: Duration = Duration::from_secs(30);

#[derive(Default)]
enum Job {
    #[default]
    Idle,
    Running(AbortHandle),
    Failed(String),
}

pub struct ModelStore {
    file: ModelFile,
    dir: PathBuf,
    job: Mutex<Job>,
    done: AtomicU64,
}

enum Failure {
    /// Worth another try from where it stopped.
    Connection(String),
    Fatal(String),
}

fn disk(e: std::io::Error) -> Failure {
    Failure::Fatal(format!("could not write the model file: {e}"))
}

impl ModelStore {
    pub fn new(file: ModelFile, dir: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            file,
            dir,
            job: Mutex::default(),
            done: AtomicU64::new(0),
        })
    }

    pub fn path(&self) -> PathBuf {
        self.dir.join(&self.file.name)
    }

    /// The other models in the folder, by name.
    pub fn custom_files(&self) -> Vec<CustomFile> {
        let mut files: Vec<CustomFile> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                // Follows links, which spare a second copy of a large file.
                let meta = std::fs::metadata(e.path()).ok()?;
                (meta.is_file() && name != self.file.name && is_model_name(&name)).then_some(
                    CustomFile {
                        name,
                        bytes: meta.len(),
                    },
                )
            })
            .collect();
        files.sort_by(|a, b| a.name.cmp(&b.name));
        files
    }

    /// Path of an added model. Only names from `custom_files` count, so a
    /// request cannot reach outside the folder.
    pub fn custom_path(&self, name: &str) -> Option<PathBuf> {
        let known = self.custom_files().iter().any(|f| f.name == name);
        known.then(|| self.dir.join(name))
    }

    pub fn name(&self) -> &str {
        &self.file.name
    }

    fn part(&self) -> PathBuf {
        self.dir.join(format!("{}.part", self.file.name))
    }

    pub fn is_ready(&self) -> bool {
        std::fs::metadata(self.path()).is_ok_and(|m| m.is_file() && m.len() == self.file.bytes)
    }

    fn job(&self) -> MutexGuard<'_, Job> {
        self.job.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn status(&self) -> BackendStatus {
        if self.is_ready() {
            return BackendStatus::Ready;
        }
        let bytes = self.file.bytes;
        match &*self.job() {
            Job::Running(_) => BackendStatus::Downloading {
                done: self.done.load(Ordering::Relaxed),
                bytes,
            },
            Job::Idle => BackendStatus::NeedsDownload { bytes, error: None },
            Job::Failed(e) => BackendStatus::NeedsDownload {
                bytes,
                error: Some(e.clone()),
            },
        }
    }

    /// Start or continue the download. Does nothing if it is running or done.
    pub fn download(self: &Arc<Self>) {
        let mut job = self.job();
        if matches!(*job, Job::Running(_)) || self.is_ready() {
            return;
        }
        self.done.store(0, Ordering::Relaxed);
        let store = self.clone();
        // The task needs `job` to report, so it cannot finish before the
        // handle is stored below.
        let task = tokio::spawn(async move {
            let result = store.fetch_with_retries().await;
            *store.job() = match result {
                Ok(()) => {
                    tracing::info!("voice: speech model downloaded and verified");
                    Job::Idle
                }
                Err(e) => {
                    tracing::warn!("voice: model download failed: {e}");
                    Job::Failed(e)
                }
            };
        });
        *job = Job::Running(task.abort_handle());
    }

    /// Stop the download; what has arrived is kept for the next try.
    pub fn cancel(&self) {
        let mut job = self.job();
        if let Job::Running(task) = &*job {
            task.abort();
        }
        *job = Job::Idle;
    }

    /// Delete the model and any partial download.
    pub fn remove(&self) -> std::io::Result<()> {
        self.cancel();
        for p in [self.path(), self.part()] {
            match std::fs::remove_file(p) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
        Ok(())
    }

    async fn fetch_with_retries(&self) -> Result<(), String> {
        let mut idle_tries = 0;
        loop {
            let before = self.done.load(Ordering::Relaxed);
            match self.fetch().await {
                Ok(()) => return Ok(()),
                Err(Failure::Fatal(e)) => return Err(e),
                Err(Failure::Connection(e)) => {
                    let moved = self.done.load(Ordering::Relaxed) > before;
                    idle_tries = if moved { 1 } else { idle_tries + 1 };
                    if idle_tries >= MAX_IDLE_TRIES {
                        return Err(e);
                    }
                    tracing::info!("voice: download interrupted, continuing: {e}");
                    tokio::time::sleep(Duration::from_secs(1 << idle_tries)).await;
                }
            }
        }
    }

    async fn fetch(&self) -> Result<(), Failure> {
        std::fs::create_dir_all(&self.dir).map_err(disk)?;
        let part = std::fs::OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(self.part())
            .map_err(disk)?;
        // Two servers writing one file would only find out at the checksum.
        part.try_lock().map_err(|_| {
            Failure::Fatal("another SearchWala is already downloading the model".into())
        })?;

        let (mut part, mut hash, mut have) = {
            let limit = self.file.bytes;
            let resumed = spawn_blocking(move || {
                let (mut hash, mut have) = (Sha256::new(), 0);
                let mut buf = vec![0; 1 << 20];
                loop {
                    let n = (&part).read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    hash.update(&buf[..n]);
                    have += n as u64;
                }
                if have > limit {
                    part.set_len(0)?;
                    (hash, have) = (Sha256::new(), 0);
                }
                Ok((part, hash, have))
            });
            let (f, h, n) = resumed
                .await
                .map_err(|e| Failure::Fatal(e.to_string()))?
                .map_err(disk)?;
            (tokio::fs::File::from_std(f), h, n)
        };
        self.done.store(have, Ordering::Relaxed);

        if have < self.file.bytes {
            let failed = |e: wreq::Error| Failure::Connection(format!("download failed: {e}"));
            let mut request = client()?.get(&self.file.url);
            if have > 0 {
                request = request.header("Range", format!("bytes={have}-"));
            }
            let response = request.send().await.map_err(failed)?;
            match response.status().as_u16() {
                206 => {}
                200 if have == 0 => {}
                200 => {
                    // The server ignored the range and sent everything.
                    part.set_len(0).await.map_err(disk)?;
                    (hash, have) = (Sha256::new(), 0);
                }
                code @ (408 | 429 | 500..=599) => {
                    return Err(Failure::Connection(format!(
                        "the download server answered {code}"
                    )))
                }
                code => {
                    return Err(Failure::Fatal(format!(
                        "the download server answered {code}"
                    )))
                }
            }
            let mut body = response.bytes_stream();
            while let Some(chunk) = body.next().await {
                let chunk = chunk.map_err(failed)?;
                have += chunk.len() as u64;
                if have > self.file.bytes {
                    break;
                }
                part.write_all(&chunk).await.map_err(disk)?;
                hash.update(&chunk);
                self.done.store(have, Ordering::Relaxed);
            }
            part.flush().await.map_err(disk)?;
            if have < self.file.bytes {
                return Err(Failure::Connection("the connection was cut".into()));
            }
        }

        let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if have != self.file.bytes || got != self.file.sha256 {
            drop(part);
            std::fs::remove_file(self.part()).map_err(disk)?;
            return Err(Failure::Fatal(
                "the downloaded file did not match its checksum and was deleted".into(),
            ));
        }
        part.sync_all().await.map_err(disk)?;
        drop(part);
        std::fs::rename(self.part(), self.path()).map_err(disk)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

fn client() -> Result<wreq::Client, Failure> {
    let b = wreq::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(STALL)
        // The host redirects to its storage servers; the checksum decides
        // whether what comes back is accepted.
        .redirect(if cfg!(test) {
            wreq::redirect::Policy::limited(5)
        } else {
            crate::ssrf::scrape_redirect_policy(5)
        })
        .https_only(!cfg!(test));
    #[cfg(not(test))]
    let b = b.dns_resolver(Arc::new(crate::ssrf::PublicOnlyResolver));
    b.build().map_err(|e| Failure::Fatal(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderMap, StatusCode};
    use std::sync::atomic::AtomicUsize;

    fn body() -> Vec<u8> {
        (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect()
    }

    /// Serves `body()`; the first `cuts` answers stop after 100 kB.
    async fn server(cuts: usize, ranges: bool) -> (String, Arc<AtomicUsize>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let seen = hits.clone();
        let app = axum::Router::new().route(
            "/m",
            axum::routing::get(move |h: HeaderMap| {
                let n = seen.fetch_add(1, Ordering::SeqCst);
                async move {
                    let all = body();
                    let from = h
                        .get("range")
                        .filter(|_| ranges)
                        .and_then(|v| v.to_str().ok()?.strip_prefix("bytes=")?.strip_suffix('-'))
                        .and_then(|v| v.parse::<usize>().ok());
                    let code = from.map_or(StatusCode::OK, |_| StatusCode::PARTIAL_CONTENT);
                    let from = from.unwrap_or(0);
                    let to = if n < cuts { from + 100_000 } else { all.len() };
                    (code, all[from..to.min(all.len())].to_vec())
                }
            }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/m", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await });
        (url, hits)
    }

    fn store(name: &str, url: String, sha256: Option<&str>) -> Arc<ModelStore> {
        let dir = std::env::temp_dir().join(format!("sw-voice-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let hash: String = Sha256::digest(body())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let file = ModelFile {
            name: "m.gguf".into(),
            url,
            bytes: body().len() as u64,
            sha256: sha256.map_or(hash, str::to_string),
        };
        ModelStore::new(file, dir)
    }

    async fn settle(s: &Arc<ModelStore>) -> BackendStatus {
        s.download();
        for _ in 0..400 {
            match s.status() {
                BackendStatus::Downloading { .. } => {}
                done => return done,
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("the download never finished");
    }

    #[tokio::test]
    async fn an_interrupted_download_continues_and_is_verified() {
        for (name, ranges) in [("ranges", true), ("noranges", false)] {
            let (url, hits) = server(1, ranges).await;
            let s = store(name, url, None);
            assert_eq!(settle(&s).await, BackendStatus::Ready);
            assert_eq!(std::fs::read(s.path()).unwrap(), body());
            assert_eq!(hits.load(Ordering::SeqCst), 2);
            assert!(!s.part().exists());
            s.remove().unwrap();
            assert!(!s.is_ready());
            std::fs::remove_dir_all(s.dir()).unwrap();
        }
    }

    #[tokio::test]
    async fn a_wrong_checksum_leaves_nothing_behind() {
        let (url, _) = server(0, true).await;
        let s = store("checksum", url, Some("00"));
        let BackendStatus::NeedsDownload { error: Some(e), .. } = settle(&s).await else {
            panic!("a bad file must not be accepted");
        };
        assert!(e.contains("checksum"), "{e}");
        assert!(!s.path().exists() && !s.part().exists());
        std::fs::remove_dir_all(s.dir()).unwrap();
    }

    #[tokio::test]
    async fn a_missing_file_fails_at_once() {
        let (url, _) = server(0, true).await;
        let s = store("missing", format!("{url}/nope"), None);
        let BackendStatus::NeedsDownload { error: Some(e), .. } = settle(&s).await else {
            panic!("expected an error");
        };
        assert!(e.contains("404"), "{e}");
        std::fs::remove_dir_all(s.dir()).unwrap();
    }

    #[test]
    fn the_pinned_file_names_an_exact_revision() {
        let f = ModelFile::nemotron_q5();
        assert_eq!(f.sha256.len(), 64);
        let revision = f.url.split('/').nth(6).unwrap();
        assert!(revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(f.url.ends_with(&f.name));
    }

    #[test]
    fn only_model_files_on_hugging_face_are_accepted() {
        let want = "https://huggingface.co/a/b/resolve/main/sub/m.q8_0.gguf";
        for link in [
            want,
            " https://huggingface.co/a/b/blob/main/sub/m.q8_0.gguf?download=true ",
        ] {
            let (url, name) = file_link(link).unwrap();
            assert_eq!((url.as_str(), name.as_str()), (want, "m.q8_0.gguf"));
        }
        for link in [
            "",
            "huggingface.co/a/b/blob/main/m.gguf",
            "http://huggingface.co/a/b/blob/main/m.gguf",
            "https://huggingface.co.evil.example/a/b/blob/main/m.gguf",
            "https://evil.example/a/b/blob/main/m.gguf",
            "https://huggingface.co/a/b",
            "https://huggingface.co/a/b/blob/main/model.safetensors",
            "https://huggingface.co/a/b/blob/main/..%2Fm.gguf",
        ] {
            assert!(file_link(link).is_err(), "{link}");
        }
    }

    #[test]
    fn added_files_are_found_in_the_folder_and_nowhere_else() {
        let s = store("folder", String::new(), None);
        assert!(s.custom_files().is_empty());
        std::fs::create_dir_all(s.dir()).unwrap();
        for name in [
            "b.gguf",
            "a.gguf",
            "m.gguf",
            "notes.txt",
            "c.gguf.part",
            ".x.gguf",
        ] {
            std::fs::write(s.dir().join(name), "12").unwrap();
        }
        let names: Vec<String> = s.custom_files().into_iter().map(|f| f.name).collect();
        assert_eq!(names, ["a.gguf", "b.gguf"]);
        assert_eq!(s.custom_path("a.gguf"), Some(s.dir().join("a.gguf")));
        for name in ["../a.gguf", "/etc/passwd", "notes.txt", "missing.gguf"] {
            assert_eq!(s.custom_path(name), None, "{name}");
        }
        std::fs::remove_dir_all(s.dir()).unwrap();
    }
}
