use crate::codec::{EncodeOptions, EncodeStats, decode_from_video, encode_to_mp4, hex_encode, sha256_bytes};
use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use lru::LruCache;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::process::Command;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub path: String,
    pub size: u64,
    pub mode: u32,
    pub mtime_secs: u64,
    pub sha256: String,
    pub frames: usize,
    pub mp4_size: u64,
    pub video_file: String,
    #[serde(default)]
    pub youtube_video_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ManifestData {
    pub version: u32,
    pub directories: Vec<String>,
    pub files: BTreeMap<String, ManifestEntry>,
}

#[derive(Debug, Clone)]
pub struct StoredVideo {
    pub video_file: String,
    pub youtube_video_id: Option<String>,
    pub mp4_size: u64,
    pub stats: EncodeStats,
}

#[async_trait]
pub trait StorageBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    /// Encode `data` into a YouTube-proof MP4 and store it in the backend.
    async fn put_file(&self, rel_path: &str, data: &[u8]) -> Result<StoredVideo>;

    /// Ensure the encoded MP4 exists locally and return its path (for decoding or `.videos/` streaming).
    async fn ensure_local_mp4(&self, entry: &ManifestEntry) -> Result<PathBuf>;

    /// Decode file bytes directly from the stored video (bypassing decoded-bytes cache).
    async fn get_file_uncached(&self, entry: &ManifestEntry) -> Result<Vec<u8>> {
        let mp4_path = self.ensure_local_mp4(entry).await?;
        let decoded = tokio::task::spawn_blocking(move || decode_from_video(&mp4_path))
            .await
            .context("decode task panicked")??;
        debug!(
            "decoded {} from video: {} frames ({} valid, {} corrupted, inner_rs_fixed={}, outer_rs_recovered={})",
            entry.path,
            decoded.stats.frames_read,
            decoded.stats.valid_frames,
            decoded.stats.corrupted_frames,
            decoded.stats.inner_rs_corrected_bytes,
            decoded.stats.outer_rs_recovered_frames,
        );
        Ok(decoded.data)
    }

    /// Delete the stored video associated with `entry`.
    async fn delete_file(&self, entry: &ManifestEntry) -> Result<()>;
}

/// Default local YouTube-compression simulator backend:
/// Every file is encoded into a real lossy H.264/YUV420p MP4 stored under `<data_dir>/videos/`.
pub struct LocalSimulatorBackend {
    videos_dir: PathBuf,
    encode_opts: EncodeOptions,
    seq: AtomicU64,
}

impl LocalSimulatorBackend {
    pub fn new(data_dir: &Path, encode_opts: EncodeOptions) -> Result<Self> {
        let videos_dir = data_dir.join("videos");
        std::fs::create_dir_all(&videos_dir)
            .with_context(|| format!("failed to create videos dir {}", videos_dir.display()))?;
        Ok(Self {
            videos_dir,
            encode_opts,
            seq: AtomicU64::new(1),
        })
    }

    fn next_video_filename(&self, rel_path: &str, sha256: &[u8; 32]) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let slug: String = rel_path
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' })
            .take(40)
            .collect();
        let sha_short = hex_encode(&sha256[..6]);
        format!("{slug}_{sha_short}_{ts}_{n}.mp4")
    }
}

#[async_trait]
impl StorageBackend for LocalSimulatorBackend {
    fn backend_name(&self) -> &'static str {
        "local-youtube-sim"
    }

    async fn put_file(&self, rel_path: &str, data: &[u8]) -> Result<StoredVideo> {
        let sha = sha256_bytes(data);
        let video_file = self.next_video_filename(rel_path, &sha);
        let tmp_path = self.videos_dir.join(format!(".{video_file}.tmp.mp4"));
        let final_path = self.videos_dir.join(&video_file);

        let filename = rel_path.to_string();
        let bytes = data.to_vec();
        let opts = self.encode_opts.clone();
        let tmp_for_encode = tmp_path.clone();

        let stats = tokio::task::spawn_blocking(move || {
            encode_to_mp4(&filename, &bytes, &tmp_for_encode, &opts)
        })
        .await
        .context("encode task panicked")??;

        tokio::fs::rename(&tmp_path, &final_path)
            .await
            .with_context(|| format!("failed to commit {}", final_path.display()))?;

        info!(
            "encoded {rel_path} ({} B -> {} frames, {} B H.264 CRF-{} mp4, sha256={})",
            stats.input_bytes,
            stats.total_frames,
            stats.mp4_bytes,
            self.encode_opts.crf,
            &hex_encode(&stats.sha256)[..12]
        );

        Ok(StoredVideo {
            video_file,
            youtube_video_id: None,
            mp4_size: stats.mp4_bytes,
            stats,
        })
    }

    async fn ensure_local_mp4(&self, entry: &ManifestEntry) -> Result<PathBuf> {
        let p = self.videos_dir.join(&entry.video_file);
        if !p.exists() {
            bail!("local video file missing: {}", p.display());
        }
        Ok(p)
    }

    async fn delete_file(&self, entry: &ManifestEntry) -> Result<()> {
        let p = self.videos_dir.join(&entry.video_file);
        if p.exists() {
            let _ = tokio::fs::remove_file(&p).await;
        }
        Ok(())
    }
}

/// OAuth2 credentials file schema for the real YouTube Data API v3 backend.
#[derive(Debug, Clone, Deserialize)]
pub struct YouTubeOAuthCredentials {
    pub client_id: String,
    pub client_secret: String,
    pub refresh_token: String,
}

#[derive(Debug, Deserialize)]
struct OAuthTokenResponse {
    access_token: String,
    #[serde(default = "default_expires_in")]
    expires_in: u64,
}

fn default_expires_in() -> u64 {
    3500
}

#[derive(Debug, Deserialize)]
struct YouTubeUploadResponse {
    id: String,
}

struct CachedToken {
    access_token: String,
    expires_at_secs: u64,
}

/// Real YouTube Data API v3 backend:
/// - Resumable unlisted video upload (`videos.insert`, `uploadType=resumable`)
/// - Download via `yt-dlp` (with local staging cache under `<data_dir>/videos/`)
/// - Video deletion via `videos.delete`
pub struct YouTubeBackend {
    client: Client,
    videos_dir: PathBuf,
    encode_opts: EncodeOptions,
    static_token: Option<String>,
    oauth_creds: Option<YouTubeOAuthCredentials>,
    token_cache: tokio::sync::Mutex<Option<CachedToken>>,
    seq: AtomicU64,
}

/// Sanitize and cap a file path into a valid YouTube video title (<= 100 UTF-8 bytes/chars, no `<` or `>`).
fn sanitize_youtube_title(rel_path: &str) -> String {
    let cleaned: String = rel_path
        .chars()
        .map(|c| {
            if c == '<' || c == '>' || c.is_control() {
                ' '
            } else {
                c
            }
        })
        .collect();
    let trimmed = cleaned.trim();
    let name = if trimmed.is_empty() { "file" } else { trimmed };
    let full = format!("yt-drive: {name}");
    if full.len() <= 100 && full.chars().count() <= 100 {
        return full;
    }
    // Truncate cleanly on a UTF-8 char boundary with room for "...".
    let mut out = String::new();
    for ch in full.chars() {
        if out.len() + ch.len_utf8() > 97 || out.chars().count() + 1 > 97 {
            break;
        }
        out.push(ch);
    }
    out = out.trim_end().to_string();
    out.push_str("...");
    out
}

/// Sanitize description text for YouTube metadata (no `<` or `>`, bounded length).
fn sanitize_youtube_description(rel_path: &str) -> String {
    let cleaned: String = rel_path
        .chars()
        .filter(|&c| c != '<' && c != '>' && !c.is_control())
        .take(500)
        .collect();
    format!("Encoded binary storage block managed by yt-drive\nfile: {cleaned}")
}

impl YouTubeBackend {
    pub fn new(
        data_dir: &Path,
        encode_opts: EncodeOptions,
        access_token: Option<String>,
        credentials_path: Option<&Path>,
    ) -> Result<Self> {
        let videos_dir = data_dir.join("videos");
        std::fs::create_dir_all(&videos_dir)?;

        let oauth_creds = match credentials_path {
            Some(path) => {
                let raw = std::fs::read_to_string(path).with_context(|| {
                    format!("failed to read YouTube OAuth credentials {}", path.display())
                })?;
                Some(
                    serde_json::from_str::<YouTubeOAuthCredentials>(&raw)
                        .context("invalid YouTube OAuth credentials JSON (expected client_id, client_secret, refresh_token)")?,
                )
            }
            None => None,
        };

        if access_token.is_none() && oauth_creds.is_none() {
            bail!(
                "YouTube backend requires --youtube-token (or YOUTUBE_ACCESS_TOKEN) or --youtube-credentials <oauth.json>"
            );
        }

        let client = Client::builder()
            .user_agent("yt-drive/0.1")
            .build()
            .context("failed to build HTTP client")?;

        Ok(Self {
            client,
            videos_dir,
            encode_opts,
            static_token: access_token,
            oauth_creds,
            token_cache: tokio::sync::Mutex::new(None),
            seq: AtomicU64::new(1),
        })
    }

    async fn bearer_token(&self) -> Result<String> {
        if let Some(tok) = &self.static_token {
            return Ok(tok.clone());
        }
        let creds = self
            .oauth_creds
            .as_ref()
            .ok_or_else(|| anyhow!("no YouTube OAuth credentials configured"))?;

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let mut guard = self.token_cache.lock().await;
        if let Some(cached) = guard.as_ref()
            && cached.expires_at_secs > now + 60
        {
            return Ok(cached.access_token.clone());
        }

        let resp = self
            .client
            .post("https://oauth2.googleapis.com/token")
            .form(&[
                ("client_id", creds.client_id.as_str()),
                ("client_secret", creds.client_secret.as_str()),
                ("refresh_token", creds.refresh_token.as_str()),
                ("grant_type", "refresh_token"),
            ])
            .send()
            .await
            .context("YouTube OAuth token refresh request failed")?;

        if !resp.status().is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("YouTube OAuth refresh failed: {body}");
        }
        let parsed: OAuthTokenResponse = resp.json().await?;
        let token = parsed.access_token.clone();
        *guard = Some(CachedToken {
            access_token: parsed.access_token,
            expires_at_secs: now + parsed.expires_in,
        });
        Ok(token)
    }

    async fn upload_resumable_unlisted(
        &self,
        rel_path: &str,
        mp4_path: &Path,
    ) -> Result<String> {
        let token = self.bearer_token().await?;
        let mp4_bytes = tokio::fs::read(mp4_path).await?;
        let title = sanitize_youtube_title(rel_path);
        let description = sanitize_youtube_description(rel_path);
        let metadata = serde_json::json!({
            "snippet": {
                "title": title,
                "description": description,
                "categoryId": "28"
            },
            "status": {
                "privacyStatus": "unlisted",
                "selfDeclaredMadeForKids": false
            }
        });

        // Step 1: Initiate resumable upload session
        let init_resp = self
            .client
            .post("https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status")
            .bearer_auth(&token)
            .header("X-Upload-Content-Length", mp4_bytes.len().to_string())
            .header("X-Upload-Content-Type", "video/mp4")
            .json(&metadata)
            .send()
            .await
            .context("YouTube resumable upload init failed")?;

        if !init_resp.status().is_success() {
            let status = init_resp.status();
            let body = init_resp.text().await.unwrap_or_default();
            bail!("YouTube upload init failed ({status}): {body}");
        }

        let upload_uri = init_resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| anyhow!("YouTube upload init missing Location header"))?
            .to_string();

        // Step 2: PUT the MP4 bytes to the upload session URI
        let put_resp = self
            .client
            .put(&upload_uri)
            .bearer_auth(&token)
            .header("Content-Type", "video/mp4")
            .body(mp4_bytes)
            .send()
            .await
            .context("YouTube video upload PUT failed")?;

        if !put_resp.status().is_success() {
            let status = put_resp.status();
            let body = put_resp.text().await.unwrap_or_default();
            bail!("YouTube video upload failed ({status}): {body}");
        }

        let uploaded: YouTubeUploadResponse = put_resp.json().await?;
        Ok(uploaded.id)
    }

    async fn download_via_ytdlp(&self, video_id: &str, dest_mp4: &Path) -> Result<()> {
        let url = format!("https://www.youtube.com/watch?v={video_id}");
        let tmp_out = dest_mp4.with_extension("dl.mp4");
        let output = Command::new("yt-dlp")
            .args([
                "-f",
                "bestvideo[height>=1440]/bestvideo[height>=1080]/bestvideo[height>=720]/bestvideo/best",
                "--no-part",
                "--quiet",
                "-o",
            ])
            .arg(&tmp_out)
            .arg(&url)
            .output()
            .await
            .context("failed to execute yt-dlp (install via `brew install yt-dlp`)")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("yt-dlp failed for {video_id}: {}", stderr.trim());
        }
        tokio::fs::rename(&tmp_out, dest_mp4).await?;
        Ok(())
    }
}

#[async_trait]
impl StorageBackend for YouTubeBackend {
    fn backend_name(&self) -> &'static str {
        "youtube-api-v3"
    }

    async fn put_file(&self, rel_path: &str, data: &[u8]) -> Result<StoredVideo> {
        let sha = sha256_bytes(data);
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let video_file = format!("yt_{}_{n}.mp4", hex_encode(&sha[..8]));
        let local_mp4 = self.videos_dir.join(&video_file);

        let filename = rel_path.to_string();
        let bytes = data.to_vec();
        let opts = self.encode_opts.clone();
        let mp4_for_encode = local_mp4.clone();

        let t_enc = std::time::Instant::now();
        let stats = tokio::task::spawn_blocking(move || {
            encode_to_mp4(&filename, &bytes, &mp4_for_encode, &opts)
        })
        .await
        .context("encode task panicked")??;
        let enc_secs = t_enc.elapsed().as_secs_f64();

        let t_up = std::time::Instant::now();
        let video_id = self.upload_resumable_unlisted(rel_path, &local_mp4).await?;
        let up_secs = t_up.elapsed().as_secs_f64();
        let dur_secs = stats.total_frames as f64 / self.encode_opts.fps.max(1) as f64;
        info!(
            "uploaded {rel_path} -> https://youtu.be/{video_id} ({} B -> {} frames / {:.1}s video, {:.2} MB MP4, encode={:.2}s, upload={:.2}s)",
            stats.input_bytes,
            stats.total_frames,
            dur_secs,
            stats.mp4_bytes as f64 / 1_000_000.0,
            enc_secs,
            up_secs
        );

        Ok(StoredVideo {
            video_file,
            youtube_video_id: Some(video_id),
            mp4_size: stats.mp4_bytes,
            stats,
        })
    }

    async fn ensure_local_mp4(&self, entry: &ManifestEntry) -> Result<PathBuf> {
        let local_mp4 = self.videos_dir.join(&entry.video_file);
        if local_mp4.exists() {
            return Ok(local_mp4);
        }
        let Some(video_id) = &entry.youtube_video_id else {
            bail!("entry {} has neither local video nor youtube_video_id", entry.path);
        };
        self.download_via_ytdlp(video_id, &local_mp4).await?;
        Ok(local_mp4)
    }

    async fn delete_file(&self, entry: &ManifestEntry) -> Result<()> {
        let local_mp4 = self.videos_dir.join(&entry.video_file);
        if local_mp4.exists() {
            let _ = tokio::fs::remove_file(&local_mp4).await;
        }
        if let Some(video_id) = &entry.youtube_video_id {
            if let Ok(token) = self.bearer_token().await {
                let url = format!(
                    "https://www.googleapis.com/youtube/v3/videos?id={video_id}"
                );
                match self.client.delete(&url).bearer_auth(&token).send().await {
                    Ok(resp) if resp.status().is_success() => {
                        info!("deleted YouTube video {video_id}");
                    }
                    Ok(resp) => {
                        warn!("failed to delete YouTube video {video_id}: {}", resp.status());
                    }
                    Err(e) => {
                        warn!("error deleting YouTube video {video_id}: {e}");
                    }
                }
            }
        }
        Ok(())
    }
}

/// Byte-budgeted in-memory LRU cache for decoded file payloads (disabled when `max_bytes == 0`).
pub struct ByteLruCache {
    max_bytes: usize,
    inner: Mutex<LruState>,
}

struct LruState {
    map: LruCache<String, Arc<Vec<u8>>>,
    used_bytes: usize,
}

impl ByteLruCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            inner: Mutex::new(LruState {
                map: LruCache::new(NonZeroUsize::new(4096).unwrap()),
                used_bytes: 0,
            }),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    pub fn get(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        if self.max_bytes == 0 {
            return None;
        }
        let mut guard = self.inner.lock().unwrap();
        guard.map.get(key).cloned()
    }

    pub fn put(&self, key: String, val: Arc<Vec<u8>>) {
        if self.max_bytes == 0 || val.len() > self.max_bytes {
            return;
        }
        let mut guard = self.inner.lock().unwrap();
        if let Some(prev) = guard.map.pop(&key) {
            guard.used_bytes = guard.used_bytes.saturating_sub(prev.len());
        }
        while guard.used_bytes + val.len() > self.max_bytes {
            let Some((_, evicted)) = guard.map.pop_lru() else {
                break;
            };
            guard.used_bytes = guard.used_bytes.saturating_sub(evicted.len());
        }
        guard.used_bytes += val.len();
        guard.map.put(key, val);
    }

    pub fn remove(&self, key: &str) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(prev) = guard.map.pop(key) {
            guard.used_bytes = guard.used_bytes.saturating_sub(prev.len());
        }
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap();
        guard.map.clear();
        guard.used_bytes = 0;
    }
}

/// High-level storage engine coordinating the manifest JSON, storage backend, and decoded-file LRU cache.
pub struct DriveStore {
    manifest_path: PathBuf,
    manifest: RwLock<ManifestData>,
    backend: Arc<dyn StorageBackend>,
    cache: ByteLruCache,
}

impl DriveStore {
    pub fn open(
        data_dir: &Path,
        backend: Arc<dyn StorageBackend>,
        cache_bytes: usize,
    ) -> Result<Self> {
        std::fs::create_dir_all(data_dir)
            .with_context(|| format!("failed to create data dir {}", data_dir.display()))?;
        let manifest_path = data_dir.join("manifest.json");
        let manifest = if manifest_path.exists() {
            let raw = std::fs::read_to_string(&manifest_path)
                .with_context(|| format!("failed to read {}", manifest_path.display()))?;
            serde_json::from_str::<ManifestData>(&raw).unwrap_or_else(|e| {
                warn!("corrupt manifest.json ({e}), starting fresh");
                ManifestData {
                    version: 1,
                    ..Default::default()
                }
            })
        } else {
            ManifestData {
                version: 1,
                ..Default::default()
            }
        };

        Ok(Self {
            manifest_path,
            manifest: RwLock::new(manifest),
            backend,
            cache: ByteLruCache::new(cache_bytes),
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.backend_name()
    }

    pub fn cache_enabled(&self) -> bool {
        self.cache.is_enabled()
    }

    pub fn clear_cache(&self) {
        self.cache.clear();
    }

    pub async fn snapshot_manifest(&self) -> ManifestData {
        self.manifest.read().await.clone()
    }

    async fn save_manifest_locked(&self, data: &ManifestData) -> Result<()> {
        let tmp = self.manifest_path.with_extension("json.tmp");
        let json = serde_json::to_vec_pretty(data)?;
        tokio::fs::write(&tmp, &json).await?;
        tokio::fs::rename(&tmp, &self.manifest_path).await?;
        Ok(())
    }

    pub async fn record_directory(&self, rel_path: &str) -> Result<()> {
        let mut guard = self.manifest.write().await;
        if !guard.directories.iter().any(|d| d == rel_path) {
            guard.directories.push(rel_path.to_string());
            guard.directories.sort();
            self.save_manifest_locked(&guard).await?;
        }
        Ok(())
    }

    pub async fn remove_directory(&self, rel_path: &str) -> Result<()> {
        let mut guard = self.manifest.write().await;
        let orig_len = guard.directories.len();
        guard.directories.retain(|d| d != rel_path);
        if guard.directories.len() != orig_len {
            self.save_manifest_locked(&guard).await?;
        }
        Ok(())
    }

    /// Encode & persist a file through the backend, update manifest, and populate LRU cache (if enabled).
    /// Skips re-encoding and re-uploading when an identical SHA-256 is already stored at `rel_path`.
    pub async fn put_file(&self, rel_path: &str, data: &[u8], mode: u32) -> Result<ManifestEntry> {
        let sha_hex = hex_encode(&sha256_bytes(data));
        {
            let guard = self.manifest.read().await;
            if let Some(existing) = guard.files.get(rel_path)
                && existing.sha256 == sha_hex
                && existing.size == data.len() as u64
            {
                debug!("put_file({rel_path}): content unchanged (sha256={}), skipping re-upload", &sha_hex[..12]);
                return Ok(existing.clone());
            }
        }

        let stored = self.backend.put_file(rel_path, data).await?;
        let mtime_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let entry = ManifestEntry {
            path: rel_path.to_string(),
            size: data.len() as u64,
            mode,
            mtime_secs,
            sha256: hex_encode(&stored.stats.sha256),
            frames: stored.stats.total_frames,
            mp4_size: stored.mp4_size,
            video_file: stored.video_file,
            youtube_video_id: stored.youtube_video_id,
        };

        let old_entry = {
            let mut guard = self.manifest.write().await;
            let prev = guard.files.insert(rel_path.to_string(), entry.clone());
            self.save_manifest_locked(&guard).await?;
            prev
        };

        if let Some(prev) = old_entry {
            let _ = self.backend.delete_file(&prev).await;
        }

        if self.cache.is_enabled() {
            self.cache
                .put(rel_path.to_string(), Arc::new(data.to_vec()));
        } else {
            self.cache.remove(rel_path);
        }

        Ok(entry)
    }

    pub async fn get_file_entry(&self, rel_path: &str) -> Option<ManifestEntry> {
        self.manifest.read().await.files.get(rel_path).cloned()
    }

    /// Read file bytes (using LRU cache if enabled, otherwise live video decode).
    pub async fn read_file(&self, rel_path: &str) -> Result<Arc<Vec<u8>>> {
        if let Some(hit) = self.cache.get(rel_path) {
            return Ok(hit);
        }
        let entry = self
            .get_file_entry(rel_path)
            .await
            .ok_or_else(|| anyhow!("file not found in manifest: {rel_path}"))?;
        let decoded = self.backend.get_file_uncached(&entry).await?;
        let arc = Arc::new(decoded);
        if self.cache.is_enabled() {
            self.cache.put(rel_path.to_string(), arc.clone());
        }
        Ok(arc)
    }

    /// Read the raw encoded MP4 video bytes for `.videos/<path>.mp4`.
    pub async fn read_video_mp4(&self, rel_path: &str) -> Result<Vec<u8>> {
        let entry = self
            .get_file_entry(rel_path)
            .await
            .ok_or_else(|| anyhow!("video entry not found: {rel_path}"))?;
        let mp4_path = self.backend.ensure_local_mp4(&entry).await?;
        tokio::fs::read(&mp4_path)
            .await
            .with_context(|| format!("failed reading MP4 {}", mp4_path.display()))
    }

    pub async fn delete_file(&self, rel_path: &str) -> Result<()> {
        self.cache.remove(rel_path);
        let removed = {
            let mut guard = self.manifest.write().await;
            let prev = guard.files.remove(rel_path);
            if prev.is_some() {
                self.save_manifest_locked(&guard).await?;
            }
            prev
        };
        if let Some(entry) = removed {
            self.backend.delete_file(&entry).await?;
        }
        Ok(())
    }

    pub async fn rename_path(&self, from: &str, to: &str, is_dir: bool) -> Result<()> {
        if from == to {
            return Ok(());
        }
        let mut guard = self.manifest.write().await;
        if is_dir {
            let from_prefix = format!("{from}/");
            let to_prefix = format!("{to}/");

            for d in &mut guard.directories {
                if d == from {
                    *d = to.to_string();
                } else if let Some(rest) = d.strip_prefix(&from_prefix) {
                    *d = format!("{to_prefix}{rest}");
                }
            }
            guard.directories.sort();
            guard.directories.dedup();

            let keys: Vec<String> = guard
                .files
                .keys()
                .filter(|k| k.starts_with(&from_prefix))
                .cloned()
                .collect();
            for old_key in keys {
                if let Some(mut entry) = guard.files.remove(&old_key) {
                    let rest = old_key.strip_prefix(&from_prefix).unwrap();
                    let new_key = format!("{to_prefix}{rest}");
                    entry.path = new_key.clone();
                    guard.files.insert(new_key.clone(), entry);
                    if let Some(cached) = self.cache.get(&old_key) {
                        self.cache.remove(&old_key);
                        self.cache.put(new_key, cached);
                    }
                }
            }
        } else if let Some(mut entry) = guard.files.remove(from) {
            if let Some(overwritten) = guard.files.remove(to) {
                let _ = self.backend.delete_file(&overwritten).await;
            }
            entry.path = to.to_string();
            guard.files.insert(to.to_string(), entry);
            if let Some(cached) = self.cache.get(from) {
                self.cache.remove(from);
                self.cache.put(to.to_string(), cached);
            } else {
                self.cache.remove(to);
            }
        }
        self.save_manifest_locked(&guard).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::sanitize_youtube_title;

    #[test]
    fn test_sanitize_youtube_title_limits_and_chars() {
        let long_pdf = "Polycentric_systems_for_coping_with_collective_action_and_global_environmental_change (2) (1).pdf";
        let t = sanitize_youtube_title(long_pdf);
        assert!(t.len() <= 100);
        assert!(t.chars().count() <= 100);
        assert!(t.ends_with("..."));

        let bad = "foo/<bar>\n\tbaz.txt";
        let t2 = sanitize_youtube_title(bad);
        assert!(!t2.contains('<') && !t2.contains('>') && !t2.contains('\n'));
        assert!(t2.len() <= 100);

        let unicode = "ăîșțâ🔥".repeat(30);
        let t3 = sanitize_youtube_title(&unicode);
        assert!(t3.len() <= 100);
        assert!(t3.chars().count() <= 100);
        assert!(t3.ends_with("..."));

        assert_eq!(sanitize_youtube_title("   "), "yt-drive: file");
    }
}
