use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use nfsserve::tcp::{NFSTcp, NFSTcpListener};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;
use yt_drive::backend::{DriveStore, LocalSimulatorBackend, StorageBackend, YouTubeBackend};
use yt_drive::codec::{CodecProfile, EncodeOptions, decode_from_video, hex_encode, render_preview_png};
use yt_drive::vfs::{YtDriveNfs, YtDriveVfs};

#[derive(Subcommand, Debug)]
enum Commands {
    /// Decode a yt-drive YouTube URL or local video file back into the original file (no OAuth required).
    Decode {
        /// YouTube URL (https://youtu.be/... or youtube.com/watch?v=...) or local video file path.
        source: String,

        /// Output file path (defaults to the embedded filename in the current directory; pass "-" for stdout).
        output: Option<PathBuf>,

        /// Open the decoded file with the default OS application after saving.
        #[arg(long)]
        open: bool,
    },
}

#[derive(Parser, Debug)]
#[command(
    name = "yt-drive",
    version,
    about = "Zero-kext macOS virtual hard drive storing files in YouTube-compression-proof video frames",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Directory where yt-drive will be mounted (created if missing; defaults to ~/yt-drive).
    mountpoint: Option<PathBuf>,

    /// Data directory for manifest.json and local MP4 video store.
    #[arg(long, default_value = "~/.yt-drive")]
    data_dir: PathBuf,

    /// Use the real YouTube Data API v3 backend (unlisted uploads + yt-dlp downloads).
    #[arg(long)]
    youtube: bool,

    /// YouTube OAuth2 access token (for --youtube).
    #[arg(long, env = "YOUTUBE_ACCESS_TOKEN")]
    youtube_token: Option<String>,

    /// Path to JSON file with { client_id, client_secret, refresh_token } (for --youtube).
    #[arg(long, env = "YOUTUBE_CREDENTIALS")]
    youtube_credentials: Option<PathBuf>,

    /// Disable decoded-file read cache (force live H.264/VP9 video-frame decoding on every read).
    #[arg(long)]
    no_cache: bool,

    /// In-memory decoded-file LRU cache size in MiB.
    #[arg(long, default_value_t = 128)]
    cache_mb: usize,

    /// H.264 CRF quantization factor for video encoding (default 34 with -g 1 all-intra).
    #[arg(long, default_value_t = 34)]
    crf: u8,

    /// Video frame rate (fps).
    #[arg(long, default_value_t = 24)]
    fps: u32,

    /// Use legacy 720p 8x8 codec profile instead of high-density 1440p 4x4.
    #[arg(long)]
    legacy_720p: bool,

    /// Disable fast deflate pre-compression of compressible files.
    #[arg(long)]
    no_compress: bool,

    /// Localhost TCP port to bind the NFSv3 server on (0 picks an ephemeral port).
    #[arg(long, default_value_t = 0)]
    port: u16,

    /// Start the localhost NFSv3 server without calling /sbin/mount_nfs.
    #[arg(long)]
    no_mount: bool,

    /// Render a single encoded video frame PNG preview of <FILE> and exit.
    #[arg(long, value_names = ["INPUT_FILE", "OUTPUT_PNG"], num_args = 2)]
    render_preview: Option<Vec<PathBuf>>,

    /// Frame index to export with --render-preview.
    #[arg(long, default_value_t = 0)]
    preview_frame: usize,

    /// Enable verbose logging.
    #[arg(short, long)]
    verbose: bool,
}

fn expand_tilde(path: &Path) -> PathBuf {
    let Some(s) = path.to_str() else {
        return path.to_path_buf();
    };
    if s == "~" {
        return dirs::home_dir().unwrap_or_else(|| path.to_path_buf());
    }
    if let Some(rest) = s.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    path.to_path_buf()
}

async fn mount_nfs_macos(port: u16, mountpoint: &Path, no_cache: bool) -> Result<()> {
    // Use `noac` when --no-cache is set so macOS kernel doesn't serve stale page cache over live video decode.
    let cache_opt = if no_cache { "noac" } else { "actimeo=2" };
    let opts = format!(
        "rw,nolocks,vers=3,tcp,rsize=131072,wsize=131072,soft,intr,timeo=100,retrans=3,{cache_opt},port={port},mountport={port}"
    );
    let output = Command::new("/sbin/mount_nfs")
        .args(["-o", &opts, "127.0.0.1:/"])
        .arg(mountpoint)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .context("failed to execute /sbin/mount_nfs")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("mount_nfs failed ({}): {}", output.status, stderr.trim());
    }
    Ok(())
}

async fn unmount_macos(mountpoint: &Path) -> Result<()> {
    let attempts: &[(&str, &[&str])] = &[
        ("/sbin/umount", &[]),
        ("/usr/sbin/diskutil", &["unmount"]),
        ("/usr/sbin/diskutil", &["unmount", "force"]),
    ];

    let mut last_err = String::new();
    for (idx, (bin, args)) in attempts.iter().enumerate() {
        let output = Command::new(bin)
            .args(*args)
            .arg(mountpoint)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
            .with_context(|| format!("failed to execute {bin}"))?;

        if output.status.success() {
            return Ok(());
        }

        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let combined = format!("{} {}", stdout.trim(), stderr.trim())
            .trim()
            .to_string();

        if combined.contains("not currently mounted") || combined.contains("already unmounted") {
            return Ok(());
        }

        if idx == 0 {
            warn!("graceful umount failed ({combined}), retrying with diskutil unmount");
        }
        last_err = combined;
    }

    bail!("failed to unmount {}: {}", mountpoint.display(), last_err);
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigint = signal(SignalKind::interrupt()).expect("register SIGINT");
        let mut sigterm = signal(SignalKind::terminate()).expect("register SIGTERM");
        tokio::select! {
            _ = sigint.recv() => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

async fn run_decode(source: &str, output: Option<&Path>, open_after: bool) -> Result<()> {
    let is_url = source.starts_with("http://") || source.starts_with("https://");
    let mut temp_file: Option<PathBuf> = None;

    let video_path = if is_url {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let dl_path = std::env::temp_dir().join(format!(
            "yt-drive-decode-{}-{ts}.vid",
            std::process::id()
        ));
        eprintln!("yt-drive: downloading {source} via yt-dlp...");
        let out = Command::new("yt-dlp")
            .args([
                "-f",
                "bestvideo[height>=1440]/bestvideo[height>=1080]/bestvideo[height>=720]/bestvideo/best",
                "--no-part",
                "--quiet",
                "-o",
            ])
            .arg(&dl_path)
            .arg(source)
            .output()
            .await
            .context("failed to execute yt-dlp (install via `brew install yt-dlp`)")?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            bail!("yt-dlp download failed: {}", stderr.trim());
        }
        temp_file = Some(dl_path.clone());
        dl_path
    } else {
        expand_tilde(Path::new(source))
    };

    let t0 = std::time::Instant::now();
    let decode_path = video_path.clone();
    let decoded_res = tokio::task::spawn_blocking(move || decode_from_video(&decode_path))
        .await
        .context("decode task panicked")?;
    if let Some(tmp) = temp_file {
        let _ = std::fs::remove_file(tmp);
    }
    let decoded = decoded_res?;
    let dt = t0.elapsed().as_secs_f64();

    let sha_hex = hex_encode(&decoded.sha256);
    if output == Some(Path::new("-")) {
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(&decoded.data)?;
        stdout.flush()?;
        eprintln!(
            "yt-drive: decoded {} ({} B, {}/{} frames, inner_rs_fixed={}, outer_rs_recovered={}, {:.2}s, sha256={sha_hex})",
            decoded.filename,
            decoded.data.len(),
            decoded.stats.valid_frames,
            decoded.stats.frames_read,
            decoded.stats.inner_rs_corrected_bytes,
            decoded.stats.outer_rs_recovered_frames,
            dt,
        );
        return Ok(());
    }

    let out_path = match output {
        Some(p) => expand_tilde(p),
        None => {
            // Strip any directory components from embedded filename to prevent path traversal.
            let safe_name = Path::new(&decoded.filename)
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty() && *s != "." && *s != "..")
                .unwrap_or("decoded.bin");
            PathBuf::from(safe_name)
        }
    };

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&out_path, &decoded.data)
        .with_context(|| format!("failed writing decoded file {}", out_path.display()))?;

    eprintln!(
        "yt-drive: decoded {} ({} B, {}/{} frames, inner_rs_fixed={}, outer_rs_recovered={}, {:.2}s)",
        decoded.filename,
        decoded.data.len(),
        decoded.stats.valid_frames,
        decoded.stats.frames_read,
        decoded.stats.inner_rs_corrected_bytes,
        decoded.stats.outer_rs_recovered_frames,
        dt,
    );
    eprintln!("sha256:   {sha_hex}");
    eprintln!("saved:    {}", out_path.display());

    if open_after {
        #[cfg(target_os = "macos")]
        let opener = "open";
        #[cfg(not(target_os = "macos"))]
        let opener = "xdg-open";

        let status = Command::new(opener)
            .arg(&out_path)
            .status()
            .await
            .with_context(|| format!("failed to launch `{opener}` for {}", out_path.display()))?;
        if !status.success() {
            bail!("`{opener}` exited with status {status}");
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let default_filter = if cli.verbose {
        "yt_drive=debug,nfsserve=info"
    } else {
        "yt_drive=info,nfsserve=error"
    };
    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter));
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_target(false)
        .init();

    if let Some(Commands::Decode {
        source,
        output,
        open,
    }) = &cli.command
    {
        return run_decode(source, output.as_deref(), *open).await;
    }

    // Preview frame render sub-mode
    if let Some(paths) = &cli.render_preview {
        let input = expand_tilde(&paths[0]);
        let output = expand_tilde(&paths[1]);
        let data = std::fs::read(&input)
            .with_context(|| format!("failed reading {}", input.display()))?;
        let filename = input
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file.bin");
        let stats = render_preview_png(filename, &data, cli.preview_frame, &output)?;
        eprintln!(
            "yt-drive: rendered frame {} of {} ({} B, {} data + {} parity frames, sha256={}) -> {}",
            cli.preview_frame,
            stats.total_frames,
            stats.input_bytes,
            stats.data_frames,
            stats.parity_frames,
            &hex_encode(&stats.sha256)[..16],
            output.display()
        );
        return Ok(());
    }

    let data_dir = expand_tilde(&cli.data_dir);
    let encode_opts = EncodeOptions {
        profile: if cli.legacy_720p {
            CodecProfile::V1_720p
        } else {
            CodecProfile::V2_1440p
        },
        fps: cli.fps,
        crf: cli.crf,
        preset: "medium".to_string(),
        all_intra: !cli.legacy_720p,
        compress: !cli.no_compress,
    };

    let backend: Arc<dyn StorageBackend> = if cli.youtube {
        let creds = cli.youtube_credentials.as_deref().map(expand_tilde);
        Arc::new(YouTubeBackend::new(
            &data_dir,
            encode_opts,
            cli.youtube_token.clone(),
            creds.as_deref(),
        )?)
    } else {
        Arc::new(LocalSimulatorBackend::new(&data_dir, encode_opts)?)
    };

    let cache_bytes = if cli.no_cache {
        0
    } else {
        cli.cache_mb.saturating_mul(1024 * 1024)
    };
    let store = Arc::new(DriveStore::open(&data_dir, backend, cache_bytes)?);
    let vfs = YtDriveVfs::new(store.clone()).await;
    let nfs = YtDriveNfs::new(vfs.clone());

    let mountpoint_raw = expand_tilde(
        cli.mountpoint
            .as_deref()
            .unwrap_or_else(|| Path::new("~/yt-drive")),
    );
    if !cli.no_mount {
        std::fs::create_dir_all(&mountpoint_raw).with_context(|| {
            format!(
                "failed to create mountpoint directory {}",
                mountpoint_raw.display()
            )
        })?;
    }
    let mountpoint = mountpoint_raw
        .canonicalize()
        .unwrap_or_else(|_| mountpoint_raw.clone());

    let bind_addr = format!("127.0.0.1:{}", cli.port);
    let listener = NFSTcpListener::bind(&bind_addr, nfs)
        .await
        .with_context(|| format!("failed to bind NFSv3 listener on {bind_addr}"))?;
    let port = listener.get_listen_port();

    let server_handle = tokio::spawn(async move {
        if let Err(e) = listener.handle_forever().await {
            tracing::error!("NFSv3 server stopped with error: {e}");
        }
    });

    let cache_desc = if cli.no_cache {
        "disabled (live video decode)".to_string()
    } else {
        format!("{} MiB LRU", cli.cache_mb)
    };

    if cli.no_mount {
        eprintln!(
            "yt-drive: NFSv3 server on 127.0.0.1:{port} (backend: {}, cache: {cache_desc}, data: {})",
            store.backend_name(),
            data_dir.display()
        );
        wait_for_shutdown_signal().await;
        vfs.flush_all_dirty().await;
        server_handle.abort();
        return Ok(());
    }

    if let Err(e) = mount_nfs_macos(port, &mountpoint, cli.no_cache).await {
        server_handle.abort();
        return Err(e);
    }

    info!("mounted yt-drive at {}", mountpoint.display());
    eprintln!(
        "yt-drive: mounted {} (127.0.0.1:{port}, backend: {}, crf: {}, cache: {cache_desc})",
        mountpoint.display(),
        store.backend_name(),
        cli.crf
    );
    eprintln!(
        "Videos:   {}/.videos/",
        mountpoint.display()
    );
    eprintln!("Press Ctrl+C to flush and unmount cleanly.");

    wait_for_shutdown_signal().await;
    eprintln!("\nyt-drive: flushing pending video encodes and unmounting {}...", mountpoint.display());

    vfs.flush_all_dirty().await;
    // Keep NFS server alive until umount finishes so MOUNTPROC3_UMNT completes cleanly.
    let umount_res = unmount_macos(&mountpoint).await;
    server_handle.abort();
    umount_res?;

    eprintln!("yt-drive: unmounted cleanly.");
    Ok(())
}
