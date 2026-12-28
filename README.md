# yt-drive

Zero-kext macOS virtual hard drive that encodes arbitrary files into YouTube-compression-proof video frames and mounts them in Finder and the terminal over localhost NFSv3.

No kernel extensions, no macFUSE, no SIP changes, and no root privileges are required.

![Encoded yt-drive frame](preview_frame.png)

## Quick start

```bash
cargo build --release
./target/release/yt-drive ~/yt-drive
```

In another terminal (or Finder):

```bash
cp photo.png ~/yt-drive/photo.png
ls -lh ~/yt-drive ~/yt-drive/.videos
shasum -a 256 photo.png ~/yt-drive/photo.png
open ~/yt-drive/.videos/photo.png.mp4
```

Press `Ctrl+C` (or send `SIGTERM`) to flush pending encodes and unmount cleanly.

## How the codec survives YouTube transcoding

Files are framed with a manifest header and encoded into `1280x720` `yuv420p` video frames (`156x78` grid of `8x8` DCT-aligned luma-only blocks):

- **Luma-only DCT alignment:** Data cells use studio black (`Y=16`) and white (`Y=235`) on exact `8x8` macroblock boundaries with neutral chroma (`U=128, V=128`), so YUV `4:2:0` chroma subsampling never alters data bits.
- **Core sampling + per-frame calibration:** A full-width alternating calibration strip (`y=64..72`) measures each decoded frame's white/black luma levels dynamically. The decoder averages only the inner `4x4` pixels of each `8x8` block to reject H.264/VP9 deblocking bleed.
- **Concatenated 2D Reed-Solomon FEC:**
  - **Inner code:** 6 interleaved `RS(253, 229)` error-correcting codewords per frame (`1,308` payload bytes/frame after the 66-byte CRC32-checked header) fix up to 72 unknown corrupted bytes (576 contiguous burst bits) per frame in-place.
  - **Outer code:** Cross-frame stripes of up to 16 data frames plus `>= 25%` parity frames (minimum 2 parity frames per stripe) via `reed-solomon-erasure` reconstruct completely dropped or unrecoverable frames bit-for-bit.
- **End-to-end verification:** Every decoded file is checked against the `SHA-256` digest stored in every frame header.

## Backends

- **Local YouTube-compression simulator (default):** Encodes every written file into a lossy `libx264 -crf 28 -pix_fmt yuv420p` MP4 under `~/.yt-drive/videos/` and decodes back from video frames on read. Pass `--no-cache` to bypass the in-memory LRU read cache and decode directly from MP4 frames on every read.
- **YouTube Data API v3 (`--youtube`):** Uploads encoded MP4s as unlisted videos using resumable `videos.insert`, stores a local path-to-video-ID index in `~/.yt-drive/manifest.json`, and downloads via `yt-dlp` on read. Authenticate with `--youtube-token` (`YOUTUBE_ACCESS_TOKEN`) or `--youtube-credentials <oauth.json>` (`{ "client_id", "client_secret", "refresh_token" }`).

The read-only `.videos/` virtual folder inside the mount mirrors your directory tree and exposes each file's encoded `.mp4` directly.

## CLI options

```text
yt-drive [OPTIONS] [MOUNTPOINT]

Arguments:
  [MOUNTPOINT]  Mount directory [default: ~/yt-drive]

Options:
      --data-dir <PATH>              Manifest and video store [default: ~/.yt-drive]
      --youtube                      Use real YouTube Data API v3 + yt-dlp backend
      --youtube-token <TOKEN>        OAuth2 access token [env: YOUTUBE_ACCESS_TOKEN]
      --youtube-credentials <PATH>   OAuth2 JSON with client_id, client_secret, refresh_token
      --no-cache                     Decode from video frames on every read
      --cache-mb <N>                 Decoded-file LRU cache in MiB [default: 128]
      --crf <N>                      H.264 CRF quantization factor [default: 28]
      --fps <N>                      Video frame rate [default: 15]
      --port <PORT>                  Localhost TCP port (0 = ephemeral) [default: 0]
      --no-mount                     Run NFSv3 server without calling mount_nfs
      --render-preview <IN> <OUT>    Render one encoded frame as PNG and exit
      --preview-frame <N>            Frame index for --render-preview [default: 0]
  -v, --verbose                      Enable debug logging
```

## Measured verification (Apple Silicon, macOS, release build)

- **Lossy transcode survival:** Bit-exact `SHA-256` recovery after 2-generation `libx264 -crf 28 -pix_fmt yuv420p` AND `libvpx-vp9 -crf 32 -pix_fmt yuv420p` re-encoding.
- **Corruption & frame-drop recovery:** Bit-exact `SHA-256` recovery with 30 injected corrupted bytes fixed by inner `RS(253, 229)` and 2 `ffmpeg`-dropped frames at `libx264 -crf 32` reconstructed by outer Reed-Solomon.
- **Live NFSv3 TCP throughput (`--no-cache`, 128 KiB binary):**
  - Write + H.264 CRF-28 encode: `0.331s` (`386.3 KiB/s`)
  - Cold restart live H.264 video-frame decode: `0.079s` (`1,614.0 KiB/s`)

## Requirements and macOS permission note

- `ffmpeg` (`brew install ffmpeg`), plus `yt-dlp` (`brew install yt-dlp`) for `--youtube`.
- macOS treats localhost NFS mounts as Network Volumes. The first time an app (Terminal, Ghostty, Finder, etc.) accesses `~/yt-drive`, macOS may prompt to grant **Files & Folders -> Network Volumes** permission for that app.

## Tests

```bash
cargo test --release
```

## License

MIT
