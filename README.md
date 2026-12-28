# yt-drive

Zero-kext macOS virtual hard drive that encodes arbitrary files into YouTube-compression-proof video frames and mounts them in Finder and the terminal over localhost NFSv3.

No kernel extensions, no macFUSE, no SIP changes, and no root privileges are required.

![Encoded yt-drive frame](preview_frame.png)

## Quick start

```bash
cargo build --release
./target/release/yt-drive ~/yt-drive
```

Or mount backed by your real YouTube channel (Unlisted videos):

```bash
./target/release/yt-drive --youtube --youtube-credentials ~/.yt-drive/youtube_oauth.json ~/yt-drive
```

In another terminal (or Finder):

```bash
cp photo.png ~/yt-drive/photo.png
ls -lh ~/yt-drive ~/yt-drive/.videos
shasum -a 256 photo.png ~/yt-drive/photo.png
open ~/yt-drive/.videos/photo.png.mp4
```

Press `Ctrl+C` (or send `SIGTERM`) to flush pending encodes and unmount cleanly.

### Decode any YouTube URL with zero auth

Anyone can pull and verify a file directly from a public/unlisted `yt-drive` YouTube link (or local `.mp4`) with one command:

```bash
./target/release/yt-drive decode https://youtu.be/<video-id>
./target/release/yt-drive decode https://youtu.be/<video-id> output.bin
./target/release/yt-drive decode https://youtu.be/<video-id> - | shasum -a 256
```

## How the codec survives YouTube transcoding

Files are optionally deflate-compressed (when shrinking by `>= 5%`), framed with a manifest header, and encoded into `2560x1440` `yuv420p` (`24 fps`) video frames (`632x336` grid of `4x4` luma-only blocks — `24,790` net payload bytes/frame):

- **1440p YouTube tier + luma-only blocks:** Data cells use studio black (`Y=16`) and white (`Y=235`) on exact `4x4` boundaries with neutral chroma (`U=128, V=128`), unlocking YouTube's high-bitrate 1440p VP9/AV1 tier while preventing YUV `4:2:0` chroma subsampling from altering data bits.
- **Core sampling + per-frame calibration:** A full-width alternating `8x8` calibration strip (`y=64..72`) measures each decoded frame's white/black luma levels dynamically. The decoder averages only the inner `2x2` core of each `4x4` block to reject H.264/VP9/AV1 deblocking bleed.
- **Concatenated 2D Reed-Solomon FEC:**
  - **Inner code:** 104 interleaved `RS(255, 239)` error-correcting codewords per frame fix up to 832 corrupted bytes (6,656 contiguous burst bits) per frame in-place.
  - **Outer code:** Cross-frame stripes of up to 16 data frames plus `>= 12.5%` parity frames (minimum 2 parity frames per stripe) via `reed-solomon-erasure` reconstruct completely dropped or unrecoverable frames bit-for-bit.
- **All-intra parallel encode + backward compatibility:** Encodes with `libx264 -g 1 -preset medium -crf 34` and multi-threaded Rust frame rendering/decoding. Auto-detects and decodes both v2 (`1440p 4x4`) and legacy v1 (`720p 8x8`) videos.
- **End-to-end verification:** Every decoded file is verified against the `SHA-256` digest stored in every frame header.

## Backends

- **Local YouTube-compression simulator (default):** Encodes every written file into a lossy H.264 MP4 under `~/.yt-drive/videos/` and decodes back from video frames on read. Pass `--no-cache` to bypass the in-memory LRU read cache and decode directly from MP4 frames on every read.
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
      --crf <N>                      H.264 CRF quantization factor [default: 34]
      --fps <N>                      Video frame rate [default: 24]
      --legacy-720p                  Use legacy 720p 8x8 codec profile
      --no-compress                  Disable fast deflate pre-compression
      --port <PORT>                  Localhost TCP port (0 = ephemeral) [default: 0]
      --no-mount                     Run NFSv3 server without calling mount_nfs
      --render-preview <IN> <OUT>    Render one encoded frame as PNG and exit
      --preview-frame <N>            Frame index for --render-preview [default: 0]
  -v, --verbose                      Enable debug logging
```

## Measured verification (Apple Silicon, macOS, release build)

Interleaved A/B benchmark (`N = 5`, `844,818 B` incompressible binary, `--no-cache`):

| Metric | v1 (`720p 8x8 @ 15 fps`) | v2 (`1440p 4x4 @ 24 fps`) | Delta |
| :--- | ---: | ---: | ---: |
| Video duration | `53.9s` (`808` frames) | `1.71s` (`41` frames) | `31.5x` shorter |
| Local encode (median) | `1.857s` (`0.43 MiB/s`) | `0.270s` (`2.98 MiB/s`) | `6.88x` faster |
| Local live decode (median) | `2.138s` (`0.38 MiB/s`) | `1.183s` (`0.68 MiB/s`) | `1.81x` faster |
| MP4 size | `3.69 MB` | `3.29 MB` | `11%` smaller |

Live YouTube round-trip verification (`844,818 B` incompressible binary):
- Uploaded `41` frames (`1.71s`, `3.29 MB`) as Unlisted `1440p` in `4.64s`.
- Deleted local MP4, downloaded YouTube's server-transcoded `1440p` stream via `yt-dlp`, decoded live with bit-exact `SHA-256` match (`0` bit errors).

## Requirements and macOS permission note

- `ffmpeg` (`brew install ffmpeg`), plus `yt-dlp` (`brew install yt-dlp`) for `--youtube`.
- macOS treats localhost NFS mounts as Network Volumes. The first time an app (Terminal, Ghostty, Finder, etc.) accesses `~/yt-drive`, macOS may prompt to grant **Files & Folders -> Network Volumes** permission for that app.

## Tests

```bash
cargo test --release
```

## License

MIT
