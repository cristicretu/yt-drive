# yt-drive

Mount YouTube as a local read-write macOS drive (`~/yt-drive`) via localhost NFSv3. Files are encoded into `1440p` video frames with concatenated Reed-Solomon error correction and survive YouTube's AV1/VP9 re-encoding bit-for-bit.

No kernel extensions, no macFUSE, no SIP changes, no root.

![Encoded yt-drive frame](preview_frame.png)

## Verify without OAuth (5 seconds)

Pull a real file directly off a live YouTube video and verify its `SHA-256`:

```bash
cargo build --release
./target/release/yt-drive decode https://youtu.be/DncofaDuXOQ - | shasum -a 256
# expected: 062905a8e57eabe9382bbd5d37299a870cf046dd6d33521b56f4a3c2959ac0ad
```

## Run

Local mode (default — runs a local lossy H.264 transcode simulator under `~/.yt-drive/videos/`):

```bash
./target/release/yt-drive ~/yt-drive
```

Real YouTube mode (uploads Unlisted videos via YouTube Data API v3, downloads via `yt-dlp`):

```bash
./target/release/yt-drive --youtube --youtube-credentials ~/.yt-drive/youtube_oauth.json ~/yt-drive
```

Use `~/yt-drive` from Finder or another terminal:

```bash
cp photo.png ~/yt-drive/photo.png
shasum -a 256 photo.png ~/yt-drive/photo.png
open ~/yt-drive/.videos/photo.png.mp4
```

Press `Ctrl+C` (or `SIGTERM`) to flush pending writes and unmount cleanly.

## Codec design

Each file is optionally deflate-compressed (only if it shrinks `>= 5%`), framed with a header + `SHA-256`, and rendered to `2560x1440` `yuv420p` (`24 fps`) frames:

- **Luma-only `4x4` grid:** `632x336` cells (`26,544` raw bytes/frame) using studio black (`Y=16`) and white (`Y=235`) with neutral chroma (`U=V=128`), so `4:2:0` chroma subsampling cannot corrupt data. `1440p` unlocks YouTube's higher-bitrate VP9/AV1 tier.
- **Per-frame calibration + inner core sampling:** An `8x8` alternating strip (`y=64..72`) sets each frame's black/white threshold dynamically; the decoder averages only the inner `2x2` core of each `4x4` block to ignore deblocking bleed.
- **Concatenated 2D Reed-Solomon:**
  - **Inner:** 104 interleaved `RS(255, 239)` codewords per frame (`24,790` net payload bytes/frame), fixing up to 832 corrupted bytes (6,656 contiguous burst bits) per frame in-place.
  - **Outer:** Stripes of up to 16 data frames + `>= 12.5%` parity frames (min 2 parity frames per stripe) via `reed-solomon-erasure`, reconstructing dropped/unrecoverable frames bit-for-bit.
- **All-intra encode + parallel pipeline:** `libx264 -g 1 -preset medium -crf 34` skips useless motion search on whitened random blocks; frame rendering and decoding run across CPU cores. Auto-detects and decodes both v2 (`1440p 4x4`) and legacy v1 (`720p 8x8`) videos.
- **Virtual `.videos/` mirror:** Read-only directory inside the mount exposing each file's raw encoded `.mp4`.

## Measured numbers (Apple Silicon, macOS, `--release`, `--no-cache`)

Interleaved A/B (`N = 5`, `844,818 B` incompressible binary):

| Metric | v1 (`720p 8x8 @ 15fps`) | v2 (`1440p 4x4 @ 24fps`) | Delta |
| :--- | ---: | ---: | ---: |
| Video duration | `53.9s` (`808` frames) | `1.71s` (`41` frames) | `31.5x` shorter |
| Local encode (median) | `1.857s` (`0.43 MiB/s`) | `0.270s` (`2.98 MiB/s`) | `6.88x` faster |
| Local live decode (median) | `2.138s` (`0.38 MiB/s`) | `1.183s` (`0.68 MiB/s`) | `1.81x` faster |
| MP4 size | `3.69 MB` | `3.29 MB` | `11%` smaller |

Live YouTube round-trip (`844,818 B` incompressible binary):
- Upload: `41` frames (`1.71s`, `3.29 MB` MP4) uploaded in `4.64s`.
- Real YouTube `1440p` VP9 transcode raw BER: `0.00001%` (max `1/8` byte errors per RS block).
- Cold download (local MP4 deleted) + live decode: `10.37s`, exact `SHA-256` match (`0` bit errors).

## Limitations & disclaimer

- This is an educational codec and virtual filesystem experiment, not a real backup solution. Storing arbitrary files on YouTube violates YouTube's Terms of Service at scale and free YouTube Data API v3 quota caps out around ~6 uploads/day per GCP project (~1,600 units/upload out of 10,000/day).
- Default mode runs entirely locally without touching YouTube.
- macOS classifies localhost NFS mounts as Network Volumes; the first time an app (Terminal, Ghostty, Finder) opens `~/yt-drive`, macOS prompts for **Files & Folders -> Network Volumes**.

## Requirements & CLI

Requires `ffmpeg` (`brew install ffmpeg`), plus `yt-dlp` (`brew install yt-dlp`) for `--youtube` and `decode <url>`.

```text
yt-drive [OPTIONS] [MOUNTPOINT]
yt-drive decode <URL_OR_VIDEO> [OUTPUT | -]

Options:
      --data-dir <PATH>              Manifest and video store [default: ~/.yt-drive]
      --youtube                      Use YouTube Data API v3 + yt-dlp backend
      --youtube-token <TOKEN>        OAuth2 access token [env: YOUTUBE_ACCESS_TOKEN]
      --youtube-credentials <PATH>   OAuth2 JSON ({ client_id, client_secret, refresh_token })
      --no-cache                     Decode from video frames on every read
      --cache-mb <N>                 Decoded-file LRU cache in MiB [default: 128]
      --crf <N>                      H.264 CRF [default: 34]
      --fps <N>                      Video fps [default: 24]
      --legacy-720p                  Encode with legacy 720p 8x8 profile
      --no-compress                  Disable deflate pre-compression
      --port <PORT>                  Localhost TCP port (0 = ephemeral) [default: 0]
      --no-mount                     Start NFSv3 server without mount_nfs
      --render-preview <IN> <OUT>    Render one encoded frame as PNG
      --preview-frame <N>            Frame index for --render-preview [default: 0]
  -v, --verbose                      Debug logging
```

## Tests

```bash
cargo test --release
```

## License

MIT
