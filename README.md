
# yt-drive

A macOS virtual drive (`~/yt-drive`) that stores files as video frames on YouTube and mounts them in Finder over localhost NFSv3. No kexts, no macFUSE, no root.


https://github.com/user-attachments/assets/e8353905-33d6-444b-bb4b-344e63a026b1


## Build & run

Requires `ffmpeg` (and `yt-dlp` for `--youtube` / `decode`).

```bash
cargo build --release

# local mode (encodes/decodes lossy H.264 mp4s under ~/.yt-drive/videos)
./target/release/yt-drive ~/yt-drive

# youtube mode (uploads unlisted videos via YouTube Data API v3)
./target/release/yt-drive --youtube --youtube-credentials ~/.yt-drive/youtube_oauth.json ~/yt-drive
```

Once mounted, use `~/yt-drive` like a normal folder. Every file's encoded `.mp4` is also exposed read-only under `~/yt-drive/.videos/`. Press `Ctrl+C` to unmount.

To decode a file directly from a YouTube link without OAuth (downloads and opens the PDF from the demo):

```bash
cargo install --git https://github.com/cristicretu/yt-drive
yt-drive decode --open https://youtu.be/WUk3bjq6ttQ
# sha256: 7f255cfaac136bf19fe045f062953b17f124f8df6a87111144625eda3f83787b
```

## How it works

Files are optionally deflate-compressed, framed with a `SHA-256` header, and packed into `2560x1440` `yuv420p` frames (`24 fps`) using `4x4` luma-only blocks (`Y=16/235`, `U=V=128`, `24,790` payload bytes/frame). An `8x8` calibration strip sets the per-frame threshold dynamically and the decoder samples the inner `2x2` core of each block to ignore deblocking bleed.

Each frame carries 104 interleaved `RS(255, 239)` inner codewords, and stripes of up to 16 frames add `>= 12.5%` (min 2) outer Reed-Solomon parity frames to recover dropped frames. An 825 KB incompressible file encodes to 41 frames (`1.7s`, `3.3 MB` MP4) and round-trips bit-exact through YouTube's 1440p VP9/AV1 transcode (`~0.00001%` raw BER before RS).

![Encoded yt-drive frame](preview_frame.png)

## Notes

- macOS treats localhost NFS mounts as Network Volumes and may prompt once for Files & Folders access.
- Don't use YouTube as real storage; this is an experiment, violates YouTube ToS at scale, and free Data API quota tops out around ~6 uploads/day.
- Run `cargo test --release` for codec (H.264, VP9, frame-drop RS) and NFSv3 tests.

MIT License.
