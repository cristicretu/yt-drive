use crate::font::glyph_5x7;
use anyhow::{Context, Result, anyhow, bail};
use crc32fast::Hasher as Crc32;
use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use reed_solomon::{Decoder as InnerRsDecoder, Encoder as InnerRsEncoder};
use reed_solomon_erasure::galois_8::ReedSolomon as OuterRs;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

pub const HUD_HEIGHT: usize = 64;
pub const CAL_Y0: usize = 64;
pub const CAL_CELL: usize = 8;
pub const GRID_X0: usize = 16;
pub const GRID_Y0: usize = 80;
pub const GRID_MARGIN_BOTTOM: usize = 16;

pub const FRAME_HEADER_BYTES: usize = 66;
pub const MAX_STRIPE_DATA_SHARDS: usize = 16;

const FRAME_MAGIC_V1: &[u8; 4] = b"YTD1";
const FRAME_MAGIC_V2: &[u8; 4] = b"YTD2";
const STREAM_MAGIC_V1: &[u8; 4] = b"YTF1";
const STREAM_MAGIC_V2: &[u8; 4] = b"YTF2";
const FORMAT_VERSION_V1: u8 = 1;
const FORMAT_VERSION_V2: u8 = 2;
const FLAG_PARITY: u8 = 0x01;
const STREAM_FLAG_DEFLATE: u8 = 0x01;

const LUMA_BLACK: u8 = 16;
const LUMA_WHITE: u8 = 235;
const CHROMA_NEUTRAL: u8 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecProfile {
    /// Legacy 720p 8x8 luma blocks (1,308 net payload bytes/frame).
    V1_720p,
    /// High-density 1440p 4x4 luma blocks (24,790 net payload bytes/frame — 19x density).
    V2_1440p,
}

#[derive(Debug, Clone, Copy)]
pub struct ProfileSpec {
    pub profile: CodecProfile,
    pub width: usize,
    pub height: usize,
    pub cell_size: usize,
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub raw_frame_bytes: usize,
    pub inner_blocks: usize,
    pub inner_data_len: usize,
    pub inner_ecc_len: usize,
    pub inner_cw_len: usize,
    pub inner_encoded_bytes: usize,
    pub frame_payload_bytes: usize,
    pub shard_data_bytes: usize,
    pub frame_magic: [u8; 4],
    pub version: u8,
}

impl CodecProfile {
    pub const fn spec(self) -> ProfileSpec {
        match self {
            CodecProfile::V1_720p => {
                let width = 1280;
                let height = 720;
                let cell_size = 8;
                let grid_cols = (width - 2 * GRID_X0) / cell_size; // 156
                let grid_rows = (height - GRID_Y0 - GRID_MARGIN_BOTTOM) / cell_size; // 78
                let raw_frame_bytes = (grid_cols * grid_rows) / 8; // 1,521
                let inner_blocks = 6;
                let inner_data_len = 229;
                let inner_ecc_len = 24;
                let inner_cw_len = inner_data_len + inner_ecc_len; // 253
                let inner_encoded_bytes = inner_blocks * inner_cw_len; // 1,518
                let frame_payload_bytes = inner_blocks * inner_data_len; // 1,374
                let shard_data_bytes = frame_payload_bytes - FRAME_HEADER_BYTES; // 1,308
                ProfileSpec {
                    profile: self,
                    width,
                    height,
                    cell_size,
                    grid_cols,
                    grid_rows,
                    raw_frame_bytes,
                    inner_blocks,
                    inner_data_len,
                    inner_ecc_len,
                    inner_cw_len,
                    inner_encoded_bytes,
                    frame_payload_bytes,
                    shard_data_bytes,
                    frame_magic: *FRAME_MAGIC_V1,
                    version: FORMAT_VERSION_V1,
                }
            }
            CodecProfile::V2_1440p => {
                let width = 2560;
                let height = 1440;
                let cell_size = 4;
                let grid_cols = (width - 2 * GRID_X0) / cell_size; // 632
                let grid_rows = (height - GRID_Y0 - GRID_MARGIN_BOTTOM) / cell_size; // 336
                let raw_frame_bytes = (grid_cols * grid_rows) / 8; // 26,544
                let inner_blocks = 104;
                let inner_data_len = 239;
                let inner_ecc_len = 16;
                let inner_cw_len = inner_data_len + inner_ecc_len; // 255
                let inner_encoded_bytes = inner_blocks * inner_cw_len; // 26,520
                let frame_payload_bytes = inner_blocks * inner_data_len; // 24,856
                let shard_data_bytes = frame_payload_bytes - FRAME_HEADER_BYTES; // 24,790
                ProfileSpec {
                    profile: self,
                    width,
                    height,
                    cell_size,
                    grid_cols,
                    grid_rows,
                    raw_frame_bytes,
                    inner_blocks,
                    inner_data_len,
                    inner_ecc_len,
                    inner_cw_len,
                    inner_encoded_bytes,
                    frame_payload_bytes,
                    shard_data_bytes,
                    frame_magic: *FRAME_MAGIC_V2,
                    version: FORMAT_VERSION_V2,
                }
            }
        }
    }
}

/// Deterministic fixed whitening mask (xorshift64) applied to encoded frame bytes
/// so long runs of 0x00/0xFF still produce balanced 50/50 luma density for H.264/VP9/AV1.
fn whitening_mask(len: usize) -> Vec<u8> {
    let mut mask = vec![0u8; len];
    let mut state: u64 = 0x5954_4452_4956_4531; // "YTDRIVE1"
    for b in &mut mask {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *b = (state & 0xFF) as u8;
    }
    mask
}

#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub profile: CodecProfile,
    pub fps: u32,
    pub crf: u8,
    pub preset: String,
    /// Use `-g 1` (all-intra) to skip wasted P-frame motion search on whitened data frames.
    pub all_intra: bool,
    /// Apply fast deflate pre-compression when it shrinks payload by >= 5%.
    pub compress: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            profile: CodecProfile::V2_1440p,
            fps: 24,
            crf: 34,
            preset: "medium".to_string(),
            all_intra: true,
            compress: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodeStats {
    pub input_bytes: usize,
    pub stored_payload_bytes: usize,
    pub compressed: bool,
    pub mp4_bytes: u64,
    pub total_frames: usize,
    pub data_frames: usize,
    pub parity_frames: usize,
    pub stripes: usize,
    pub sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct DecodeStats {
    pub frames_read: usize,
    pub valid_frames: usize,
    pub corrupted_frames: usize,
    pub inner_rs_corrected_bytes: usize,
    pub outer_rs_recovered_frames: usize,
}

#[derive(Debug, Clone)]
pub struct DecodedFile {
    pub filename: String,
    pub data: Vec<u8>,
    pub sha256: [u8; 32],
    pub stats: DecodeStats,
}

#[derive(Debug, Clone)]
pub struct FramePacket {
    pub stripe_id: u32,
    pub shard_idx: u16,
    pub data_shards: u16,
    pub parity_shards: u16,
    pub total_stripes: u32,
    pub total_stream_bytes: u64,
    pub is_parity: bool,
    pub file_sha256: [u8; 32],
    pub shard_bytes: Vec<u8>,
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().into()
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn parity_shards_for(profile: CodecProfile, data_shards: usize) -> usize {
    match profile {
        CodecProfile::V1_720p => data_shards.div_ceil(4).max(2),
        // V2: >= 12.5% parity with minimum 2 full dropped frames recoverable per stripe.
        CodecProfile::V2_1440p => data_shards.div_ceil(8).max(2),
    }
}

fn maybe_deflate(data: &[u8], enable: bool) -> (Vec<u8>, bool) {
    if !enable || data.len() < 256 {
        return (data.to_vec(), false);
    }
    let mut enc = DeflateEncoder::new(Vec::with_capacity(data.len() / 2), Compression::fast());
    if enc.write_all(data).is_ok()
        && let Ok(compressed) = enc.finish()
        && compressed.len() < (data.len() * 95) / 100
    {
        return (compressed, true);
    }
    (data.to_vec(), false)
}

/// Build all outer-RS encoded frame packets for a file using the given profile.
pub fn build_frame_packets_with_options(
    filename: &str,
    data: &[u8],
    profile: CodecProfile,
    compress: bool,
) -> Result<(Vec<FramePacket>, EncodeStats)> {
    let spec = profile.spec();
    let file_sha256 = sha256_bytes(data);
    let name_bytes = filename.as_bytes();
    if name_bytes.len() > u16::MAX as usize {
        bail!("filename too long ({} bytes)", name_bytes.len());
    }

    let (body, is_compressed) = maybe_deflate(data, compress);
    let stored_payload_bytes = body.len();

    // Stream framing YTF2: [YTF2][flags:u8][orig_size:u64][body_len:u64][name_len:u16][name][body]
    let mut stream = Vec::with_capacity(4 + 1 + 8 + 8 + 2 + name_bytes.len() + body.len());
    stream.extend_from_slice(STREAM_MAGIC_V2);
    stream.push(if is_compressed { STREAM_FLAG_DEFLATE } else { 0 });
    stream.extend_from_slice(&(data.len() as u64).to_le_bytes());
    stream.extend_from_slice(&(body.len() as u64).to_le_bytes());
    stream.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    stream.extend_from_slice(name_bytes);
    stream.extend_from_slice(&body);

    let total_stream_bytes = stream.len() as u64;
    let shard_len = spec.shard_data_bytes;
    let total_data_shards = stream.len().div_ceil(shard_len).max(1);
    let total_stripes = total_data_shards.div_ceil(MAX_STRIPE_DATA_SHARDS);

    let mut packets = Vec::new();
    let mut total_parity_frames = 0usize;

    for stripe_id in 0..total_stripes {
        let start_shard = stripe_id * MAX_STRIPE_DATA_SHARDS;
        let end_shard = ((stripe_id + 1) * MAX_STRIPE_DATA_SHARDS).min(total_data_shards);
        let k = end_shard - start_shard;
        let m = parity_shards_for(profile, k);
        total_parity_frames += m;

        let mut shards: Vec<Vec<u8>> = Vec::with_capacity(k + m);
        for local_idx in 0..k {
            let global_shard = start_shard + local_idx;
            let byte_start = global_shard * shard_len;
            let mut shard = vec![0u8; shard_len];
            if byte_start < stream.len() {
                let byte_end = (byte_start + shard_len).min(stream.len());
                let slice = &stream[byte_start..byte_end];
                shard[..slice.len()].copy_from_slice(slice);
            }
            shards.push(shard);
        }
        for _ in 0..m {
            shards.push(vec![0u8; shard_len]);
        }

        let rs = OuterRs::new(k, m).context("failed to initialize outer Reed-Solomon codec")?;
        rs.encode(&mut shards)
            .context("outer Reed-Solomon encode failed")?;

        for (shard_idx, shard_bytes) in shards.into_iter().enumerate() {
            packets.push(FramePacket {
                stripe_id: stripe_id as u32,
                shard_idx: shard_idx as u16,
                data_shards: k as u16,
                parity_shards: m as u16,
                total_stripes: total_stripes as u32,
                total_stream_bytes,
                is_parity: shard_idx >= k,
                file_sha256,
                shard_bytes,
            });
        }
    }

    let stats = EncodeStats {
        input_bytes: data.len(),
        stored_payload_bytes,
        compressed: is_compressed,
        mp4_bytes: 0,
        total_frames: packets.len(),
        data_frames: total_data_shards,
        parity_frames: total_parity_frames,
        stripes: total_stripes,
        sha256: file_sha256,
    };

    Ok((packets, stats))
}

pub fn build_frame_packets(filename: &str, data: &[u8]) -> Result<(Vec<FramePacket>, EncodeStats)> {
    build_frame_packets_with_options(filename, data, CodecProfile::V2_1440p, true)
}

/// Serialize a FramePacket into inner-RS protected, interleaved, whitened frame bytes.
pub fn encode_packet_bytes(
    pkt: &FramePacket,
    spec: &ProfileSpec,
    mask: &[u8],
    inner_enc: &InnerRsEncoder,
) -> Vec<u8> {
    let mut payload = vec![0u8; spec.frame_payload_bytes];
    payload[0..4].copy_from_slice(&spec.frame_magic);
    payload[4] = spec.version;
    payload[5] = if pkt.is_parity { FLAG_PARITY } else { 0 };
    payload[6..10].copy_from_slice(&pkt.stripe_id.to_le_bytes());
    payload[10..12].copy_from_slice(&pkt.shard_idx.to_le_bytes());
    payload[12..14].copy_from_slice(&pkt.data_shards.to_le_bytes());
    payload[14..16].copy_from_slice(&pkt.parity_shards.to_le_bytes());
    payload[16..20].copy_from_slice(&pkt.total_stripes.to_le_bytes());
    payload[20..28].copy_from_slice(&pkt.total_stream_bytes.to_le_bytes());
    payload[28..30].copy_from_slice(&(spec.shard_data_bytes as u16).to_le_bytes());
    payload[30..62].copy_from_slice(&pkt.file_sha256);

    payload[FRAME_HEADER_BYTES..FRAME_HEADER_BYTES + spec.shard_data_bytes]
        .copy_from_slice(&pkt.shard_bytes);

    let mut crc = Crc32::new();
    crc.update(&payload[0..62]);
    crc.update(&payload[FRAME_HEADER_BYTES..spec.frame_payload_bytes]);
    let checksum = crc.finalize();
    payload[62..66].copy_from_slice(&checksum.to_le_bytes());

    let mut out = vec![0xA5u8; spec.raw_frame_bytes];
    for b in 0..spec.inner_blocks {
        let block_in = &payload[b * spec.inner_data_len..(b + 1) * spec.inner_data_len];
        let codeword = inner_enc.encode(block_in);
        debug_assert_eq!(codeword.len(), spec.inner_cw_len);
        for i in 0..spec.inner_cw_len {
            let pos = i * spec.inner_blocks + b;
            out[pos] = codeword[i] ^ mask[pos];
        }
    }
    out
}

/// Decode raw frame bytes back into a CRC-verified FramePacket + inner RS corrected symbol count.
pub fn decode_packet_bytes(
    raw: &[u8],
    spec: &ProfileSpec,
    mask: &[u8],
    inner_dec: &InnerRsDecoder,
) -> Result<(FramePacket, usize)> {
    let mut payload = vec![0u8; spec.frame_payload_bytes];
    let mut total_corrected = 0usize;

    let mut cw = vec![0u8; spec.inner_cw_len];
    for b in 0..spec.inner_blocks {
        for i in 0..spec.inner_cw_len {
            let pos = i * spec.inner_blocks + b;
            cw[i] = raw[pos] ^ mask[pos];
        }
        let (buf, errs) = inner_dec
            .correct_err_count(&cw, None)
            .map_err(|_| anyhow!("inner RS uncorrectable errors in block {b}"))?;
        total_corrected += errs;
        payload[b * spec.inner_data_len..(b + 1) * spec.inner_data_len].copy_from_slice(buf.data());
    }

    if &payload[0..4] != &spec.frame_magic {
        bail!("invalid frame magic");
    }
    if payload[4] != spec.version {
        bail!("unsupported format version {}", payload[4]);
    }
    let expected_crc = u32::from_le_bytes(payload[62..66].try_into().unwrap());
    let mut crc = Crc32::new();
    crc.update(&payload[0..62]);
    crc.update(&payload[FRAME_HEADER_BYTES..spec.frame_payload_bytes]);
    if crc.finalize() != expected_crc {
        bail!("frame CRC32 mismatch");
    }

    let is_parity = (payload[5] & FLAG_PARITY) != 0;
    let stripe_id = u32::from_le_bytes(payload[6..10].try_into().unwrap());
    let shard_idx = u16::from_le_bytes(payload[10..12].try_into().unwrap());
    let data_shards = u16::from_le_bytes(payload[12..14].try_into().unwrap());
    let parity_shards = u16::from_le_bytes(payload[14..16].try_into().unwrap());
    let total_stripes = u32::from_le_bytes(payload[16..20].try_into().unwrap());
    let total_stream_bytes = u64::from_le_bytes(payload[20..28].try_into().unwrap());
    let shard_len = u16::from_le_bytes(payload[28..30].try_into().unwrap()) as usize;
    if shard_len != spec.shard_data_bytes {
        bail!("unexpected shard_len {shard_len}");
    }
    let mut file_sha256 = [0u8; 32];
    file_sha256.copy_from_slice(&payload[30..62]);

    let shard_bytes = payload[FRAME_HEADER_BYTES..spec.frame_payload_bytes].to_vec();

    Ok((
        FramePacket {
            stripe_id,
            shard_idx,
            data_shards,
            parity_shards,
            total_stripes,
            total_stream_bytes,
            is_parity,
            file_sha256,
            shard_bytes,
        },
        total_corrected,
    ))
}

fn format_human_size(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes}B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2}MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn truncate_ascii(s: &str, max_chars: usize) -> String {
    let clean: String = s
        .chars()
        .map(|c| if c.is_ascii_graphic() || c == ' ' { c } else { '_' })
        .collect();
    if clean.len() <= max_chars {
        clean
    } else if max_chars > 3 {
        format!("{}...", &clean[..max_chars - 3])
    } else {
        clean[..max_chars].to_string()
    }
}

#[inline]
fn rgb_to_yuv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let r = r as f32;
    let g = g as f32;
    let b = b as f32;
    let y = (16.0 + 0.257 * r + 0.504 * g + 0.098 * b).clamp(16.0, 235.0) as u8;
    let u = (128.0 - 0.148 * r - 0.291 * g + 0.439 * b).clamp(16.0, 240.0) as u8;
    let v = (128.0 + 0.439 * r - 0.368 * g - 0.071 * b).clamp(16.0, 240.0) as u8;
    (y, u, v)
}

fn draw_rect_yuv(
    yuv: &mut [u8],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    color: (u8, u8, u8),
) {
    let y_size = width * height;
    let uv_w = width / 2;
    let uv_size = uv_w * (height / 2);
    let (y_plane, uv_planes) = yuv.split_at_mut(y_size);
    let (u_plane, v_plane) = uv_planes.split_at_mut(uv_size);

    let x1 = (x0 + w).min(width);
    let y1 = (y0 + h).min(height);
    for y in y0..y1 {
        let row = &mut y_plane[y * width + x0..y * width + x1];
        row.fill(color.0);
    }
    let ux0 = x0 / 2;
    let ux1 = x1.div_ceil(2).min(uv_w);
    let uy0 = y0 / 2;
    let uy1 = y1.div_ceil(2).min(height / 2);
    for uy in uy0..uy1 {
        u_plane[uy * uv_w + ux0..uy * uv_w + ux1].fill(color.1);
        v_plane[uy * uv_w + ux0..uy * uv_w + ux1].fill(color.2);
    }
}

fn draw_text_yuv(
    yuv: &mut [u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    scale: usize,
    text: &str,
    color: (u8, u8, u8),
) {
    let mut cx = x;
    let advance = 6 * scale;
    for ch in text.chars() {
        if cx + 5 * scale >= width {
            break;
        }
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    draw_rect_yuv(
                        yuv,
                        width,
                        height,
                        cx + rx * scale,
                        y + ry * scale,
                        scale,
                        scale,
                        color,
                    );
                }
            }
        }
        cx += advance;
    }
}

/// Render a full YUV420p frame for the given `ProfileSpec`.
pub fn render_frame_yuv420p(
    yuv: &mut [u8],
    spec: &ProfileSpec,
    frame_bytes: &[u8],
    filename: &str,
    input_bytes: usize,
    frame_idx: usize,
    total_frames: usize,
    pkt: &FramePacket,
) {
    let w = spec.width;
    let h = spec.height;
    let cell = spec.cell_size;
    let y_size = w * h;
    let uv_size = (w / 2) * (h / 2);
    debug_assert_eq!(yuv.len(), y_size + 2 * uv_size);

    // 1. Fill entire frame with studio black luma and neutral chroma.
    yuv[..y_size].fill(LUMA_BLACK);
    yuv[y_size..].fill(CHROMA_NEUTRAL);

    // 2. Render crisp top HUD strip (y = 0..64).
    let hud_bg = rgb_to_yuv(15, 19, 24);
    let hud_track = rgb_to_yuv(34, 44, 56);
    let hud_accent = if pkt.is_parity {
        rgb_to_yuv(245, 158, 11)
    } else {
        rgb_to_yuv(56, 189, 248)
    };
    let text_primary = rgb_to_yuv(240, 244, 248);
    let text_muted = rgb_to_yuv(165, 179, 196);

    draw_rect_yuv(yuv, w, h, 0, 0, w, HUD_HEIGHT, hud_bg);
    draw_rect_yuv(yuv, w, h, 0, HUD_HEIGHT - 4, w, 4, hud_track);
    let fill_w = ((frame_idx + 1) * w) / total_frames.max(1);
    draw_rect_yuv(yuv, w, h, 0, HUD_HEIGHT - 4, fill_w.max(8), 4, hud_accent);

    let max_name = if w >= 2000 { 52 } else { 28 };
    let short_name = truncate_ascii(filename, max_name);
    let size_str = format_human_size(input_bytes);
    let header_left = format!("YT-DRIVE  {short_name}  ({size_str})");
    draw_text_yuv(yuv, w, h, 16, 8, 3, &header_left, text_primary);

    let frame_tag = format!("F {:03}/{:03}", frame_idx + 1, total_frames);
    let tag_w = frame_tag.len() * 6 * 3;
    let tag_x = w.saturating_sub(tag_w + 16);
    draw_text_yuv(yuv, w, h, tag_x, 8, 3, &frame_tag, hud_accent);

    let kind_label = if pkt.is_parity { "RS-PARITY" } else { "DATA-SHARD" };
    let sha_prefix = hex_encode(&pkt.file_sha256[..6]).to_uppercase();
    let line2 = format!(
        "{kind_label}  {}P {}X{}  STRIPE {}/{}  SHARD {}/{}  OUTER RS({}+{})  INNER RS({},{})  SHA256:{}",
        h,
        cell,
        cell,
        pkt.stripe_id + 1,
        pkt.total_stripes,
        pkt.shard_idx + 1,
        pkt.data_shards + pkt.parity_shards,
        pkt.data_shards,
        pkt.parity_shards,
        spec.inner_cw_len,
        spec.inner_data_len,
        sha_prefix
    );
    draw_text_yuv(yuv, w, h, 16, 38, 2, &line2, text_muted);

    // 3. Calibration strip at y = 64..72: alternating white/black 8x8 blocks across full width.
    let y_plane = &mut yuv[..y_size];
    for col in 0..(w / CAL_CELL) {
        let luma = if col % 2 == 0 { LUMA_WHITE } else { LUMA_BLACK };
        let x0 = col * CAL_CELL;
        for dy in 0..CAL_CELL {
            let row_start = (CAL_Y0 + dy) * w + x0;
            y_plane[row_start..row_start + CAL_CELL].fill(luma);
        }
    }

    // 4. Data matrix: luma-only blocks aligned cleanly to 4x4 or 8x8 DCT boundaries.
    if cell == 4 {
        for row in 0..spec.grid_rows {
            let py_base = GRID_Y0 + row * 4;
            let row_bit_base = row * spec.grid_cols;
            // Render first scanline of this 4-pixel-tall cell row, then copy it 3 times!
            let line0_off = py_base * w + GRID_X0;
            for col in 0..spec.grid_cols {
                let bit_idx = row_bit_base + col;
                let bit = (frame_bytes[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1;
                let luma = if bit == 1 { LUMA_WHITE } else { LUMA_BLACK };
                let x = line0_off + col * 4;
                y_plane[x] = luma;
                y_plane[x + 1] = luma;
                y_plane[x + 2] = luma;
                y_plane[x + 3] = luma;
            }
            let row_px_len = spec.grid_cols * 4;
            for dy in 1..4 {
                let dst = (py_base + dy) * w + GRID_X0;
                y_plane.copy_within(line0_off..line0_off + row_px_len, dst);
            }
        }
    } else {
        for row in 0..spec.grid_rows {
            let py_base = GRID_Y0 + row * cell;
            let row_bit_base = row * spec.grid_cols;
            let line0_off = py_base * w + GRID_X0;
            for col in 0..spec.grid_cols {
                let bit_idx = row_bit_base + col;
                let bit = (frame_bytes[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1;
                let luma = if bit == 1 { LUMA_WHITE } else { LUMA_BLACK };
                let x = line0_off + col * cell;
                y_plane[x..x + cell].fill(luma);
            }
            let row_px_len = spec.grid_cols * cell;
            for dy in 1..cell {
                let dst = (py_base + dy) * w + GRID_X0;
                y_plane.copy_within(line0_off..line0_off + row_px_len, dst);
            }
        }
    }
}

/// Sample a decoded grayscale (luma-only) frame back into raw frame bytes.
/// Uses the calibration strip for dynamic threshold adaptation and inner core sampling
/// (2x2 core for 4x4 cells, 4x4 core for 8x8 cells) to reject H.264/VP9/AV1 deblocking bleed.
pub fn sample_luma_frame(luma: &[u8], spec: &ProfileSpec) -> Result<Vec<u8>> {
    let w = spec.width;
    let h = spec.height;
    if luma.len() != w * h {
        bail!(
            "unexpected luma frame size {} (expected {})",
            luma.len(),
            w * h
        );
    }

    // Measure white/black luma levels from calibration strip (skip outer 4 cols on each side).
    let mut white_sum: u64 = 0;
    let mut white_cnt: u64 = 0;
    let mut black_sum: u64 = 0;
    let mut black_cnt: u64 = 0;

    let cal_cols = w / CAL_CELL;
    for col in 4..(cal_cols - 4) {
        let x0 = col * CAL_CELL;
        let mut cell_sum: u64 = 0;
        for dy in 2..6 {
            let row_off = (CAL_Y0 + dy) * w + x0;
            cell_sum += luma[row_off + 2] as u64
                + luma[row_off + 3] as u64
                + luma[row_off + 4] as u64
                + luma[row_off + 5] as u64;
        }
        if col % 2 == 0 {
            white_sum += cell_sum;
            white_cnt += 16;
        } else {
            black_sum += cell_sum;
            black_cnt += 16;
        }
    }

    let avg_white = white_sum / white_cnt.max(1);
    let avg_black = black_sum / black_cnt.max(1);
    let mid = if avg_white > avg_black + 30 {
        (avg_white + avg_black) / 2
    } else {
        128
    };

    let mut out = vec![0u8; spec.raw_frame_bytes];
    if spec.cell_size == 4 {
        let threshold_x4 = mid * 4;
        for row in 0..spec.grid_rows {
            let r1 = (GRID_Y0 + row * 4 + 1) * w + GRID_X0;
            let r2 = r1 + w;
            let bit_base = row * spec.grid_cols;
            for col in 0..spec.grid_cols {
                let x = col * 4;
                let sum = luma[r1 + x + 1] as u64
                    + luma[r1 + x + 2] as u64
                    + luma[r2 + x + 1] as u64
                    + luma[r2 + x + 2] as u64;
                if sum >= threshold_x4 {
                    let bit_idx = bit_base + col;
                    out[bit_idx >> 3] |= 1 << (7 - (bit_idx & 7));
                }
            }
        }
    } else {
        let cell = spec.cell_size;
        let threshold_x16 = mid * 16;
        for row in 0..spec.grid_rows {
            let py_base = GRID_Y0 + row * cell;
            let bit_base = row * spec.grid_cols;
            for col in 0..spec.grid_cols {
                let px0 = GRID_X0 + col * cell;
                let mut sum: u64 = 0;
                for dy in 2..6 {
                    let row_off = (py_base + dy) * w + px0;
                    sum += luma[row_off + 2] as u64
                        + luma[row_off + 3] as u64
                        + luma[row_off + 4] as u64
                        + luma[row_off + 5] as u64;
                }
                if sum >= threshold_x16 {
                    let bit_idx = bit_base + col;
                    out[bit_idx >> 3] |= 1 << (7 - (bit_idx & 7));
                }
            }
        }
    }

    Ok(out)
}

fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
}

/// Encode arbitrary file bytes into a lossy H.264/YUV420p MP4 video via `ffmpeg`,
/// rendering & inner-RS encoding frames in parallel across CPU cores.
pub fn encode_to_mp4(
    filename: &str,
    data: &[u8],
    out_mp4: &Path,
    opts: &EncodeOptions,
) -> Result<EncodeStats> {
    let spec = opts.profile.spec();
    let (packets, mut stats) =
        build_frame_packets_with_options(filename, data, opts.profile, opts.compress)?;
    let mask = whitening_mask(spec.inner_encoded_bytes);
    let total_frames = packets.len();

    let mut args = vec![
        "-y".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
        "-s".to_string(),
        format!("{}x{}", spec.width, spec.height),
        "-r".to_string(),
        opts.fps.to_string(),
        "-i".to_string(),
        "pipe:0".to_string(),
        "-c:v".to_string(),
        "libx264".to_string(),
        "-preset".to_string(),
        opts.preset.clone(),
        "-crf".to_string(),
        opts.crf.to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
        "-movflags".to_string(),
        "+faststart".to_string(),
    ];
    if opts.all_intra {
        args.push("-g".to_string());
        args.push("1".to_string());
    }

    let mut child = Command::new("ffmpeg")
        .args(&args)
        .arg(out_mp4)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg for encoding")?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow!("failed to open ffmpeg stdin"))?;
    let mut stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("failed to open ffmpeg stderr"))?;

    let stderr_thread = std::thread::spawn(move || {
        let mut buf = String::new();
        let _ = stderr_pipe.read_to_string(&mut buf);
        buf
    });

    let yuv_len = spec.width * spec.height * 3 / 2;
    let threads = worker_count().min(total_frames.max(1));
    let batch_size = (threads * 2).min(16);
    let mut write_err: Option<std::io::Error> = None;

    for batch_start in (0..total_frames).step_by(batch_size) {
        let batch_end = (batch_start + batch_size).min(total_frames);
        let batch_len = batch_end - batch_start;
        let mut batch_yuvs: Vec<Vec<u8>> = (0..batch_len).map(|_| vec![0u8; yuv_len]).collect();

        if threads <= 1 || batch_len == 1 {
            let inner_enc = InnerRsEncoder::new(spec.inner_ecc_len);
            for (local_i, yuv_buf) in batch_yuvs.iter_mut().enumerate() {
                let idx = batch_start + local_i;
                let pkt = &packets[idx];
                let fb = encode_packet_bytes(pkt, &spec, &mask, &inner_enc);
                render_frame_yuv420p(
                    yuv_buf,
                    &spec,
                    &fb,
                    filename,
                    data.len(),
                    idx,
                    total_frames,
                    pkt,
                );
            }
        } else {
            let mask_ref = &mask;
            let pkts_slice = &packets[batch_start..batch_end];
            let per_thread = batch_len.div_ceil(threads);
            std::thread::scope(|s| {
                for (t_idx, yuv_chunk) in batch_yuvs.chunks_mut(per_thread).enumerate() {
                    let chunk_start = t_idx * per_thread;
                    let chunk_pkts = &pkts_slice[chunk_start..chunk_start + yuv_chunk.len()];
                    s.spawn(move || {
                        let inner_enc = InnerRsEncoder::new(spec.inner_ecc_len);
                        for (j, yuv_buf) in yuv_chunk.iter_mut().enumerate() {
                            let global_idx = batch_start + chunk_start + j;
                            let pkt = &chunk_pkts[j];
                            let fb = encode_packet_bytes(pkt, &spec, mask_ref, &inner_enc);
                            render_frame_yuv420p(
                                yuv_buf,
                                &spec,
                                &fb,
                                filename,
                                data.len(),
                                global_idx,
                                total_frames,
                                pkt,
                            );
                        }
                    });
                }
            });
        }

        for yuv_buf in &batch_yuvs {
            if let Err(e) = stdin.write_all(yuv_buf) {
                write_err = Some(e);
                break;
            }
        }
        if write_err.is_some() {
            break;
        }
    }

    let _ = stdin.flush();
    drop(stdin);

    let status = child.wait().context("failed waiting on ffmpeg encoder")?;
    let stderr_text = stderr_thread.join().unwrap_or_default();

    if !status.success() {
        bail!("ffmpeg encode failed ({status}): {}", stderr_text.trim());
    }
    if let Some(e) = write_err {
        return Err(e).context("failed writing raw frames to ffmpeg stdin");
    }

    stats.mp4_bytes = std::fs::metadata(out_mp4)?.len();
    Ok(stats)
}

/// Reassemble file bytes from decoded FramePackets using outer Reed-Solomon erasure recovery
/// and full SHA-256 verification. Supports both YTF1 (legacy uncompressed) and YTF2 (deflate).
pub fn reconstruct_from_packets(
    packets: Vec<FramePacket>,
    frames_read: usize,
    corrupted_frames: usize,
    inner_rs_corrected_bytes: usize,
) -> Result<DecodedFile> {
    if packets.is_empty() {
        bail!("no valid yt-drive frames found in video ({frames_read} frames scanned)");
    }

    let valid_frames = packets.len();
    let total_stripes = packets[0].total_stripes as usize;
    let total_stream_bytes = packets[0].total_stream_bytes as usize;
    let expected_sha = packets[0].file_sha256;

    struct StripeAccum {
        k: usize,
        m: usize,
        shards: Vec<Option<Vec<u8>>>,
    }

    let mut stripes: BTreeMap<usize, StripeAccum> = BTreeMap::new();
    for pkt in packets {
        let sid = pkt.stripe_id as usize;
        if sid >= total_stripes {
            continue;
        }
        let k = pkt.data_shards as usize;
        let m = pkt.parity_shards as usize;
        if k == 0 || m == 0 || (pkt.shard_idx as usize) >= k + m {
            continue;
        }
        let accum = stripes.entry(sid).or_insert_with(|| StripeAccum {
            k,
            m,
            shards: vec![None; k + m],
        });
        if accum.k == k && accum.m == m {
            let slot = &mut accum.shards[pkt.shard_idx as usize];
            if slot.is_none() {
                *slot = Some(pkt.shard_bytes);
            }
        }
    }

    let mut stream = Vec::with_capacity(total_stream_bytes + 32_768);
    let mut outer_rs_recovered_frames = 0usize;

    for sid in 0..total_stripes {
        let Some(mut accum) = stripes.remove(&sid) else {
            bail!("missing entire stripe {sid}/{total_stripes}");
        };
        let missing_data = accum.shards[..accum.k]
            .iter()
            .filter(|s| s.is_none())
            .count();
        if missing_data > 0 {
            let present_total = accum.shards.iter().filter(|s| s.is_some()).count();
            if present_total < accum.k {
                bail!(
                    "stripe {sid} unrecoverable: only {present_total} shards present, need {}",
                    accum.k
                );
            }
            let rs = OuterRs::new(accum.k, accum.m)
                .context("failed to initialize outer Reed-Solomon decoder")?;
            rs.reconstruct_data(&mut accum.shards)
                .with_context(|| format!("outer RS reconstruction failed on stripe {sid}"))?;
            outer_rs_recovered_frames += missing_data;
        }
        for shard in accum.shards.into_iter().take(accum.k) {
            let bytes = shard.ok_or_else(|| anyhow!("missing reconstructed data shard"))?;
            stream.extend_from_slice(&bytes);
        }
    }

    if stream.len() < total_stream_bytes {
        bail!(
            "reconstructed stream too short ({} < {total_stream_bytes})",
            stream.len()
        );
    }
    stream.truncate(total_stream_bytes);

    let (filename, data) = if stream.len() >= 23 && &stream[0..4] == STREAM_MAGIC_V2 {
        let flags = stream[4];
        let orig_size = u64::from_le_bytes(stream[5..13].try_into().unwrap()) as usize;
        let body_len = u64::from_le_bytes(stream[13..21].try_into().unwrap()) as usize;
        let name_len = u16::from_le_bytes(stream[21..23].try_into().unwrap()) as usize;
        let payload_start = 23 + name_len;
        if payload_start + body_len > stream.len() {
            bail!("corrupted YTF2 stream length metadata");
        }
        let filename = String::from_utf8_lossy(&stream[23..payload_start]).into_owned();
        let raw_body = &stream[payload_start..payload_start + body_len];
        let data = if (flags & STREAM_FLAG_DEFLATE) != 0 {
            let mut dec = DeflateDecoder::new(raw_body);
            let mut out = Vec::with_capacity(orig_size);
            dec.read_to_end(&mut out)
                .context("deflate decompression failed")?;
            out
        } else {
            raw_body.to_vec()
        };
        if data.len() != orig_size {
            bail!("decoded size mismatch ({} != {orig_size})", data.len());
        }
        (filename, data)
    } else if stream.len() >= 14 && &stream[0..4] == STREAM_MAGIC_V1 {
        let file_size = u64::from_le_bytes(stream[4..12].try_into().unwrap()) as usize;
        let name_len = u16::from_le_bytes(stream[12..14].try_into().unwrap()) as usize;
        let payload_start = 14 + name_len;
        if payload_start + file_size > stream.len() {
            bail!("corrupted YTF1 stream length metadata");
        }
        let filename = String::from_utf8_lossy(&stream[14..payload_start]).into_owned();
        let data = stream[payload_start..payload_start + file_size].to_vec();
        (filename, data)
    } else {
        bail!("invalid yt-drive stream header");
    };

    let actual_sha = sha256_bytes(&data);
    if actual_sha != expected_sha {
        bail!(
            "SHA-256 verification failed: expected {}, got {}",
            hex_encode(&expected_sha),
            hex_encode(&actual_sha)
        );
    }

    Ok(DecodedFile {
        filename,
        data,
        sha256: actual_sha,
        stats: DecodeStats {
            frames_read,
            valid_frames,
            corrupted_frames,
            inner_rs_corrected_bytes,
            outer_rs_recovered_frames,
        },
    })
}

/// Probe native video dimensions via `ffprobe` to automatically select V2 (1440p) or V1 (720p)
/// and skip redundant software scaling when dimensions already match.
fn detect_video_profile(video_path: &Path) -> (CodecProfile, bool) {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
        ])
        .arg(video_path)
        .output();

    if let Ok(o) = out
        && o.status.success()
    {
        let s = String::from_utf8_lossy(&o.stdout);
        if let Some((w_str, h_str)) = s.trim().split_once('x')
            && let (Ok(w), Ok(h)) = (w_str.parse::<usize>(), h_str.parse::<usize>())
        {
            if w <= 1600 {
                return (CodecProfile::V1_720p, w == 1280 && h == 720);
            }
            return (CodecProfile::V2_1440p, w == 2560 && h == 1440);
        }
    }
    (CodecProfile::V2_1440p, false)
}

/// Decode a video file (MP4, WebM, MKV, AV1, VP9, H.264) back into bit-exact verified original
/// file bytes, auto-detecting V2 (1440p 4x4) vs legacy V1 (720p 8x8) and decoding frames in parallel.
pub fn decode_from_video(video_path: &Path) -> Result<DecodedFile> {
    let (profile, native_match) = detect_video_profile(video_path);
    decode_from_video_with_profile(video_path, profile, native_match)
}

pub fn decode_from_video_with_profile(
    video_path: &Path,
    profile: CodecProfile,
    native_match: bool,
) -> Result<DecodedFile> {
    let spec = profile.spec();
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-loglevel", "error", "-i"]).arg(video_path);
    if !native_match {
        cmd.args([
            "-vf",
            &format!("scale={}:{}:flags=neighbor", spec.width, spec.height),
        ]);
    }
    let mut child = cmd
        .args(["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg for decoding")?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("failed to open ffmpeg stdout"))?;
    let mut stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("failed to open ffmpeg stderr"))?;

    let stderr_thread = std::thread::spawn(move || {
        let mut buf = String::new();
        let _ = stderr_pipe.read_to_string(&mut buf);
        buf
    });

    let mask = whitening_mask(spec.inner_encoded_bytes);
    let frame_len = spec.width * spec.height;
    let threads = worker_count();
    let batch_cap = (threads * 2).min(16);

    let mut packets = Vec::new();
    let mut frames_read = 0usize;
    let mut corrupted_frames = 0usize;
    let mut inner_rs_corrected_bytes = 0usize;

    loop {
        let mut batch: Vec<Vec<u8>> = Vec::with_capacity(batch_cap);
        for _ in 0..batch_cap {
            let mut luma_buf = vec![0u8; frame_len];
            let mut filled = 0usize;
            while filled < frame_len {
                let n = stdout
                    .read(&mut luma_buf[filled..])
                    .context("failed reading decoded frame from ffmpeg")?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            if filled < frame_len {
                break;
            }
            batch.push(luma_buf);
        }

        if batch.is_empty() {
            break;
        }
        frames_read += batch.len();

        let results: Vec<Result<(FramePacket, usize)>> = if threads <= 1 || batch.len() == 1 {
            let inner_dec = InnerRsDecoder::new(spec.inner_ecc_len);
            batch
                .iter()
                .map(|luma| {
                    sample_luma_frame(luma, &spec)
                        .and_then(|raw| decode_packet_bytes(&raw, &spec, &mask, &inner_dec))
                })
                .collect()
        } else {
            let mask_ref = &mask;
            let per_thread = batch.len().div_ceil(threads);
            let mut out_chunks: Vec<Vec<Result<(FramePacket, usize)>>> = Vec::new();
            std::thread::scope(|s| {
                let handles: Vec<_> = batch
                    .chunks(per_thread)
                    .map(|chunk| {
                        s.spawn(move || {
                            let inner_dec = InnerRsDecoder::new(spec.inner_ecc_len);
                            chunk
                                .iter()
                                .map(|luma| {
                                    sample_luma_frame(luma, &spec).and_then(|raw| {
                                        decode_packet_bytes(&raw, &spec, mask_ref, &inner_dec)
                                    })
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                for h in handles {
                    out_chunks.push(h.join().unwrap());
                }
            });
            out_chunks.into_iter().flatten().collect()
        };

        for res in results {
            match res {
                Ok((pkt, corrected)) => {
                    inner_rs_corrected_bytes += corrected;
                    packets.push(pkt);
                }
                Err(_) => {
                    corrupted_frames += 1;
                }
            }
        }
    }

    let status = child.wait().context("failed waiting on ffmpeg decoder")?;
    let stderr_text = stderr_thread.join().unwrap_or_default();
    if !status.success() {
        bail!("ffmpeg decode failed ({status}): {}", stderr_text.trim());
    }

    reconstruct_from_packets(
        packets,
        frames_read,
        corrupted_frames,
        inner_rs_corrected_bytes,
    )
}

/// Convert a YUV420p frame buffer to crisp RGB24 and write it as a PNG file.
pub fn write_yuv420p_as_png(yuv: &[u8], width: usize, height: usize, out_png: &Path) -> Result<()> {
    let y_size = width * height;
    let uv_w = width / 2;
    let uv_size = uv_w * (height / 2);
    let y_plane = &yuv[..y_size];
    let u_plane = &yuv[y_size..y_size + uv_size];
    let v_plane = &yuv[y_size + uv_size..y_size + 2 * uv_size];

    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        let uy = y / 2;
        for x in 0..width {
            let yv = y_plane[y * width + x] as f32 - 16.0;
            let uv = u_plane[uy * uv_w + (x / 2)] as f32 - 128.0;
            let vv = v_plane[uy * uv_w + (x / 2)] as f32 - 128.0;

            let r = (1.164 * yv + 1.596 * vv).clamp(0.0, 255.0) as u8;
            let g = (1.164 * yv - 0.392 * uv - 0.813 * vv).clamp(0.0, 255.0) as u8;
            let b = (1.164 * yv + 2.017 * uv).clamp(0.0, 255.0) as u8;

            let idx = (y * width + x) * 3;
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }

    let file = File::create(out_png)
        .with_context(|| format!("failed to create preview PNG {}", out_png.display()))?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width as u32, height as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&rgb)?;
    Ok(())
}

/// Render a single encoded frame (default frame 0) of a file directly to a PNG for visual inspection.
pub fn render_preview_png(
    filename: &str,
    data: &[u8],
    frame_idx: usize,
    out_png: &Path,
) -> Result<EncodeStats> {
    let profile = CodecProfile::V2_1440p;
    let spec = profile.spec();
    let (packets, stats) = build_frame_packets_with_options(filename, data, profile, true)?;
    let mask = whitening_mask(spec.inner_encoded_bytes);
    let inner_enc = InnerRsEncoder::new(spec.inner_ecc_len);
    let idx = frame_idx.min(packets.len().saturating_sub(1));
    let pkt = &packets[idx];
    let frame_bytes = encode_packet_bytes(pkt, &spec, &mask, &inner_enc);

    let mut yuv = vec![0u8; spec.width * spec.height * 3 / 2];
    render_frame_yuv420p(
        &mut yuv,
        &spec,
        &frame_bytes,
        filename,
        data.len(),
        idx,
        packets.len(),
        pkt,
    );
    write_yuv420p_as_png(&yuv, spec.width, spec.height, out_png)?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn make_incompressible_png_and_random(size: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut buf, 128, 128);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            let mut pixels = vec![0u8; 128 * 128 * 3];
            let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
            for p in &mut pixels {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *p = (rng & 0xFF) as u8;
            }
            writer.write_image_data(&pixels).unwrap();
        }
        let mut rng: u64 = 0xCAFE_BABE_DEAD_BEEF;
        while buf.len() < size {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            buf.push((rng & 0xFF) as u8);
        }
        buf
    }

    #[test]
    fn test_survival_h264_crf28_and_vp9_crf32_real_transcode() {
        let tmp = TempDir::new().unwrap();
        // ~150 KiB incompressible binary (multi-frame V2 1440p 4x4)
        let payload = make_incompressible_png_and_random(150_000);
        let orig_sha = sha256_bytes(&payload);

        let initial_mp4 = tmp.path().join("encoded.mp4");
        let stats = encode_to_mp4(
            "sample_bundle.png",
            &payload,
            &initial_mp4,
            &EncodeOptions::default(),
        )
        .unwrap();
        assert!(stats.total_frames >= 8);
        assert!(stats.parity_frames >= 2);

        // 1) Brutal YouTube-style H.264 re-encode (2nd generation lossy CRF 28 YUV420p)
        let yt_h264 = tmp.path().join("yt_reencode_h264.mp4");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-i",
                initial_mp4.to_str().unwrap(),
                "-c:v",
                "libx264",
                "-crf",
                "28",
                "-pix_fmt",
                "yuv420p",
                yt_h264.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "ffmpeg libx264 re-encode failed");

        let decoded_h264 = decode_from_video(&yt_h264).unwrap();
        assert_eq!(decoded_h264.sha256, orig_sha);
        assert_eq!(decoded_h264.data, payload);
        assert_eq!(decoded_h264.filename, "sample_bundle.png");

        // 2) Brutal YouTube-style VP9 re-encode (libvpx-vp9 CRF 32 YUV420p)
        let yt_vp9 = tmp.path().join("yt_reencode_vp9.webm");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-i",
                initial_mp4.to_str().unwrap(),
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "32",
                "-b:v",
                "0",
                "-deadline",
                "realtime",
                "-cpu-used",
                "8",
                "-pix_fmt",
                "yuv420p",
                yt_vp9.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "ffmpeg libvpx-vp9 re-encode failed");

        let decoded_vp9 = decode_from_video(&yt_vp9).unwrap();
        assert_eq!(decoded_vp9.sha256, orig_sha);
        assert_eq!(decoded_vp9.data, payload);
    }

    #[test]
    fn test_reed_solomon_recovery_under_injected_corruption_and_dropped_frames() {
        let profile = CodecProfile::V2_1440p;
        let spec = profile.spec();
        // ~420 KiB incompressible -> 2 stripes (stripe 0: K=16, M=2; stripe 1: K>=1, M=2)
        let payload = make_incompressible_png_and_random(420_000);
        let orig_sha = sha256_bytes(&payload);

        let (packets, stats) =
            build_frame_packets_with_options("corrupt_test.bin", &payload, profile, false).unwrap();
        assert!(stats.stripes >= 2);
        let mask = whitening_mask(spec.inner_encoded_bytes);
        let inner_enc = InnerRsEncoder::new(spec.inner_ecc_len);
        let inner_dec = InnerRsDecoder::new(spec.inner_ecc_len);
        let y_size = spec.width * spec.height;
        let mut yuv = vec![0u8; y_size * 3 / 2];

        let mut recovered_packets = Vec::new();
        let mut corrupted_frames = 0usize;
        let mut inner_corrected_total = 0usize;

        for (idx, pkt) in packets.iter().enumerate() {
            // Drop 2 full data frames in stripe 0 (exact M=2 parity budget!)
            if pkt.stripe_id == 0 && (pkt.shard_idx == 2 || pkt.shard_idx == 11) {
                corrupted_frames += 1;
                continue;
            }
            // Drop 1 data frame in stripe 1 (within M=2 parity budget!)
            if pkt.stripe_id == 1 && pkt.shard_idx == 0 {
                corrupted_frames += 1;
                continue;
            }

            let mut frame_bytes = encode_packet_bytes(pkt, &spec, &mask, &inner_enc);

            // Inject 200 contiguous corrupted bytes into frame 0 -> inner RS(255, 239) fixes all 200 in-place!
            if idx == 0 {
                for slot in frame_bytes.iter_mut().take(200) {
                    *slot ^= 0xFF;
                }
            }

            render_frame_yuv420p(
                &mut yuv,
                &spec,
                &frame_bytes,
                "corrupt_test.bin",
                payload.len(),
                idx,
                packets.len(),
                pkt,
            );

            let sampled = sample_luma_frame(&yuv[..y_size], &spec).unwrap();
            let (dec_pkt, corrected) = decode_packet_bytes(&sampled, &spec, &mask, &inner_dec).unwrap();
            inner_corrected_total += corrected;
            recovered_packets.push(dec_pkt);
        }

        assert!(
            inner_corrected_total >= 200,
            "expected inner RS to correct >= 200 injected byte errors, got {inner_corrected_total}"
        );

        let decoded = reconstruct_from_packets(
            recovered_packets,
            packets.len(),
            corrupted_frames,
            inner_corrected_total,
        )
        .unwrap();

        assert_eq!(decoded.sha256, orig_sha);
        assert_eq!(decoded.data, payload);
        assert_eq!(decoded.stats.outer_rs_recovered_frames, 3);
    }

    #[test]
    fn test_empty_file_and_v1_backward_compat() {
        let tmp = TempDir::new().unwrap();
        // Empty file in V2
        let mp4 = tmp.path().join("empty.mp4");
        encode_to_mp4("empty.txt", &[], &mp4, &EncodeOptions::default()).unwrap();
        let decoded = decode_from_video(&mp4).unwrap();
        assert!(decoded.data.is_empty());
        assert_eq!(decoded.filename, "empty.txt");
        assert_eq!(decoded.sha256, sha256_bytes(&[]));

        // Legacy V1 720p video auto-detected & decoded cleanly!
        let v1_data = b"legacy 720p v1 backward compatibility payload\n".repeat(100);
        let v1_mp4 = tmp.path().join("legacy_v1.mp4");
        let v1_opts = EncodeOptions {
            profile: CodecProfile::V1_720p,
            fps: 15,
            crf: 28,
            preset: "veryfast".to_string(),
            all_intra: false,
            compress: false,
        };
        encode_to_mp4("legacy.txt", &v1_data, &v1_mp4, &v1_opts).unwrap();
        let dec_v1 = decode_from_video(&v1_mp4).unwrap();
        assert_eq!(dec_v1.data, v1_data);
        assert_eq!(dec_v1.sha256, sha256_bytes(&v1_data));
    }

    #[test]
    fn test_ffmpeg_dropped_frames_and_deflate_compression() {
        let tmp = TempDir::new().unwrap();
        // 1) Incompressible 200 KiB -> drop 2 real frames via ffmpeg select filter at CRF 34
        let payload = make_incompressible_png_and_random(200_000);
        let orig_sha = sha256_bytes(&payload);
        let initial_mp4 = tmp.path().join("orig.mp4");
        encode_to_mp4("dropped.bin", &payload, &initial_mp4, &EncodeOptions::default()).unwrap();

        let mangled_mp4 = tmp.path().join("mangled_crf34.mp4");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-i",
                initial_mp4.to_str().unwrap(),
                "-vf",
                "select='not(eq(n\\,1)+eq(n\\,5))',setpts=N/FRAME_RATE/TB",
                "-c:v",
                "libx264",
                "-g",
                "1",
                "-preset",
                "medium",
                "-crf",
                "34",
                "-pix_fmt",
                "yuv420p",
                mangled_mp4.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success());

        let decoded = decode_from_video(&mangled_mp4).unwrap();
        assert_eq!(decoded.sha256, orig_sha);
        assert_eq!(decoded.data, payload);
        assert_eq!(decoded.stats.outer_rs_recovered_frames, 2);

        // 2) Compressible text payload shrinks drastically via deflate!
        let text = b"fn yt_drive_fast() { /* highly compressible source code */ }\n".repeat(4000);
        let text_mp4 = tmp.path().join("source.mp4");
        let stats = encode_to_mp4("source.rs", &text, &text_mp4, &EncodeOptions::default()).unwrap();
        assert!(stats.compressed, "expected deflate to activate on text");
        assert!(
            stats.total_frames <= 3,
            "240 KiB of repetitive text should fit in <= 3 frames, got {}",
            stats.total_frames
        );
        let dec_text = decode_from_video(&text_mp4).unwrap();
        assert_eq!(dec_text.data, text);
    }
}
