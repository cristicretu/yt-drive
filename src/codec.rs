use crate::font::glyph_5x7;
use anyhow::{Context, Result, anyhow, bail};
use crc32fast::Hasher as Crc32;
use reed_solomon::{Decoder as InnerRsDecoder, Encoder as InnerRsEncoder};
use reed_solomon_erasure::galois_8::ReedSolomon as OuterRs;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

pub const FRAME_WIDTH: usize = 1280;
pub const FRAME_HEIGHT: usize = 720;
pub const CELL_SIZE: usize = 8;

/// Top HUD band height (8 rows of 8x8 macroblocks = 64px).
pub const HUD_HEIGHT: usize = 64;
/// Calibration strip sits at y = 64..72 (1 row of 8x8 blocks).
pub const CAL_Y0: usize = 64;
/// Quiet zone border around the data matrix (multiples of 8).
pub const GRID_X0: usize = 16;
pub const GRID_Y0: usize = 80;
pub const GRID_COLS: usize = 156; // (1280 - 32) / 8
pub const GRID_ROWS: usize = 78; // (720 - 80 - 16) / 8

pub const RAW_FRAME_BITS: usize = GRID_COLS * GRID_ROWS; // 12,168 bits
pub const RAW_FRAME_BYTES: usize = RAW_FRAME_BITS / 8; // 1,521 bytes

/// Concatenated Inner Reed-Solomon parameters: 6 interleaved RS(253, 229) blocks per frame.
/// Each block corrects up to 12 unknown byte errors -> 72 arbitrary corrupted bytes per frame
/// (up to 576 contiguous burst bits).
pub const INNER_BLOCKS: usize = 6;
pub const INNER_DATA_LEN: usize = 229;
pub const INNER_ECC_LEN: usize = 24;
pub const INNER_CODEWORD_LEN: usize = INNER_DATA_LEN + INNER_ECC_LEN; // 253
pub const INNER_ENCODED_BYTES: usize = INNER_BLOCKS * INNER_CODEWORD_LEN; // 1,518 <= 1,521
pub const FRAME_PAYLOAD_BYTES: usize = INNER_BLOCKS * INNER_DATA_LEN; // 1,374

pub const FRAME_HEADER_BYTES: usize = 66;
pub const SHARD_DATA_BYTES: usize = FRAME_PAYLOAD_BYTES - FRAME_HEADER_BYTES; // 1,308

/// Outer Reed-Solomon stripe parameters across frames.
pub const MAX_STRIPE_DATA_SHARDS: usize = 16;

const FRAME_MAGIC: &[u8; 4] = b"YTD1";
const STREAM_MAGIC: &[u8; 4] = b"YTF1";
const FORMAT_VERSION: u8 = 1;
const FLAG_PARITY: u8 = 0x01;

const LUMA_BLACK: u8 = 16;
const LUMA_WHITE: u8 = 235;
const CHROMA_NEUTRAL: u8 = 128;

/// Deterministic fixed whitening mask (xorshift64) applied to encoded frame bytes
/// so long runs of 0x00/0xFF still produce balanced 50/50 luma density for H.264/VP9 rate control.
fn whitening_mask() -> [u8; INNER_ENCODED_BYTES] {
    let mut mask = [0u8; INNER_ENCODED_BYTES];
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
    pub fps: u32,
    pub crf: u8,
    pub preset: String,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            fps: 15,
            crf: 28,
            preset: "veryfast".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodeStats {
    pub input_bytes: usize,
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

fn parity_shards_for(data_shards: usize) -> usize {
    // At least 25% parity and minimum 2 full parity frames per stripe.
    data_shards.div_ceil(4).max(2)
}

/// Build all outer-RS encoded frame packets for a file.
pub fn build_frame_packets(filename: &str, data: &[u8]) -> Result<(Vec<FramePacket>, EncodeStats)> {
    let file_sha256 = sha256_bytes(data);
    let name_bytes = filename.as_bytes();
    if name_bytes.len() > u16::MAX as usize {
        bail!("filename too long ({} bytes)", name_bytes.len());
    }

    // Stream framing: [YTF1][file_size:u64][name_len:u16][name][raw_file_bytes]
    let mut stream = Vec::with_capacity(4 + 8 + 2 + name_bytes.len() + data.len());
    stream.extend_from_slice(STREAM_MAGIC);
    stream.extend_from_slice(&(data.len() as u64).to_le_bytes());
    stream.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    stream.extend_from_slice(name_bytes);
    stream.extend_from_slice(data);

    let total_stream_bytes = stream.len() as u64;
    let total_data_shards = stream.len().div_ceil(SHARD_DATA_BYTES).max(1);
    let total_stripes = total_data_shards.div_ceil(MAX_STRIPE_DATA_SHARDS);

    let mut packets = Vec::new();
    let mut total_parity_frames = 0usize;

    for stripe_id in 0..total_stripes {
        let start_shard = stripe_id * MAX_STRIPE_DATA_SHARDS;
        let end_shard = ((stripe_id + 1) * MAX_STRIPE_DATA_SHARDS).min(total_data_shards);
        let k = end_shard - start_shard;
        let m = parity_shards_for(k);
        total_parity_frames += m;

        let mut shards: Vec<Vec<u8>> = Vec::with_capacity(k + m);
        for local_idx in 0..k {
            let global_shard = start_shard + local_idx;
            let byte_start = global_shard * SHARD_DATA_BYTES;
            let mut shard = vec![0u8; SHARD_DATA_BYTES];
            if byte_start < stream.len() {
                let byte_end = (byte_start + SHARD_DATA_BYTES).min(stream.len());
                let slice = &stream[byte_start..byte_end];
                shard[..slice.len()].copy_from_slice(slice);
            }
            shards.push(shard);
        }
        for _ in 0..m {
            shards.push(vec![0u8; SHARD_DATA_BYTES]);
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
        mp4_bytes: 0,
        total_frames: packets.len(),
        data_frames: total_data_shards,
        parity_frames: total_parity_frames,
        stripes: total_stripes,
        sha256: file_sha256,
    };

    Ok((packets, stats))
}

/// Serialize a FramePacket into inner-RS protected, interleaved, whitened frame bytes.
pub fn encode_packet_bytes(pkt: &FramePacket, mask: &[u8; INNER_ENCODED_BYTES]) -> [u8; RAW_FRAME_BYTES] {
    let mut payload = [0u8; FRAME_PAYLOAD_BYTES];
    payload[0..4].copy_from_slice(FRAME_MAGIC);
    payload[4] = FORMAT_VERSION;
    payload[5] = if pkt.is_parity { FLAG_PARITY } else { 0 };
    payload[6..10].copy_from_slice(&pkt.stripe_id.to_le_bytes());
    payload[10..12].copy_from_slice(&pkt.shard_idx.to_le_bytes());
    payload[12..14].copy_from_slice(&pkt.data_shards.to_le_bytes());
    payload[14..16].copy_from_slice(&pkt.parity_shards.to_le_bytes());
    payload[16..20].copy_from_slice(&pkt.total_stripes.to_le_bytes());
    payload[20..28].copy_from_slice(&pkt.total_stream_bytes.to_le_bytes());
    payload[28..30].copy_from_slice(&(SHARD_DATA_BYTES as u16).to_le_bytes());
    payload[30..62].copy_from_slice(&pkt.file_sha256);

    payload[FRAME_HEADER_BYTES..FRAME_HEADER_BYTES + SHARD_DATA_BYTES]
        .copy_from_slice(&pkt.shard_bytes);

    let mut crc = Crc32::new();
    crc.update(&payload[0..62]);
    crc.update(&payload[FRAME_HEADER_BYTES..FRAME_PAYLOAD_BYTES]);
    let checksum = crc.finalize();
    payload[62..66].copy_from_slice(&checksum.to_le_bytes());

    // Inner RS(253, 229) across 6 interleaved blocks.
    let inner_enc = InnerRsEncoder::new(INNER_ECC_LEN);
    let mut out = [0u8; RAW_FRAME_BYTES];
    for b in 0..INNER_BLOCKS {
        let block_in = &payload[b * INNER_DATA_LEN..(b + 1) * INNER_DATA_LEN];
        let codeword = inner_enc.encode(block_in);
        debug_assert_eq!(codeword.len(), INNER_CODEWORD_LEN);
        for i in 0..INNER_CODEWORD_LEN {
            let pos = i * INNER_BLOCKS + b;
            out[pos] = codeword[i] ^ mask[pos];
        }
    }
    // Tail padding bytes (3 bytes) are filled with balanced 0xA5 pattern.
    for slot in &mut out[INNER_ENCODED_BYTES..RAW_FRAME_BYTES] {
        *slot = 0xA5;
    }
    out
}

/// Decode raw frame bytes back into a CRC-verified FramePacket + inner RS corrected symbol count.
pub fn decode_packet_bytes(
    raw: &[u8; RAW_FRAME_BYTES],
    mask: &[u8; INNER_ENCODED_BYTES],
) -> Result<(FramePacket, usize)> {
    let inner_dec = InnerRsDecoder::new(INNER_ECC_LEN);
    let mut payload = [0u8; FRAME_PAYLOAD_BYTES];
    let mut total_corrected = 0usize;

    let mut cw = [0u8; INNER_CODEWORD_LEN];
    for b in 0..INNER_BLOCKS {
        for i in 0..INNER_CODEWORD_LEN {
            let pos = i * INNER_BLOCKS + b;
            cw[i] = raw[pos] ^ mask[pos];
        }
        let (buf, errs) = inner_dec
            .correct_err_count(&cw, None)
            .map_err(|_| anyhow!("inner RS uncorrectable errors in block {b}"))?;
        total_corrected += errs;
        payload[b * INNER_DATA_LEN..(b + 1) * INNER_DATA_LEN].copy_from_slice(buf.data());
    }

    if &payload[0..4] != FRAME_MAGIC {
        bail!("invalid frame magic");
    }
    if payload[4] != FORMAT_VERSION {
        bail!("unsupported format version {}", payload[4]);
    }
    let expected_crc = u32::from_le_bytes(payload[62..66].try_into().unwrap());
    let mut crc = Crc32::new();
    crc.update(&payload[0..62]);
    crc.update(&payload[FRAME_HEADER_BYTES..FRAME_PAYLOAD_BYTES]);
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
    if shard_len != SHARD_DATA_BYTES {
        bail!("unexpected shard_len {shard_len}");
    }
    let mut file_sha256 = [0u8; 32];
    file_sha256.copy_from_slice(&payload[30..62]);

    let shard_bytes = payload[FRAME_HEADER_BYTES..FRAME_PAYLOAD_BYTES].to_vec();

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
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    color: (u8, u8, u8),
) {
    let y_size = FRAME_WIDTH * FRAME_HEIGHT;
    let uv_w = FRAME_WIDTH / 2;
    let uv_size = uv_w * (FRAME_HEIGHT / 2);
    let (y_plane, uv_planes) = yuv.split_at_mut(y_size);
    let (u_plane, v_plane) = uv_planes.split_at_mut(uv_size);

    let x1 = (x0 + w).min(FRAME_WIDTH);
    let y1 = (y0 + h).min(FRAME_HEIGHT);
    for y in y0..y1 {
        let row = &mut y_plane[y * FRAME_WIDTH + x0..y * FRAME_WIDTH + x1];
        row.fill(color.0);
    }
    let ux0 = x0 / 2;
    let ux1 = x1.div_ceil(2).min(uv_w);
    let uy0 = y0 / 2;
    let uy1 = y1.div_ceil(2).min(FRAME_HEIGHT / 2);
    for uy in uy0..uy1 {
        u_plane[uy * uv_w + ux0..uy * uv_w + ux1].fill(color.1);
        v_plane[uy * uv_w + ux0..uy * uv_w + ux1].fill(color.2);
    }
}

fn draw_text_yuv(
    yuv: &mut [u8],
    x: usize,
    y: usize,
    scale: usize,
    text: &str,
    color: (u8, u8, u8),
) {
    let mut cx = x;
    let advance = 6 * scale;
    for ch in text.chars() {
        if cx + 5 * scale >= FRAME_WIDTH {
            break;
        }
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    draw_rect_yuv(
                        yuv,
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

/// Render a full 1280x720 YUV420p frame into `yuv` (must be `FRAME_WIDTH * FRAME_HEIGHT * 3 / 2` bytes).
pub fn render_frame_yuv420p(
    yuv: &mut [u8],
    frame_bytes: &[u8; RAW_FRAME_BYTES],
    filename: &str,
    input_bytes: usize,
    frame_idx: usize,
    total_frames: usize,
    pkt: &FramePacket,
) {
    let y_size = FRAME_WIDTH * FRAME_HEIGHT;
    let uv_size = (FRAME_WIDTH / 2) * (FRAME_HEIGHT / 2);
    debug_assert_eq!(yuv.len(), y_size + 2 * uv_size);

    // 1. Fill entire frame with studio black luma and neutral chroma.
    yuv[..y_size].fill(LUMA_BLACK);
    yuv[y_size..].fill(CHROMA_NEUTRAL);

    // 2. Render crisp top HUD strip (y = 0..64).
    let hud_bg = rgb_to_yuv(15, 19, 24);
    let hud_track = rgb_to_yuv(34, 44, 56);
    let hud_accent = if pkt.is_parity {
        rgb_to_yuv(245, 158, 11) // amber for parity frames
    } else {
        rgb_to_yuv(56, 189, 248) // crisp cyan-blue for data frames
    };
    let text_primary = rgb_to_yuv(240, 244, 248);
    let text_muted = rgb_to_yuv(165, 179, 196);

    draw_rect_yuv(yuv, 0, 0, FRAME_WIDTH, HUD_HEIGHT, hud_bg);
    // Progress track along bottom 4px of HUD (y = 60..64)
    draw_rect_yuv(yuv, 0, HUD_HEIGHT - 4, FRAME_WIDTH, 4, hud_track);
    let fill_w = ((frame_idx + 1) * FRAME_WIDTH) / total_frames.max(1);
    draw_rect_yuv(yuv, 0, HUD_HEIGHT - 4, fill_w.max(8), 4, hud_accent);

    // Top HUD line 1 (scale 3 -> 21px tall, cleanly readable on phone)
    let short_name = truncate_ascii(filename, 28);
    let size_str = format_human_size(input_bytes);
    let header_left = format!("YT-DRIVE  {short_name}  ({size_str})");
    draw_text_yuv(yuv, 16, 8, 3, &header_left, text_primary);

    // Right-aligned frame counter on line 1
    let frame_tag = format!("F {:03}/{:03}", frame_idx + 1, total_frames);
    let tag_w = frame_tag.len() * 6 * 3;
    let tag_x = FRAME_WIDTH.saturating_sub(tag_w + 16);
    draw_text_yuv(yuv, tag_x, 8, 3, &frame_tag, hud_accent);

    // Top HUD line 2 (scale 2 -> 14px tall)
    let kind_label = if pkt.is_parity { "RS-PARITY" } else { "DATA-SHARD" };
    let sha_prefix = hex_encode(&pkt.file_sha256[..6]).to_uppercase();
    let line2 = format!(
        "{kind_label}  STRIPE {}/{}  SHARD {}/{}  OUTER RS({}+{})  INNER RS(253,229)  SHA256:{}",
        pkt.stripe_id + 1,
        pkt.total_stripes,
        pkt.shard_idx + 1,
        pkt.data_shards + pkt.parity_shards,
        pkt.data_shards,
        pkt.parity_shards,
        sha_prefix
    );
    draw_text_yuv(yuv, 16, 38, 2, &line2, text_muted);

    // 3. Calibration strip at y = 64..72: alternating white/black 8x8 blocks across full width.
    let y_plane = &mut yuv[..y_size];
    for col in 0..(FRAME_WIDTH / CELL_SIZE) {
        let luma = if col % 2 == 0 { LUMA_WHITE } else { LUMA_BLACK };
        let x0 = col * CELL_SIZE;
        for dy in 0..CELL_SIZE {
            let row_start = (CAL_Y0 + dy) * FRAME_WIDTH + x0;
            y_plane[row_start..row_start + CELL_SIZE].fill(luma);
        }
    }

    // 4. Data matrix: 156 x 78 cells of 8x8 luma-only blocks at exact 8x8 DCT boundaries.
    for row in 0..GRID_ROWS {
        let py_base = GRID_Y0 + row * CELL_SIZE;
        for col in 0..GRID_COLS {
            let bit_idx = row * GRID_COLS + col;
            let byte_idx = bit_idx >> 3;
            let bit_in_byte = 7 - (bit_idx & 7);
            let bit = (frame_bytes[byte_idx] >> bit_in_byte) & 1;
            let luma = if bit == 1 { LUMA_WHITE } else { LUMA_BLACK };

            let px0 = GRID_X0 + col * CELL_SIZE;
            for dy in 0..CELL_SIZE {
                let offset = (py_base + dy) * FRAME_WIDTH + px0;
                y_plane[offset..offset + CELL_SIZE].fill(luma);
            }
        }
    }
}

/// Sample a decoded 1280x720 grayscale (luma-only) frame back into RAW_FRAME_BYTES.
/// Uses the calibration strip for dynamic threshold adaptation and samples only the inner
/// 4x4 core of each 8x8 block to reject H.264/VP9 deblocking filter bleed.
pub fn sample_luma_frame(luma: &[u8]) -> Result<[u8; RAW_FRAME_BYTES]> {
    if luma.len() != FRAME_WIDTH * FRAME_HEIGHT {
        bail!(
            "unexpected luma frame size {} (expected {})",
            luma.len(),
            FRAME_WIDTH * FRAME_HEIGHT
        );
    }

    // Measure white/black luma levels from calibration strip (skip outer 4 cols on each side).
    let mut white_sum: u64 = 0;
    let mut white_cnt: u64 = 0;
    let mut black_sum: u64 = 0;
    let mut black_cnt: u64 = 0;

    let total_cols = FRAME_WIDTH / CELL_SIZE;
    for col in 4..(total_cols - 4) {
        let x0 = col * CELL_SIZE;
        let mut cell_sum: u64 = 0;
        for dy in 2..6 {
            let row_off = (CAL_Y0 + dy) * FRAME_WIDTH + x0;
            for dx in 2..6 {
                cell_sum += luma[row_off + dx] as u64;
            }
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
    let threshold_x16: u64 = if avg_white > avg_black + 30 {
        ((avg_white + avg_black) / 2) * 16
    } else {
        128 * 16
    };

    let mut out = [0u8; RAW_FRAME_BYTES];
    for row in 0..GRID_ROWS {
        let py_base = GRID_Y0 + row * CELL_SIZE;
        for col in 0..GRID_COLS {
            let px0 = GRID_X0 + col * CELL_SIZE;
            let mut sum: u64 = 0;
            for dy in 2..6 {
                let row_off = (py_base + dy) * FRAME_WIDTH + px0;
                sum += luma[row_off + 2] as u64
                    + luma[row_off + 3] as u64
                    + luma[row_off + 4] as u64
                    + luma[row_off + 5] as u64;
            }
            if sum >= threshold_x16 {
                let bit_idx = row * GRID_COLS + col;
                out[bit_idx >> 3] |= 1 << (7 - (bit_idx & 7));
            }
        }
    }

    Ok(out)
}

/// Encode arbitrary file bytes into a lossy H.264/YUV420p MP4 video via `ffmpeg`.
pub fn encode_to_mp4(
    filename: &str,
    data: &[u8],
    out_mp4: &Path,
    opts: &EncodeOptions,
) -> Result<EncodeStats> {
    let (packets, mut stats) = build_frame_packets(filename, data)?;
    let mask = whitening_mask();
    let total_frames = packets.len();

    let mut child = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            &format!("{FRAME_WIDTH}x{FRAME_HEIGHT}"),
            "-r",
            &opts.fps.to_string(),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            &opts.preset,
            "-crf",
            &opts.crf.to_string(),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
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

    let yuv_len = FRAME_WIDTH * FRAME_HEIGHT * 3 / 2;
    let mut yuv_buf = vec![0u8; yuv_len];
    let mut write_err: Option<std::io::Error> = None;

    for (idx, pkt) in packets.iter().enumerate() {
        let frame_bytes = encode_packet_bytes(pkt, &mask);
        render_frame_yuv420p(
            &mut yuv_buf,
            &frame_bytes,
            filename,
            data.len(),
            idx,
            total_frames,
            pkt,
        );
        if let Err(e) = stdin.write_all(&yuv_buf) {
            write_err = Some(e);
            break;
        }
    }
    let _ = stdin.flush();
    drop(stdin);

    let status = child.wait().context("failed waiting on ffmpeg encoder")?;
    let stderr_text = stderr_thread.join().unwrap_or_default();

    if !status.success() {
        bail!(
            "ffmpeg encode failed ({status}): {}",
            stderr_text.trim()
        );
    }
    if let Some(e) = write_err {
        return Err(e).context("failed writing raw frames to ffmpeg stdin");
    }

    stats.mp4_bytes = std::fs::metadata(out_mp4)?.len();
    Ok(stats)
}

/// Reassemble file bytes from decoded (possibly partial/reordered/duplicated) FramePackets
/// using outer Reed-Solomon erasure recovery and full SHA-256 verification.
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

    // Group shards by stripe_id, tracking (k, m) and deduplicating shard_idx.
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

    let mut stream = Vec::with_capacity(total_stream_bytes + SHARD_DATA_BYTES);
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

    if stream.len() < 14 || &stream[0..4] != STREAM_MAGIC {
        bail!("invalid yt-drive stream header");
    }
    let file_size = u64::from_le_bytes(stream[4..12].try_into().unwrap()) as usize;
    let name_len = u16::from_le_bytes(stream[12..14].try_into().unwrap()) as usize;
    let payload_start = 14 + name_len;
    if payload_start + file_size > stream.len() {
        bail!("corrupted stream length metadata");
    }
    let filename = String::from_utf8_lossy(&stream[14..payload_start]).into_owned();
    let data = stream[payload_start..payload_start + file_size].to_vec();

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

/// Decode a video file (MP4, WebM, MKV, etc.) back into bit-exact verified original file bytes
/// by streaming luma frames from `ffmpeg`.
pub fn decode_from_video(video_path: &Path) -> Result<DecodedFile> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(video_path)
        .args([
            "-vf",
            &format!("scale={FRAME_WIDTH}:{FRAME_HEIGHT}:flags=neighbor"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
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

    let mask = whitening_mask();
    let frame_len = FRAME_WIDTH * FRAME_HEIGHT;
    let mut luma_buf = vec![0u8; frame_len];
    let mut packets = Vec::new();
    let mut frames_read = 0usize;
    let mut corrupted_frames = 0usize;
    let mut inner_rs_corrected_bytes = 0usize;

    loop {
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
        if filled == 0 {
            break;
        }
        if filled < frame_len {
            break;
        }
        frames_read += 1;
        match sample_luma_frame(&luma_buf).and_then(|raw| decode_packet_bytes(&raw, &mask)) {
            Ok((pkt, corrected)) => {
                inner_rs_corrected_bytes += corrected;
                packets.push(pkt);
            }
            Err(_) => {
                corrupted_frames += 1;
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
pub fn write_yuv420p_as_png(yuv: &[u8], out_png: &Path) -> Result<()> {
    let y_size = FRAME_WIDTH * FRAME_HEIGHT;
    let uv_w = FRAME_WIDTH / 2;
    let uv_size = uv_w * (FRAME_HEIGHT / 2);
    let y_plane = &yuv[..y_size];
    let u_plane = &yuv[y_size..y_size + uv_size];
    let v_plane = &yuv[y_size + uv_size..y_size + 2 * uv_size];

    let mut rgb = vec![0u8; FRAME_WIDTH * FRAME_HEIGHT * 3];
    for y in 0..FRAME_HEIGHT {
        let uy = y / 2;
        for x in 0..FRAME_WIDTH {
            let yv = y_plane[y * FRAME_WIDTH + x] as f32 - 16.0;
            let uv = u_plane[uy * uv_w + (x / 2)] as f32 - 128.0;
            let vv = v_plane[uy * uv_w + (x / 2)] as f32 - 128.0;

            let r = (1.164 * yv + 1.596 * vv).clamp(0.0, 255.0) as u8;
            let g = (1.164 * yv - 0.392 * uv - 0.813 * vv).clamp(0.0, 255.0) as u8;
            let b = (1.164 * yv + 2.017 * uv).clamp(0.0, 255.0) as u8;

            let idx = (y * FRAME_WIDTH + x) * 3;
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }

    let file = File::create(out_png)
        .with_context(|| format!("failed to create preview PNG {}", out_png.display()))?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, FRAME_WIDTH as u32, FRAME_HEIGHT as u32);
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
    let (packets, stats) = build_frame_packets(filename, data)?;
    let mask = whitening_mask();
    let idx = frame_idx.min(packets.len().saturating_sub(1));
    let pkt = &packets[idx];
    let frame_bytes = encode_packet_bytes(pkt, &mask);

    let mut yuv = vec![0u8; FRAME_WIDTH * FRAME_HEIGHT * 3 / 2];
    render_frame_yuv420p(
        &mut yuv,
        &frame_bytes,
        filename,
        data.len(),
        idx,
        packets.len(),
        pkt,
    );
    write_yuv420p_as_png(&yuv, out_png)?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn make_synthetic_png_bytes() -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut buf, 128, 128);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            let mut pixels = vec![0u8; 128 * 128 * 3];
            for y in 0..128 {
                for x in 0..128 {
                    let i = (y * 128 + x) * 3;
                    pixels[i] = ((x * 2) ^ (y * 3)) as u8;
                    pixels[i + 1] = ((x.wrapping_mul(7) + y.wrapping_mul(11)) & 0xFF) as u8;
                    pixels[i + 2] = ((x + y) * 2) as u8;
                }
            }
            writer.write_image_data(&pixels).unwrap();
        }
        buf
    }

    #[test]
    fn test_survival_h264_crf28_and_vp9_crf32_real_transcode() {
        let tmp = TempDir::new().unwrap();
        // Mix real PNG binary + repetitive source-like bytes (~24 KiB -> multiple stripes + parity)
        let mut payload = make_synthetic_png_bytes();
        let text_chunk = b"fn yt_drive_block_codec() -> [u8; 32] { /* YouTube survival test */ }\n";
        for i in 0..240 {
            payload.extend_from_slice(text_chunk);
            payload.push((i & 0xFF) as u8);
        }
        let orig_sha = sha256_bytes(&payload);

        let initial_mp4 = tmp.path().join("encoded.mp4");
        let stats = encode_to_mp4(
            "sample_bundle.png",
            &payload,
            &initial_mp4,
            &EncodeOptions::default(),
        )
        .unwrap();
        assert!(stats.total_frames >= 10);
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
        // Create ~22 KiB payload (2 stripes: stripe 0 has K=16, M=4; stripe 1 has K=1+, M=2).
        let mut payload = vec![0u8; 22_000];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 37 + 13) ^ (i >> 3)) as u8;
        }
        let orig_sha = sha256_bytes(&payload);

        let (packets, stats) = build_frame_packets("corrupt_test.bin", &payload).unwrap();
        assert!(stats.stripes >= 2);
        let mask = whitening_mask();
        let y_size = FRAME_WIDTH * FRAME_HEIGHT;
        let mut yuv = vec![0u8; y_size * 3 / 2];

        let mut recovered_packets = Vec::new();
        let mut corrupted_frames = 0usize;
        let mut inner_corrected_total = 0usize;

        for (idx, pkt) in packets.iter().enumerate() {
            // Simulate 3 completely dropped/destroyed data frames in stripe 0 (within M=4 parity budget!)
            if pkt.stripe_id == 0 && (pkt.shard_idx == 1 || pkt.shard_idx == 5 || pkt.shard_idx == 11) {
                corrupted_frames += 1;
                continue;
            }
            // Also drop 1 data frame in stripe 1 (within M=2 parity budget!)
            if pkt.stripe_id == 1 && pkt.shard_idx == 0 {
                corrupted_frames += 1;
                continue;
            }

            let mut frame_bytes = encode_packet_bytes(pkt, &mask);

            // Inject 30 corrupted bytes (spread across interleaved codewords) into frame 0
            // to prove INNER RS(253, 229) fixes them in-place without even needing outer RS!
            if idx == 0 {
                for j in 0..30 {
                    frame_bytes[j] ^= 0xFF;
                }
            }

            render_frame_yuv420p(
                &mut yuv,
                &frame_bytes,
                "corrupt_test.bin",
                payload.len(),
                idx,
                packets.len(),
                pkt,
            );

            // Sample luma back from rendered frame and decode
            let sampled = sample_luma_frame(&yuv[..y_size]).unwrap();
            let (dec_pkt, corrected) = decode_packet_bytes(&sampled, &mask).unwrap();
            inner_corrected_total += corrected;
            recovered_packets.push(dec_pkt);
        }

        assert!(
            inner_corrected_total >= 30,
            "expected inner RS to correct >= 30 injected byte errors, got {inner_corrected_total}"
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
        assert_eq!(decoded.stats.outer_rs_recovered_frames, 4);
    }

    #[test]
    fn test_empty_file_roundtrip() {
        let tmp = TempDir::new().unwrap();
        let mp4 = tmp.path().join("empty.mp4");
        encode_to_mp4("empty.txt", &[], &mp4, &EncodeOptions::default()).unwrap();
        let decoded = decode_from_video(&mp4).unwrap();
        assert!(decoded.data.is_empty());
        assert_eq!(decoded.filename, "empty.txt");
        assert_eq!(decoded.sha256, sha256_bytes(&[]));
    }

    #[test]
    fn test_ffmpeg_dropped_frames_and_extreme_crf_recovery() {
        let tmp = TempDir::new().unwrap();
        // ~18 KiB binary payload -> 1 full stripe of 14 data frames + 4 parity frames
        let mut payload = vec![0u8; 18_000];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(251) + 17) ^ (i >> 2)) as u8;
        }
        let orig_sha = sha256_bytes(&payload);

        let initial_mp4 = tmp.path().join("orig.mp4");
        encode_to_mp4("dropped.bin", &payload, &initial_mp4, &EncodeOptions::default()).unwrap();

        // Literally drop frames 2 and 7 via ffmpeg select filter while re-encoding at harsh CRF 32!
        let mangled_mp4 = tmp.path().join("mangled_crf32.mp4");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-i",
                initial_mp4.to_str().unwrap(),
                "-vf",
                "select='not(eq(n\\,2)+eq(n\\,7))',setpts=N/FRAME_RATE/TB",
                "-c:v",
                "libx264",
                "-crf",
                "32",
                "-pix_fmt",
                "yuv420p",
                mangled_mp4.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "ffmpeg frame-drop + CRF 32 re-encode failed");

        let decoded = decode_from_video(&mangled_mp4).unwrap();
        assert_eq!(decoded.sha256, orig_sha);
        assert_eq!(decoded.data, payload);
        assert_eq!(
            decoded.stats.outer_rs_recovered_frames, 2,
            "expected outer RS to recover exactly 2 ffmpeg-dropped frames"
        );
    }
}
