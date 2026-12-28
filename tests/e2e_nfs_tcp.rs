//! End-to-end RFC 1813 NFSv3 TCP wire-protocol test against the compiled `yt-drive` binary.
//! Exercises real ONC-RPC calls (MOUNT, MKDIR, CREATE, multi-chunk WRITE, READDIR, LOOKUP,
//! READ on `.videos/*.mp4`, cold server restart with `--no-cache`, live H.264 video-frame
//! decode READ, RENAME, REMOVE, UMNT) and measures real encode/decode throughput.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use yt_drive::codec::{hex_encode, sha256_bytes};

const MOUNT_PROG: u32 = 100005;
const MOUNT_VERS: u32 = 3;
const MOUNTPROC3_MNT: u32 = 1;
const MOUNTPROC3_UMNT: u32 = 3;

const NFS_PROG: u32 = 100003;
const NFS_VERS: u32 = 3;
const NFSPROC3_LOOKUP: u32 = 3;
const NFSPROC3_READ: u32 = 6;
const NFSPROC3_WRITE: u32 = 7;
const NFSPROC3_CREATE: u32 = 8;
const NFSPROC3_MKDIR: u32 = 9;
const NFSPROC3_REMOVE: u32 = 12;
const NFSPROC3_RENAME: u32 = 14;
const NFSPROC3_READDIR: u32 = 16;

struct XdrBuf(Vec<u8>);

impl XdrBuf {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    fn opaque(&mut self, data: &[u8]) {
        self.u32(data.len() as u32);
        self.0.extend_from_slice(data);
        let pad = (4 - (data.len() % 4)) % 4;
        for _ in 0..pad {
            self.0.push(0);
        }
    }
    fn str(&mut self, s: &str) {
        self.opaque(s.as_bytes());
    }
    fn empty_sattr3(&mut self) {
        // mode=false, uid=false, gid=false, size=false, atime=0, mtime=0
        for _ in 0..6 {
            self.u32(0);
        }
    }
}

struct XdrReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> XdrReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn u32(&mut self) -> u32 {
        let v = u32::from_be_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_be_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        v
    }
    fn skip(&mut self, n: usize) {
        self.pos += n;
    }
    fn opaque(&mut self) -> Vec<u8> {
        let len = self.u32() as usize;
        let out = self.buf[self.pos..self.pos + len].to_vec();
        let pad = (4 - (len % 4)) % 4;
        self.pos += len + pad;
        out
    }
    fn skip_post_op_attr(&mut self) {
        let present = self.u32();
        if present != 0 {
            // fattr3 is 84 bytes in XDR (21 x u32-equivalent words: 5*u32 + 2*u64 + 2*u32 + 2*u64 + 3*2*u32 = 84)
            self.skip(84);
        }
    }
}

struct NfsClient {
    stream: TcpStream,
    xid: u32,
}

impl NfsClient {
    fn connect(port: u16) -> Self {
        let stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to NFSv3 port");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        Self { stream, xid: 1 }
    }

    fn call(&mut self, prog: u32, vers: u32, proc_num: u32, args: &[u8]) -> Vec<u8> {
        let xid = self.xid;
        self.xid += 1;

        let mut req = XdrBuf::new();
        req.u32(xid);
        req.u32(0); // CALL
        req.u32(2); // RPC version 2
        req.u32(prog);
        req.u32(vers);
        req.u32(proc_num);
        // AUTH_NONE cred + verf
        req.u32(0);
        req.u32(0);
        req.u32(0);
        req.u32(0);
        req.0.extend_from_slice(args);

        let rm = 0x8000_0000u32 | (req.0.len() as u32);
        self.stream.write_all(&rm.to_be_bytes()).unwrap();
        self.stream.write_all(&req.0).unwrap();
        self.stream.flush().unwrap();

        // Read Record Marking fragments
        let mut resp = Vec::new();
        loop {
            let mut hdr = [0u8; 4];
            self.stream.read_exact(&mut hdr).unwrap();
            let val = u32::from_be_bytes(hdr);
            let last = (val & 0x8000_0000) != 0;
            let len = (val & 0x7FFF_FFFF) as usize;
            let start = resp.len();
            resp.resize(start + len, 0);
            self.stream.read_exact(&mut resp[start..]).unwrap();
            if last {
                break;
            }
        }

        let mut r = XdrReader::new(&resp);
        assert_eq!(r.u32(), xid, "XID mismatch");
        assert_eq!(r.u32(), 1, "expected REPLY");
        assert_eq!(r.u32(), 0, "expected MSG_ACCEPTED");
        let _verf_flavor = r.u32();
        let _verf_body = r.opaque();
        assert_eq!(r.u32(), 0, "expected ACCEPT_STAT SUCCESS");
        resp[r.pos..].to_vec()
    }

    fn mount(&mut self, path: &str) -> Vec<u8> {
        let mut a = XdrBuf::new();
        a.str(path);
        let body = self.call(MOUNT_PROG, MOUNT_VERS, MOUNTPROC3_MNT, &a.0);
        let mut r = XdrReader::new(&body);
        assert_eq!(r.u32(), 0, "MNT failed");
        r.opaque()
    }

    fn umount(&mut self, path: &str) {
        let mut a = XdrBuf::new();
        a.str(path);
        let _ = self.call(MOUNT_PROG, MOUNT_VERS, MOUNTPROC3_UMNT, &a.0);
    }

    fn lookup(&mut self, dir_fh: &[u8], name: &str) -> Result<Vec<u8>, u32> {
        let mut a = XdrBuf::new();
        a.opaque(dir_fh);
        a.str(name);
        let body = self.call(NFS_PROG, NFS_VERS, NFSPROC3_LOOKUP, &a.0);
        let mut r = XdrReader::new(&body);
        let status = r.u32();
        if status != 0 {
            return Err(status);
        }
        Ok(r.opaque())
    }

    fn mkdir(&mut self, dir_fh: &[u8], name: &str) -> Vec<u8> {
        let mut a = XdrBuf::new();
        a.opaque(dir_fh);
        a.str(name);
        a.empty_sattr3();
        let body = self.call(NFS_PROG, NFS_VERS, NFSPROC3_MKDIR, &a.0);
        let mut r = XdrReader::new(&body);
        assert_eq!(r.u32(), 0, "MKDIR failed");
        assert_eq!(r.u32(), 1, "expected post_op_fh3");
        r.opaque()
    }

    fn create(&mut self, dir_fh: &[u8], name: &str) -> Vec<u8> {
        let mut a = XdrBuf::new();
        a.opaque(dir_fh);
        a.str(name);
        a.u32(0); // UNCHECKED
        a.empty_sattr3();
        let body = self.call(NFS_PROG, NFS_VERS, NFSPROC3_CREATE, &a.0);
        let mut r = XdrReader::new(&body);
        assert_eq!(r.u32(), 0, "CREATE failed");
        assert_eq!(r.u32(), 1, "expected post_op_fh3");
        r.opaque()
    }

    fn write_all_chunks(&mut self, fh: &[u8], data: &[u8], chunk_size: usize) {
        let mut offset = 0usize;
        while offset < data.len() {
            let end = (offset + chunk_size).min(data.len());
            let slice = &data[offset..end];
            let mut a = XdrBuf::new();
            a.opaque(fh);
            a.u64(offset as u64);
            a.u32(slice.len() as u32);
            a.u32(2); // FILE_SYNC
            a.opaque(slice);
            let body = self.call(NFS_PROG, NFS_VERS, NFSPROC3_WRITE, &a.0);
            let mut r = XdrReader::new(&body);
            assert_eq!(r.u32(), 0, "WRITE failed at offset {offset}");
            offset = end;
        }
    }

    fn read_all(&mut self, fh: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut offset = 0u64;
        loop {
            let mut a = XdrBuf::new();
            a.opaque(fh);
            a.u64(offset);
            a.u32(131072);
            let body = self.call(NFS_PROG, NFS_VERS, NFSPROC3_READ, &a.0);
            let mut r = XdrReader::new(&body);
            assert_eq!(r.u32(), 0, "READ failed at offset {offset}");
            r.skip_post_op_attr();
            let _count = r.u32();
            let eof = r.u32() != 0;
            let chunk = r.opaque();
            offset += chunk.len() as u64;
            out.extend_from_slice(&chunk);
            if eof || chunk.is_empty() {
                break;
            }
        }
        out
    }

    fn readdir(&mut self, dir_fh: &[u8]) -> Vec<String> {
        let mut a = XdrBuf::new();
        a.opaque(dir_fh);
        a.u64(0); // cookie
        a.u64(0); // cookieverf
        a.u32(65536);
        let body = self.call(NFS_PROG, NFS_VERS, NFSPROC3_READDIR, &a.0);
        let mut r = XdrReader::new(&body);
        assert_eq!(r.u32(), 0, "READDIR failed");
        r.skip_post_op_attr();
        r.skip(8); // cookieverf
        let mut names = Vec::new();
        while r.u32() != 0 {
            let _fileid = r.u64();
            let name = String::from_utf8(r.opaque()).unwrap();
            let _cookie = r.u64();
            names.push(name);
        }
        names
    }

    fn rename(&mut self, from_dir: &[u8], from_name: &str, to_dir: &[u8], to_name: &str) {
        let mut a = XdrBuf::new();
        a.opaque(from_dir);
        a.str(from_name);
        a.opaque(to_dir);
        a.str(to_name);
        let body = self.call(NFS_PROG, NFS_VERS, NFSPROC3_RENAME, &a.0);
        let mut r = XdrReader::new(&body);
        assert_eq!(r.u32(), 0, "RENAME failed");
    }

    fn remove(&mut self, dir_fh: &[u8], name: &str) {
        let mut a = XdrBuf::new();
        a.opaque(dir_fh);
        a.str(name);
        let body = self.call(NFS_PROG, NFS_VERS, NFSPROC3_REMOVE, &a.0);
        let mut r = XdrReader::new(&body);
        assert_eq!(r.u32(), 0, "REMOVE failed");
    }
}

fn spawn_yt_drive(data_dir: &std::path::Path, port: u16) -> Child {
    let bin = env!("CARGO_BIN_EXE_yt-drive");
    let child = Command::new(bin)
        .args([
            "--no-mount",
            "--no-cache",
            "--port",
            &port.to_string(),
            "--data-dir",
            data_dir.to_str().unwrap(),
            "/tmp/unused-mnt",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn yt-drive");

    // Wait until TCP port accepts connections
    for _ in 0..50 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return child;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("yt-drive failed to listen on port {port}");
}

fn pick_free_port() -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

#[test]
fn test_live_nfs_tcp_binary_e2e_cold_restart_and_throughput() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("data");

    // Prepare real binary PNG + text + 128 KiB pseudo-random binary payload
    let text_bytes = b"yt-drive live NFSv3 TCP end-to-end verification!\n".repeat(40);
    let mut png_bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_bytes, 160, 120);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        let mut px = vec![0u8; 160 * 120 * 3];
        for (i, p) in px.iter_mut().enumerate() {
            *p = ((i.wrapping_mul(29) ^ (i >> 4)) & 0xFF) as u8;
        }
        w.write_image_data(&px).unwrap();
    }
    let mut bench_bytes = vec![0u8; 131_072]; // 128 KiB
    let mut rng: u64 = 0xDEADBEEF_CAFEBABE;
    for b in &mut bench_bytes {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        *b = (rng & 0xFF) as u8;
    }

    let text_sha = sha256_bytes(&text_bytes);
    let png_sha = sha256_bytes(&png_bytes);
    let bench_sha = sha256_bytes(&bench_bytes);

    // === SESSION 1: Write files through real NFSv3 TCP server ===
    let port1 = pick_free_port();
    let mut srv1 = spawn_yt_drive(&data_dir, port1);
    {
        let mut cli = NfsClient::connect(port1);
        let root_fh = cli.mount("/");
        let nested_fh = cli.mkdir(&root_fh, "nested");

        let txt_fh = cli.create(&root_fh, "hello.txt");
        cli.write_all_chunks(&txt_fh, &text_bytes, 65536);

        let png_fh = cli.create(&nested_fh, "photo.png");
        cli.write_all_chunks(&png_fh, &png_bytes, 32768);

        let t0 = Instant::now();
        let bench_fh = cli.create(&root_fh, "bench128k.bin");
        cli.write_all_chunks(&bench_fh, &bench_bytes, 65536);
        // Listing `.videos/` flushes all dirty files synchronously into real H.264 MP4s
        let videos_fh = cli.lookup(&root_fh, ".videos").unwrap();
        let videos_list = cli.readdir(&videos_fh);
        let enc_dt = t0.elapsed();

        eprintln!(
            "[E2E] 128 KiB write + H.264 CRF-28 encode: {:.3}s ({:.1} KiB/s)",
            enc_dt.as_secs_f64(),
            128.0 / enc_dt.as_secs_f64()
        );
        assert!(videos_list.contains(&"hello.txt.mp4".to_string()));
        assert!(videos_list.contains(&"bench128k.bin.mp4".to_string()));
        assert!(videos_list.contains(&"nested".to_string()));

        // Read actual `.videos/nested/photo.png.mp4` over NFSv3 and verify with ffprobe
        let videos_nested = cli.lookup(&videos_fh, "nested").unwrap();
        let mp4_fh = cli.lookup(&videos_nested, "photo.png.mp4").unwrap();
        let mp4_bytes = cli.read_all(&mp4_fh);
        assert_eq!(&mp4_bytes[4..8], b"ftyp", "expected real MP4 container");

        let probe_mp4 = tmp.path().join("pulled_from_videos.mp4");
        std::fs::write(&probe_mp4, &mp4_bytes).unwrap();
        let probe_out = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height",
                "-of",
                "csv=p=0",
            ])
            .arg(&probe_mp4)
            .output()
            .unwrap();
        let probe_str = String::from_utf8_lossy(&probe_out.stdout).trim().to_string();
        eprintln!("[E2E] .videos/nested/photo.png.mp4 ffprobe: {probe_str} ({} B)", mp4_bytes.len());
        assert_eq!(probe_str, "h264,2560,1440,yuv420p");

        cli.umount("/");
    }
    let _ = Command::new("kill")
        .args(["-INT", &srv1.id().to_string()])
        .status();
    let _ = srv1.wait();

    // === SESSION 2: Cold restart with --no-cache -> live H.264 video-frame decode ===
    let port2 = pick_free_port();
    let mut srv2 = spawn_yt_drive(&data_dir, port2);
    {
        let mut cli = NfsClient::connect(port2);
        let root_fh = cli.mount("/");

        let txt_fh = cli.lookup(&root_fh, "hello.txt").unwrap();
        let read_txt = cli.read_all(&txt_fh);
        assert_eq!(sha256_bytes(&read_txt), text_sha);

        let nested_fh = cli.lookup(&root_fh, "nested").unwrap();
        let png_fh = cli.lookup(&nested_fh, "photo.png").unwrap();
        let read_png = cli.read_all(&png_fh);
        assert_eq!(sha256_bytes(&read_png), png_sha);

        let t0 = Instant::now();
        let bench_fh = cli.lookup(&root_fh, "bench128k.bin").unwrap();
        let read_bench = cli.read_all(&bench_fh);
        let dec_dt = t0.elapsed();
        assert_eq!(sha256_bytes(&read_bench), bench_sha);
        eprintln!(
            "[E2E] 128 KiB cold live video-frame decode: {:.3}s ({:.1} KiB/s), sha256={}",
            dec_dt.as_secs_f64(),
            128.0 / dec_dt.as_secs_f64(),
            &hex_encode(&bench_sha)[..16]
        );

        // Live rename + remove over NFSv3
        cli.rename(&root_fh, "hello.txt", &root_fh, "hello_moved.txt");
        let moved_fh = cli.lookup(&root_fh, "hello_moved.txt").unwrap();
        assert_eq!(sha256_bytes(&cli.read_all(&moved_fh)), text_sha);
        cli.remove(&root_fh, "hello_moved.txt");
        assert!(cli.lookup(&root_fh, "hello_moved.txt").is_err());

        cli.umount("/");
    }
    let _ = Command::new("kill")
        .args(["-INT", &srv2.id().to_string()])
        .status();
    let _ = srv2.wait();
}
