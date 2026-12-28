use crate::backend::{DriveStore, ManifestEntry};
use async_trait::async_trait;
use nfsserve::nfs::{
    fattr3, fileid3, filename3, ftype3, nfspath3, nfsstat3, nfstime3, sattr3, set_atime,
    set_mode3, set_mtime, set_size3, specdata3,
};
use nfsserve::vfs::{DirEntry, NFSFileSystem, ReadDirResult, VFSCapabilities};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, RwLock};
use tracing::{debug, error, warn};

const ROOT_ID: fileid3 = 1;
const VIDEO_MIRROR_FLAG: fileid3 = 1 << 62;
const VIDEOS_ROOT_ID: fileid3 = ROOT_ID | VIDEO_MIRROR_FLAG;
const VIDEOS_DIR_NAME: &str = ".videos";
const FLUSH_DEBOUNCE_WRITE_MS: u64 = 350;
const FLUSH_DEBOUNCE_CREATE_MS: u64 = 1500;

fn now_nfstime() -> nfstime3 {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    nfstime3 {
        seconds: d.as_secs() as u32,
        nseconds: d.subsec_nanos(),
    }
}

fn nfstime_from_secs(secs: u64) -> nfstime3 {
    nfstime3 {
        seconds: secs as u32,
        nseconds: 0,
    }
}

#[inline]
fn is_video_mirror(id: fileid3) -> bool {
    (id & VIDEO_MIRROR_FLAG) != 0
}

#[inline]
fn real_id_of(id: fileid3) -> fileid3 {
    id & !VIDEO_MIRROR_FLAG
}

/// Ephemeral macOS Finder metadata files stored in RAM without encoding to video.
fn is_macos_sidecar(name: &str) -> bool {
    name == ".DS_Store"
        || name.starts_with("._")
        || name == ".Spotlight-V100"
        || name == ".Trashes"
        || name == ".fseventsd"
        || name == ".TemporaryItems"
}

struct DirState {
    children: BTreeMap<String, fileid3>,
    mode: u32,
    mtime: nfstime3,
    atime: nfstime3,
}

struct FileState {
    size: u64,
    mp4_size: u64,
    mode: u32,
    mtime: nfstime3,
    atime: nfstime3,
    /// True for macOS Finder sidecar files (.DS_Store, ._*) kept lightweight in RAM.
    ephemeral: bool,
    /// True once persisted to the video backend & manifest.
    persisted: bool,
    /// True while unencoded writes sit in `staging`.
    dirty: bool,
    /// Monotonic counter to coalesce multi-chunk NFS writes into a single video encode.
    write_gen: u64,
    /// Staging buffer during active writes (or full RAM backing for ephemeral Finder files).
    staging: Option<Vec<u8>>,
    /// Per-file serialization lock for video encode flushes.
    flush_lock: Arc<AsyncMutex<()>>,
}

enum NodeKind {
    Dir(DirState),
    File(FileState),
}

struct Node {
    id: fileid3,
    parent: fileid3,
    name: String,
    kind: NodeKind,
}

struct FsTree {
    nodes: HashMap<fileid3, Node>,
}

impl FsTree {
    fn new(now: nfstime3) -> Self {
        let mut nodes = HashMap::new();
        nodes.insert(
            ROOT_ID,
            Node {
                id: ROOT_ID,
                parent: ROOT_ID,
                name: String::new(),
                kind: NodeKind::Dir(DirState {
                    children: BTreeMap::new(),
                    mode: 0o755,
                    mtime: now,
                    atime: now,
                }),
            },
        );
        Self { nodes }
    }

    fn rel_path(&self, id: fileid3) -> Option<String> {
        let mut parts = Vec::new();
        let mut cur = id;
        while cur != ROOT_ID {
            let node = self.nodes.get(&cur)?;
            parts.push(node.name.as_str());
            if node.parent == cur {
                break;
            }
            cur = node.parent;
        }
        parts.reverse();
        Some(parts.join("/"))
    }

    fn is_descendant(&self, ancestor: fileid3, mut candidate: fileid3) -> bool {
        loop {
            if candidate == ancestor {
                return true;
            }
            if candidate == ROOT_ID {
                return false;
            }
            let Some(node) = self.nodes.get(&candidate) else {
                return false;
            };
            if node.parent == candidate {
                return false;
            }
            candidate = node.parent;
        }
    }
}

pub struct YtDriveVfs {
    store: Arc<DriveStore>,
    tree: Arc<RwLock<FsTree>>,
    next_id: AtomicU64,
    uid: u32,
    gid: u32,
}

impl YtDriveVfs {
    pub async fn new(store: Arc<DriveStore>) -> Arc<Self> {
        let now = now_nfstime();
        let uid = unsafe { libc::getuid() };
        let gid = unsafe { libc::getgid() };

        let vfs = Arc::new(Self {
            store: store.clone(),
            tree: Arc::new(RwLock::new(FsTree::new(now))),
            next_id: AtomicU64::new(ROOT_ID + 1),
            uid,
            gid,
        });

        let manifest = store.snapshot_manifest().await;
        vfs.hydrate_from_manifest(manifest).await;
        vfs
    }

    async fn hydrate_from_manifest(&self, manifest: crate::backend::ManifestData) {
        let mut tree = self.tree.write().await;
        let now = now_nfstime();

        for dir_path in &manifest.directories {
            let _ = self.ensure_dir_path_locked(&mut tree, dir_path, now);
        }

        for (rel_path, entry) in manifest.files {
            self.insert_manifest_file_locked(&mut tree, &rel_path, &entry, now);
        }
    }

    fn alloc_id(&self) -> fileid3 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn ensure_dir_path_locked(
        &self,
        tree: &mut FsTree,
        rel_path: &str,
        now: nfstime3,
    ) -> fileid3 {
        let mut cur = ROOT_ID;
        for seg in rel_path.split('/').filter(|s| !s.is_empty()) {
            let existing = match tree.nodes.get(&cur) {
                Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) => d.children.get(seg).copied(),
                _ => None,
            };
            if let Some(child_id) = existing {
                cur = child_id;
            } else {
                let new_id = self.alloc_id();
                tree.nodes.insert(
                    new_id,
                    Node {
                        id: new_id,
                        parent: cur,
                        name: seg.to_string(),
                        kind: NodeKind::Dir(DirState {
                            children: BTreeMap::new(),
                            mode: 0o755,
                            mtime: now,
                            atime: now,
                        }),
                    },
                );
                if let Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) = tree.nodes.get_mut(&cur)
                {
                    d.children.insert(seg.to_string(), new_id);
                }
                cur = new_id;
            }
        }
        cur
    }

    fn insert_manifest_file_locked(
        &self,
        tree: &mut FsTree,
        rel_path: &str,
        entry: &ManifestEntry,
        now: nfstime3,
    ) {
        let parts: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
        let Some((&filename, parent_parts)) = parts.split_last() else {
            return;
        };
        let parent_dir_path = parent_parts.join("/");
        let parent_id = if parent_dir_path.is_empty() {
            ROOT_ID
        } else {
            self.ensure_dir_path_locked(tree, &parent_dir_path, now)
        };

        let id = self.alloc_id();
        let mtime = nfstime_from_secs(entry.mtime_secs);
        tree.nodes.insert(
            id,
            Node {
                id,
                parent: parent_id,
                name: filename.to_string(),
                kind: NodeKind::File(FileState {
                    size: entry.size,
                    mp4_size: entry.mp4_size,
                    mode: entry.mode,
                    mtime,
                    atime: mtime,
                    ephemeral: false,
                    persisted: true,
                    dirty: false,
                    write_gen: 0,
                    staging: None,
                    flush_lock: Arc::new(AsyncMutex::new(())),
                }),
            },
        );
        if let Some(Node {
            kind: NodeKind::Dir(d),
            ..
        }) = tree.nodes.get_mut(&parent_id)
        {
            d.children.insert(filename.to_string(), id);
        }
    }

    fn make_fattr(&self, fileid: fileid3, ftype: ftype3, mode: u32, nlink: u32, size: u64, mtime: nfstime3, atime: nfstime3) -> fattr3 {
        fattr3 {
            ftype,
            mode,
            nlink,
            uid: self.uid,
            gid: self.gid,
            size,
            used: size,
            rdev: specdata3 {
                specdata1: 0,
                specdata2: 0,
            },
            fsid: 1,
            fileid,
            atime,
            mtime,
            ctime: mtime,
        }
    }

    fn attr_for_node(&self, node: &Node, video_mirror: bool) -> fattr3 {
        let fid = if video_mirror {
            node.id | VIDEO_MIRROR_FLAG
        } else {
            node.id
        };
        match &node.kind {
            NodeKind::Dir(d) => {
                let mode = if video_mirror { 0o555 } else { d.mode };
                self.make_fattr(fid, ftype3::NF3DIR, mode, 2, 4096, d.mtime, d.atime)
            }
            NodeKind::File(f) => {
                if video_mirror {
                    self.make_fattr(fid, ftype3::NF3REG, 0o444, 1, f.mp4_size, f.mtime, f.atime)
                } else {
                    self.make_fattr(fid, ftype3::NF3REG, f.mode, 1, f.size, f.mtime, f.atime)
                }
            }
        }
    }

    /// Flush a single dirty file to the video backend (serialised per-file).
    pub async fn flush_file(&self, id: fileid3) -> Result<(), nfsstat3> {
        let flush_lock = {
            let tree = self.tree.read().await;
            let Some(node) = tree.nodes.get(&id) else {
                return Ok(());
            };
            match &node.kind {
                NodeKind::File(f) if f.dirty && !f.ephemeral => f.flush_lock.clone(),
                _ => return Ok(()),
            }
        };

        let _serial = flush_lock.lock().await;

        let snapshot = {
            let tree = self.tree.read().await;
            let Some(node) = tree.nodes.get(&id) else {
                return Ok(());
            };
            let rel_path = tree.rel_path(id).ok_or(nfsstat3::NFS3ERR_NOENT)?;
            match &node.kind {
                NodeKind::File(f) if f.dirty && !f.ephemeral => {
                    let bytes = f.staging.clone().unwrap_or_default();
                    Some((rel_path, bytes, f.mode, f.write_gen))
                }
                _ => None,
            }
        };

        let Some((rel_path, bytes, mode, gen_before)) = snapshot else {
            return Ok(());
        };

        let entry = self
            .store
            .put_file(&rel_path, &bytes, mode)
            .await
            .map_err(|e| {
                error!("failed encoding/storing {rel_path}: {e:#}");
                nfsstat3::NFS3ERR_IO
            })?;

        let mut tree = self.tree.write().await;
        if let Some(Node {
            kind: NodeKind::File(f),
            ..
        }) = tree.nodes.get_mut(&id)
        {
            f.mp4_size = entry.mp4_size;
            f.persisted = true;
            if f.write_gen == gen_before {
                f.dirty = false;
                f.staging = None;
            }
        }
        Ok(())
    }

    /// Flush every dirty file across the filesystem (used before `.videos/` inspection and unmount).
    pub async fn flush_all_dirty(&self) {
        let dirty_ids: Vec<fileid3> = {
            let tree = self.tree.read().await;
            tree.nodes
                .values()
                .filter_map(|n| match &n.kind {
                    NodeKind::File(f) if f.dirty && !f.ephemeral => Some(n.id),
                    _ => None,
                })
                .collect()
        };

        for id in dirty_ids {
            if let Err(e) = self.flush_file(id).await {
                warn!("flush_all_dirty: failed flushing file id {id}: {e:?}");
            }
        }
    }

    fn schedule_debounced_flush(vfs: Arc<Self>, id: fileid3, expected_gen: u64, delay_ms: u64) {
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            let should_flush = {
                let tree = vfs.tree.read().await;
                match tree.nodes.get(&id) {
                    Some(Node {
                        kind: NodeKind::File(f),
                        ..
                    }) => f.dirty && !f.ephemeral && f.write_gen == expected_gen,
                    _ => false,
                }
            };
            if should_flush {
                let _ = vfs.flush_file(id).await;
            }
        });
    }
}

/// Thin wrapper holding `Arc<YtDriveVfs>` so `NFSFileSystem` methods can spawn debounced
/// background flush tasks cleanly while keeping `NFSTcpListener::bind` ergonomic.
#[derive(Clone)]
pub struct YtDriveNfs {
    pub inner: Arc<YtDriveVfs>,
}

impl YtDriveNfs {
    pub fn new(inner: Arc<YtDriveVfs>) -> Self {
        Self { inner }
    }
}

fn paginate_entries(
    all: Vec<DirEntry>,
    start_after: fileid3,
    max_entries: usize,
) -> ReadDirResult {
    let start_idx = if start_after == 0 {
        0
    } else {
        match all.iter().position(|e| e.fileid == start_after) {
            Some(pos) => pos + 1,
            None => {
                return ReadDirResult {
                    entries: Vec::new(),
                    end: true,
                };
            }
        }
    };

    if start_idx >= all.len() {
        return ReadDirResult {
            entries: Vec::new(),
            end: true,
        };
    }

    let limit = max_entries.max(1);
    let end_idx = (start_idx + limit).min(all.len());
    let end = end_idx >= all.len();
    let entries = all.into_iter().skip(start_idx).take(limit).collect();

    ReadDirResult { entries, end }
}

#[async_trait]
impl NFSFileSystem for YtDriveNfs {
    fn capabilities(&self) -> VFSCapabilities {
        VFSCapabilities::ReadWrite
    }

    fn root_dir(&self) -> fileid3 {
        ROOT_ID
    }

    async fn lookup(&self, dirid: fileid3, filename: &filename3) -> Result<fileid3, nfsstat3> {
        let name = std::str::from_utf8(filename.as_ref()).map_err(|_| nfsstat3::NFS3ERR_NOENT)?;
        debug!("lookup(dir={dirid}, name={name:?})");

        if is_video_mirror(dirid) {
            self.inner.flush_all_dirty().await;
            let real_dir = real_id_of(dirid);
            let tree = self.inner.tree.read().await;
            let parent_node = tree.nodes.get(&real_dir).ok_or(nfsstat3::NFS3ERR_NOENT)?;

            if name == "." {
                return Ok(dirid);
            }
            if name == ".." {
                return if dirid == VIDEOS_ROOT_ID {
                    Ok(ROOT_ID)
                } else {
                    Ok(parent_node.parent | VIDEO_MIRROR_FLAG)
                };
            }

            let NodeKind::Dir(d) = &parent_node.kind else {
                return Err(nfsstat3::NFS3ERR_NOTDIR);
            };

            // Direct subdirectory match in `.videos/`
            if let Some(&cid) = d.children.get(name) {
                if let Some(Node {
                    kind: NodeKind::Dir(_),
                    ..
                }) = tree.nodes.get(&cid)
                {
                    return Ok(cid | VIDEO_MIRROR_FLAG);
                }
            }
            // Encoded video match: `<filename>.mp4` -> real file `<filename>`
            if let Some(base) = name.strip_suffix(".mp4") {
                if let Some(&cid) = d.children.get(base) {
                    if let Some(Node {
                        kind: NodeKind::File(f),
                        ..
                    }) = tree.nodes.get(&cid)
                    {
                        if !f.ephemeral && f.persisted {
                            return Ok(cid | VIDEO_MIRROR_FLAG);
                        }
                    }
                }
            }
            return Err(nfsstat3::NFS3ERR_NOENT);
        }

        if dirid == ROOT_ID && name == VIDEOS_DIR_NAME {
            return Ok(VIDEOS_ROOT_ID);
        }

        let tree = self.inner.tree.read().await;
        let parent_node = tree.nodes.get(&dirid).ok_or(nfsstat3::NFS3ERR_NOENT)?;
        if name == "." {
            return Ok(dirid);
        }
        if name == ".." {
            return Ok(parent_node.parent);
        }
        let NodeKind::Dir(d) = &parent_node.kind else {
            return Err(nfsstat3::NFS3ERR_NOTDIR);
        };
        d.children
            .get(name)
            .copied()
            .ok_or(nfsstat3::NFS3ERR_NOENT)
    }

    async fn getattr(&self, id: fileid3) -> Result<fattr3, nfsstat3> {
        let mirror = is_video_mirror(id);
        if mirror {
            self.inner.flush_all_dirty().await;
        }
        let real_id = real_id_of(id);
        let tree = self.inner.tree.read().await;
        let node = tree.nodes.get(&real_id).ok_or(nfsstat3::NFS3ERR_NOENT)?;
        Ok(self.inner.attr_for_node(node, mirror))
    }

    async fn setattr(&self, id: fileid3, setattr: sattr3) -> Result<fattr3, nfsstat3> {
        if is_video_mirror(id) {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }

        let mut need_flush = false;
        let mut schedule_gen: Option<(u64, u64)> = None;
        let mut need_load_before_truncate: Option<(String, u64)> = None;

        // Check if we are truncating a persisted, non-staged file to a non-zero size
        if let set_size3::size(new_size) = setattr.size {
            if new_size > 0 {
                let tree = self.inner.tree.read().await;
                if let Some(node) = tree.nodes.get(&id) {
                    if let NodeKind::File(f) = &node.kind {
                        if !f.ephemeral && f.persisted && f.staging.is_none() {
                            if let Some(rel) = tree.rel_path(id) {
                                need_load_before_truncate = Some((rel, new_size));
                            }
                        }
                    }
                }
            }
        }

        let preloaded = if let Some((rel, _)) = need_load_before_truncate {
            Some(
                self.inner
                    .store
                    .read_file(&rel)
                    .await
                    .map_err(|_| nfsstat3::NFS3ERR_IO)?
                    .as_ref()
                    .clone(),
            )
        } else {
            None
        };

        let attr = {
            let mut tree = self.inner.tree.write().await;
            let node = tree.nodes.get_mut(&id).ok_or(nfsstat3::NFS3ERR_NOENT)?;
            let now = now_nfstime();

            match &mut node.kind {
                NodeKind::Dir(d) => {
                    if let set_mode3::mode(m) = setattr.mode {
                        d.mode = m & 0o7777;
                    }
                    match setattr.mtime {
                        set_mtime::DONT_CHANGE => {}
                        set_mtime::SET_TO_SERVER_TIME => d.mtime = now,
                        set_mtime::SET_TO_CLIENT_TIME(t) => d.mtime = t,
                    }
                    match setattr.atime {
                        set_atime::DONT_CHANGE => {}
                        set_atime::SET_TO_SERVER_TIME => d.atime = now,
                        set_atime::SET_TO_CLIENT_TIME(t) => d.atime = t,
                    }
                }
                NodeKind::File(f) => {
                    if let set_mode3::mode(m) = setattr.mode {
                        f.mode = m & 0o7777;
                    }
                    if let set_size3::size(new_size) = setattr.size {
                        let new_len = new_size as usize;
                        if f.staging.is_none() {
                            f.staging = Some(preloaded.unwrap_or_default());
                        }
                        if let Some(buf) = &mut f.staging {
                            buf.resize(new_len, 0);
                        }
                        f.size = new_size;
                        f.mtime = now;
                        if !f.ephemeral {
                            f.dirty = true;
                            f.write_gen = f.write_gen.wrapping_add(1);
                            // Always debounce setattr(size): macOS Finder preallocates files with
                            // ftruncate(size) BEFORE writing any bytes — flushing synchronously here
                            // would upload a zero-filled dummy video before write() even begins!
                            schedule_gen = Some((f.write_gen, FLUSH_DEBOUNCE_CREATE_MS));
                        }
                    }
                    match setattr.mtime {
                        set_mtime::DONT_CHANGE => {}
                        set_mtime::SET_TO_SERVER_TIME => {
                            f.mtime = now;
                            if f.dirty && !f.ephemeral && f.size > 0 {
                                need_flush = true;
                            }
                        }
                        set_mtime::SET_TO_CLIENT_TIME(t) => {
                            f.mtime = t;
                            if f.dirty && !f.ephemeral && f.size > 0 {
                                need_flush = true;
                            }
                        }
                    }
                    match setattr.atime {
                        set_atime::DONT_CHANGE => {}
                        set_atime::SET_TO_SERVER_TIME => f.atime = now,
                        set_atime::SET_TO_CLIENT_TIME(t) => f.atime = t,
                    }
                }
            }
            self.inner.attr_for_node(node, false)
        };

        if need_flush {
            self.inner.flush_file(id).await?;
        } else if let Some((wgen, delay_ms)) = schedule_gen {
            YtDriveVfs::schedule_debounced_flush(self.inner.clone(), id, wgen, delay_ms);
        }

        Ok(attr)
    }

    async fn read(&self, id: fileid3, offset: u64, count: u32) -> Result<(Vec<u8>, bool), nfsstat3> {
        // Virtual `.videos/<path>.mp4` read: stream raw encoded MP4 bytes.
        if is_video_mirror(id) {
            self.inner.flush_all_dirty().await;
            let real_id = real_id_of(id);
            let rel_path = {
                let tree = self.inner.tree.read().await;
                let node = tree.nodes.get(&real_id).ok_or(nfsstat3::NFS3ERR_NOENT)?;
                if !matches!(node.kind, NodeKind::File(_)) {
                    return Err(nfsstat3::NFS3ERR_ISDIR);
                }
                tree.rel_path(real_id).ok_or(nfsstat3::NFS3ERR_NOENT)?
            };
            let mp4 = self
                .inner
                .store
                .read_video_mp4(&rel_path)
                .await
                .map_err(|_| nfsstat3::NFS3ERR_IO)?;
            let start = offset as usize;
            if start >= mp4.len() {
                return Ok((Vec::new(), true));
            }
            let end = start.saturating_add(count as usize).min(mp4.len());
            let eof = end >= mp4.len();
            return Ok((mp4[start..end].to_vec(), eof));
        }

        // Flush dirty file first so video encoding completes before read-back
        // (and so `--no-cache` reads genuinely decode back from the H.264 video frames).
        let is_dirty_real = {
            let tree = self.inner.tree.read().await;
            let node = tree.nodes.get(&id).ok_or(nfsstat3::NFS3ERR_NOENT)?;
            match &node.kind {
                NodeKind::Dir(_) => return Err(nfsstat3::NFS3ERR_ISDIR),
                NodeKind::File(f) => f.dirty && !f.ephemeral,
            }
        };
        if is_dirty_real {
            self.inner.flush_file(id).await?;
        }

        // Fast path for ephemeral macOS sidecars or still-staged files; otherwise read via DriveStore.
        let maybe_direct = {
            let tree = self.inner.tree.read().await;
            let node = tree.nodes.get(&id).ok_or(nfsstat3::NFS3ERR_NOENT)?;
            let NodeKind::File(f) = &node.kind else {
                return Err(nfsstat3::NFS3ERR_ISDIR);
            };
            if f.ephemeral {
                let buf = f.staging.as_deref().unwrap_or(&[]);
                let start = offset as usize;
                if start >= buf.len() {
                    Some((Vec::new(), true))
                } else {
                    let end = start.saturating_add(count as usize).min(buf.len());
                    Some((buf[start..end].to_vec(), end >= buf.len()))
                }
            } else if let Some(buf) = &f.staging {
                let start = offset as usize;
                if start >= buf.len() {
                    Some((Vec::new(), true))
                } else {
                    let end = start.saturating_add(count as usize).min(buf.len());
                    Some((buf[start..end].to_vec(), end >= buf.len()))
                }
            } else if !f.persisted {
                Some((Vec::new(), true))
            } else {
                None
            }
        };

        if let Some(res) = maybe_direct {
            return Ok(res);
        }

        let rel_path = {
            let tree = self.inner.tree.read().await;
            tree.rel_path(id).ok_or(nfsstat3::NFS3ERR_NOENT)?
        };

        let bytes = self
            .inner
            .store
            .read_file(&rel_path)
            .await
            .map_err(|e| {
                error!("failed reading/decoding {rel_path}: {e:#}");
                nfsstat3::NFS3ERR_IO
            })?;

        let start = offset as usize;
        if start >= bytes.len() {
            return Ok((Vec::new(), true));
        }
        let end = start.saturating_add(count as usize).min(bytes.len());
        let eof = end >= bytes.len();
        Ok((bytes[start..end].to_vec(), eof))
    }

    async fn write(&self, id: fileid3, offset: u64, data: &[u8]) -> Result<fattr3, nfsstat3> {
        if is_video_mirror(id) {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }

        // If writing to an already-persisted file without an active staging buffer, load current
        // bytes first so partial/random-offset writes preserve untouched regions.
        let need_preload = {
            let tree = self.inner.tree.read().await;
            let node = tree.nodes.get(&id).ok_or(nfsstat3::NFS3ERR_NOENT)?;
            match &node.kind {
                NodeKind::Dir(_) => return Err(nfsstat3::NFS3ERR_ISDIR),
                NodeKind::File(f) => {
                    if !f.ephemeral && f.persisted && f.staging.is_none() {
                        Some(tree.rel_path(id).ok_or(nfsstat3::NFS3ERR_NOENT)?)
                    } else {
                        None
                    }
                }
            }
        };

        let preloaded = if let Some(rel) = need_preload {
            Some(
                self.inner
                    .store
                    .read_file(&rel)
                    .await
                    .map_err(|_| nfsstat3::NFS3ERR_IO)?
                    .as_ref()
                    .clone(),
            )
        } else {
            None
        };

        let (attr, schedule_gen) = {
            let mut tree = self.inner.tree.write().await;
            let node = tree.nodes.get_mut(&id).ok_or(nfsstat3::NFS3ERR_NOENT)?;
            let NodeKind::File(f) = &mut node.kind else {
                return Err(nfsstat3::NFS3ERR_ISDIR);
            };

            if f.staging.is_none() {
                f.staging = Some(preloaded.unwrap_or_default());
            }
            let buf = f.staging.as_mut().unwrap();
            let start = offset as usize;
            let end = start.saturating_add(data.len());
            if end > buf.len() {
                buf.resize(end, 0);
            }
            buf[start..end].copy_from_slice(data);

            f.size = buf.len() as u64;
            f.mtime = now_nfstime();

            let wgen = if f.ephemeral {
                None
            } else {
                f.dirty = true;
                f.write_gen = f.write_gen.wrapping_add(1);
                Some(f.write_gen)
            };

            (self.inner.attr_for_node(node, false), wgen)
        };

        if let Some(wgen) = schedule_gen {
            YtDriveVfs::schedule_debounced_flush(
                self.inner.clone(),
                id,
                wgen,
                FLUSH_DEBOUNCE_WRITE_MS,
            );
        }

        Ok(attr)
    }

    async fn create(
        &self,
        dirid: fileid3,
        filename: &filename3,
        attr: sattr3,
    ) -> Result<(fileid3, fattr3), nfsstat3> {
        if is_video_mirror(dirid) {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }
        let name = std::str::from_utf8(filename.as_ref()).map_err(|_| nfsstat3::NFS3ERR_INVAL)?;
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(nfsstat3::NFS3ERR_INVAL);
        }
        if dirid == ROOT_ID && name == VIDEOS_DIR_NAME {
            return Err(nfsstat3::NFS3ERR_EXIST);
        }

        let mode = match attr.mode {
            set_mode3::mode(m) => m & 0o7777,
            set_mode3::Void => 0o644,
        };
        let now = now_nfstime();
        let ephemeral = is_macos_sidecar(name);

        let (id, fattr, schedule_gen) = {
            let mut tree = self.inner.tree.write().await;
            let existing = match tree.nodes.get(&dirid) {
                Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) => d.children.get(name).copied(),
                Some(_) => return Err(nfsstat3::NFS3ERR_NOTDIR),
                None => return Err(nfsstat3::NFS3ERR_NOENT),
            };

            if let Some(eid) = existing {
                let node = tree.nodes.get_mut(&eid).ok_or(nfsstat3::NFS3ERR_NOENT)?;
                let NodeKind::File(f) = &mut node.kind else {
                    return Err(nfsstat3::NFS3ERR_ISDIR);
                };
                if let set_size3::size(sz) = attr.size {
                    f.staging = Some(vec![0u8; sz as usize]);
                    f.size = sz;
                } else {
                    f.staging = Some(Vec::new());
                    f.size = 0;
                }
                f.mode = mode;
                f.mtime = now;
                let wgen = if f.ephemeral {
                    None
                } else {
                    f.dirty = true;
                    f.write_gen = f.write_gen.wrapping_add(1);
                    Some(f.write_gen)
                };
                (eid, self.inner.attr_for_node(node, false), wgen)
            } else {
                let new_id = self.inner.alloc_id();
                let init_size = match attr.size {
                    set_size3::size(sz) => sz,
                    set_size3::Void => 0,
                };
                let write_gen = if ephemeral { 0 } else { 1 };
                let node = Node {
                    id: new_id,
                    parent: dirid,
                    name: name.to_string(),
                    kind: NodeKind::File(FileState {
                        size: init_size,
                        mp4_size: 0,
                        mode,
                        mtime: now,
                        atime: now,
                        ephemeral,
                        persisted: false,
                        dirty: !ephemeral,
                        write_gen,
                        staging: Some(vec![0u8; init_size as usize]),
                        flush_lock: Arc::new(AsyncMutex::new(())),
                    }),
                };
                let fattr = self.inner.attr_for_node(&node, false);
                tree.nodes.insert(new_id, node);
                if let Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) = tree.nodes.get_mut(&dirid)
                {
                    d.children.insert(name.to_string(), new_id);
                    d.mtime = now;
                }
                (new_id, fattr, if ephemeral { None } else { Some(write_gen) })
            }
        };

        if let Some(wgen) = schedule_gen {
            YtDriveVfs::schedule_debounced_flush(
                self.inner.clone(),
                id,
                wgen,
                FLUSH_DEBOUNCE_CREATE_MS,
            );
        }

        Ok((id, fattr))
    }

    async fn create_exclusive(
        &self,
        dirid: fileid3,
        filename: &filename3,
    ) -> Result<fileid3, nfsstat3> {
        if is_video_mirror(dirid) {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }
        let name = std::str::from_utf8(filename.as_ref()).map_err(|_| nfsstat3::NFS3ERR_INVAL)?;
        {
            let tree = self.inner.tree.read().await;
            let parent = tree.nodes.get(&dirid).ok_or(nfsstat3::NFS3ERR_NOENT)?;
            let NodeKind::Dir(d) = &parent.kind else {
                return Err(nfsstat3::NFS3ERR_NOTDIR);
            };
            if d.children.contains_key(name) || (dirid == ROOT_ID && name == VIDEOS_DIR_NAME) {
                return Err(nfsstat3::NFS3ERR_EXIST);
            }
        }
        let (id, _) = self.create(dirid, filename, sattr3::default()).await?;
        Ok(id)
    }

    async fn mkdir(
        &self,
        dirid: fileid3,
        dirname: &filename3,
    ) -> Result<(fileid3, fattr3), nfsstat3> {
        if is_video_mirror(dirid) {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }
        let name = std::str::from_utf8(dirname.as_ref()).map_err(|_| nfsstat3::NFS3ERR_INVAL)?;
        if name.is_empty() || name == "." || name == ".." || name.contains('/') {
            return Err(nfsstat3::NFS3ERR_INVAL);
        }
        if dirid == ROOT_ID && name == VIDEOS_DIR_NAME {
            return Err(nfsstat3::NFS3ERR_EXIST);
        }

        let now = now_nfstime();
        let (new_id, fattr, rel_path) = {
            let mut tree = self.inner.tree.write().await;
            let parent = tree.nodes.get(&dirid).ok_or(nfsstat3::NFS3ERR_NOENT)?;
            let NodeKind::Dir(d) = &parent.kind else {
                return Err(nfsstat3::NFS3ERR_NOTDIR);
            };
            if d.children.contains_key(name) {
                return Err(nfsstat3::NFS3ERR_EXIST);
            }

            let new_id = self.inner.alloc_id();
            let node = Node {
                id: new_id,
                parent: dirid,
                name: name.to_string(),
                kind: NodeKind::Dir(DirState {
                    children: BTreeMap::new(),
                    mode: 0o755,
                    mtime: now,
                    atime: now,
                }),
            };
            let fattr = self.inner.attr_for_node(&node, false);
            tree.nodes.insert(new_id, node);
            if let Some(Node {
                kind: NodeKind::Dir(d),
                ..
            }) = tree.nodes.get_mut(&dirid)
            {
                d.children.insert(name.to_string(), new_id);
                d.mtime = now;
            }
            let rel_path = tree.rel_path(new_id).unwrap_or_default();
            (new_id, fattr, rel_path)
        };

        if !is_macos_sidecar(name) && !rel_path.is_empty() {
            let _ = self.inner.store.record_directory(&rel_path).await;
        }

        Ok((new_id, fattr))
    }

    async fn remove(&self, dirid: fileid3, filename: &filename3) -> Result<(), nfsstat3> {
        if is_video_mirror(dirid) {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }
        let name = std::str::from_utf8(filename.as_ref()).map_err(|_| nfsstat3::NFS3ERR_NOENT)?;
        if dirid == ROOT_ID && name == VIDEOS_DIR_NAME {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }

        let (removed_rel, is_dir, ephemeral) = {
            let mut tree = self.inner.tree.write().await;
            let target_id = match tree.nodes.get(&dirid) {
                Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) => d.children.get(name).copied().ok_or(nfsstat3::NFS3ERR_NOENT)?,
                Some(_) => return Err(nfsstat3::NFS3ERR_NOTDIR),
                None => return Err(nfsstat3::NFS3ERR_NOENT),
            };

            let (is_dir, ephemeral) = match tree.nodes.get(&target_id) {
                Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) => {
                    if !d.children.is_empty() {
                        return Err(nfsstat3::NFS3ERR_NOTEMPTY);
                    }
                    (true, is_macos_sidecar(name))
                }
                Some(Node {
                    kind: NodeKind::File(f),
                    ..
                }) => (false, f.ephemeral),
                None => return Err(nfsstat3::NFS3ERR_NOENT),
            };

            let rel = tree.rel_path(target_id).unwrap_or_default();
            if let Some(Node {
                kind: NodeKind::Dir(d),
                ..
            }) = tree.nodes.get_mut(&dirid)
            {
                d.children.remove(name);
                d.mtime = now_nfstime();
            }
            tree.nodes.remove(&target_id);
            (rel, is_dir, ephemeral)
        };

        if !ephemeral && !removed_rel.is_empty() {
            if is_dir {
                let _ = self.inner.store.remove_directory(&removed_rel).await;
            } else {
                let _ = self.inner.store.delete_file(&removed_rel).await;
            }
        }
        Ok(())
    }

    async fn rename(
        &self,
        from_dirid: fileid3,
        from_filename: &filename3,
        to_dirid: fileid3,
        to_filename: &filename3,
    ) -> Result<(), nfsstat3> {
        if is_video_mirror(from_dirid) || is_video_mirror(to_dirid) {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }
        let from_name =
            std::str::from_utf8(from_filename.as_ref()).map_err(|_| nfsstat3::NFS3ERR_INVAL)?;
        let to_name =
            std::str::from_utf8(to_filename.as_ref()).map_err(|_| nfsstat3::NFS3ERR_INVAL)?;
        if to_name.is_empty() || to_name == "." || to_name == ".." || to_name.contains('/') {
            return Err(nfsstat3::NFS3ERR_INVAL);
        }
        if (from_dirid == ROOT_ID && from_name == VIDEOS_DIR_NAME)
            || (to_dirid == ROOT_ID && to_name == VIDEOS_DIR_NAME)
        {
            return Err(nfsstat3::NFS3ERR_ROFS);
        }

        // Flush any pending dirty writes on the source file before moving its manifest path.
        let src_id_opt = {
            let tree = self.inner.tree.read().await;
            match tree.nodes.get(&from_dirid) {
                Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) => d.children.get(from_name).copied(),
                _ => None,
            }
        };
        if let Some(src_id) = src_id_opt {
            self.inner.flush_file(src_id).await?;
        }

        let (old_rel, new_rel, is_dir, was_ephemeral, overwritten_rel) = {
            let mut tree = self.inner.tree.write().await;
            let src_id = match tree.nodes.get(&from_dirid) {
                Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) => d
                    .children
                    .get(from_name)
                    .copied()
                    .ok_or(nfsstat3::NFS3ERR_NOENT)?,
                Some(_) => return Err(nfsstat3::NFS3ERR_NOTDIR),
                None => return Err(nfsstat3::NFS3ERR_NOENT),
            };

            let (is_dir, was_ephemeral) = match tree.nodes.get(&src_id) {
                Some(Node {
                    kind: NodeKind::Dir(_),
                    ..
                }) => (true, is_macos_sidecar(from_name)),
                Some(Node {
                    kind: NodeKind::File(f),
                    ..
                }) => (false, f.ephemeral),
                None => return Err(nfsstat3::NFS3ERR_NOENT),
            };

            if is_dir && tree.is_descendant(src_id, to_dirid) {
                return Err(nfsstat3::NFS3ERR_INVAL);
            }

            let existing_dst = match tree.nodes.get(&to_dirid) {
                Some(Node {
                    kind: NodeKind::Dir(d),
                    ..
                }) => d.children.get(to_name).copied(),
                Some(_) => return Err(nfsstat3::NFS3ERR_NOTDIR),
                None => return Err(nfsstat3::NFS3ERR_NOENT),
            };

            if existing_dst == Some(src_id) {
                return Ok(());
            }

            let mut overwritten_rel = None;
            if let Some(dst_id) = existing_dst {
                match tree.nodes.get(&dst_id) {
                    Some(Node {
                        kind: NodeKind::Dir(d),
                        ..
                    }) => {
                        if !is_dir {
                            return Err(nfsstat3::NFS3ERR_ISDIR);
                        }
                        if !d.children.is_empty() {
                            return Err(nfsstat3::NFS3ERR_NOTEMPTY);
                        }
                        tree.nodes.remove(&dst_id);
                    }
                    Some(Node {
                        kind: NodeKind::File(f),
                        ..
                    }) => {
                        if is_dir {
                            return Err(nfsstat3::NFS3ERR_NOTDIR);
                        }
                        if !f.ephemeral {
                            overwritten_rel = tree.rel_path(dst_id);
                        }
                        tree.nodes.remove(&dst_id);
                    }
                    None => {}
                }
            }

            let old_rel = tree.rel_path(src_id).unwrap_or_default();
            let now = now_nfstime();

            if let Some(Node {
                kind: NodeKind::Dir(d),
                ..
            }) = tree.nodes.get_mut(&from_dirid)
            {
                d.children.remove(from_name);
                d.mtime = now;
            }
            if let Some(node) = tree.nodes.get_mut(&src_id) {
                node.parent = to_dirid;
                node.name = to_name.to_string();
                if let NodeKind::File(f) = &mut node.kind {
                    f.ephemeral = is_macos_sidecar(to_name);
                }
            }
            if let Some(Node {
                kind: NodeKind::Dir(d),
                ..
            }) = tree.nodes.get_mut(&to_dirid)
            {
                d.children.insert(to_name.to_string(), src_id);
                d.mtime = now;
            }

            let new_rel = tree.rel_path(src_id).unwrap_or_default();
            (old_rel, new_rel, is_dir, was_ephemeral, overwritten_rel)
        };

        if let Some(ov) = overwritten_rel {
            let _ = self.inner.store.delete_file(&ov).await;
        }
        if !was_ephemeral && !old_rel.is_empty() && !new_rel.is_empty() {
            let _ = self
                .inner
                .store
                .rename_path(&old_rel, &new_rel, is_dir)
                .await;
        }
        Ok(())
    }

    async fn readdir(
        &self,
        dirid: fileid3,
        start_after: fileid3,
        max_entries: usize,
    ) -> Result<ReadDirResult, nfsstat3> {
        let mirror = is_video_mirror(dirid);
        if mirror {
            self.inner.flush_all_dirty().await;
        }
        let real_dir = real_id_of(dirid);
        let tree = self.inner.tree.read().await;
        let parent_node = tree.nodes.get(&real_dir).ok_or(nfsstat3::NFS3ERR_NOENT)?;
        let NodeKind::Dir(d) = &parent_node.kind else {
            return Err(nfsstat3::NFS3ERR_NOTDIR);
        };

        let mut entries = Vec::with_capacity(d.children.len() + 1);

        if !mirror && dirid == ROOT_ID {
            entries.push(DirEntry {
                fileid: VIDEOS_ROOT_ID,
                name: filename3::from(VIDEOS_DIR_NAME.as_bytes()),
                attr: self.inner.attr_for_node(parent_node, true),
            });
        }

        for (name, &cid) in &d.children {
            let Some(child) = tree.nodes.get(&cid) else {
                continue;
            };
            if mirror {
                match &child.kind {
                    NodeKind::Dir(_) => {
                        entries.push(DirEntry {
                            fileid: cid | VIDEO_MIRROR_FLAG,
                            name: filename3::from(name.as_bytes()),
                            attr: self.inner.attr_for_node(child, true),
                        });
                    }
                    NodeKind::File(f) => {
                        if !f.ephemeral && f.persisted {
                            let mp4_name = format!("{name}.mp4");
                            entries.push(DirEntry {
                                fileid: cid | VIDEO_MIRROR_FLAG,
                                name: filename3::from(mp4_name.as_bytes()),
                                attr: self.inner.attr_for_node(child, true),
                            });
                        }
                    }
                }
            } else {
                entries.push(DirEntry {
                    fileid: cid,
                    name: filename3::from(name.as_bytes()),
                    attr: self.inner.attr_for_node(child, false),
                });
            }
        }

        Ok(paginate_entries(entries, start_after, max_entries))
    }

    async fn symlink(
        &self,
        _dirid: fileid3,
        _linkname: &filename3,
        _symlink: &nfspath3,
        _attr: &sattr3,
    ) -> Result<(fileid3, fattr3), nfsstat3> {
        Err(nfsstat3::NFS3ERR_NOTSUPP)
    }

    async fn readlink(&self, _id: fileid3) -> Result<nfspath3, nfsstat3> {
        Err(nfsstat3::NFS3ERR_INVAL)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::LocalSimulatorBackend;
    use crate::codec::{EncodeOptions, sha256_bytes};
    use tempfile::TempDir;

    #[tokio::test]
    async fn test_vfs_write_read_no_cache_videos_rename_remove() {
        let tmp = TempDir::new().unwrap();
        let backend = Arc::new(
            LocalSimulatorBackend::new(tmp.path(), EncodeOptions::default()).unwrap(),
        );
        // cache_bytes = 0 (--no-cache) forces live H.264 MP4 video decoding on every read!
        let store = Arc::new(DriveStore::open(tmp.path(), backend, 0).unwrap());
        let vfs = YtDriveVfs::new(store.clone()).await;
        let nfs = YtDriveNfs::new(vfs.clone());

        // 1. mkdir("docs")
        let (dir_id, dir_attr) = nfs
            .mkdir(ROOT_ID, &filename3::from(b"docs".as_slice()))
            .await
            .unwrap();
        assert_eq!(dir_attr.ftype as u32, ftype3::NF3DIR as u32);

        // 2. create + multi-chunk write inside docs/hello.bin
        let (file_id, _) = nfs
            .create(dir_id, &filename3::from(b"hello.bin".as_slice()), sattr3::default())
            .await
            .unwrap();
        let mut payload = Vec::new();
        for i in 0u32..4096 {
            payload.extend_from_slice(&i.to_le_bytes());
        }
        let orig_sha = sha256_bytes(&payload);

        // Write in 2 chunks to exercise multi-RPC coalescing
        nfs.write(file_id, 0, &payload[..8192]).await.unwrap();
        nfs.write(file_id, 8192, &payload[8192..]).await.unwrap();

        // 3. Read back with --no-cache (triggers barrier flush -> H.264 encode -> live video decode!)
        let (read_bytes, eof) = nfs.read(file_id, 0, 1024 * 1024).await.unwrap();
        assert!(eof);
        assert_eq!(sha256_bytes(&read_bytes), orig_sha);
        assert_eq!(read_bytes, payload);

        // 4. Verify `.videos/docs/hello.bin.mp4` exists and contains a valid MP4 ftyp header
        let videos_root = nfs
            .lookup(ROOT_ID, &filename3::from(b".videos".as_slice()))
            .await
            .unwrap();
        let videos_docs = nfs
            .lookup(videos_root, &filename3::from(b"docs".as_slice()))
            .await
            .unwrap();
        let videos_mp4_id = nfs
            .lookup(videos_docs, &filename3::from(b"hello.bin.mp4".as_slice()))
            .await
            .unwrap();
        let mp4_attr = nfs.getattr(videos_mp4_id).await.unwrap();
        assert!(mp4_attr.size > 1000, "MP4 video should be non-trivial size");
        let (mp4_head, _) = nfs.read(videos_mp4_id, 0, 64).await.unwrap();
        assert_eq!(&mp4_head[4..8], b"ftyp", "expected valid ISO BMFF MP4 header");

        // Writing inside `.videos/` must be rejected with ROFS
        assert!(matches!(
            nfs.remove(videos_docs, &filename3::from(b"hello.bin.mp4".as_slice())).await,
            Err(nfsstat3::NFS3ERR_ROFS)
        ));

        // 5. Rename docs/hello.bin -> renamed.bin at root and verify read-back
        nfs.rename(
            dir_id,
            &filename3::from(b"hello.bin".as_slice()),
            ROOT_ID,
            &filename3::from(b"renamed.bin".as_slice()),
        )
        .await
        .unwrap();
        let moved_id = nfs
            .lookup(ROOT_ID, &filename3::from(b"renamed.bin".as_slice()))
            .await
            .unwrap();
        let (moved_bytes, _) = nfs.read(moved_id, 0, 1024 * 1024).await.unwrap();
        assert_eq!(sha256_bytes(&moved_bytes), orig_sha);

        // 6. Remove file and empty dir
        nfs.remove(ROOT_ID, &filename3::from(b"renamed.bin".as_slice()))
            .await
            .unwrap();
        nfs.remove(ROOT_ID, &filename3::from(b"docs".as_slice()))
            .await
            .unwrap();
        assert!(nfs
            .lookup(ROOT_ID, &filename3::from(b"renamed.bin".as_slice()))
            .await
            .is_err());
    }

    #[tokio::test]
    async fn test_vfs_persists_across_remount() {
        let tmp = TempDir::new().unwrap();
        let payload = b"persisted through H.264 video frames across remount!\n".repeat(120);
        let orig_sha = sha256_bytes(&payload);

        // Session 1: write and flush
        {
            let backend = Arc::new(
                LocalSimulatorBackend::new(tmp.path(), EncodeOptions::default()).unwrap(),
            );
            let store = Arc::new(DriveStore::open(tmp.path(), backend, 0).unwrap());
            let vfs = YtDriveVfs::new(store).await;
            let nfs = YtDriveNfs::new(vfs.clone());

            let (dir_id, _) = nfs
                .mkdir(ROOT_ID, &filename3::from(b"archive".as_slice()))
                .await
                .unwrap();
            let (fid, _) = nfs
                .create(dir_id, &filename3::from(b"note.txt".as_slice()), sattr3::default())
                .await
                .unwrap();
            nfs.write(fid, 0, &payload).await.unwrap();
            vfs.flush_all_dirty().await;
        }

        // Session 2: brand new VFS + DriveStore reading manifest.json + decoding MP4 live
        {
            let backend = Arc::new(
                LocalSimulatorBackend::new(tmp.path(), EncodeOptions::default()).unwrap(),
            );
            let store = Arc::new(DriveStore::open(tmp.path(), backend, 0).unwrap());
            let vfs = YtDriveVfs::new(store).await;
            let nfs = YtDriveNfs::new(vfs);

            let dir_id = nfs
                .lookup(ROOT_ID, &filename3::from(b"archive".as_slice()))
                .await
                .unwrap();
            let fid = nfs
                .lookup(dir_id, &filename3::from(b"note.txt".as_slice()))
                .await
                .unwrap();
            let (bytes, eof) = nfs.read(fid, 0, 1024 * 1024).await.unwrap();
            assert!(eof);
            assert_eq!(sha256_bytes(&bytes), orig_sha);
            assert_eq!(bytes, payload);
        }
    }
}
