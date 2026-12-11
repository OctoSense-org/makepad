//! Jailed per-app file storage for Splash isolates.
//!
//! Mini-apps get an OS-style private data directory — the same model as an
//! Android app's internal storage or an iOS app container: the app sees a
//! filesystem rooted at "/", and that root IS its own sandbox directory. The
//! host assigns the real directory per isolate (`Splash::set_sandbox_dir`);
//! script code can never observe or influence the real location.
//!
//! Registered in isolates as `mod.fs` — deliberately shadowing the stripped
//! real fs module, so inside an app "the filesystem" simply *is* the jail:
//!
//! ```text
//! fs.write("/notes.json", text)     fs.read("/notes.json")
//! fs.exists(path)  fs.remove(path)  fs.mkdir(path)  fs.list(path)
//! fs.append(path, text)
//! ```
//!
//! Containment (all enforced here, in the host layer, not in script):
//! - Paths are resolved LEXICALLY against the root: `..` above the root, NUL
//!   bytes, over-long names/depth are errors before any I/O happens. Leading
//!   `/` means "the app's root", not the host filesystem.
//! - The per-VM root lives in Rust state keyed by the isolate's heap — script
//!   code has no handle to read or overwrite it.
//! - Symlink defense in depth: no API here can create links, and every
//!   existing path component under the root is verified non-symlink before
//!   use, so even a link smuggled into the directory can't redirect I/O out.
//! - Quotas: per-file and whole-jail size caps, entry-count cap.
//! - No isolate root configured (previews, validation without one) → every
//!   call errors with "storage not available".

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::makepad_draw::makepad_platform::makepad_script;
use makepad_script::*;

mod commits;
pub use commits::{jail_writes, PrivateStage};

/// Largest single file the jail accepts (write or append result).
pub const MAX_FILE_BYTES: u64 = 1024 * 1024;
/// Largest file a native host may stage into a jail
/// ([`StorageSnapshot::prepare_import`]): a document the person chose, a
/// recording. Staged bytes never pass through the script heap, so the
/// per-file write limit does not apply; the jail's byte quota still does.
pub const MAX_IMPORT_BYTES: u64 = 64 * 1024 * 1024;
/// Largest total jail size.
pub const MAX_TOTAL_BYTES: u64 = 16 * 1024 * 1024;
/// Most entries (files + dirs) a jail may hold.
pub const MAX_ENTRIES: usize = 256;
/// Deepest nesting and longest single path component.
const MAX_DEPTH: usize = 16;
const MAX_NAME: usize = 128;

std::thread_local! {
    /// Only the UI thread holds the strong reference. Worker-held lifetime
    /// handles expire together when the app tag, root or quota changes.
    static SCOPE_LIFETIMES: std::cell::RefCell<HashMap<usize, std::sync::Arc<()>>> =
        std::cell::RefCell::new(HashMap::new());

    /// heap-key → sandbox root for every live isolate that has one. Thread
    /// local like the isolate registry itself (isolates are UI-thread-owned).
    static SANDBOX_ROOTS: std::cell::RefCell<HashMap<usize, PathBuf>> =
        std::cell::RefCell::new(HashMap::new());

    /// heap-key → total-bytes cap, for isolates the host has granted more
    /// room than the default. Absent means [`MAX_TOTAL_BYTES`]. Kept host-side
    /// beside the root so script can neither read nor raise its own quota.
    static JAIL_QUOTAS: std::cell::RefCell<HashMap<usize, u64>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Raises (or clears) an isolate's whole-jail byte cap. `None` restores the
/// default. Existing files are never deleted by lowering it — the smaller cap
/// simply refuses further growth.
pub(crate) fn set_quota_for_heap(heap_key: usize, total_bytes: Option<u64>) {
    JAIL_QUOTAS.with(|q| {
        let mut q = q.borrow_mut();
        if q.get(&heap_key).copied().unwrap_or(MAX_TOTAL_BYTES) != total_bytes.unwrap_or(MAX_TOTAL_BYTES) {
            invalidate_scope(heap_key);
        }
        match total_bytes {
            Some(bytes) => {
                q.insert(heap_key, bytes);
            }
            None => {
                q.remove(&heap_key);
            }
        }
    });
}

/// This isolate's whole-jail cap.
fn quota_for_vm(vm: &ScriptVm) -> u64 {
    let heap_key = vm.heap_key();
    JAIL_QUOTAS.with(|q| q.borrow().get(&heap_key).copied()).unwrap_or(MAX_TOTAL_BYTES)
}

/// Assigns (or clears) the sandbox root for an isolate, keyed by its heap.
pub(crate) fn set_root_for_heap(heap_key: usize, root: Option<PathBuf>) {
    SANDBOX_ROOTS.with(|r| {
        let mut r = r.borrow_mut();
        if r.get(&heap_key) != root.as_ref() {
            invalidate_scope(heap_key);
        }
        match root {
            Some(root) => {
                r.insert(heap_key, root);
            }
            None => {
                r.remove(&heap_key);
            }
        }
    });
}

/// Drops roots for reclaimed isolates (called from the isolate GC).
pub(crate) fn gc_roots(dead_heaps: &[usize]) {
    for heap in dead_heaps { invalidate_scope(*heap); }
    SANDBOX_ROOTS.with(|r| {
        let mut r = r.borrow_mut();
        for heap in dead_heaps {
            r.remove(heap);
        }
    });
    JAIL_QUOTAS.with(|q| {
        let mut q = q.borrow_mut();
        for heap in dead_heaps {
            q.remove(heap);
        }
    });
}

/// The sandbox root of the isolate with this heap, if it has one.
pub fn root_for_heap(heap_key: usize) -> Option<PathBuf> {
    SANDBOX_ROOTS.with(|r| r.borrow().get(&heap_key).cloned())
}

fn root_for_vm(vm: &ScriptVm) -> Option<PathBuf> {
    let heap_key = vm.heap_key();
    SANDBOX_ROOTS.with(|r| r.borrow().get(&heap_key).cloned())
}

/// A native host's view of a live isolate's existing jail. Never constructed
/// from script arguments. Obtain and commit on the UI thread, where script
/// filesystem writes are serialized. worker_snapshot permits bounded worker
/// IO; refresh this live scope before committing an asynchronous result.
pub struct StorageAccess {
    root: PathBuf,
    quota: u64,
}

/// Immutable native scope captured on the UI. Workers may read bounded bytes
/// or stage a new file; only StorageAccess::commit_import exposes staged data
/// in the live jail, serialized with script writes and current quota checks.
#[derive(Clone)]
pub struct StorageSnapshot { root: PathBuf, quota: u64 }
pub struct PreparedStorageImport { scope: StorageSnapshot, path: String, temporary: PathBuf, bytes: u64 }
impl Drop for PreparedStorageImport {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.temporary); }
}
impl StorageSnapshot {
    pub fn read_bytes(&self, path: &str) -> Result<Vec<u8>, String> {
        let target=resolve_jailed(&self.root,path)?;
        verify_no_symlinks(&self.root,&target)?;
        read_storage_bytes(&target)
    }
    /// Write privately beside (outside) the app's jail on a worker. The app
    /// cannot read the temporary through fs, and Drop removes abandoned work.
    pub fn prepare_import(&self, path:&str, bytes:&[u8])->Result<PreparedStorageImport,String>{
        use std::io::Write;
        if bytes.len() as u64>MAX_IMPORT_BYTES{return Err("file too large".into());}
        let target=resolve_jailed(&self.root,path)?;
        if target==self.root{return Err("cannot write the storage root".into());}
        verify_no_symlinks(&self.root,&target)?;
        let parent=self.root.parent().ok_or("storage has no private staging area")?;
        std::fs::create_dir_all(parent).map_err(|_|"cannot prepare native file staging")?;
        static NEXT:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(1);
        let sequence=NEXT.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
        let stamp=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|_|"invalid clock")?.as_nanos();
        let temporary=parent.join(format!(".native-import-{}-{stamp}-{sequence}",std::process::id()));
        let mut options=std::fs::OpenOptions::new();options.write(true).create_new(true);
        #[cfg(unix)]{use std::os::unix::fs::OpenOptionsExt;options.mode(0o600);}
        let mut file=options.open(&temporary).map_err(|_|"cannot stage native file")?;
        let staged=PreparedStorageImport{scope:self.clone(),path:path.into(),temporary,bytes:bytes.len() as u64};
        let written=file.write_all(bytes).and_then(|_|file.sync_all());
        drop(file);
        written.map_err(|_|"native file staging failed")?;
        Ok(staged)
    }
}

/// A worker may check whether the originating isolate still owns the same
/// storage. Only the thread that owns the isolate can mint a lifetime.
#[derive(Clone)]
pub struct StorageLifetime(std::sync::Weak<()>);

impl StorageLifetime {
    pub fn is_live(&self) -> bool { self.0.strong_count() != 0 }
}

pub fn storage_lifetime_for_heap(heap_key: usize, app_id: &str) -> Option<StorageLifetime> {
    storage_for_heap(heap_key, app_id)?;
    SCOPE_LIFETIMES.with(|scopes| {
        let mut scopes = scopes.borrow_mut();
        Some(StorageLifetime(std::sync::Arc::downgrade(scopes.entry(heap_key).or_default())))
    })
}

pub(crate) fn invalidate_scope(heap_key: usize) {
    SCOPE_LIFETIMES.with(|scopes| scopes.borrow_mut().remove(&heap_key));
}

pub fn storage_for_heap(heap_key: usize, app_id: &str) -> Option<StorageAccess> {
    if crate::splash_host::app_tag_for_heap(heap_key).as_deref() != Some(app_id) { return None; }
    Some(StorageAccess {
        root: root_for_heap(heap_key)?,
        quota: JAIL_QUOTAS.with(|q| q.borrow().get(&heap_key).copied()).unwrap_or(MAX_TOTAL_BYTES),
    })
}

impl StorageAccess {
    pub fn quota(&self) -> u64 { self.quota }

    /// Native sessions must not save into a different account/jail after an
    /// asynchronous operation. This compares host scopes without exposing paths.
    pub fn same_scope(&self, other: &Self) -> bool { self.root == other.root && self.quota == other.quota }

    pub fn worker_snapshot(&self)->StorageSnapshot{StorageSnapshot{root:self.root.clone(),quota:self.quota}}

    /// UI-thread-only final commit. Bulk IO has finished; quota/entry checks
    /// and an atomic no-overwrite link run between script turns. Staging is on
    /// this same filesystem, never copied across it on the UI thread.
    pub fn commit_import(&self, staged:PreparedStorageImport)->Result<(),String>{
        jail_writes(&self.root).change(|| self.commit_import_locked(staged))
    }

    fn commit_import_locked(&self, staged:PreparedStorageImport)->Result<(),String>{
        if self.root!=staged.scope.root||self.quota!=staged.scope.quota{return Err("app storage scope changed".into());}
        let real=self.target(&staged.path)?;
        if std::fs::symlink_metadata(&real).is_ok(){return Err("destination already exists".into());}
        if staged.bytes>MAX_IMPORT_BYTES{return Err("file too large".into());}
        let(total,entries)=jail_usage(&self.root);
        if total.saturating_add(staged.bytes)>self.quota{return Err("app storage is full".into());}
        if entries.saturating_add(missing_entries(&self.root,&real))>MAX_ENTRIES{return Err("too many files".into());}
        if let Some(parent)=real.parent(){std::fs::create_dir_all(parent).map_err(|_|"cannot prepare destination")?;}
        verify_no_symlinks(&self.root,&real)?;
        let metadata=std::fs::symlink_metadata(&staged.temporary).map_err(|_|"staged native file is unavailable")?;
        if !metadata.is_file()||metadata.len()!=staged.bytes{return Err("staged native file changed".into());}
        std::fs::hard_link(&staged.temporary,&real).map_err(|_|"cannot commit native file without overwriting".into())
    }

    pub fn validate_path(&self, path: &str) -> Result<(), String> {
        self.target(path).map(|_| ())
    }

    fn target(&self, path: &str) -> Result<PathBuf, String> {
        let real = resolve_jailed(&self.root, path)?;
        if real == self.root { return Err("cannot use the storage root as a file".into()); }
        verify_no_symlinks(&self.root, &real)?;
        Ok(real)
    }

    /// Single-file import never replaces an app's existing document.
    pub fn import_new(&self, path: &str, bytes: &[u8]) -> Result<(), String> {
        write_storage_bytes(&self.root, &self.target(path)?, self.quota, bytes, false, true)
    }

    pub fn read_bytes(&self, path: &str) -> Result<Vec<u8>, String> {
        read_storage_bytes(&self.target(path)?)
    }

    /// The bytes of a file on its way out of the jail: what an import may
    /// have let in, not the bound on what a script reads into its heap.
    pub fn read_bytes_up_to(&self, path: &str, limit: u64) -> Result<Vec<u8>, String> {
        read_storage_bytes_up_to(&self.target(path)?, limit.min(MAX_IMPORT_BYTES))
    }
}

/// Resolves an app-visible path to a real path inside `root`, purely
/// lexically — no filesystem access. `..` that would climb above the root is
/// an error (not clamped: a climbing path is always an app bug or an escape
/// attempt, and silently retargeting it would mask both).
pub fn resolve_jailed(root: &Path, virtual_path: &str) -> Result<PathBuf, String> {
    if virtual_path.contains('\0') {
        return Err("invalid path".to_string());
    }
    let mut parts: Vec<&str> = Vec::new();
    for comp in virtual_path.split(['/', '\\']) {
        match comp {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err("path escapes the app's storage".to_string());
                }
            }
            name => {
                // The host creates these temporary directories for root-confined
                // engines. A script must not change a result during publication.
                if engine_stage_name(name) { return Err("private storage path".into()); }
                // A drive prefix or NTFS alternate stream is never a jail
                // component. Refuse Windows device names on every host too.
                let stem = name.split('.').next().unwrap_or("").to_ascii_uppercase();
                if name.contains(':') || name.ends_with([' ', '.'])
                    || matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
                    || (stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT"))
                        && matches!(stem.as_bytes()[3], b'1'..=b'9')) {
                    return Err("invalid path component".into());
                }
                if name.len() > MAX_NAME {
                    return Err("path component too long".to_string());
                }
                parts.push(name);
            }
        }
    }
    if parts.len() > MAX_DEPTH {
        return Err("path too deep".to_string());
    }
    let mut real = root.to_path_buf();
    for p in parts {
        real.push(p);
    }
    Ok(real)
}

fn engine_stage_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let Some((pid, sequence)) = lower.strip_prefix(".engine-staging-").and_then(|s| s.split_once('-')) else { return false };
    !pid.is_empty() && !sequence.is_empty() && pid.bytes().chain(sequence.bytes()).all(|c| c.is_ascii_digit())
}

/// Symlink defense: every EXISTING component from `root` down to `real` must
/// be a plain file/dir. The API can't create links, but if one ever appears
/// in the jail (a bug elsewhere, a hostile unpacker later), it must not
/// redirect I/O outside.
pub(crate) fn verify_no_symlinks(root: &Path, real: &Path) -> Result<(), String> {
    let mut cursor = root.to_path_buf();
    let rel = real.strip_prefix(root).map_err(|_| "path escapes the app's storage")?;
    for comp in std::iter::once(None).chain(rel.components().map(Some)) {
        if let Some(comp) = comp { cursor.push(comp); }
        match std::fs::symlink_metadata(&cursor) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err("path escapes the app's storage".to_string());
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return Err("cannot inspect storage path".into()),
        }
    }
    Ok(())
}

/// Current jail usage: (total bytes, entry count). Small trees by
/// construction (entry cap), so a full walk per write is fine.
fn jail_usage(root: &Path) -> (u64, usize) {
    fn walk(root: &Path, dir: &Path, private: &std::collections::HashSet<PathBuf>, bytes: &mut u64, entries: &mut usize, depth: usize) {
        if depth > MAX_DEPTH { *entries = MAX_ENTRIES + 1; return; }
        let Ok(read) = std::fs::read_dir(dir) else {
            if dir.exists() { *entries = MAX_ENTRIES + 1; }
            return;
        };
        for entry in read.flatten() {
            if entry.path().strip_prefix(root).is_ok_and(|relative| private.contains(relative)) { continue; }
            *entries += 1;
            if *entries > MAX_ENTRIES { return; }
            let Ok(meta) = std::fs::symlink_metadata(entry.path()) else {
                *entries = MAX_ENTRIES + 1; return;
            };
            if meta.file_type().is_symlink() { *entries = MAX_ENTRIES + 1; return; }
            if meta.is_dir() {
                walk(root, &entry.path(), private, bytes, entries, depth + 1);
            } else {
                *bytes = bytes.saturating_add(meta.len());
            }
        }
    }
    let mut bytes = 0;
    let mut entries = 0;
    walk(root, root, &jail_writes(root).private_dirs(), &mut bytes, &mut entries, 0);
    (bytes, entries)
}

fn open_storage_file(real: &Path) -> Result<std::fs::File, String> {
    // Refuse devices/FIFOs before opening: inspecting an open descriptor is too
    // late for a FIFO, whose open could block the script/UI thread indefinitely.
    let before = std::fs::symlink_metadata(real).map_err(|_| "file not found")?;
    if !before.is_file() { return Err("not a regular file".into()); }
    let file = std::fs::File::open(real).map_err(|_| "file not found")?;
    let meta = file.metadata().map_err(|_| "cannot inspect file")?;
    if !meta.is_file() { return Err("not a regular file".into()); }
    Ok(file)
}

fn read_storage_bytes(real: &Path) -> Result<Vec<u8>, String> {
    read_storage_bytes_up_to(real, MAX_FILE_BYTES)
}

fn read_storage_bytes_up_to(real: &Path, limit: u64) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let file = open_storage_file(real)?;
    if file.metadata().map_err(|_| "cannot inspect file")?.len() > limit { return Err("file too large".into()); }
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes).map_err(|_| "read failed")?;
    if bytes.len() as u64 > limit { return Err("file too large".into()); }
    Ok(bytes)
}

// Keep existing script reads compatible with native camera files: capture can
// create a photo larger than the per-file write limit and only checks whether
// the jail has room before capture. Applying either MAX_FILE_BYTES or the jail
// cap here would newly make those existing images unreadable. The new transfer
// service deliberately uses the bounded read above instead.
fn read_script_bytes(real: &Path) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut file = open_storage_file(real)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|_| "read failed")?;
    Ok(bytes)
}

fn write_storage_bytes(root: &Path, real: &Path, quota: u64, bytes: &[u8], append: bool, create_new: bool) -> Result<(), String> {
    jail_writes(root).change(|| write_storage_bytes_locked(root, real, quota, bytes, append, create_new))
}

fn write_storage_bytes_locked(root: &Path, real: &Path, quota: u64, bytes: &[u8], append: bool, create_new: bool) -> Result<(), String> {
    use std::io::Write;
    if real == root { return Err("cannot write the storage root".into()); }
    verify_no_symlinks(root, real)?;
    let existing = match std::fs::symlink_metadata(real) {
        Ok(meta) => {
            if create_new { return Err("destination already exists".into()); }
            if !meta.is_file() { return Err("not a regular file".into()); }
            meta.len()
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
        Err(_) => return Err("cannot inspect storage path".into()),
    };
    let new_len = (if append { existing } else { 0 }).saturating_add(bytes.len() as u64);
    if new_len > MAX_FILE_BYTES { return Err("file too large".into()); }
    let (total, entries) = jail_usage(root);
    if total.saturating_sub(existing).saturating_add(new_len) > quota { return Err("app storage is full".into()); }
    if entries.saturating_add(missing_entries(root, real)) > MAX_ENTRIES { return Err("too many files".into()); }
    if let Some(parent) = real.parent() {
        std::fs::create_dir_all(parent).map_err(|_| "write failed")?;
    }
    verify_no_symlinks(root, real)?;
    std::fs::OpenOptions::new().write(true).create(true).create_new(create_new)
        .append(append).truncate(!append).open(real)
        .and_then(|mut file| file.write_all(bytes)).map_err(|_| "write failed".into())
}

/// How many path components between `root` and `real` don't exist yet — what
/// `create_dir_all` would newly materialize (plus the leaf if absent). Used
/// to charge directory creation against the entry cap, so `mkdir` and deep
/// writes can't sprawl inodes past `MAX_ENTRIES` unbounded.
fn missing_entries(root: &Path, real: &Path) -> usize {
    let mut n = 0;
    let mut cursor = real.to_path_buf();
    while cursor != *root && !cursor.exists() {
        n += 1;
        if !cursor.pop() {
            break;
        }
    }
    n
}

/// A resolved, symlink-checked target ready for I/O, or a script error string.
fn target(vm: &mut ScriptVm, path_value: ScriptValue) -> Result<(PathBuf, PathBuf), String> {
    let Some(root) = root_for_vm(vm) else {
        return Err("storage not available in this context".to_string());
    };
    let mut virtual_path = None;
    // (string_with yields nothing for non-strings.)
    vm.string_with(path_value, |_vm, s| {
        virtual_path = Some(s.to_string());
    });
    let Some(virtual_path) = virtual_path else {
        return Err("path must be a string".to_string());
    };
    let real = resolve_jailed(&root, &virtual_path)?;
    verify_no_symlinks(&root, &real)?;
    Ok((root, real))
}

/// Registers the jailed `fs` module into an isolate VM.
pub fn script_mod(vm: &mut ScriptVm) {
    let fs = vm.new_module(id!(fs));

    vm.add_method(fs, id_lut!(read), script_args_def!(path = NIL), |vm, args| {
        let path = script_value!(vm, args.path);
        match target(vm, path) {
            Ok((_root, real)) => match read_script_bytes(&real).and_then(|bytes| String::from_utf8(bytes).map_err(|_| "file is not UTF-8".into())) {
                Ok(text) => vm.new_string_with(|_vm, s| s.push_str(&text)).into(),
                Err(_) => script_err_io!(vm.trap(), "file not found"),
            },
            Err(e) => script_err_io!(vm.trap(), "{}", e),
        }
    });

    // `fs.read_bytes(path)`: a file as a byte array, for what is not text (a
    // photo the camera took, to hand to an Image). Charged to the heap like
    // any allocation.
    vm.add_method(fs, id_lut!(read_bytes), script_args_def!(path = NIL), |vm, args| {
        let path = script_value!(vm, args.path);
        match target(vm, path) {
            Ok((_root, real)) => match read_script_bytes(&real) {
                Ok(bytes) => vm.heap_mut().new_array_from_vec_u8(bytes).into(),
                Err(_) => script_err_io!(vm.trap(), "file not found"),
            },
            Err(e) => script_err_io!(vm.trap(), "{}", e),
        }
    });

    for (sym, append) in [(id_lut!(write), false), (id_lut!(append), true)] {
        vm.add_method(
            fs,
            sym,
            script_args_def!(path = NIL, data = NIL),
            move |vm, args| {
                let path = script_value!(vm, args.path);
                let data = script_value!(vm, args.data);
                let (root, real) = match target(vm, path) {
                    Ok(t) => t,
                    Err(e) => return script_err_io!(vm.trap(), "{}", e),
                };
                // The root is a directory; writing "/" (or "" / "/x/..") must
                // not reach create_dir_all(root.parent()) below, which lands
                // OUTSIDE the jail. Reject it like `remove` does.
                if real == root {
                    return script_err_io!(vm.trap(), "cannot write the storage root");
                }
                let mut text = None;
                vm.string_with(data, |_vm, s| text = Some(s.to_string()));
                let Some(text) = text else {
                    return script_err_io!(vm.trap(), "data must be a string");
                };
                let result = write_storage_bytes(&root, &real, quota_for_vm(vm), text.as_bytes(), append, false);
                match result {
                    Ok(()) => NIL,
                    Err(_) => script_err_io!(vm.trap(), "write failed"),
                }
            },
        );
    }

    vm.add_method(fs, id_lut!(write_bytes), script_args_def!(path = NIL, data = NIL), |vm, args| {
        let path = script_value!(vm, args.path);
        let data = script_value!(vm, args.data);
        let (root, real) = match target(vm, path) {
            Ok(target) => target,
            Err(e) => return script_err_io!(vm.trap(), "{}", e),
        };
        let Some(array) = data.as_array() else {
            return script_err_io!(vm.trap(), "data must be a u8 byte array");
        };
        let ScriptArrayStorage::U8(bytes) = vm.heap().array_storage(array) else {
            return script_err_io!(vm.trap(), "data must be a u8 byte array");
        };
        match write_storage_bytes(&root, &real, quota_for_vm(vm), bytes, false, false) {
            Ok(()) => NIL,
            Err(e) => script_err_io!(vm.trap(), "{}", e),
        }
    });

    vm.add_method(fs, id_lut!(exists), script_args_def!(path = NIL), |vm, args| {
        let path = script_value!(vm, args.path);
        match target(vm, path) {
            Ok((_root, real)) => real.exists().into(),
            Err(e) => script_err_io!(vm.trap(), "{}", e),
        }
    });

    vm.add_method(fs, id_lut!(remove), script_args_def!(path = NIL), |vm, args| {
        let path = script_value!(vm, args.path);
        match target(vm, path) {
            Ok((root, real)) => {
                if real == root {
                    return script_err_io!(vm.trap(), "cannot remove the storage root");
                }
                let result = jail_writes(&root).change(|| match std::fs::metadata(&real) {
                    Ok(m) if m.is_dir() => std::fs::remove_dir(&real),
                    Ok(_) => std::fs::remove_file(&real),
                    Err(e) => Err(e),
                });
                match result {
                    Ok(()) => NIL,
                    Err(_) => script_err_io!(vm.trap(), "remove failed"),
                }
            }
            Err(e) => script_err_io!(vm.trap(), "{}", e),
        }
    });

    vm.add_method(fs, id_lut!(mkdir), script_args_def!(path = NIL), |vm, args| {
        let path = script_value!(vm, args.path);
        match target(vm, path) {
            Ok((root, real)) => {
                // Charge new dirs against the entry cap — otherwise mkdir is an
                // unbounded inode-exhaustion hole (it never touched jail_usage).
                let missing = missing_entries(&root, &real);
                if missing > 0 {
                    let (_bytes, entries) = jail_usage(&root);
                    if entries + missing > MAX_ENTRIES {
                        return script_err_io!(vm.trap(), "too many files");
                    }
                }
                match std::fs::create_dir_all(&real) {
                    Ok(()) => NIL,
                    Err(_) => script_err_io!(vm.trap(), "mkdir failed"),
                }
            }
            Err(e) => script_err_io!(vm.trap(), "{}", e),
        }
    });

    // Directory listing: an array of names, directories marked with a
    // trailing "/". Sorted for determinism.
    vm.add_method(fs, id_lut!(list), script_args_def!(path = NIL), |vm, args| {
        let path = script_value!(vm, args.path);
        match target(vm, path) {
            Ok((_root, real)) => {
                let mut names: Vec<String> = Vec::new();
                match std::fs::read_dir(&real) {
                    Ok(read) => {
                        for entry in read.flatten() {
                            let mut name = entry.file_name().to_string_lossy().into_owned();
                            if engine_stage_name(&name) { continue; }
                            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                                name.push('/');
                            }
                            names.push(name);
                        }
                    }
                    Err(_) => return script_err_io!(vm.trap(), "not a directory"),
                }
                names.sort();
                let array = vm.heap_mut().new_array();
                for name in &names {
                    let name = vm.new_string(name);
                    vm.heap_mut().array_push_unchecked(array, name);
                }
                array.into()
            }
            Err(e) => script_err_io!(vm.trap(), "{}", e),
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn existing_large_camera_files_remain_script_readable_but_not_exportable() {
        let file = std::env::temp_dir().join(format!("mp-camera-read-{}", std::process::id()));
        let bytes = vec![0x7f; MAX_FILE_BYTES as usize + 256 * 1024];
        std::fs::write(&file, &bytes).unwrap();
        assert_eq!(read_script_bytes(&file).unwrap(), bytes);
        assert!(read_storage_bytes(&file).is_err(), "new interactive transfer still enforces its 1 MiB bound");
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn native_import_uses_live_owner_quota_and_refuses_overwrite() {
        let heap = 918293;
        let dir = std::env::temp_dir().join(format!("mp-import-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        set_root_for_heap(heap, Some(dir.clone()));
        set_quota_for_heap(heap, Some(4));
        crate::splash_host::set_tag_for_heap(heap, Some("app.one".into()));
        assert!(storage_for_heap(heap, "app.two").is_none());
        let storage = storage_for_heap(heap, "app.one").unwrap();
        storage.import_new("images/a.bin", &[0, 255, 1]).unwrap();
        assert_eq!(storage.read_bytes("images/a.bin").unwrap(), [0, 255, 1]);
        assert!(storage.import_new("images/a.bin", &[9]).is_err());
        assert!(storage.import_new("b", &[1, 2]).is_err());
        assert!(storage.import_new("../../outside", &[1]).is_err());
        assert!(storage.import_new("/", &[1]).is_err());
        gc_roots(&[heap]);
        assert!(storage_for_heap(heap, "app.one").is_none());
        crate::splash_host::set_tag_for_heap(heap, None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn native_import_rejects_file_limit_entries_and_symlinked_jail() {
        let dir = std::env::temp_dir().join(format!("mp-import-limits-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let storage = StorageAccess { root: dir.clone(), quota: MAX_TOTAL_BYTES };
        assert!(storage.import_new("large", &vec![0; MAX_FILE_BYTES as usize + 1]).is_err());
        for index in 0..MAX_ENTRIES { std::fs::write(dir.join(index.to_string()), []).unwrap(); }
        assert!(storage.import_new("too-many", &[]).is_err());
        #[cfg(unix)] {
            assert!(read_storage_bytes(Path::new("/dev/null")).is_err(), "never open devices as app documents");
            let link = dir.with_extension("link");
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&dir, &link).unwrap();
            let linked = StorageAccess { root: link.clone(), quota: MAX_TOTAL_BYTES };
            assert!(linked.import_new("outside", &[0]).is_err());
            assert!(linked.read_bytes("0").is_err());
            std::fs::remove_file(link).unwrap();
            std::fs::remove_file(dir.join("0")).unwrap();
            std::os::unix::fs::symlink(&dir, dir.join("cycle")).unwrap();
            assert!(storage.import_new("cycle/escape", &[]).is_err());
            assert!(storage.import_new("new", &[]).is_err());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn worker_staging_rechecks_scope_quota_and_destination_without_exposing_partial_bytes() {
        let parent=std::env::temp_dir().join(format!("mp-staged-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let root=parent.join("app");std::fs::create_dir_all(&root).unwrap();
        let storage=StorageAccess{root:root.clone(),quota:4};
        let stage=storage.worker_snapshot().prepare_import("voice.wav",&[1,2]).unwrap();
        let temporary=stage.temporary.clone();assert!(!root.join("voice.wav").exists());
        std::fs::write(root.join("other"),[3,4,5]).unwrap();
        assert!(storage.commit_import(stage).is_err());assert!(!temporary.exists());assert!(!root.join("voice.wav").exists());
        std::fs::remove_file(root.join("other")).unwrap();
        let stage=storage.worker_snapshot().prepare_import("voice.wav",&[1,2]).unwrap();
        let other=StorageAccess{root:parent.join("another-account"),quota:4};assert!(other.commit_import(stage).is_err());
        let stage=storage.worker_snapshot().prepare_import("voice.wav",&[1,2]).unwrap();storage.commit_import(stage).unwrap();
        let stage=storage.worker_snapshot().prepare_import("voice.wav",&[9]).unwrap();assert!(storage.commit_import(stage).is_err());
        assert_eq!(storage.read_bytes("voice.wav").unwrap(),[1,2]);
        let stage=storage.worker_snapshot().prepare_import("cancelled.wav",&[1]).unwrap();let temporary=stage.temporary.clone();drop(stage);assert!(!temporary.exists());
        assert!(storage.worker_snapshot().read_bytes("../outside").is_err());
        std::fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn jail_resolution_contains_and_rejects() {
        let root = Path::new("/jail/app");
        let ok = |p: &str| resolve_jailed(root, p).unwrap();
        assert_eq!(ok("/notes.json"), root.join("notes.json"));
        assert_eq!(ok("notes.json"), root.join("notes.json"));
        assert_eq!(ok("/a/./b//c"), root.join("a").join("b").join("c"));
        assert_eq!(ok("/a/../b"), root.join("b"));
        assert_eq!(ok("/"), root.to_path_buf());

        // Escapes and abuse are errors, not clamps.
        assert!(resolve_jailed(root, "..").is_err());
        assert!(resolve_jailed(root, "/../etc/passwd").is_err());
        assert!(resolve_jailed(root, "a/../../b").is_err());
        assert!(resolve_jailed(root, "\\..\\..\\x").is_err());
        assert!(resolve_jailed(root, "a\0b").is_err());
        let long = "x".repeat(200);
        assert!(resolve_jailed(root, &long).is_err());
        let deep = (0..20).map(|_| "d").collect::<Vec<_>>().join("/");
        assert!(resolve_jailed(root, &deep).is_err());
    }

    #[test]
    fn symlink_defense_blocks_links() {
        let dir = std::env::temp_dir().join("mp_jail_symlink_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", dir.join("link")).unwrap();
            let real = resolve_jailed(&dir, "/link/passwd").unwrap();
            assert!(verify_no_symlinks(&dir, &real).is_err());
        }
        let real = resolve_jailed(&dir, "/sub/file.txt").unwrap();
        assert!(verify_no_symlinks(&dir, &real).is_ok());
    }

    #[test]
    fn missing_entries_counts_new_components() {
        let dir = std::env::temp_dir().join("mp_jail_missing_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a")).unwrap();
        // a/ exists; a/b and a/b/c.txt do not → 2 new components.
        assert_eq!(missing_entries(&dir, &dir.join("a/b/c.txt")), 2);
        // fully existing → 0.
        std::fs::write(dir.join("a/x.txt"), b"hi").unwrap();
        assert_eq!(missing_entries(&dir, &dir.join("a/x.txt")), 0);
        // the root itself is never counted.
        assert_eq!(missing_entries(&dir, &dir), 0);
    }
}
