use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

#[cfg(target_os = "macos")]
use crate::pty_spawn;
#[cfg(target_os = "macos")]
type UnixChild = pty_spawn::Child;
#[cfg(target_os = "linux")]
type UnixChild = std::process::Child;

#[cfg(windows)]
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    os::windows::io::FromRawHandle,
    sync::Mutex,
};
#[cfg(windows)]
use windows::{
    core::{PCWSTR, PWSTR},
    Win32::{
        Foundation::{
            CloseHandle, SetHandleInformation, HANDLE, HANDLE_FLAGS, HANDLE_FLAG_INHERIT,
        },
        Security::SECURITY_ATTRIBUTES,
        System::{
            Console::{ClosePseudoConsole, CreatePseudoConsole, ResizePseudoConsole, COORD, HPCON},
            Pipes::CreatePipe,
            Threading::{
                CreateProcessW, DeleteProcThreadAttributeList, InitializeProcThreadAttributeList,
                TerminateProcess, UpdateProcThreadAttribute, WaitForSingleObject,
                EXTENDED_STARTUPINFO_PRESENT, LPPROC_THREAD_ATTRIBUTE_LIST,
                PROCESS_CREATION_FLAGS, PROCESS_INFORMATION, PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE,
                STARTUPINFOEXW,
            },
        },
    },
};

#[cfg(windows)]
const WINDOWS_READER_BACKLOG_CHUNKS: usize = 32;

#[cfg(windows)]
mod win_job_ffi {
    use std::ffi::c_void;

    pub const CREATE_SUSPENDED: u32 = 0x0000_0004;
    pub const CREATE_UNICODE_ENVIRONMENT: u32 = 0x0000_0400;
    pub const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
    pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    pub struct JobObjectBasicLimitInformation {
        pub per_process_user_time_limit: i64,
        pub per_job_user_time_limit: i64,
        pub limit_flags: u32,
        pub minimum_working_set_size: usize,
        pub maximum_working_set_size: usize,
        pub active_process_limit: u32,
        pub affinity: usize,
        pub priority_class: u32,
        pub scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct IoCounters {
        pub read_operation_count: u64,
        pub write_operation_count: u64,
        pub other_operation_count: u64,
        pub read_transfer_count: u64,
        pub write_transfer_count: u64,
        pub other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct JobObjectExtendedLimitInformation {
        pub basic: JobObjectBasicLimitInformation,
        pub io_info: IoCounters,
        pub process_memory_limit: usize,
        pub job_memory_limit: usize,
        pub peak_process_memory_used: usize,
        pub peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateJobObjectW(attrs: *const c_void, name: *const u16) -> *mut c_void;
        pub fn SetInformationJobObject(
            job: *mut c_void,
            info_class: i32,
            info: *const c_void,
            info_len: u32,
        ) -> i32;
        pub fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        pub fn ResumeThread(thread: *mut c_void) -> u32;
    }
}

/// Input bytes that may wait in a session's writer queue before a paste is
/// refused. A program that stops reading (raw mode, then busy or asleep)
/// never drains the queue; without a bound, every further paste would pile
/// up in memory for as long as it stays that way.
pub const PASTE_QUEUE_LIMIT: usize = 16 << 20;

/// Above this backlog, terminal-generated replies (DA, DSR, …) are dropped:
/// a program that asks without ever reading its input can otherwise grow the
/// queue without bound. Twice the paste limit, so a full paste queue alone
/// never costs a reply.
pub const REPLY_QUEUE_LIMIT: usize = 2 * PASTE_QUEUE_LIMIT;

/// Why the writer turned input away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputRejected {
    /// The PTY is gone (the writer hit EOF/EIO, or never started).
    Closed,
    /// The program is not reading; `pending` bytes are already queued.
    QueueFull { pending: usize },
}

/// The UI thread's handle to a session's writer thread.
///
/// Every write to the PTY happens on that thread, never on the caller's:
/// the master can take only as much as the tty's input queue holds (about
/// 1 KiB on macOS, 4 KiB on Linux) and a program in raw mode that stops
/// reading leaves it full indefinitely. A synchronous write there parked
/// the UI thread, and with it every tab and pane of the window.
///
/// Calls never block and never take a lock: bytes travel over an unbounded
/// channel, and the backlog is an atomic byte counter the writer lowers as
/// the program consumes its input. One FIFO carries keys, pastes and
/// replies, so they reach the program in exactly the order they were sent.
/// What is bounded is the backlog:
///
/// - [`PtyWriter::send`] (keys, mouse and focus reports, typed text) is
///   never refused while the PTY lives. It arrives at human speed, and
///   losing a keystroke silently is worse than queueing it.
/// - [`PtyWriter::send_paste`] is refused, whole, while the backlog is at
///   [`PASTE_QUEUE_LIMIT`] or above. A paste is never cut in two (half a
///   bracketed paste would leave the program in paste mode); a refused one
///   is reported so the widget can say so.
/// - [`PtyWriter::send_reply`] is dropped above [`REPLY_QUEUE_LIMIT`].
///
/// Dropping the handle ends the thread even with bytes still queued:
/// closing a tab never waits for a program that stopped reading.
pub struct PtyWriter {
    tx: Option<mpsc::Sender<Vec<u8>>>,
    pending: Arc<AtomicUsize>,
    /// Set by this handle's drop: the thread stops, queue or not.
    closed: Arc<AtomicBool>,
    /// Set by the thread when the PTY stopped taking input for good.
    dead: Arc<AtomicBool>,
}

impl PtyWriter {
    /// Keys and other small, interactive input. `Err` only once the PTY is
    /// gone.
    pub fn send(&self, data: Vec<u8>) -> Result<(), InputRejected> {
        self.push(data, usize::MAX)
    }

    /// Paste (and programmatic insertions that behave like one). Accepted
    /// whole while the backlog is below [`PASTE_QUEUE_LIMIT`], whatever its
    /// own size; refused whole otherwise.
    pub fn send_paste(&self, data: Vec<u8>) -> Result<(), InputRejected> {
        self.push(data, PASTE_QUEUE_LIMIT)
    }

    /// Replies the emulator generates (device attributes, cursor reports).
    pub fn send_reply(&self, data: Vec<u8>) -> Result<(), InputRejected> {
        self.push(data, REPLY_QUEUE_LIMIT)
    }

    /// Bytes accepted but not yet taken by the program.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::Acquire)
    }

    fn push(&self, data: Vec<u8>, limit: usize) -> Result<(), InputRejected> {
        let tx = self.tx.as_ref().ok_or(InputRejected::Closed)?;
        if self.dead.load(Ordering::Acquire) {
            return Err(InputRejected::Closed);
        }
        if data.is_empty() {
            return Ok(());
        }
        let pending = self.pending();
        if pending >= limit {
            return Err(InputRejected::QueueFull { pending });
        }
        let len = data.len();
        self.pending.fetch_add(len, Ordering::AcqRel);
        tx.send(data).map_err(|_| {
            self.pending.fetch_sub(len, Ordering::AcqRel);
            InputRejected::Closed
        })
    }

    /// Start the writer thread. `write` does one write on that thread; see
    /// [`WriterThread::run`].
    fn spawn(write: impl FnMut(&[u8]) -> io::Result<usize> + Send + 'static) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let pending = Arc::new(AtomicUsize::new(0));
        let closed = Arc::new(AtomicBool::new(false));
        let dead = Arc::new(AtomicBool::new(false));
        let thread = WriterThread {
            rx,
            pending: pending.clone(),
            closed: closed.clone(),
            dead: dead.clone(),
        };
        std::thread::Builder::new()
            .name("terminal-pty-write".into())
            .spawn(move || thread.run(write))?;
        Ok(PtyWriter {
            tx: Some(tx),
            pending,
            closed,
            dead,
        })
    }

    /// A writer that refuses everything (no PTY to write to).
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    fn refusing() -> Self {
        PtyWriter {
            tx: None,
            pending: Arc::new(AtomicUsize::new(0)),
            closed: Arc::new(AtomicBool::new(true)),
            dead: Arc::new(AtomicBool::new(true)),
        }
    }
}

impl Drop for PtyWriter {
    fn drop(&mut self) {
        // The flag stops a writer waiting for the program to read; dropping
        // the sender wakes one waiting for input.
        self.closed.store(true, Ordering::Release);
        self.tx = None;
    }
}

/// The writer thread's end: its own descriptor (or handle) and the queue.
struct WriterThread {
    rx: mpsc::Receiver<Vec<u8>>,
    pending: Arc<AtomicUsize>,
    closed: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
}

impl WriterThread {
    /// Write every chunk in order, as fast as the program takes them.
    /// `write` hands back how many bytes went out, `Ok(0)` meaning "not
    /// now", and waits (briefly) for room itself.
    fn run(self, write: impl FnMut(&[u8]) -> io::Result<usize>) {
        self.pump(write);
        // Refuse further input from here on. The receiver drops with `self`.
        self.dead.store(true, Ordering::Release);
    }

    fn pump(&self, mut write: impl FnMut(&[u8]) -> io::Result<usize>) {
        while let Ok(chunk) = self.rx.recv() {
            let mut offset = 0;
            while offset < chunk.len() {
                if self.closed.load(Ordering::Acquire) {
                    return;
                }
                match write(&chunk[offset..]) {
                    Ok(n) => {
                        offset += n;
                        self.pending.fetch_sub(n, Ordering::AcqRel);
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    // EIO/EOF: the program and its tty are gone.
                    Err(_) => return,
                }
            }
        }
    }
}

/// PTY handle — spawns a shell in a pseudo-terminal.
///
/// macOS uses `openpty` and direct `posix_spawn` file actions, never fork.
/// Linux uses `openpty` plus `std::process::Command::spawn`.
/// The master fd is nonblocking for its whole life. Output is read by one
/// thread (`take_reader`), input written by another (`start_writer`); each
/// holds its own `dup` and waits for readiness with `poll`, so neither ever
/// parks the UI thread.
pub struct Pty {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    master_fd: i32,
    #[cfg(windows)]
    stdin: Arc<Mutex<File>>,
    #[cfg(windows)]
    read_rx: mpsc::Receiver<Vec<u8>>,
    #[cfg(windows)]
    child_pid: i32,
    #[cfg(windows)]
    process_handle: isize,
    #[cfg(windows)]
    job_handle: isize,
    #[cfg(windows)]
    pseudo_console: isize,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    child: Option<UnixChild>,
}

impl Pty {
    /// Spawn the login shell in a new PTY. With `command`, the shell runs
    /// that one job instead of an interactive session (`shell -l -c cmd`,
    /// `cmd.exe /c cmd`) and the PTY ends when it exits — terminal's
    /// `--preview` pager.
    pub fn spawn(
        cols: u16,
        rows: u16,
        shell: Option<&str>,
        command: Option<&str>,
        env: &[(&str, &str)],
        cwd: Option<&std::path::Path>,
    ) -> io::Result<Self> {
        Self::spawn_opts(cols, rows, shell, true, command, env, cwd)
    }

    /// [`spawn`](Self::spawn) with the login flag explicit: `login` runs the
    /// shell as a login shell (`-l`, the default); off, it reads only its
    /// interactive startup files. Windows shells have no such flag.
    pub fn spawn_opts(
        cols: u16,
        rows: u16,
        shell: Option<&str>,
        login: bool,
        command: Option<&str>,
        env: &[(&str, &str)],
        cwd: Option<&std::path::Path>,
    ) -> io::Result<Self> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            Self::spawn_unix(cols, rows, shell, login, command, env, cwd)
        }
        #[cfg(windows)]
        {
            let _ = login;
            Self::spawn_windows(cols, rows, shell, command, env, cwd)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        {
            let _ = (cols, rows, shell, login, command, env, cwd);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "PTY not implemented for this platform",
            ))
        }
    }

    #[cfg(windows)]
    fn spawn_windows(
        cols: u16,
        rows: u16,
        shell: Option<&str>,
        command: Option<&str>,
        env: &[(&str, &str)],
        cwd: Option<&std::path::Path>,
    ) -> io::Result<Self> {
        let shell = shell
            .map(str::to_owned)
            .unwrap_or_else(|| "cmd.exe".to_owned());
        let command_line = windows_shell_command(&shell, command);
        let mut command_line_wide = wide_null(&command_line);
        let mut startup_info = STARTUPINFOEXW::default();
        startup_info.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
        // STARTF_USESTDHANDLES
        startup_info.StartupInfo.dwFlags.0 |= 0x00000100;
        startup_info.StartupInfo.hStdInput = invalid_handle();
        startup_info.StartupInfo.hStdOutput = invalid_handle();
        startup_info.StartupInfo.hStdError = invalid_handle();

        let pipe_security = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: std::ptr::null_mut(),
            bInheritHandle: true.into(),
        };

        let mut conpty_input_read = WinHandle::invalid();
        let mut host_input_write = WinHandle::invalid();
        let mut host_output_read = WinHandle::invalid();
        let mut conpty_output_write = WinHandle::invalid();

        unsafe {
            CreatePipe(
                &mut conpty_input_read.0,
                &mut host_input_write.0,
                Some(&pipe_security),
                0,
            )
            .map_err(windows_err)?;
            CreatePipe(
                &mut host_output_read.0,
                &mut conpty_output_write.0,
                Some(&pipe_security),
                0,
            )
            .map_err(windows_err)?;
            SetHandleInformation(
                host_input_write.raw(),
                HANDLE_FLAG_INHERIT.0,
                HANDLE_FLAGS::default(),
            )
            .map_err(windows_err)?;
            SetHandleInformation(
                host_output_read.raw(),
                HANDLE_FLAG_INHERIT.0,
                HANDLE_FLAGS::default(),
            )
            .map_err(windows_err)?;
        }

        let mut pseudo_console = WinPseudoConsole(unsafe {
            CreatePseudoConsole(
                to_conpty_coord(cols, rows),
                conpty_input_read.raw(),
                conpty_output_write.raw(),
                0,
            )
            .map_err(windows_err)?
        });

        // ConPTY owns these ends now.
        drop(conpty_input_read);
        drop(conpty_output_write);

        let attr_list = ProcThreadAttributeList::new(1)?;
        let pseudo_console_value = pseudo_console.raw();
        unsafe {
            UpdateProcThreadAttribute(
                attr_list.raw(),
                0,
                PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE as usize,
                Some(pseudo_console_value.0 as *const std::ffi::c_void),
                std::mem::size_of::<HPCON>(),
                None,
                None,
            )
            .map_err(windows_err)?;
        }
        startup_info.lpAttributeList = attr_list.raw();

        // Attach a Job Object so dropping the Pty terminates the entire
        // Windows process tree (shell + all children + grandchildren).
        let raw_job = unsafe { win_job_ffi::CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if raw_job.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut job = WinHandle(HANDLE(raw_job));
        unsafe {
            let mut limits = win_job_ffi::JobObjectExtendedLimitInformation::default();
            limits.basic.limit_flags = win_job_ffi::JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = win_job_ffi::SetInformationJobObject(
                job.raw().0,
                win_job_ffi::JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&limits as *const win_job_ffi::JobObjectExtendedLimitInformation).cast(),
                std::mem::size_of::<win_job_ffi::JobObjectExtendedLimitInformation>() as u32,
            );
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
        }

        let env_block = build_windows_env_block(env);
        let env_ptr = Some(env_block.as_ptr().cast::<std::ffi::c_void>());

        let mut process_info = PROCESS_INFORMATION::default();
        let cwd_wide = cwd.map(|path| wide_null_os(path.as_os_str()));
        let cwd_ptr = cwd_wide
            .as_ref()
            .map(|value| PCWSTR(value.as_ptr()))
            .unwrap_or(PCWSTR::null());
        let creation_flags = PROCESS_CREATION_FLAGS(
            EXTENDED_STARTUPINFO_PRESENT.0
                | win_job_ffi::CREATE_UNICODE_ENVIRONMENT
                | win_job_ffi::CREATE_SUSPENDED,
        );
        unsafe {
            CreateProcessW(
                PCWSTR::null(),
                Some(PWSTR(command_line_wide.as_mut_ptr())),
                None,
                None,
                false,
                creation_flags,
                env_ptr,
                cwd_ptr,
                &startup_info.StartupInfo,
                &mut process_info,
            )
            .map_err(windows_err)?;
        }

        let assign_ok =
            unsafe { win_job_ffi::AssignProcessToJobObject(job.raw().0, process_info.hProcess.0) };
        if assign_ok == 0 {
            let err = io::Error::last_os_error();
            unsafe {
                let _ = TerminateProcess(process_info.hProcess, 1);
                let _ = CloseHandle(process_info.hThread);
                let _ = CloseHandle(process_info.hProcess);
            }
            return Err(err);
        }

        unsafe {
            let _ = win_job_ffi::ResumeThread(process_info.hThread.0);
            let _ = CloseHandle(process_info.hThread);
        }
        drop(attr_list);

        let stdin_file = host_input_write.into_file();
        let stdout_file = host_output_read.into_file();
        let stdin = Arc::new(Mutex::new(stdin_file));

        let (read_tx, read_rx) = mpsc::sync_channel::<Vec<u8>>(WINDOWS_READER_BACKLOG_CHUNKS);
        spawn_pipe_reader(stdout_file, read_tx);

        Ok(Self {
            stdin,
            read_rx,
            child_pid: process_info.dwProcessId as i32,
            process_handle: process_info.hProcess.0 as isize,
            job_handle: job.take().0 as isize,
            pseudo_console: pseudo_console.take().0,
        })
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn spawn_unix(
        cols: u16,
        rows: u16,
        shell: Option<&str>,
        login: bool,
        command: Option<&str>,
        env: &[(&str, &str)],
        cwd: Option<&std::path::Path>,
    ) -> io::Result<Self> {
        #[cfg(target_os = "macos")]
        use std::os::fd::AsRawFd;
        use std::os::fd::FromRawFd;
        #[cfg(target_os = "linux")]
        use std::os::unix::process::CommandExt;
        use std::process::Command;
        #[cfg(target_os = "linux")]
        use std::process::Stdio;

        let env_shell = env.iter().find_map(|(key, value)| {
            (*key == "SHELL" && !value.is_empty()).then(|| (*value).to_owned())
        });
        let shell = shell
            .map(str::to_owned)
            .or(env_shell)
            .or_else(|| std::env::var("SHELL").ok())
            .unwrap_or_else(|| "/bin/zsh".to_owned());

        let (master, slave) = unsafe { open_pty(cols, rows)? };
        unsafe {
            set_cloexec(master);
            set_cloexec(slave);
            set_nonblocking(master);
        }
        // Own both descriptors before any fallible setup, including cloning
        // stdio or building the spawn actions.
        let master_file = unsafe { std::fs::File::from_raw_fd(master) };
        let slave_file = unsafe { std::fs::File::from_raw_fd(slave) };

        let mut cmd = Command::new(&shell);
        if login {
            cmd.arg("-l");
        }
        if let Some(command) = command {
            cmd.arg("-c").arg(command);
        }
        cmd.env("TERM", "xterm-256color");
        cmd.env("COLORTERM", "truecolor");
        // A GUI launched by an automation shell must not inherit that
        // shell's color suppression into its interactive terminal.
        cmd.env_remove("NO_COLOR");
        cmd.env("TERM_PROGRAM", "terminal");
        cmd.env("TERM_PROGRAM_VERSION", env!("CARGO_PKG_VERSION"));
        // A terminal spawned inside makepad-wm inherits the compositor's
        // studio vars; the shell's children must not think they are hosted
        // makepad clients.
        cmd.env_remove("STUDIO_HOST");
        cmd.env_remove("STUDIO_BUILD");
        cmd.env_remove("STUDIO_CRATE");
        cmd.env_remove("STUDIO_HANDSHAKE_STDIN");
        cmd.env_remove("MAKEPAD_STDIN_LOOP");
        // Where the platform gives the app a data directory of its own, that
        // is the shell's home and where it starts.
        let platform_home = makepad_widgets::makepad_platform::home::platform_data_dir();
        if let Some(home) = &platform_home {
            cmd.env("HOME", home);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        if let Some(cwd) = cwd.or(platform_home.as_deref()) {
            cmd.current_dir(cwd);
        }

        // Make the spawned shell/session own the slave PTY as controlling terminal,
        // so kernel SIGWINCH delivery works for foreground jobs on resize.
        #[cfg(target_os = "linux")]
        unsafe {
            cmd.pre_exec(move || {
                if libc_ffi::setsid() == -1 {
                    return Err(io::Error::last_os_error());
                }
                if libc_ffi::ioctl(0, libc_ffi::TIOCSCTTY, 0) == -1 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }

        #[cfg(target_os = "macos")]
        let child = pty_spawn::spawn(&cmd, slave_file.as_raw_fd(), &pty_spawn::screen_helper()?)?;
        #[cfg(target_os = "linux")]
        let child = {
            cmd.stdin(Stdio::from(slave_file.try_clone()?));
            cmd.stdout(Stdio::from(slave_file.try_clone()?));
            cmd.stderr(Stdio::from(slave_file));
            cmd.spawn()?
        };

        use std::os::fd::IntoRawFd;
        Ok(Self {
            master_fd: master_file.into_raw_fd(),
            child: Some(child),
        })
    }

    pub fn try_write(&self, data: &[u8]) -> io::Result<usize> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            return write_fd_once(self.master_fd, data);
        }
        #[cfg(windows)]
        {
            let mut stdin = self.stdin.lock().map_err(|_| {
                io::Error::new(io::ErrorKind::BrokenPipe, "terminal stdin lock poisoned")
            })?;
            return stdin.write(data);
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        {
            let _ = data;
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "PTY not implemented for this platform",
            ));
        }
    }

    pub fn write(&self, data: &[u8]) -> io::Result<()> {
        let mut offset = 0usize;
        while offset < data.len() {
            match self.try_write(&data[offset..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "PTY write returned 0",
                    ));
                }
                Ok(n) => offset += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Start this PTY's writer thread and return its handle (see
    /// [`PtyWriter`]). Call once; the thread ends when the handle drops.
    pub fn start_writer(&self) -> io::Result<PtyWriter> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            // Its own descriptor, closed when the thread ends, for the
            // reason `take_reader` gives. The file description (and so
            // O_NONBLOCK) is shared with the master.
            let fd = unsafe { libc_ffi::dup(self.master_fd) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            unsafe { set_cloexec(fd) };
            let owned = OwnedFd(fd);
            return PtyWriter::spawn(move |data| {
                let fd = owned.raw();
                match write_fd_once(fd, data) {
                    Ok(n) => Ok(n),
                    // The tty's input queue is full: the program is not
                    // reading. Wait for room, but only briefly, so the
                    // thread notices a closed session.
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        wait_ready(fd, libc_ffi::POLLOUT, WRITER_POLL_MS)?;
                        Ok(0)
                    }
                    Err(err) => Err(err),
                }
            });
        }
        #[cfg(windows)]
        {
            let stdin = self.stdin.clone();
            return PtyWriter::spawn(move |data| {
                let mut stdin = stdin.lock().map_err(|_| {
                    io::Error::new(io::ErrorKind::BrokenPipe, "terminal stdin lock poisoned")
                })?;
                let n = stdin.write(data)?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "PTY write returned 0",
                    ));
                }
                stdin.flush()?;
                Ok(n)
            });
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        {
            Ok(PtyWriter::refusing())
        }
    }

    /// Take a blocking reader for a dedicated reader thread. On Unix the
    /// master stays NONBLOCKING — `O_NONBLOCK` belongs to the open file
    /// description, which every dup shares, so clearing it for the reader
    /// would make the writer's `write()` block as well (it once did, and a
    /// big paste into a raw-mode program that stopped reading froze the
    /// whole window). The reader waits in `poll` instead. On Windows it
    /// hands over the ConPTY output channel. May only be called once.
    ///
    /// The reader gets its OWN `dup` of the master, and closes it when its
    /// loop ends. That ownership is what keeps a teardown from deadlocking:
    /// `close()` on the last descriptor of a pty master BLOCKS IN THE KERNEL
    /// while a thread is parked on it, and the reader can only leave its
    /// wait once the slave side is gone — so the UI thread would wait on
    /// the reader while the reader waits on the shell. With a dup
    /// outstanding, `Pty::drop`'s close is a refcount decrement that returns
    /// at once, and the tty is torn down by the reader's own close after its
    /// `read()` has returned. (Sharing one raw fd number across threads and
    /// closing it under a live reader was unsound anyway: the number can be
    /// handed straight back out by the next `open`.)
    pub fn take_reader(&mut self) -> PtyReader {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            unsafe {
                // A dup does not inherit FD_CLOEXEC: set it, or the next
                // shell we spawn inherits this master and holds the tty open.
                let read_fd = libc_ffi::dup(self.master_fd);
                let read_fd = if read_fd >= 0 {
                    set_cloexec(read_fd);
                    read_fd
                } else {
                    // Out of descriptors: fall back to sharing (the old
                    // behavior) rather than losing the terminal entirely.
                    self.master_fd
                };
                PtyReader {
                    master_fd: read_fd,
                    owns_fd: read_fd != self.master_fd,
                }
            }
        }
        #[cfg(windows)]
        {
            let (_, dead_rx) = mpsc::channel();
            PtyReader {
                read_rx: std::mem::replace(&mut self.read_rx, dead_rx),
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        {
            PtyReader {}
        }
    }

    pub fn try_read(&self) -> Option<Vec<u8>> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        unsafe {
            let mut buf = [0u8; 4096];
            let n = libc_ffi::read(self.master_fd, buf.as_mut_ptr() as *mut _, buf.len());
            if n > 0 {
                return Some(buf[..n as usize].to_vec());
            }
            if n == 0 {
                return None;
            }

            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(code)
                    if code == libc_ffi::EAGAIN
                        || code == libc_ffi::EWOULDBLOCK
                        || code == libc_ffi::EINTR =>
                {
                    None
                }
                _ => None,
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            #[cfg(windows)]
            {
                return self.read_rx.try_recv().ok();
            }
            #[cfg(not(windows))]
            {
                None
            }
        }
    }

    pub fn resize(&self, cols: u16, rows: u16) -> io::Result<()> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        unsafe {
            let ws = libc_ffi::winsize {
                ws_row: rows,
                ws_col: cols,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            if libc_ffi::ioctl(self.master_fd, libc_ffi::TIOCSWINSZ, &ws) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            #[cfg(windows)]
            {
                let pseudo_console = raw_hpcon(self.pseudo_console);
                unsafe {
                    ResizePseudoConsole(pseudo_console, to_conpty_coord(cols, rows))
                        .map_err(windows_err)?;
                }
            }
            #[cfg(not(windows))]
            {
                let _ = (cols, rows);
            }
        }
        Ok(())
    }

    /// True once the shell process has exited (poll; non-blocking).
    pub fn child_exited(&mut self) -> bool {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            match self.child.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(Some(_))),
                None => true,
            }
        }
        #[cfg(windows)]
        {
            unsafe {
                let handle = raw_handle(self.process_handle);
                if handle.is_invalid() {
                    return true;
                }
                // WAIT_OBJECT_0 == 0 means signaled (process ended).
                WaitForSingleObject(handle, 0).0 == 0
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        {
            true
        }
    }

    /// The process group in the PTY's foreground: the shell itself when it
    /// is at its prompt, else the job it is running.
    pub fn foreground_pgrp(&self) -> Option<i32> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let pgrp = unsafe { libc_ffi::tcgetpgrp(self.master_fd) };
            (pgrp > 0).then_some(pgrp)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            None
        }
    }

    pub fn child_pid(&self) -> i32 {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            self.child.as_ref().map(|c| c.id() as i32).unwrap_or(-1)
        }
        #[cfg(windows)]
        {
            self.child_pid
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        {
            -1
        }
    }
}

/// Blocking read half for a dedicated reader thread (see `Pty::take_reader`).
pub struct PtyReader {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    master_fd: i32,
    /// The fd is this reader's own dup and is closed with it. False only in
    /// the out-of-descriptors fallback, where it is the `Pty`'s to close.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    owns_fd: bool,
    #[cfg(windows)]
    read_rx: mpsc::Receiver<Vec<u8>>,
}

impl PtyReader {
    /// Block until output arrives. `None` = EOF/closed (shell exited).
    pub fn read(&mut self) -> Option<Vec<u8>> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        unsafe {
            let mut buf = [0u8; 65536];
            loop {
                let n = libc_ffi::read(self.master_fd, buf.as_mut_ptr() as *mut _, buf.len());
                if n > 0 {
                    return Some(buf[..n as usize].to_vec());
                }
                if n == 0 {
                    return None;
                }
                let err = io::Error::last_os_error();
                match err.raw_os_error() {
                    Some(code) if code == libc_ffi::EINTR => continue,
                    // Nothing yet: wait for output (or hang-up).
                    Some(code) if code == libc_ffi::EAGAIN || code == libc_ffi::EWOULDBLOCK => {
                        if wait_ready(self.master_fd, libc_ffi::POLLIN, -1).is_err() {
                            return None;
                        }
                    }
                    // EIO on the master is how Linux signals slave close.
                    _ => return None,
                }
            }
        }
        #[cfg(windows)]
        {
            self.read_rx.recv().ok()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        {
            None
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl Drop for PtyReader {
    fn drop(&mut self) {
        if self.owns_fd {
            unsafe {
                libc_ffi::close(self.master_fd);
            }
        }
    }
}

impl Drop for Pty {
    fn drop(&mut self) {
        // The job goes FIRST. Spawning gave the shell its own session, so
        // its pid is also its process-group id: signalling the group takes
        // whatever it started with it (a pager the shell forked instead of
        // exec'ing would otherwise outlive us holding the slave). With the
        // slave gone the reader thread's `read()` returns and it closes its
        // dup — the last reference — which is what actually tears the tty
        // down. Reap rather than `try_wait`: a killed child left unwaited is
        // a zombie for the life of the process, and a Quick-Look panel
        // restarts its pager on every arrow key.
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if let Some(mut child) = self.child.take() {
            // Only signal the GROUP while the child is demonstrably still
            // running: once it has been reaped (`child_exited` polls with
            // `try_wait`) its pid is the kernel's to hand out again, and a
            // group kill on a recycled id would hit a stranger. `kill`/`wait`
            // below are safe either way — std remembers the exit status.
            if matches!(child.try_wait(), Ok(None)) {
                unsafe {
                    libc_ffi::killpg(child.id() as i32, libc_ffi::SIGKILL);
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        unsafe {
            libc_ffi::close(self.master_fd);
        }
        #[cfg(windows)]
        unsafe {
            let job_handle = raw_handle(self.job_handle);
            if !job_handle.is_invalid() {
                let _ = CloseHandle(job_handle);
                self.job_handle = 0;
            }
            let process_handle = raw_handle(self.process_handle);
            if !process_handle.is_invalid() {
                let _ = TerminateProcess(process_handle, 1);
                let _ = WaitForSingleObject(process_handle, 50);
                let _ = CloseHandle(process_handle);
                self.process_handle = 0;
            }
            let pseudo_console = raw_hpcon(self.pseudo_console);
            if !pseudo_console.is_invalid() {
                ClosePseudoConsole(pseudo_console);
                self.pseudo_console = 0;
            }
        }
    }
}

#[cfg(windows)]
fn windows_err(err: windows::core::Error) -> io::Error {
    io::Error::other(err.to_string())
}

#[cfg(windows)]
fn wide_null(value: &str) -> Vec<u16> {
    value.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn wide_null_os(value: &std::ffi::OsStr) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    value.encode_wide().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn build_windows_env_block(extra: &[(&str, &str)]) -> Vec<u16> {
    let mut map: BTreeMap<String, (String, String)> = BTreeMap::new();
    for (k, v) in std::env::vars() {
        map.insert(k.to_ascii_uppercase(), (k, v));
    }
    for (k, v) in [
        ("TERM", "xterm-256color"),
        ("COLORTERM", "truecolor"),
        ("PYTHONUTF8", "1"),
        ("TERM_PROGRAM", "terminal"),
        ("TERM_PROGRAM_VERSION", env!("CARGO_PKG_VERSION")),
    ] {
        map.insert(k.to_ascii_uppercase(), (k.to_owned(), v.to_owned()));
    }
    for (k, v) in extra {
        if v.is_empty() {
            map.remove(&k.to_ascii_uppercase());
        } else {
            map.insert(k.to_ascii_uppercase(), ((*k).to_owned(), (*v).to_owned()));
        }
    }
    let mut block: Vec<u16> = Vec::new();
    for (_, (k, v)) in map {
        let entry = format!("{k}={v}");
        block.extend(entry.encode_utf16());
        block.push(0);
    }
    block.push(0);
    block
}

#[cfg(windows)]
fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(windows)]
fn quote_windows_argv_arg(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..backslashes * 2 + 1 {
                    out.push('\\');
                }
                backslashes = 0;
                out.push('"');
            }
            _ => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(ch);
            }
        }
    }
    for _ in 0..backslashes * 2 {
        out.push('\\');
    }
    out.push('"');
    out
}

#[cfg(windows)]
fn windows_shell_command(shell: &str, command: Option<&str>) -> String {
    let quoted_shell = if shell.contains(' ') && !shell.starts_with('"') {
        format!("\"{shell}\"")
    } else {
        shell.to_owned()
    };
    let Some(command) = command else {
        return quoted_shell;
    };
    let lower = std::path::Path::new(shell)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(shell)
        .to_ascii_lowercase();
    if lower.contains("powershell") || lower == "pwsh" || lower == "pwsh.exe" {
        let utf16: Vec<u8> = command
            .encode_utf16()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        let encoded = base64_encode(&utf16);
        format!("{quoted_shell} -NoLogo -NoProfile -EncodedCommand {encoded}")
    } else if lower.contains("bash")
        || lower == "sh"
        || lower == "sh.exe"
        || lower.contains("brush")
        || lower.contains("octosh")
        || lower == "nu"
        || lower == "nu.exe"
    {
        format!("{quoted_shell} -c {}", quote_windows_argv_arg(command))
    } else {
        format!("{quoted_shell} /c {command}")
    }
}

#[cfg(windows)]
fn to_conpty_coord(cols: u16, rows: u16) -> COORD {
    COORD {
        X: cols.clamp(1, i16::MAX as u16) as i16,
        Y: rows.clamp(1, i16::MAX as u16) as i16,
    }
}

#[cfg(windows)]
fn raw_handle(raw: isize) -> HANDLE {
    HANDLE(raw as *mut std::ffi::c_void)
}

#[cfg(windows)]
fn raw_hpcon(raw: isize) -> HPCON {
    HPCON(raw)
}

#[cfg(windows)]
fn invalid_handle() -> HANDLE {
    HANDLE((-1isize) as *mut std::ffi::c_void)
}

#[cfg(windows)]
struct WinPseudoConsole(HPCON);

#[cfg(windows)]
impl WinPseudoConsole {
    fn raw(&self) -> HPCON {
        self.0
    }

    fn take(&mut self) -> HPCON {
        let handle = self.0;
        self.0 = HPCON::default();
        handle
    }
}

#[cfg(windows)]
impl Drop for WinPseudoConsole {
    fn drop(&mut self) {
        unsafe {
            if !self.0.is_invalid() {
                ClosePseudoConsole(self.0);
            }
        }
    }
}

#[cfg(windows)]
struct WinHandle(HANDLE);

#[cfg(windows)]
impl WinHandle {
    fn invalid() -> Self {
        Self(HANDLE::default())
    }

    fn raw(&self) -> HANDLE {
        self.0
    }

    fn take(&mut self) -> HANDLE {
        let handle = self.0;
        self.0 = HANDLE::default();
        handle
    }

    fn into_file(mut self) -> File {
        let handle = self.take();
        unsafe { File::from_raw_handle(handle.0) }
    }
}

#[cfg(windows)]
impl Drop for WinHandle {
    fn drop(&mut self) {
        unsafe {
            if !self.0.is_invalid() {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

#[cfg(windows)]
struct ProcThreadAttributeList {
    _storage: Vec<u8>,
    list: LPPROC_THREAD_ATTRIBUTE_LIST,
}

#[cfg(windows)]
impl ProcThreadAttributeList {
    fn new(attribute_count: u32) -> io::Result<Self> {
        let mut size = 0usize;
        unsafe {
            let _ = InitializeProcThreadAttributeList(None, attribute_count, Some(0), &mut size);
        }
        if size == 0 {
            return Err(io::Error::other(
                "InitializeProcThreadAttributeList returned size 0",
            ));
        }

        let mut storage = vec![0u8; size];
        let list = LPPROC_THREAD_ATTRIBUTE_LIST(storage.as_mut_ptr().cast());
        unsafe {
            InitializeProcThreadAttributeList(Some(list), attribute_count, Some(0), &mut size)
                .map_err(windows_err)?;
        }
        Ok(Self {
            _storage: storage,
            list,
        })
    }

    fn raw(&self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.list
    }
}

#[cfg(windows)]
impl Drop for ProcThreadAttributeList {
    fn drop(&mut self) {
        unsafe {
            DeleteProcThreadAttributeList(self.list);
        }
    }
}

#[cfg(windows)]
fn spawn_pipe_reader<R: Read + Send + 'static>(mut reader: R, tx: mpsc::SyncSender<Vec<u8>>) {
    std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if tx.send(buf[..n].to_vec()).is_err() {
                        break;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    });
}

/// How long the writer thread waits for the program to make room before it
/// checks whether its session has closed.
#[cfg(any(target_os = "macos", target_os = "linux"))]
const WRITER_POLL_MS: i32 = 100;

/// A descriptor the writer thread owns and closes when it ends.
#[cfg(any(target_os = "macos", target_os = "linux"))]
struct OwnedFd(i32);

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl OwnedFd {
    /// A method, not the field: the writer closure must capture (own) the
    /// whole value, or edition-2021 capture would take just the `i32` and
    /// close the descriptor as soon as the closure is built.
    fn raw(&self) -> i32 {
        self.0
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl Drop for OwnedFd {
    fn drop(&mut self) {
        unsafe {
            libc_ffi::close(self.0);
        }
    }
}

/// Wait up to `timeout_ms` (-1: forever) for `events` on `fd`. `Err` once
/// the other side has hung up or the fd is unusable and `events` cannot
/// happen any more; `Ok` on readiness, timeout or a signal.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn wait_ready(fd: i32, events: i16, timeout_ms: i32) -> io::Result<()> {
    let mut pfd = libc_ffi::pollfd {
        fd,
        events,
        revents: 0,
    };
    let n = unsafe { libc_ffi::poll(&mut pfd, 1, timeout_ms) };
    if n < 0 {
        let err = io::Error::last_os_error();
        return match err.raw_os_error() {
            Some(code) if code == libc_ffi::EINTR => Ok(()),
            _ => Err(err),
        };
    }
    let gone = libc_ffi::POLLHUP | libc_ffi::POLLERR | libc_ffi::POLLNVAL;
    if pfd.revents & events == 0 && pfd.revents & gone != 0 {
        return Err(io::Error::new(io::ErrorKind::BrokenPipe, "PTY hung up"));
    }
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn write_fd_once(fd: i32, data: &[u8]) -> io::Result<usize> {
    let n = unsafe { libc_ffi::write(fd, data.as_ptr() as *const _, data.len()) };
    if n > 0 {
        return Ok(n as usize);
    }
    if n == 0 {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "PTY write returned 0",
        ));
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(code) if code == libc_ffi::EINTR => {
            Err(io::Error::new(io::ErrorKind::Interrupted, err))
        }
        Some(code) if code == libc_ffi::EAGAIN || code == libc_ffi::EWOULDBLOCK => {
            Err(io::Error::new(io::ErrorKind::WouldBlock, err))
        }
        _ => Err(err),
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
unsafe fn set_cloexec(fd: i32) {
    let flags = libc_ffi::fcntl_int(fd, libc_ffi::F_GETFD, 0);
    if flags >= 0 {
        libc_ffi::fcntl_int(fd, libc_ffi::F_SETFD, flags | libc_ffi::FD_CLOEXEC);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
unsafe fn set_nonblocking(fd: i32) {
    let flags = libc_ffi::fcntl_int(fd, libc_ffi::F_GETFL, 0);
    if flags >= 0 {
        libc_ffi::fcntl_int(fd, libc_ffi::F_SETFL, flags | libc_ffi::O_NONBLOCK);
    }
}

/// Open a PTY master/slave pair. Returns `(master_fd, slave_fd)`.
#[cfg(any(target_os = "macos", target_os = "linux"))]
unsafe fn open_pty(cols: u16, rows: u16) -> io::Result<(i32, i32)> {
    let mut master: i32 = -1;
    let mut slave: i32 = -1;
    let ws = libc_ffi::winsize {
        ws_row: rows,
        ws_col: cols,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };

    let ret = libc_ffi::openpty(
        &mut master,
        &mut slave,
        std::ptr::null_mut(),
        std::ptr::null(),
        &ws,
    );
    if ret != 0 {
        return Err(io::Error::last_os_error());
    }

    Ok((master, slave))
}

/// Minimal FFI bindings — no libc crate dependency.
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod libc_ffi {
    #[cfg_attr(any(target_os = "macos", target_os = "linux"), link(name = "util"))]
    extern "C" {
        pub fn openpty(
            amaster: *mut i32,
            aslave: *mut i32,
            name: *mut i8,
            termp: *const std::ffi::c_void,
            winp: *const winsize,
        ) -> i32;
    }

    extern "C" {
        pub fn close(fd: i32) -> i32;
        pub fn dup(fd: i32) -> i32;
        pub fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
        pub fn write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
        pub fn ioctl(fd: i32, request: usize, ...) -> i32;
        pub fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        pub fn poll(fds: *mut pollfd, nfds: NfdsT, timeout: i32) -> i32;
        #[cfg(target_os = "linux")]
        pub fn setsid() -> i32;
        pub fn killpg(pgrp: i32, sig: i32) -> i32;
        pub fn tcgetpgrp(fd: i32) -> i32;
    }

    pub const SIGKILL: i32 = 9;

    pub unsafe fn fcntl_int(fd: i32, cmd: i32, arg: i32) -> i32 {
        fcntl(fd, cmd, arg)
    }

    pub const F_GETFD: i32 = 1;
    pub const F_SETFD: i32 = 2;
    pub const F_GETFL: i32 = 3;
    pub const F_SETFL: i32 = 4;
    pub const FD_CLOEXEC: i32 = 1;

    #[cfg(target_os = "macos")]
    pub const O_NONBLOCK: i32 = 0x0004;
    #[cfg(target_os = "linux")]
    pub const O_NONBLOCK: i32 = 0x0800;

    pub const EINTR: i32 = 4;
    #[cfg(target_os = "macos")]
    pub const EAGAIN: i32 = 35;
    #[cfg(target_os = "macos")]
    pub const EWOULDBLOCK: i32 = 35;
    #[cfg(target_os = "linux")]
    pub const EAGAIN: i32 = 11;
    #[cfg(target_os = "linux")]
    pub const EWOULDBLOCK: i32 = 11;

    #[cfg(target_os = "macos")]
    pub const TIOCSWINSZ: usize = 0x80087467;
    #[cfg(target_os = "linux")]
    pub const TIOCSWINSZ: usize = 0x5414;
    #[cfg(target_os = "linux")]
    pub const TIOCSCTTY: usize = 0x540E;

    #[cfg(target_os = "macos")]
    pub type NfdsT = std::ffi::c_uint;
    #[cfg(target_os = "linux")]
    pub type NfdsT = std::ffi::c_ulong;

    pub const POLLIN: i16 = 0x1;
    pub const POLLOUT: i16 = 0x4;
    pub const POLLERR: i16 = 0x8;
    pub const POLLHUP: i16 = 0x10;
    pub const POLLNVAL: i16 = 0x20;

    #[repr(C)]
    pub struct pollfd {
        pub fd: i32,
        pub events: i16,
        pub revents: i16,
    }

    #[repr(C)]
    pub struct winsize {
        pub ws_row: u16,
        pub ws_col: u16,
        pub ws_xpixel: u16,
        pub ws_ypixel: u16,
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;

    #[test]
    fn windows_shell_command_handles_all_backends() {
        let ps = windows_shell_command("powershell.exe", Some("Write-Output \"hi\""));
        assert!(ps.starts_with("powershell.exe -NoLogo -NoProfile -EncodedCommand "));
        let pwsh = windows_shell_command(r"C:\Program Files\PowerShell\7\pwsh.exe", Some("echo 1"));
        assert!(pwsh.starts_with(r#""C:\Program Files\PowerShell\7\pwsh.exe" -NoLogo -NoProfile -EncodedCommand "#));
        let brush = windows_shell_command(r"C:\shells\brush.exe", Some(r#"echo "a b""#));
        assert_eq!(brush, r#"C:\shells\brush.exe -c "echo \"a b\"""#);
        let cmd = windows_shell_command("cmd.exe", Some("echo ok"));
        assert_eq!(cmd, "cmd.exe /c echo ok");
        let interactive = windows_shell_command(r"C:\Program Files\Git\bin\bash.exe", None);
        assert_eq!(interactive, r#""C:\Program Files\Git\bin\bash.exe""#);
    }

    #[test]
    fn windows_env_block_merges_and_terminates() {
        let block = build_windows_env_block(&[
            ("MAKEPAD_WIN_TEST_KEY", "hello_世界"),
            ("TERM", "xterm-ghostty"),
        ]);
        assert!(block.ends_with(&[0, 0]));
        let entries: Vec<String> = block
            .split(|&u| u == 0)
            .filter(|s| !s.is_empty())
            .map(String::from_utf16_lossy)
            .collect();
        assert!(entries.iter().any(|e| e == "MAKEPAD_WIN_TEST_KEY=hello_世界"));
        assert!(entries.iter().any(|e| e == "TERM=xterm-ghostty"));
        assert!(entries.iter().any(|e| e == "COLORTERM=truecolor"));
    }
}
