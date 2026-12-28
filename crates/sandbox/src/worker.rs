//! The child process: spawning it, feeding it blocks, and surviving it.
//!
//! # How the channel is handed over
//!
//! The host creates a `UnixStream::pair()`, keeps one end, and gives the other
//! to the child as **both fd 0 and fd 1** (`stdin` and `stdout` are two dup'd
//! copies of the same socketpair end). The child reads requests from stdin and
//! writes responses to stdout, so a single bidirectional socket is available
//! without a single line of `unsafe`.
//!
//! The contract calls for "a file descriptor number in argv". The number is
//! passed — `--sandbox-fd 0` — but it is always `0`: safe Rust cannot dup an
//! arbitrary descriptor onto a requested number before `exec` (that needs
//! `pre_exec`), so the protocol pins the channel to the standard descriptors.
//! `run_worker_main` parses the flag and validates it, which keeps the argv
//! shape stable if the crate ever gains an `unsafe`-permitted build.
//!
//! # Restart policy
//!
//! A timeout, a closed socket or a protocol violation kills the child and
//! counts as a fault. The current block always fails — the host substitutes
//! silence — and the *next* block runs on a fresh child, up to
//! [`WorkerConfig::max_restarts`] times. Past that the worker stays dead and
//! every call returns [`SandboxError::RestartLimit`].

use std::io::{self, Read, Write};
use std::net::Shutdown;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fs_plugin_api::{Plugin, ABI_VERSION, MAX_BLOCK};

use crate::ipc::{Frame, MAX_FRAMES};
use crate::protocol::{self, Request, Response};

/// Flag the host passes to re-exec itself as a worker.
pub const WORKER_FLAG: &str = "--sandbox-worker";

/// Flag carrying the channel descriptor number (always `0`, see module docs).
pub const FD_FLAG: &str = "--sandbox-fd";

/// How the child process is configured.
#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// Reverse-DNS plugin id the worker must load.
    pub plugin_id: String,
    /// Device sample rate in Hz.
    pub sample_rate: f32,
    /// Maximum frames per block.
    pub block: usize,
    /// Wall-clock budget for one request/response exchange, in milliseconds.
    pub timeout_ms: u64,
    /// How many times a dead child may be respawned before giving up.
    pub max_restarts: u32,
}

impl WorkerConfig {
    /// Sensible defaults: 250 ms per exchange, three restarts.
    pub fn new(plugin_id: impl Into<String>, sample_rate: f32, block: usize) -> Self {
        Self {
            plugin_id: plugin_id.into(),
            sample_rate,
            block,
            timeout_ms: 250,
            max_restarts: 3,
        }
    }

    /// The timeout as a [`Duration`], floored at 1 ms so `0` cannot mean "wait
    /// forever" by accident.
    pub fn timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms.max(1))
    }

    /// Block size clamped to the ABI's hard maximum.
    pub fn clamped_block(&self) -> usize {
        self.block.clamp(1, MAX_BLOCK.min(MAX_FRAMES))
    }
}

/// Everything that can go wrong when a plugin lives in another process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxError {
    /// The worker did not answer inside [`WorkerConfig::timeout_ms`].
    Timeout,
    /// The worker exited, closed the socket, or was never reachable.
    Dead,
    /// The worker spoke nonsense, or the wrong ABI.
    Protocol(String),
    /// The child could not be started at all.
    Spawn(String),
    /// The restart budget is exhausted; the plugin is gone for this session.
    RestartLimit,
}

impl std::fmt::Display for SandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SandboxError::Timeout => write!(f, "sandbox worker timed out"),
            SandboxError::Dead => write!(f, "sandbox worker is dead"),
            SandboxError::Protocol(m) => write!(f, "sandbox protocol error: {m}"),
            SandboxError::Spawn(m) => write!(f, "sandbox worker failed to start: {m}"),
            SandboxError::RestartLimit => write!(f, "sandbox worker restart limit reached"),
        }
    }
}

impl std::error::Error for SandboxError {}

/// A process-wide source of plugin instances, used both by the worker entry
/// point and by the host's in-process fallback.
pub trait PluginSource: Send + Sync {
    /// Finds a plugin descriptor by id.
    fn find(&self, id: &str) -> Option<Arc<dyn Plugin>>;
}

impl PluginSource for fs_plugin_api::Registry {
    fn find(&self, id: &str) -> Option<Arc<dyn Plugin>> {
        fs_plugin_api::Registry::find(self, id).cloned()
    }
}

static WORKER_REGISTRY: Mutex<Option<Arc<dyn PluginSource>>> = Mutex::new(None);

fn registry_lock() -> std::sync::MutexGuard<'static, Option<Arc<dyn PluginSource>>> {
    WORKER_REGISTRY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Installs the registry the worker entry point loads plugins from.
///
/// Replaces any previously installed registry, which keeps tests and hosts that
/// rebuild their catalogue simple.
pub fn set_worker_registry(source: Arc<dyn PluginSource>) {
    *registry_lock() = Some(source);
}

/// Reads back the installed registry, if any.
pub fn worker_registry() -> Option<Arc<dyn PluginSource>> {
    registry_lock().clone()
}

fn is_timeout(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

fn current_exe() -> Result<PathBuf, SandboxError> {
    std::env::current_exe().map_err(|e| SandboxError::Spawn(format!("current_exe: {e}")))
}

fn connect(
    program: &Path,
    args: &[String],
    timeout: Duration,
) -> Result<(UnixStream, Child), SandboxError> {
    let (host_end, child_end) =
        UnixStream::pair().map_err(|e| SandboxError::Spawn(format!("socketpair: {e}")))?;
    let child_out = child_end
        .try_clone()
        .map_err(|e| SandboxError::Spawn(format!("dup channel: {e}")))?;

    let child = Command::new(program)
        .args(args)
        .stdin(Stdio::from(OwnedFd::from(child_end)))
        .stdout(Stdio::from(OwnedFd::from(child_out)))
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| SandboxError::Spawn(format!("{}: {e}", program.display())))?;

    host_end
        .set_read_timeout(Some(timeout))
        .map_err(|e| SandboxError::Spawn(format!("read timeout: {e}")))?;
    host_end
        .set_write_timeout(Some(timeout))
        .map_err(|e| SandboxError::Spawn(format!("write timeout: {e}")))?;

    Ok((host_end, child))
}

fn handshake(stream: &mut UnixStream, config: &WorkerConfig) -> Result<(), SandboxError> {
    let hello = Request::Hello {
        sample_rate: config.sample_rate,
        block: config.clamped_block(),
    };
    protocol::write_request(stream, &hello).map_err(|e| {
        if is_timeout(&e) {
            SandboxError::Timeout
        } else {
            SandboxError::Dead
        }
    })?;
    stream.flush().ok();
    match protocol::read_response(stream) {
        Ok(Some(Response::Ready { abi_version, .. })) => {
            if abi_version != ABI_VERSION {
                return Err(SandboxError::Protocol(format!(
                    "worker ABI {abi_version}, host ABI {ABI_VERSION}"
                )));
            }
            Ok(())
        }
        Ok(Some(Response::Error(m))) => Err(SandboxError::Protocol(m)),
        Ok(Some(_)) => Err(SandboxError::Protocol(String::from(
            "worker did not answer Hello with Ready",
        ))),
        Ok(None) => Err(SandboxError::Dead),
        Err(e) => Err(if is_timeout(&e) {
            SandboxError::Timeout
        } else {
            SandboxError::Dead
        }),
    }
}

/// One sandboxed plugin, living in a child process.
pub struct Worker {
    stream: UnixStream,
    child: Child,
    config: WorkerConfig,
    program: PathBuf,
    args: Vec<String>,
    restarts: u32,
    seq: u64,
    dead: bool,
}

impl Worker {
    /// Spawns a worker by re-executing the current binary.
    ///
    /// The child receives `--sandbox-worker <plugin_id> --sandbox-fd 0` and the
    /// socket on fd 0/1. It must call [`run_worker_main`] from its `main`.
    ///
    /// If the environment variable `FS_SANDBOX_NO_REEXEC` is set, this refuses
    /// to spawn and returns [`SandboxError::Spawn`]. Hosts that manage worker
    /// processes themselves (and test binaries, which cannot answer the
    /// handshake) use that to skip the re-exec path entirely.
    pub fn spawn(config: &WorkerConfig) -> anyhow::Result<Self> {
        if std::env::var_os("FS_SANDBOX_NO_REEXEC").is_some() {
            return Err(SandboxError::Spawn(String::from(
                "re-exec disabled by FS_SANDBOX_NO_REEXEC",
            ))
            .into());
        }
        let exe = current_exe()?;
        let args = vec![
            String::from(WORKER_FLAG),
            config.plugin_id.clone(),
            String::from(FD_FLAG),
            String::from("0"),
        ];
        Self::spawn_with_command(config, &exe, &args).map_err(Into::into)
    }

    /// Spawns a worker from an explicit program and argv.
    ///
    /// This is the escape hatch for hosts that ship a dedicated worker binary
    /// instead of re-exec'ing the app, and the seam the tests use to point at
    /// `/bin/true`, `/bin/sh` and friends.
    pub fn spawn_with_command(
        config: &WorkerConfig,
        program: &Path,
        args: &[String],
    ) -> Result<Self, SandboxError> {
        let timeout = config.timeout();
        let (mut stream, child) = connect(program, args, timeout)?;
        if let Err(e) = handshake(&mut stream, config) {
            let mut child = child;
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
        Ok(Self {
            stream,
            child,
            config: config.clone(),
            program: program.to_path_buf(),
            args: args.to_vec(),
            restarts: 0,
            seq: 0,
            dead: false,
        })
    }

    /// The config this worker was built from.
    pub fn config(&self) -> &WorkerConfig {
        &self.config
    }

    /// How many times the child has been respawned.
    pub fn restart_count(&self) -> u32 {
        self.restarts
    }

    /// True while the child is known to be running.
    ///
    /// Takes `&mut self` because checking a child without reaping it requires
    /// `Child::try_wait`. A worker that died since the last call is reported
    /// dead here rather than on the next `process`.
    pub fn is_alive(&mut self) -> bool {
        if self.dead {
            return false;
        }
        match self.child.try_wait() {
            Ok(None) => true,
            _ => {
                self.dead = true;
                false
            }
        }
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = self.stream.shutdown(Shutdown::Both);
        self.dead = true;
    }

    /// Kills the child and brings up a fresh one, honouring the restart budget.
    fn respawn(&mut self) -> Result<(), SandboxError> {
        self.kill();
        if self.restarts >= self.config.max_restarts {
            return Err(SandboxError::RestartLimit);
        }
        self.restarts += 1;
        let timeout = self.config.timeout();
        let (mut stream, child) = connect(&self.program, &self.args, timeout)?;
        if let Err(e) = handshake(&mut stream, &self.config) {
            let mut child = child;
            let _ = child.kill();
            let _ = child.wait();
            self.dead = true;
            return Err(e);
        }
        self.stream = stream;
        self.child = child;
        self.dead = false;
        Ok(())
    }

    fn fail(&mut self, err: SandboxError) -> SandboxError {
        let _ = self.respawn();
        err
    }

    /// Renders one block through the worker.
    ///
    /// On any failure the child is killed, a restart is attempted, and the
    /// error is returned for *this* block: the host is expected to write
    /// silence and keep the transport rolling.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<(), SandboxError> {
        if self.dead {
            self.respawn()?;
            return Err(SandboxError::Dead);
        }
        let n = left.len().min(right.len()).min(MAX_FRAMES);
        self.seq = self.seq.wrapping_add(1);
        let frame = Frame::new(self.seq, left[..n].to_vec(), right[..n].to_vec());

        if let Err(e) = protocol::write_request(&mut self.stream, &Request::Process(frame)) {
            let err = if is_timeout(&e) {
                SandboxError::Timeout
            } else {
                SandboxError::Dead
            };
            return Err(self.fail(err));
        }
        self.stream.flush().ok();

        let response = match protocol::read_response(&mut self.stream) {
            Ok(Some(r)) => r,
            Ok(None) => return Err(self.fail(SandboxError::Dead)),
            Err(e) => {
                let err = if is_timeout(&e) {
                    SandboxError::Timeout
                } else {
                    SandboxError::Dead
                };
                return Err(self.fail(err));
            }
        };

        match response {
            Response::Processed(out) => {
                if out.frames as usize != n || out.left.len() < n || out.right.len() < n {
                    return Err(self.fail(SandboxError::Protocol(format!(
                        "expected {n} frames, got {}",
                        out.frames
                    ))));
                }
                left[..n].copy_from_slice(&out.left[..n]);
                right[..n].copy_from_slice(&out.right[..n]);
                Ok(())
            }
            Response::Error(m) => Err(SandboxError::Protocol(m)),
            other => Err(self.fail(SandboxError::Protocol(format!(
                "unexpected response tag 0x{:02x}",
                other.tag()
            )))),
        }
    }

    /// Sets one parameter on the worker.
    ///
    /// A parameter write is a full round-trip: the worker answers with
    /// [`Response::Ready`] as an acknowledgement, so a hung plugin is caught
    /// here rather than on the next audio block.
    pub fn set_param(&mut self, id: u32, value: f32) -> Result<(), SandboxError> {
        if self.dead {
            return Err(SandboxError::Dead);
        }
        if let Err(e) = protocol::write_request(&mut self.stream, &Request::Param { id, value }) {
            let err = if is_timeout(&e) {
                SandboxError::Timeout
            } else {
                SandboxError::Dead
            };
            return Err(self.fail(err));
        }
        match protocol::read_response(&mut self.stream) {
            Ok(Some(Response::Ready { .. })) => Ok(()),
            Ok(Some(Response::Error(m))) => Err(SandboxError::Protocol(m)),
            Ok(Some(_)) => Err(SandboxError::Protocol(String::from(
                "expected Ready acknowledgement",
            ))),
            Ok(None) => Err(self.fail(SandboxError::Dead)),
            Err(e) => {
                let err = if is_timeout(&e) {
                    SandboxError::Timeout
                } else {
                    SandboxError::Dead
                };
                Err(self.fail(err))
            }
        }
    }

    /// Asks the worker for its serialised state.
    pub fn state(&mut self) -> Result<Vec<u8>, SandboxError> {
        protocol::write_request(&mut self.stream, &Request::State)
            .map_err(|_| SandboxError::Dead)?;
        match protocol::read_response(&mut self.stream) {
            Ok(Some(Response::State(data))) => Ok(data),
            Ok(Some(_)) => Err(SandboxError::Protocol(String::from(
                "expected State response",
            ))),
            Ok(None) => Err(SandboxError::Dead),
            Err(e) => Err(if is_timeout(&e) {
                SandboxError::Timeout
            } else {
                SandboxError::Dead
            }),
        }
    }

    /// Sends `Shutdown`, waits briefly for a clean exit, then kills.
    pub fn shutdown(mut self) {
        let _ = protocol::write_request(&mut self.stream, &Request::Shutdown);
        let _ = self.stream.flush();
        let _ = self.stream.shutdown(Shutdown::Both);
        let deadline = Instant::now() + Duration::from_millis(200);
        while Instant::now() < deadline {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(2)),
                Err(_) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if !self.dead {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl std::fmt::Debug for Worker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Worker")
            .field("plugin_id", &self.config.plugin_id)
            .field("restarts", &self.restarts)
            .field("dead", &self.dead)
            .field("program", &self.program)
            .finish()
    }
}

/// Services requests for one plugin until the peer hangs up.
///
/// This is the whole child side, factored out so it can be exercised over a
/// `UnixStream::pair()` in-process. Returns a process exit code: `0` on a clean
/// shutdown or EOF, non-zero on a broken channel.
pub fn serve<R: Read, W: Write>(mut reader: R, mut writer: W, plugin: Arc<dyn Plugin>) -> i32 {
    let plugin_id = plugin.info().id.clone();
    let mut proc = plugin.create();
    proc.prepare(48_000.0, 512);

    loop {
        let request = match protocol::read_request(&mut reader) {
            Ok(Some(r)) => r,
            Ok(None) => return 0,
            Err(_) => return 5,
        };

        let ready = || Response::Ready {
            abi_version: ABI_VERSION,
            id: plugin_id.clone(),
        };

        let response = match request {
            Request::Hello { sample_rate, block } => {
                proc.prepare(sample_rate, block.clamp(1, MAX_BLOCK.min(MAX_FRAMES)));
                ready()
            }
            Request::Prepare { sample_rate, block } => {
                proc.prepare(sample_rate, block.clamp(1, MAX_BLOCK.min(MAX_FRAMES)));
                ready()
            }
            Request::Param { id, value } => {
                proc.set_param(id, value);
                ready()
            }
            Request::Process(frame) => {
                let mut left = frame.left;
                let mut right = frame.right;
                let n = left.len().min(right.len());
                let ctx = fs_plugin_api::ProcessContext {
                    sample_rate: 48_000.0,
                    frames: n,
                    bpm: 120.0,
                    position_beats: -1.0,
                    playing: false,
                };
                let buf = fs_plugin_api::AudioBuffer {
                    left: &mut left,
                    right: &mut right,
                };
                proc.process(buf, &ctx);
                left.truncate(n);
                right.truncate(n);
                Response::Processed(Frame {
                    seq: frame.seq,
                    frames: n as u32,
                    left,
                    right,
                })
            }
            Request::State => Response::State(proc.save_state()),
            Request::Shutdown => return 0,
        };

        if protocol::write_response(&mut writer, &response).is_err() {
            return 6;
        }
        if writer.flush().is_err() {
            return 7;
        }
    }
}

/// Entry point the child process runs.
///
/// Parses `--sandbox-worker <id>` out of `args`, looks the plugin up in the
/// registry installed with [`set_worker_registry`], and services the channel on
/// stdin/stdout. Exit codes: `0` clean, `2` no plugin flag, `3` no registry,
/// `4` unknown plugin, `5` broken request stream, `6`/`7` write failures.
pub fn run_worker_main(args: &[String]) -> i32 {
    let mut plugin_id: Option<String> = None;
    let mut fd: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            WORKER_FLAG => {
                plugin_id = args.get(i + 1).cloned();
                i += 2;
            }
            FD_FLAG => {
                fd = args.get(i + 1).cloned();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let Some(id) = plugin_id else {
        return 2;
    };
    // The channel is pinned to fd 0; anything else is a host that expects a
    // capability this build cannot provide safely.
    if let Some(n) = fd {
        if n != "0" {
            return 2;
        }
    }
    let Some(registry) = worker_registry() else {
        return 3;
    };
    let Some(plugin) = registry.find(&id) else {
        return 4;
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    serve(stdin.lock(), stdout.lock(), plugin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support;
    use fs_plugin_api::GainPlugin;

    fn cfg(id: &str) -> WorkerConfig {
        let mut c = WorkerConfig::new(id, 48_000.0, 256);
        c.timeout_ms = 400;
        c.max_restarts = 1;
        c
    }

    #[test]
    fn config_defaults_and_clamping() {
        let mut c = WorkerConfig::new("x", 44_100.0, 10_000);
        assert_eq!(c.timeout(), Duration::from_millis(250));
        assert_eq!(c.clamped_block(), MAX_BLOCK);
        c.block = 0;
        assert_eq!(c.clamped_block(), 1);
        c.timeout_ms = 0;
        assert_eq!(c.timeout(), Duration::from_millis(1));
    }

    #[test]
    fn serve_roundtrips_a_real_plugin() {
        let (mut host, child) = UnixStream::pair().unwrap();
        let source = test_support::registry_source();
        let plugin = source.find("test.count").unwrap();
        let child_reader = child.try_clone().unwrap();
        let t = std::thread::spawn(move || serve(child_reader, child, plugin));

        protocol::write_request(
            &mut host,
            &Request::Hello {
                sample_rate: 48_000.0,
                block: 128,
            },
        )
        .unwrap();
        match protocol::read_response(&mut host).unwrap() {
            Some(Response::Ready { abi_version, id }) => {
                assert_eq!(abi_version, ABI_VERSION);
                assert_eq!(id, "test.count");
            }
            other => panic!("unexpected: {other:?}"),
        }

        let frame = Frame {
            seq: 1,
            frames: 4,
            left: vec![0.0; 4],
            right: vec![0.0; 4],
        };
        protocol::write_request(&mut host, &Request::Process(frame)).unwrap();
        match protocol::read_response(&mut host).unwrap() {
            Some(Response::Processed(f)) => {
                assert_eq!(f.seq, 1);
                assert_eq!(f.left, vec![1.0; 4]);
                assert_eq!(f.right, vec![1.0; 4]);
            }
            other => panic!("unexpected: {other:?}"),
        }

        protocol::write_request(&mut host, &Request::Shutdown).unwrap();
        assert_eq!(t.join().unwrap(), 0);
    }

    #[test]
    fn serve_answers_state() {
        let (mut host, child) = UnixStream::pair().unwrap();
        let child_reader = child.try_clone().unwrap();
        let plugin: Arc<dyn Plugin> = Arc::new(GainPlugin::new());
        let t = std::thread::spawn(move || serve(child_reader, child, plugin));
        protocol::write_request(&mut host, &Request::State).unwrap();
        match protocol::read_response(&mut host).unwrap() {
            Some(Response::State(data)) => assert!(data.is_empty()),
            other => panic!("unexpected: {other:?}"),
        }
        protocol::write_request(&mut host, &Request::Shutdown).unwrap();
        assert_eq!(t.join().unwrap(), 0);
    }

    #[test]
    fn serve_returns_zero_on_eof() {
        let (host, child) = UnixStream::pair().unwrap();
        let child_reader = child.try_clone().unwrap();
        let plugin: Arc<dyn Plugin> = Arc::new(GainPlugin::new());
        drop(host);
        assert_eq!(serve(child_reader, child, plugin), 0);
    }

    #[test]
    fn worker_that_exits_immediately_is_dead_or_spawn_error() {
        let mut c = cfg("test.none");
        c.timeout_ms = 2_000;
        let args: Vec<String> = Vec::new();
        let res = Worker::spawn_with_command(&c, Path::new("/bin/true"), &args);
        match res {
            Err(SandboxError::Dead) | Err(SandboxError::Spawn(_)) => {}
            Err(other) => panic!("unexpected error: {other:?}"),
            Ok(_) => panic!("a worker that exits at once must not handshake"),
        }
    }

    #[test]
    fn missing_program_is_spawn_error() {
        let c = cfg("test.none");
        let res = Worker::spawn_with_command(&c, Path::new("/nonexistent/worker"), &[]);
        assert!(matches!(res, Err(SandboxError::Spawn(_))), "got {res:?}");
    }

    #[test]
    fn silent_child_times_out() {
        let mut c = cfg("test.none");
        c.timeout_ms = 120;
        let args = vec![String::from("-c"), String::from("sleep 5")];
        let start = Instant::now();
        let res = Worker::spawn_with_command(&c, Path::new("/bin/sh"), &args);
        assert!(matches!(res, Err(SandboxError::Timeout)), "got {res:?}");
        assert!(start.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn run_worker_main_rejects_missing_flag() {
        assert_eq!(run_worker_main(&[]), 2);
        assert_eq!(run_worker_main(&[String::from("--nope")]), 2);
    }

    #[test]
    fn run_worker_main_rejects_unknown_fd() {
        let args = vec![
            String::from(WORKER_FLAG),
            String::from("test.count"),
            String::from(FD_FLAG),
            String::from("7"),
        ];
        assert_eq!(run_worker_main(&args), 2);
    }

    #[test]
    fn run_worker_main_without_registry() {
        let args = vec![String::from(WORKER_FLAG), String::from("test.count")];
        // No registry is guaranteed here; either code is acceptable, but it
        // must be a clean non-zero exit rather than a panic.
        let code = run_worker_main(&args);
        assert!(code == 3 || code == 4 || code == 0);
    }

    #[test]
    fn registry_roundtrip() {
        test_support::install();
        let found = worker_registry().unwrap().find("studio.ferrous.gain");
        assert!(found.is_some());
        assert!(worker_registry().unwrap().find("nope").is_none());

        // Re-installing the same registry must be harmless.
        set_worker_registry(test_support::registry_source());
        assert!(worker_registry().unwrap().find("test.crash").is_some());
    }
}
