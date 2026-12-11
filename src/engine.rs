//! The engine: owns every audio stream on its own thread, reconnects lost devices and
//! reports what it is doing. The handle (`Engine`) never waits for device I/O: volume and
//! delay go straight to shared atomics and buffers, status is read from a snapshot the
//! engine thread keeps up to date, and everything else is a message to the engine thread.
//!
//! The reconnect logic lives in `Core`, which talks to devices only through the `Backend`
//! trait and never reads the clock itself, so tests drive it with a fake and chosen times.

use std::collections::VecDeque;
use std::mem::discriminant;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cpal::ErrorKind;

use crate::audio::CpalBackend;
use crate::calibrate::{Detection, Measurement, NotHeard, SlotPlan, TEST_SOUND_PEAK, new_delays};
use crate::fanout::{ArmedPlan, FanOut, PlanProgress};
use crate::microphone::Recorder;
use crate::speaker::SpeakerShared;

/// How often a missing or lost device is looked for again.
const RETRY_INTERVAL: Duration = Duration::from_secs(2);
/// How often the engine thread refreshes the status snapshot when nothing else happens.
const REFRESH_INTERVAL: Duration = Duration::from_millis(100);
/// Log lines kept for readers; older ones are dropped.
const LOG_CAPACITY: usize = 100;

/// A calibration fails if the microphone delivers nothing within this time after opening.
const MICROPHONE_START_TIMEOUT: Duration = Duration::from_secs(3);
/// A calibration fails if the plan and its recording take this much longer than planned.
const CALIBRATION_STALL_MARGIN: Duration = Duration::from_secs(3);
/// Recording room before the plan starts: the wait between the microphone's first audio
/// and the first source block after arming, with a wide margin.
const PRE_ROLL_SECONDS: f64 = 2.0;
/// The microphone records this long past the plan's end before the analysis starts, so
/// a late microphone or a small timing error cannot cut off the last slot.
const RECORD_TAIL_SECONDS: f64 = 0.1;
/// Callback times of the source (or the microphone) that disagree by more than this mean
/// the stream skipped audio, which would shift the test sounds after it.
const MAX_TIMELINE_SPREAD: Duration = Duration::from_millis(40);

// ---------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Exact device name. `None` means the Windows default output, resolved to a concrete
    /// device name once at start and pinned for the engine's lifetime.
    pub source: Option<String>,
    pub speakers: Vec<SpeakerConfig>,
    /// Keep a silent output stream open on a loopback source (see `Backend::open_keep_alive`).
    pub keep_alive: bool,
}

#[derive(Clone, Debug)]
pub struct SpeakerConfig {
    /// Exact device name.
    pub name: String,
    pub delay_ms: u32,
    /// Slider position 0.0..=1.0.
    pub volume: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DeviceState {
    /// Not tried yet, or the first attempt is in progress.
    Connecting,
    Playing,
    /// Gone or not found; tried again every couple of seconds.
    Reconnecting {
        reason: String,
    },
    /// Retrying cannot fix this; needs a restart with a different setup.
    Failed {
        reason: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LogLevel {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug)]
pub struct LogLine {
    /// Increases by one per line, so a reader remembers the last one it showed.
    pub seq: u64,
    pub level: LogLevel,
    pub text: Arc<str>,
}

#[derive(Clone, Debug)]
pub struct SourceStatus {
    pub name: String,
    pub state: DeviceState,
    pub sample_rate: Option<u32>,
    /// Peak of the captured audio since the previous `status()` call (0.0..).
    pub peak: f32,
    pub xruns: u64,
}

#[derive(Clone, Debug)]
pub struct SpeakerStatus {
    pub name: String,
    pub state: DeviceState,
    pub sample_rate: Option<u32>,
    pub delay_ms: u32,
    /// Slider position 0.0..=1.0.
    pub volume: f32,
    /// Peak of the output after volume since the previous `status()` call.
    pub peak: f32,
    pub buffered_ms: f32,
    pub xruns: u64,
}

#[derive(Clone, Debug)]
pub struct Status {
    pub source: SourceStatus,
    pub speakers: Vec<SpeakerStatus>,
    /// The most recent log lines, oldest first.
    pub log: Vec<LogLine>,
    pub calibration: CalibrationStatus,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationStatus {
    /// Number of the latest calibration run: 0 before the first, then 1, 2, ... `state`
    /// belongs to this run, so a frontend acts on a `Done` exactly once by remembering the
    /// last run it handled.
    pub run: u64,
    pub state: CalibrationState,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CalibrationState {
    Idle,
    /// `progress` runs from 0.0 to 1.0 over the test sounds.
    Running {
        progress: f32,
    },
    /// The new delays are already in effect (see `CalibrationResult::applied`).
    Done(CalibrationResult),
    /// Every delay was restored to what it was before the run.
    Failed {
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationResult {
    /// One per speaker, in configuration order.
    pub speakers: Vec<SpeakerCalibration>,
    /// False when fewer than two speakers were heard: there was nothing to align, so every
    /// delay was restored (heard latencies are still reported).
    pub applied: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerCalibration {
    pub heard: Heard,
    pub old_delay_ms: u32,
    /// Equal to `old_delay_ms` when the speaker was not heard or nothing was applied.
    pub new_delay_ms: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Heard {
    /// Time from the source to the microphone with every delay at 0, in ms. Includes an
    /// offset shared by every speaker: only the differences between speakers mean something.
    Yes { latency_ms: f64 },
    /// Why not, in plain words.
    No { reason: String },
}

/// Handle to a running engine. Cheap to call from a UI thread; `Send` and `Sync`.
pub struct Engine {
    events: Sender<Message>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Engine {
    /// Returns at once; devices are opened on the engine thread.
    pub fn start(config: EngineConfig) -> Engine {
        Self::spawn(config, CpalBackend::new)
    }

    /// The backend is built on the engine thread, so every device object stays there.
    fn spawn<B, F>(config: EngineConfig, make_backend: F) -> Engine
    where
        B: Backend,
        F: FnOnce() -> B + Send + 'static,
    {
        let shared = Arc::new(Shared::new(&config));
        let (events, receiver) = mpsc::channel();
        let core_shared = shared.clone();
        let core_events = events.clone();
        let thread = std::thread::Builder::new()
            .name("amplify-engine".into())
            .spawn(move || {
                let core = Core::new(make_backend(), config, core_shared, core_events);
                run(core, receiver);
            })
            .expect("could not start the engine thread");
        Engine {
            events,
            shared,
            thread: Some(thread),
        }
    }

    pub fn status(&self) -> Status {
        let mut status = self.shared.status();
        if self.thread.as_ref().is_some_and(|t| t.is_finished()) {
            mark_engine_dead(&mut status);
        }
        status
    }

    /// Clamped to 0..=2000 ms. Takes effect at once, even while the engine thread is busy.
    pub fn set_delay_ms(&self, speaker: usize, delay_ms: u32) {
        match self.shared.fanout.speakers().get(speaker) {
            Some(shared) => {
                shared.set_delay_ms(delay_ms);
            }
            None => self.warn_no_speaker(speaker),
        }
    }

    /// Slider position, clamped to 0.0..=1.0. Ramped in the audio callback.
    pub fn set_volume(&self, speaker: usize, volume: f32) {
        match self.shared.fanout.speakers().get(speaker) {
            Some(shared) => {
                shared.set_volume(volume);
            }
            None => self.warn_no_speaker(speaker),
        }
    }

    /// Measures every speaker's latency with the test sound and the microphone `microphone`
    /// (exact device name: an input, or an output recorded in loopback), then sets the
    /// delays that align them. `level` scales the test sound (1.0 = the built-in level).
    /// Returns at once; follow it in `status().calibration`. Ignored (and logged) while a
    /// run is already going. While it runs, every delay is 0 and the end of the run sets
    /// them, so a frontend should not change (or save) delays until it is over.
    pub fn start_calibration(&self, microphone: String, level: f32) {
        self.send(Message::StartCalibration { microphone, level });
    }

    /// Stops a running calibration and restores every delay. Nothing happens if none runs.
    pub fn cancel_calibration(&self) {
        self.send(Message::CancelCalibration);
    }

    /// Debug builds only: drops the source stream as if the device had gone, so the real
    /// reconnect path can be exercised without unplugging anything.
    #[cfg(debug_assertions)]
    pub fn simulate_source_loss(&self) {
        self.send(Message::SimulateLoss(Role::Source));
    }

    /// Debug builds only: like `simulate_source_loss`, for one speaker.
    #[cfg(debug_assertions)]
    pub fn simulate_speaker_loss(&self, speaker: usize) {
        if speaker >= self.shared.fanout.speakers().len() {
            self.warn_no_speaker(speaker);
            return;
        }
        self.send(Message::SimulateLoss(Role::Speaker(speaker)));
    }

    /// Closes every stream and joins the engine thread. Waits for at most one device
    /// open that is already in progress; it cannot be interrupted.
    pub fn stop(self) {
        drop(self);
    }

    fn send(&self, message: Message) {
        if self.events.send(message).is_err() {
            self.shared
                .log(LogLevel::Error, "engine thread is not running".into());
        }
    }

    fn warn_no_speaker(&self, speaker: usize) {
        self.shared.log(
            LogLevel::Warning,
            format!("there is no speaker {}", speaker + 1),
        );
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // A send error means the thread has already ended, which join reports.
        let _ = self.events.send(Message::Stop);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            // The panic message was already printed by the panic hook; there is nobody
            // left to return it to.
            eprintln!("amplify: the engine thread panicked");
        }
    }
}

fn mark_engine_dead(status: &mut Status) {
    let dead = DeviceState::Failed {
        reason: "engine stopped unexpectedly".into(),
    };
    status.source.state = dead.clone();
    for speaker in &mut status.speakers {
        speaker.state = dead.clone();
    }
    if matches!(status.calibration.state, CalibrationState::Running { .. }) {
        status.calibration.state = CalibrationState::Failed {
            reason: "engine stopped unexpectedly".into(),
        };
    }
}

// ---------------------------------------------------------------------------------------
// Device access, implemented with cpal in `audio.rs` and faked in tests
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SourceKind {
    /// A recording device (microphone, BlackHole on macOS).
    Input,
    /// An output device recorded in loopback mode (Windows).
    Loopback,
}

/// A device that was found by name, with the format it will be opened with.
pub struct Found<D> {
    pub device: D,
    pub sample_rate: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum OpenErrorKind {
    /// No device with that exact name is connected.
    NotFound,
    /// The device uses a sample format amplify does not convert.
    UnsupportedFormat,
    Cpal(ErrorKind),
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenError {
    pub kind: OpenErrorKind,
    /// For a human: what went wrong.
    pub message: String,
}

impl OpenError {
    pub fn not_found() -> Self {
        Self {
            kind: OpenErrorKind::NotFound,
            message: "not connected".into(),
        }
    }
}

/// Opening devices. Every stream reports its errors through the given `ErrorSink`;
/// dropping a stream closes it.
pub trait Backend {
    type Device;
    type Stream;

    /// Name of the current default output, if there is one and it can be recorded.
    fn default_output_name(&mut self) -> Option<String>;
    /// Finds a source by exact name; `kind` restricts the search once it is known.
    fn find_source(
        &mut self,
        name: &str,
        kind: Option<SourceKind>,
    ) -> Result<(Found<Self::Device>, SourceKind), OpenError>;
    /// Finds an output device by exact name.
    fn find_output(&mut self, name: &str) -> Result<Found<Self::Device>, OpenError>;
    fn open_capture(
        &mut self,
        found: &Found<Self::Device>,
        fanout: Arc<FanOut>,
        errors: ErrorSink,
    ) -> Result<Self::Stream, OpenError>;
    fn open_playback(
        &mut self,
        found: &Found<Self::Device>,
        speaker: Arc<SpeakerShared>,
        errors: ErrorSink,
    ) -> Result<Self::Stream, OpenError>;
    /// A silent output stream on the loopback source. Hypothesis being measured: WASAPI
    /// loopback delivers nothing while nothing plays on the device, so the speakers run
    /// dry and rebuffer after every pause; an open output stream keeps it delivering.
    fn open_keep_alive(
        &mut self,
        found: &Found<Self::Device>,
        errors: ErrorSink,
    ) -> Result<Self::Stream, OpenError>;
    /// The calibration microphone (found with `find_source`): records mono into `recorder`.
    fn open_microphone(
        &mut self,
        found: &Found<Self::Device>,
        recorder: Arc<Recorder>,
        errors: ErrorSink,
    ) -> Result<Self::Stream, OpenError>;
}

/// What a stream's error means for the engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StreamErrorAction {
    /// A glitch; the stream keeps running. Counted, not logged.
    CountXrun,
    /// The stream keeps running, but a human should know.
    Warn,
    /// The stream is dead: drop it and reopen the device.
    Reconnect,
}

/// Classified by what cpal's WASAPI run loop does after reporting: every error except
/// these two is followed by the audio thread exiting, so the stream is dead whatever
/// the kind says. `DeviceChanged` (stream rerouted to a new default) would mean the stream
/// follows a different device; reopening by name makes that deterministic too.
pub fn classify_stream_error(kind: ErrorKind) -> StreamErrorAction {
    match kind {
        ErrorKind::Xrun => StreamErrorAction::CountXrun,
        ErrorKind::RealtimeDenied => StreamErrorAction::Warn,
        _ => StreamErrorAction::Reconnect,
    }
}

/// Open errors that trying again in two seconds will not fix.
pub fn is_permanent(kind: &OpenErrorKind) -> bool {
    match kind {
        OpenErrorKind::NotFound => false,
        OpenErrorKind::UnsupportedFormat => true,
        OpenErrorKind::Cpal(kind) => matches!(
            kind,
            ErrorKind::PermissionDenied
                | ErrorKind::UnsupportedOperation
                | ErrorKind::InvalidInput
                | ErrorKind::Other
        ),
    }
}

/// Handed to a stream's error callback. Runs on the audio thread: counts xruns without
/// locking and sends everything else to the engine thread.
pub struct ErrorSink {
    events: Sender<Message>,
    stream: StreamId,
    /// `None` for the keep-alive stream: an underrun there is silence replacing silence.
    xruns: Option<Arc<AtomicU64>>,
}

impl ErrorSink {
    pub fn report(&self, error: cpal::Error) {
        if classify_stream_error(error.kind()) == StreamErrorAction::CountXrun {
            if let Some(xruns) = &self.xruns {
                xruns.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        // Sending fails only once the engine thread has ended, when nobody needs the error.
        let _ = self.events.send(Message::StreamError {
            stream: self.stream,
            kind: error.kind(),
            text: error.to_string(),
        });
    }
}

// ---------------------------------------------------------------------------------------
// Shared between the handle and the engine thread
// ---------------------------------------------------------------------------------------

pub enum Message {
    Stop,
    StreamError {
        stream: StreamId,
        kind: ErrorKind,
        text: String,
    },
    #[cfg(debug_assertions)]
    SimulateLoss(Role),
    StartCalibration {
        microphone: String,
        level: f32,
    },
    CancelCalibration,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Role {
    Source,
    KeepAlive,
    Speaker(usize),
    /// Open only while a calibration runs.
    Microphone,
}

/// Identifies one opened stream, so errors from a stream that was already replaced are ignored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamId {
    role: Role,
    generation: u64,
}

struct Shared {
    published: Mutex<Published>,
    fanout: Arc<FanOut>,
    source_xruns: Arc<AtomicU64>,
}

/// What the engine thread last published, plus the log.
struct Published {
    source: View,
    speakers: Vec<View>,
    buffered_ms: Vec<f32>,
    log: VecDeque<LogLine>,
    next_seq: u64,
    calibration: CalibrationStatus,
}

#[derive(Clone)]
struct View {
    name: String,
    state: DeviceState,
    sample_rate: Option<u32>,
}

impl Shared {
    fn new(config: &EngineConfig) -> Self {
        let speakers = config
            .speakers
            .iter()
            .map(|s| Arc::new(SpeakerShared::new(s.delay_ms, s.volume)))
            .collect();
        let view = |name: &str| View {
            name: name.to_string(),
            state: DeviceState::Connecting,
            sample_rate: None,
        };
        let source_name = config.source.as_deref().unwrap_or(DEFAULT_SOURCE_LABEL);
        Self {
            published: Mutex::new(Published {
                source: view(source_name),
                speakers: config.speakers.iter().map(|s| view(&s.name)).collect(),
                buffered_ms: vec![0.0; config.speakers.len()],
                log: VecDeque::new(),
                next_seq: 1,
                calibration: CalibrationStatus {
                    run: 0,
                    state: CalibrationState::Idle,
                },
            }),
            fanout: Arc::new(FanOut::new(speakers)),
            source_xruns: Arc::new(AtomicU64::new(0)),
        }
    }

    /// A poisoned lock here means the engine thread panicked while publishing; the data
    /// is still readable, and the handle reports the dead thread in the status.
    fn published(&self) -> MutexGuard<'_, Published> {
        self.published
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn log(&self, level: LogLevel, text: String) {
        let mut published = self.published();
        let seq = published.next_seq;
        published.next_seq += 1;
        if published.log.len() == LOG_CAPACITY {
            published.log.pop_front();
        }
        published.log.push_back(LogLine {
            seq,
            level,
            text: text.into(),
        });
    }

    fn status(&self) -> Status {
        let published = self.published();
        let source = SourceStatus {
            name: published.source.name.clone(),
            state: published.source.state.clone(),
            sample_rate: published.source.sample_rate,
            peak: self.fanout.peak.take(),
            xruns: self.source_xruns.load(Ordering::Relaxed),
        };
        let speakers = published
            .speakers
            .iter()
            .zip(&published.buffered_ms)
            .zip(self.fanout.speakers())
            .map(|((view, &buffered_ms), shared)| SpeakerStatus {
                name: view.name.clone(),
                state: view.state.clone(),
                sample_rate: view.sample_rate,
                delay_ms: shared.delay_ms(),
                volume: shared.volume(),
                peak: shared.peak.take(),
                buffered_ms,
                xruns: shared.xruns.load(Ordering::Relaxed),
            })
            .collect();
        Status {
            source,
            speakers,
            log: published.log.iter().cloned().collect(),
            calibration: published.calibration.clone(),
        }
    }
}

const DEFAULT_SOURCE_LABEL: &str = "(default output)";

// ---------------------------------------------------------------------------------------
// Engine thread
// ---------------------------------------------------------------------------------------

fn run<B: Backend>(mut core: Core<B>, events: Receiver<Message>) {
    core.start(Instant::now());
    loop {
        let now = Instant::now();
        let wait = core.next_deadline().map_or(REFRESH_INTERVAL, |deadline| {
            deadline
                .saturating_duration_since(now)
                .min(REFRESH_INTERVAL)
        });
        match events.recv_timeout(wait) {
            Ok(Message::Stop) => break,
            Ok(message) => core.handle(message, Instant::now()),
            Err(RecvTimeoutError::Timeout) => {}
            // Cannot happen while the core holds a sender, but stopping is the safe answer.
            Err(RecvTimeoutError::Disconnected) => break,
        }
        // At most one device open per step, so a stop request waits for one open at most.
        core.step(Instant::now());
    }
    core.shutdown();
}

struct Link<S> {
    name: String,
    state: DeviceState,
    stream: Option<S>,
    generation: u64,
    /// When to try opening the device next; `None` while playing or failed.
    retry_at: Option<Instant>,
    sample_rate: Option<u32>,
}

impl<S> Link<S> {
    fn new(name: String) -> Self {
        Self {
            name,
            state: DeviceState::Connecting,
            stream: None,
            generation: 0,
            retry_at: None,
            sample_rate: None,
        }
    }

    fn is_due(&self, now: Instant) -> bool {
        self.retry_at.is_some_and(|at| at <= now)
    }

    fn holds(&self, stream: StreamId) -> bool {
        self.stream.is_some() && self.generation == stream.generation
    }
}

struct SpeakerLink<S> {
    link: Link<S>,
    /// (source rate, output rate) the speaker's buffer was last built for.
    built_rates: Option<(u32, u32)>,
}

/// The silent output stream on a loopback source. Separate from the source link so it
/// can be removed without touching anything else.
struct KeepAlive<S> {
    enabled: bool,
    stream: Option<S>,
    generation: u64,
    retry_at: Option<Instant>,
    /// Whether the last attempt failed, so repeated failures are logged once.
    failing: bool,
}

struct Core<B: Backend> {
    backend: B,
    shared: Arc<Shared>,
    events: Sender<Message>,
    /// `None` in the config: resolved to the default output's name at start.
    source_given: bool,
    source: Link<B::Stream>,
    /// Pinned on first open, so a reconnect cannot switch between an input and a loopback
    /// device that happen to share a name.
    source_kind: Option<SourceKind>,
    keep_alive: KeepAlive<B::Stream>,
    speakers: Vec<SpeakerLink<B::Stream>>,
    next_generation: u64,
    /// The calibration in progress, if any.
    calibration: Option<CalibrationRun<B::Stream>>,
    calibration_status: CalibrationStatus,
}

/// A calibration in progress. Dropping it closes the microphone.
struct CalibrationRun<S> {
    microphone: S,
    generation: u64,
    microphone_name: String,
    recorder: Arc<Recorder>,
    microphone_xruns: Arc<AtomicU64>,
    /// Built when the run starts; handed to the capture side when it is armed.
    plan: Option<SlotPlan>,
    level: f32,
    source_rate: u32,
    /// Speakers that were playing when the run started; the others cannot be heard.
    playing: Vec<bool>,
    /// Delays before the run, saved when they are set to 0 (empty until then).
    old_delays: Vec<u32>,
    /// Xrun counts of the microphone and the source when the plan was armed: a dropout
    /// after that shifts the test sounds. (cpal reports a capture discontinuity as an xrun.)
    xruns_at_arm: (u64, u64),
    armed: bool,
    /// When the current phase (waiting for the microphone, or the plan) times out. `None`
    /// until the first step after opening, so a slow open does not count against it.
    deadline: Option<Instant>,
}

impl<B: Backend> Core<B> {
    fn new(backend: B, config: EngineConfig, shared: Arc<Shared>, events: Sender<Message>) -> Self {
        let source_given = config.source.is_some();
        let source_name = config
            .source
            .unwrap_or_else(|| DEFAULT_SOURCE_LABEL.to_string());
        Self {
            backend,
            shared,
            events,
            source_given,
            source: Link::new(source_name),
            source_kind: None,
            keep_alive: KeepAlive {
                enabled: config.keep_alive,
                stream: None,
                generation: 0,
                retry_at: None,
                failing: false,
            },
            speakers: config
                .speakers
                .into_iter()
                .map(|s| SpeakerLink {
                    link: Link::new(s.name),
                    built_rates: None,
                })
                .collect(),
            next_generation: 1,
            calibration: None,
            calibration_status: CalibrationStatus {
                run: 0,
                state: CalibrationState::Idle,
            },
        }
    }

    /// Resolves the source, applies the guards and schedules every device for opening.
    /// Opens nothing itself, so a stop request is seen between opens.
    fn start(&mut self, now: Instant) {
        self.source.retry_at = Some(now);
        for speaker in &mut self.speakers {
            speaker.link.retry_at = Some(now);
        }
        if !self.source_given {
            self.resolve_default_source();
        }
        self.apply_guards();
        self.publish();
    }

    fn resolve_default_source(&mut self) {
        match self.backend.default_output_name() {
            Some(name) => {
                self.shared.log(
                    LogLevel::Info,
                    format!("Recording the default output \"{name}\"; it stays the source even if the default changes"),
                );
                self.source.name = name;
            }
            None => self.fail(
                Role::Source,
                "no source device given and no default output to record".into(),
            ),
        }
    }

    /// The source is never also a speaker (that would feed back into the recording), and
    /// no speaker appears twice. Names never change after this, so it holds on every path.
    fn apply_guards(&mut self) {
        for index in 0..self.speakers.len() {
            let name = &self.speakers[index].link.name;
            let reason = if *name == self.source.name {
                Some("it is the audio source, so playing to it would feed back into the recording")
            } else if self.speakers[..index].iter().any(|s| s.link.name == *name) {
                Some("listed twice")
            } else {
                None
            };
            if let Some(reason) = reason {
                self.fail(Role::Speaker(index), reason.into());
            }
        }
    }

    fn handle(&mut self, message: Message, now: Instant) {
        match message {
            // The run loop stops on its own; nothing to do here.
            Message::Stop => {}
            Message::StreamError { stream, kind, text } => {
                self.stream_error(stream, kind, &text, now)
            }
            #[cfg(debug_assertions)]
            Message::SimulateLoss(role) => self.simulate_loss(role, now),
            Message::StartCalibration { microphone, level } => {
                self.start_calibration(microphone, level)
            }
            Message::CancelCalibration => self.fail_calibration("cancelled".into()),
        }
        self.publish();
    }

    /// Housekeeping plus at most one device open.
    fn step(&mut self, now: Instant) {
        self.fail_poisoned_speakers();
        self.calibration_step(now);
        if let Some(role) = self.first_due(now) {
            self.attempt(role, now);
        }
        self.publish();
    }

    fn next_deadline(&self) -> Option<Instant> {
        let keep_alive = self
            .keep_alive_wanted()
            .then_some(self.keep_alive.retry_at)
            .flatten();
        let calibration = self.calibration.as_ref().and_then(|run| run.deadline);
        std::iter::once(self.source.retry_at)
            .chain(std::iter::once(keep_alive))
            .chain(std::iter::once(calibration))
            .flatten()
            .chain(self.speakers_to_open().map(|(_, at)| at))
            .min()
    }

    /// Speakers waiting to be opened, each with the time of its next attempt. None while a
    /// calibration runs: an open can block this thread for seconds, and the recording has
    /// room for only `PRE_ROLL_SECONDS` before the test sounds start. They are opened as
    /// soon as the run is over.
    fn speakers_to_open(&self) -> impl Iterator<Item = (usize, Instant)> + '_ {
        let paused = self.calibration.is_some();
        self.speakers
            .iter()
            .enumerate()
            .filter(move |_| !paused)
            .filter_map(|(index, speaker)| speaker.link.retry_at.map(|at| (index, at)))
    }

    fn shutdown(mut self) {
        self.fail_calibration("the engine stopped".into());
        // Capture first, so nothing is pushed into buffers whose speakers are closing.
        self.source.stream = None;
        self.keep_alive.stream = None;
        for speaker in &mut self.speakers {
            speaker.link.stream = None;
        }
        self.shared.log(LogLevel::Info, "Stopped".into());
    }

    fn first_due(&self, now: Instant) -> Option<Role> {
        if self.source.is_due(now) {
            return Some(Role::Source);
        }
        if self.keep_alive_wanted() && self.keep_alive.retry_at.is_some_and(|at| at <= now) {
            return Some(Role::KeepAlive);
        }
        self.speakers_to_open()
            .find(|(_, at)| *at <= now)
            .map(|(index, _)| Role::Speaker(index))
    }

    fn keep_alive_wanted(&self) -> bool {
        self.keep_alive.enabled
            && self.source.stream.is_some()
            && self.source_kind == Some(SourceKind::Loopback)
    }

    fn attempt(&mut self, role: Role, now: Instant) {
        let result = match role {
            Role::Source => self.open_source(),
            Role::KeepAlive => return self.attempt_keep_alive(now),
            Role::Microphone => unreachable!("the microphone is never retried"),

            Role::Speaker(index) => self.open_speaker(index),
        };
        match result {
            Ok(()) => {
                self.link_mut(role).retry_at = None;
                self.set_state(role, DeviceState::Playing);
                if role == Role::Source {
                    self.keep_alive.retry_at = Some(now);
                }
            }
            Err(error) if is_permanent(&error.kind) => self.fail(role, error.message),
            Err(error) => self.retry_later(role, error.message, now),
        }
    }

    fn open_source(&mut self) -> Result<(), OpenError> {
        let (found, kind) = self
            .backend
            .find_source(&self.source.name, self.source_kind)?;
        self.prepare_speakers_for_source(found.sample_rate);
        let generation = self.new_generation();
        let errors = self.error_sink(Role::Source, generation);
        let stream = self
            .backend
            .open_capture(&found, self.shared.fanout.clone(), errors)?;
        self.source.stream = Some(stream);
        self.source.generation = generation;
        self.source.sample_rate = Some(found.sample_rate);
        self.source_kind = Some(kind);
        Ok(())
    }

    /// A reopened source starts a new timeline: every speaker drops what it buffered and
    /// rebuffers together, and gets a new buffer if the source rate changed.
    fn prepare_speakers_for_source(&mut self, source_rate: u32) {
        let fanout = self.shared.fanout.clone();
        for (speaker, shared) in self.speakers.iter_mut().zip(fanout.speakers()) {
            let Some(output_rate) = speaker.link.sample_rate else {
                continue; // never opened: its buffer is built when it opens
            };
            prepare_buffer(speaker, shared, (source_rate, output_rate));
        }
    }

    fn open_speaker(&mut self, index: usize) -> Result<(), OpenError> {
        let found = self.backend.find_output(&self.speakers[index].link.name)?;
        // Until the source has been opened its rate is unknown; assume the speaker's and
        // rebuild when the source arrives.
        let source_rate = self.source.sample_rate.unwrap_or(found.sample_rate);
        let shared = self.shared.fanout.speakers()[index].clone();
        prepare_buffer(
            &mut self.speakers[index],
            &shared,
            (source_rate, found.sample_rate),
        );
        let generation = self.new_generation();
        let errors = self.error_sink(Role::Speaker(index), generation);
        let stream = self.backend.open_playback(&found, shared.clone(), errors)?;
        // Capture kept pushing while the device opened (seconds, for Bluetooth): start empty.
        shared.reset_buffer();
        let link = &mut self.speakers[index].link;
        link.stream = Some(stream);
        link.generation = generation;
        link.sample_rate = Some(found.sample_rate);
        Ok(())
    }

    fn attempt_keep_alive(&mut self, now: Instant) {
        let generation = self.new_generation();
        let errors = self.error_sink(Role::KeepAlive, generation);
        let name = self.source.name.clone();
        let result = self
            .backend
            .find_output(&name)
            .and_then(|found| self.backend.open_keep_alive(&found, errors));
        match result {
            Ok(stream) => {
                self.keep_alive.stream = Some(stream);
                self.keep_alive.generation = generation;
                self.keep_alive.retry_at = None;
                self.keep_alive.failing = false;
                self.shared.log(
                    LogLevel::Info,
                    format!("Keep-alive: silent output stream open on \"{name}\""),
                );
            }
            Err(error) => {
                let permanent = is_permanent(&error.kind);
                self.keep_alive.retry_at = (!permanent).then_some(now + RETRY_INTERVAL);
                if !self.keep_alive.failing || permanent {
                    let next = if permanent { "giving up" } else { "retrying" };
                    self.shared.log(
                        LogLevel::Warning,
                        format!("Keep-alive on \"{name}\" failed: {}; {next}", error.message),
                    );
                }
                self.keep_alive.failing = true;
            }
        }
    }

    fn stream_error(&mut self, stream: StreamId, kind: ErrorKind, text: &str, now: Instant) {
        if !self.holds(stream) {
            return; // a late report from a stream that was already replaced
        }
        match classify_stream_error(kind) {
            // Counted by the ErrorSink on the audio thread; never sent here.
            StreamErrorAction::CountXrun => {}
            StreamErrorAction::Warn => {
                let label = self.label(stream.role);
                self.shared
                    .log(LogLevel::Warning, format!("{label}: {text}"));
            }
            StreamErrorAction::Reconnect => self.lose(stream.role, format!("lost: {text}"), now),
        }
    }

    #[cfg(debug_assertions)]
    fn simulate_loss(&mut self, role: Role, now: Instant) {
        let playing = match role {
            Role::KeepAlive => self.keep_alive.stream.is_some(),
            Role::Microphone => self.calibration.is_some(),
            _ => self.link_mut(role).stream.is_some(),
        };
        if !playing {
            let label = self.label(role);
            self.shared.log(
                LogLevel::Warning,
                format!("{label}: not open, nothing to simulate"),
            );
            return;
        }
        self.lose(role, "lost: simulated (debug command)".into(), now);
    }

    fn lose(&mut self, role: Role, reason: String, now: Instant) {
        match role {
            Role::KeepAlive => {
                self.keep_alive.stream = None;
                self.keep_alive.retry_at = Some(now + RETRY_INTERVAL);
                self.shared.log(
                    LogLevel::Warning,
                    format!("Keep-alive on \"{}\" {reason}; retrying", self.source.name),
                );
            }
            Role::Source => {
                self.fail_calibration("the source was lost".into());
                self.keep_alive.stream = None;
                self.keep_alive.retry_at = None;
                self.source.stream = None;
                self.retry_later(role, reason, now);
            }
            Role::Microphone => self.fail_calibration(format!("the microphone was {reason}")),
            Role::Speaker(index) => {
                self.speakers[index].link.stream = None;
                self.retry_later(role, reason, now);
            }
        }
    }

    /// A panic while holding a speaker's buffer lock is a bug, not a device problem.
    fn fail_poisoned_speakers(&mut self) {
        let fanout = self.shared.fanout.clone();
        for (index, shared) in fanout.speakers().iter().enumerate() {
            let failed = matches!(self.speakers[index].link.state, DeviceState::Failed { .. });
            if shared.is_poisoned() && !failed {
                self.speakers[index].link.stream = None;
                self.fail(
                    Role::Speaker(index),
                    "internal error: a panic left its audio buffer unusable".into(),
                );
            }
        }
    }

    fn retry_later(&mut self, role: Role, reason: String, now: Instant) {
        self.link_mut(role).retry_at = Some(now + RETRY_INTERVAL);
        self.set_state(role, DeviceState::Reconnecting { reason });
    }

    fn fail(&mut self, role: Role, reason: String) {
        self.link_mut(role).retry_at = None;
        self.set_state(role, DeviceState::Failed { reason });
    }

    /// Logs one line when the kind of state changes. A new reason for the same state
    /// (another failed retry) only updates the status, so retries do not flood the log.
    fn set_state(&mut self, role: Role, state: DeviceState) {
        let label = self.label(role);
        let link = self.link_mut(role);
        let changed = discriminant(&link.state) != discriminant(&state);
        let rate = link.sample_rate;
        link.state = state;
        if !changed {
            return;
        }
        let (level, text) = match &self.link_mut(role).state {
            DeviceState::Connecting => (LogLevel::Info, "connecting".to_string()),
            DeviceState::Playing => (LogLevel::Info, playing_text(role, rate)),
            DeviceState::Reconnecting { reason } => {
                (LogLevel::Warning, format!("reconnecting ({reason})"))
            }
            DeviceState::Failed { reason } => (LogLevel::Error, format!("failed ({reason})")),
        };
        self.shared.log(level, format!("{label}: {text}"));
    }

    fn link_mut(&mut self, role: Role) -> &mut Link<B::Stream> {
        match role {
            // The keep-alive has no state of its own to show; it belongs to the source.
            Role::Source | Role::KeepAlive => &mut self.source,
            Role::Speaker(index) => &mut self.speakers[index].link,
            Role::Microphone => unreachable!("the microphone has no device link"),
        }
    }

    fn holds(&self, stream: StreamId) -> bool {
        match stream.role {
            Role::Source => self.source.holds(stream),
            Role::KeepAlive => {
                self.keep_alive.stream.is_some() && self.keep_alive.generation == stream.generation
            }
            Role::Speaker(index) => self.speakers[index].link.holds(stream),
            Role::Microphone => self
                .calibration
                .as_ref()
                .is_some_and(|run| run.generation == stream.generation),
        }
    }

    fn label(&self, role: Role) -> String {
        match role {
            Role::Source => format!("Source \"{}\"", self.source.name),
            Role::KeepAlive => format!("Keep-alive \"{}\"", self.source.name),
            Role::Speaker(index) => format!(
                "Speaker {} \"{}\"",
                index + 1,
                self.speakers[index].link.name
            ),
            Role::Microphone => match &self.calibration {
                Some(run) => format!("Microphone \"{}\"", run.microphone_name),
                None => "Microphone".into(),
            },
        }
    }

    fn new_generation(&mut self) -> u64 {
        let generation = self.next_generation;
        self.next_generation += 1;
        generation
    }

    fn error_sink(&self, role: Role, generation: u64) -> ErrorSink {
        let xruns = match role {
            Role::Source => Some(self.shared.source_xruns.clone()),
            Role::KeepAlive | Role::Microphone => None,
            Role::Speaker(index) => Some(self.shared.fanout.speakers()[index].xruns.clone()),
        };
        ErrorSink {
            events: self.events.clone(),
            stream: StreamId { role, generation },
            xruns,
        }
    }

    fn publish(&self) {
        // Read the buffers before taking the status lock, so a reader never waits on audio.
        let buffered_ms: Vec<f32> = self
            .shared
            .fanout
            .speakers()
            .iter()
            .map(|s| s.buffered_ms())
            .collect();
        let view = |link: &Link<B::Stream>| View {
            name: link.name.clone(),
            state: link.state.clone(),
            sample_rate: link.sample_rate,
        };
        let mut published = self.shared.published();
        published.source = view(&self.source);
        published.speakers = self.speakers.iter().map(|s| view(&s.link)).collect();
        published.buffered_ms = buffered_ms;
        published.calibration = self.calibration_status.clone();
    }

    // ----- calibration -----

    /// Opens the microphone and waits for its audio; `calibration_step` does the rest.
    fn start_calibration(&mut self, microphone: String, level: f32) {
        if self.calibration.is_some() {
            self.shared.log(
                LogLevel::Warning,
                "Calibration is already running; request ignored".into(),
            );
            return;
        }
        self.calibration_status = CalibrationStatus {
            run: self.calibration_status.run + 1,
            state: CalibrationState::Running { progress: 0.0 },
        };
        match self.open_calibration(microphone, level) {
            Ok(run) => {
                self.shared.log(
                    LogLevel::Info,
                    format!(
                        "Calibration: listening on \"{}\" ({} Hz)",
                        run.microphone_name,
                        run.recorder.sample_rate()
                    ),
                );
                self.calibration = Some(run);
            }
            Err(reason) => self.conclude_calibration(&[], Err(reason)),
        }
    }

    fn open_calibration(
        &mut self,
        microphone: String,
        level: f32,
    ) -> Result<CalibrationRun<B::Stream>, String> {
        if !level.is_finite() || level < 0.0 {
            return Err(format!("invalid test sound level {level}"));
        }
        // The test sound must not clip.
        let level = level.min(1.0 / TEST_SOUND_PEAK);
        let source_rate = match (&self.source.stream, self.source.sample_rate) {
            (Some(_), Some(rate)) => rate,
            _ => return Err("the source is not recording".into()),
        };
        let playing: Vec<bool> = self
            .speakers
            .iter()
            .map(|s| s.link.stream.is_some())
            .collect();
        if !playing.contains(&true) {
            return Err("no speaker is playing".into());
        }
        let not_opened = |e: OpenError| format!("microphone \"{microphone}\": {}", e.message);
        let (found, _kind) = self
            .backend
            .find_source(&microphone, None)
            .map_err(not_opened)?;
        let plan = SlotPlan::new(self.speakers.len(), source_rate);
        let plan_seconds = plan.total_frames() as f64 / source_rate as f64;
        let capacity =
            (PRE_ROLL_SECONDS + plan_seconds + RECORD_TAIL_SECONDS) * found.sample_rate as f64;
        let recorder = Arc::new(Recorder::new(found.sample_rate, capacity.ceil() as usize));
        let generation = self.new_generation();
        let mut errors = self.error_sink(Role::Microphone, generation);
        let microphone_xruns = Arc::new(AtomicU64::new(0));
        errors.xruns = Some(microphone_xruns.clone());
        let stream = self
            .backend
            .open_microphone(&found, recorder.clone(), errors)
            .map_err(not_opened)?;
        Ok(CalibrationRun {
            microphone: stream,
            generation,
            microphone_name: microphone,
            recorder,
            microphone_xruns,
            plan: Some(plan),
            level,
            source_rate,
            playing,
            old_delays: Vec::new(),
            xruns_at_arm: (0, 0),
            armed: false,
            deadline: None,
        })
    }

    fn calibration_step(&mut self, now: Instant) {
        let Some(run) = &mut self.calibration else {
            return;
        };
        let deadline = *run.deadline.get_or_insert(now + MICROPHONE_START_TIMEOUT);
        if !run.armed {
            if run.recorder.received() > 0 {
                self.arm_calibration(now);
            } else if now >= deadline {
                self.fail_calibration("the microphone delivers no audio".into());
            }
            return;
        }
        let Some(progress) = self.shared.fanout.plan_progress() else {
            return self.fail_calibration("internal error: the test sounds were disarmed".into());
        };
        let fraction = (progress.delivered as f64 / progress.total as f64).min(1.0);
        self.calibration_status.state = CalibrationState::Running {
            progress: fraction as f32,
        };
        if progress.finished && self.microphone_has_plan(&progress) {
            self.complete_calibration();
        } else if now >= deadline {
            let reason = if progress.finished {
                "the microphone stopped delivering audio"
            } else {
                "the source stopped delivering audio"
            };
            self.fail_calibration(reason.into());
        }
    }

    /// The microphone delivers: remember the delays, set them to 0 for the measurement
    /// and let the capture side play the test sounds from its next block on.
    fn arm_calibration(&mut self, now: Instant) {
        let Some(run) = &mut self.calibration else {
            return;
        };
        let Some(plan) = run.plan.take() else {
            return;
        };
        let speakers = self.shared.fanout.speakers();
        run.old_delays = speakers.iter().map(|s| s.delay_ms()).collect();
        for speaker in speakers {
            speaker.set_delay_ms(0);
        }
        let plan_seconds = plan.total_frames() as f64 / run.source_rate as f64;
        let plan_duration = Duration::from_secs_f64(plan_seconds);
        run.deadline = Some(now + plan_duration + CALIBRATION_STALL_MARGIN);
        run.armed = true;
        run.xruns_at_arm = (
            run.microphone_xruns.load(Ordering::Relaxed),
            self.shared.source_xruns.load(Ordering::Relaxed),
        );
        self.shared
            .fanout
            .arm(ArmedPlan::new(plan, run.source_rate, run.level));
        self.shared.log(
            LogLevel::Info,
            format!(
                "Calibration: playing test sounds for {plan_seconds:.1} s; keep the room quiet"
            ),
        );
    }

    /// The microphone has recorded the whole plan plus the tail.
    fn microphone_has_plan(&self, progress: &PlanProgress) -> bool {
        let Some(run) = &self.calibration else {
            return false;
        };
        let rate = run.recorder.sample_rate() as f64;
        let Some(plan_start) = plan_start(progress, &run.recorder) else {
            return false;
        };
        let plan_seconds = progress.total as f64 / run.source_rate as f64;
        let needed = plan_start + (plan_seconds + RECORD_TAIL_SECONDS) * rate;
        run.recorder.received() as f64 >= needed
    }

    fn complete_calibration(&mut self) {
        let Some(run) = self.calibration.take() else {
            return;
        };
        let CalibrationRun {
            microphone,
            recorder,
            microphone_xruns,
            playing,
            old_delays,
            xruns_at_arm,
            ..
        } = run;
        drop(microphone); // the recording is complete: close the microphone at once
        let Some(armed) = self.shared.fanout.disarm() else {
            let reason = "internal error: the test sounds were disarmed".into();
            return self.conclude_calibration(&old_delays, Err(reason));
        };
        self.log_calibration_timing(&armed, &recorder);
        let xruns = (
            microphone_xruns.load(Ordering::Relaxed),
            self.shared.source_xruns.load(Ordering::Relaxed),
        );
        let outcome = if xruns.0 != xruns_at_arm.0 {
            Err("the microphone dropped audio; try again".into())
        } else if xruns.1 != xruns_at_arm.1 {
            Err("the source dropped audio; try again".into())
        } else {
            measure(&armed, &recorder).map(|measurement| {
                if let Some(text) = clock_text(&measurement) {
                    self.shared.log(LogLevel::Info, text);
                }
                calibration_result(&measurement, &playing, &old_delays)
            })
        };
        self.conclude_calibration(&old_delays, outcome);
    }

    /// For live tests: where the plan landed in the recording and how regular both
    /// streams' callbacks were.
    fn log_calibration_timing(&self, armed: &ArmedPlan, recorder: &Recorder) {
        let progress = armed.progress();
        let start = plan_start(&progress, recorder).unwrap_or(f64::NAN);
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        self.shared.log(
            LogLevel::Info,
            format!(
                "Calibration timing: plan starts at {:.3} s into the recording; \
                 callback spread {:.1} ms (source), {:.1} ms (microphone)",
                start / recorder.sample_rate() as f64,
                ms(progress.timeline.spread()),
                ms(recorder.timeline().spread()),
            ),
        );
    }

    /// Ends a running calibration (if any) and restores every delay.
    fn fail_calibration(&mut self, reason: String) {
        let Some(run) = self.calibration.take() else {
            return;
        };
        drop(run.microphone);
        drop(self.shared.fanout.disarm());
        self.conclude_calibration(&run.old_delays, Err(reason));
    }

    /// Applies the result (through the same path as `Engine::set_delay_ms`), or restores
    /// `old_delays` on failure, and publishes the outcome.
    fn conclude_calibration(
        &mut self,
        old_delays: &[u32],
        outcome: Result<CalibrationResult, String>,
    ) {
        let speakers = self.shared.fanout.speakers();
        let (delays, state) = match outcome {
            Ok(result) => {
                let delays: Vec<u32> = result.speakers.iter().map(|s| s.new_delay_ms).collect();
                let text = if result.applied {
                    "Calibration finished; new delays applied"
                } else {
                    "Calibration finished; fewer than two speakers heard, delays kept"
                };
                self.shared.log(LogLevel::Info, text.into());
                (delays, CalibrationState::Done(result))
            }
            Err(reason) => {
                let restored = if old_delays.is_empty() {
                    ""
                } else {
                    "; delays restored"
                };
                self.shared.log(
                    LogLevel::Error,
                    format!("Calibration failed: {reason}{restored}"),
                );
                (old_delays.to_vec(), CalibrationState::Failed { reason })
            }
        };
        for (speaker, &delay) in speakers.iter().zip(&delays) {
            speaker.set_delay_ms(delay);
        }
        self.calibration_status.state = state;
    }
}

/// Recording sample (at the microphone rate) where plan frame 0 lies, from the callback
/// times of the capture side and of the microphone. Each estimate is the least delayed
/// callback of its own stream. The two streams are not delayed alike, so the result is
/// off by some amount, but by the same amount for every speaker: it moves all latencies
/// together and does not change the delays, which follow from their differences.
fn plan_start(progress: &PlanProgress, recorder: &Recorder) -> Option<f64> {
    let plan = progress.timeline.start()?;
    let recording = recorder.timeline().start()?;
    let seconds = if plan >= recording {
        (plan - recording).as_secs_f64()
    } else {
        -(recording - plan).as_secs_f64()
    };
    Some(seconds * recorder.sample_rate() as f64)
}

/// Finds every speaker's test sound in the recording.
fn measure(armed: &ArmedPlan, recorder: &Recorder) -> Result<Measurement, String> {
    let progress = armed.progress();
    for (what, spread) in [
        ("source", progress.timeline.spread()),
        ("microphone", recorder.timeline().spread()),
    ] {
        if spread > MAX_TIMELINE_SPREAD {
            return Err(format!(
                "the {what}'s timing was irregular by {} ms during the measurement \
                 (audio may have been skipped); try again",
                spread.as_millis()
            ));
        }
    }
    let plan_start =
        plan_start(&progress, recorder).ok_or("internal error: no timing for the recording")?;
    let rate = recorder.sample_rate() as f64;
    let recording = recorder.take();
    let plan_seconds = progress.total as f64 / armed.source_rate() as f64;
    if (recording.len() as f64) < plan_start + plan_seconds * rate {
        return Err("the recording ran out of room; try again".into());
    }
    Ok(armed.plan().measure(&recording, rate, plan_start))
}

/// What the clock slot found, for the log. Nothing when speaker 1 was not heard twice.
fn clock_text(measurement: &Measurement) -> Option<String> {
    let ppm = measurement.clock_difference_ppm?;
    Some(if measurement.clock_corrected {
        format!(
            "Calibration clock: the microphone runs {ppm:+.0} ppm against the source; corrected"
        )
    } else {
        format!(
            "Calibration clock: speaker 1's second test sound is {ppm:+.0} ppm off, too much \
             for a clock difference; not corrected"
        )
    })
}

/// Turns the measurement into per-speaker results and new delays (all delays were 0).
fn calibration_result(
    measurement: &Measurement,
    playing: &[bool],
    old_delays: &[u32],
) -> CalibrationResult {
    let latencies: Vec<Option<f64>> = measurement.speakers.iter().map(|s| s.latency_ms).collect();
    let updates = new_delays(&latencies, &vec![0.0; latencies.len()]);
    let speakers = measurement
        .speakers
        .iter()
        .zip(&updates)
        .zip(playing.iter().zip(old_delays))
        .map(|((measured, update), (&was_playing, &old_delay_ms))| {
            let heard = match (measured.latency_ms, measured.detection) {
                (Some(latency_ms), _) => Heard::Yes { latency_ms },
                (None, _) if !was_playing => Heard::No {
                    reason: "it was not playing".into(),
                },
                (None, Detection::NotHeard(why)) => Heard::No {
                    reason: not_heard_text(why),
                },
                (None, Detection::Heard(_)) => Heard::No {
                    reason: "no latency was measured".into(),
                },
            };
            // Rounded, not truncated: delays are whole milliseconds.
            let new_delay_ms = if update.measured {
                update.delay_ms.round() as u32
            } else {
                old_delay_ms
            };
            SpeakerCalibration {
                heard,
                old_delay_ms,
                new_delay_ms,
            }
        })
        .collect();
    CalibrationResult {
        speakers,
        applied: updates.iter().any(|u| u.measured),
    }
}

fn not_heard_text(why: NotHeard) -> String {
    match why {
        NotHeard::OutOfRange => "the recording does not cover its test sound".into(),
        NotHeard::Silent => "the microphone recorded only silence".into(),
        NotHeard::NoClearPeak { .. } => {
            "its test sound was not heard (too quiet, muted or switched off)".into()
        }
        NotHeard::Unlike { .. } => "something was heard, but not its test sound".into(),
        NotHeard::AtEdge => {
            "its test sound came too late (over 1.5 s) or the timing was unclear".into()
        }
    }
}

/// Gives a speaker a fresh buffer for these rates, or empties the one it has.
/// `reset()` either way, because the device behind it was (re)opened.
fn prepare_buffer<S>(speaker: &mut SpeakerLink<S>, shared: &SpeakerShared, rates: (u32, u32)) {
    if speaker.built_rates == Some(rates) {
        shared.reset_buffer();
        return;
    }
    let (source_rate, output_rate) = rates;
    shared.rebuild_buffer(source_rate, output_rate);
    speaker.built_rates = Some(rates);
}

fn playing_text(role: Role, rate: Option<u32>) -> String {
    let verb = if role == Role::Source {
        "recording"
    } else {
        "playing"
    };
    match rate {
        Some(rate) => format!("{verb} ({rate} Hz)"),
        None => verb.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::GainRamp;
    use crate::sync::Frame;
    use std::collections::HashMap;

    use std::time::Instant;

    const RATE: u32 = 48_000;
    const SOURCE: &str = "Speakers (Realtek(R) Audio)";
    const JBL: &str = "Headphones (JBL Flip 6)";
    const SONY: &str = "Lautsprecher (Sony SRS-XB13 Stereo)";

    // ----- fake devices -----

    #[derive(Default)]
    struct World {
        outputs: HashMap<String, u32>,
        inputs: HashMap<String, u32>,
        default_output: Option<String>,
        /// Open errors to return instead of opening, by device name.
        broken: HashMap<String, OpenErrorKind>,
        /// Every open attempt (find included), by device name.
        attempts: Vec<String>,
        /// Streams currently open: (device name, what kind).
        open: Vec<(u64, String, &'static str)>,
        sinks: HashMap<String, ErrorSink>,
        next_id: u64,
        /// The recorder of the microphone stream opened last.
        microphone: Option<Arc<Recorder>>,
    }

    type SharedWorld = Arc<Mutex<World>>;

    impl World {
        fn attempts_for(&self, name: &str) -> usize {
            self.attempts.iter().filter(|n| *n == name).count()
        }

        fn is_open(&self, name: &str, what: &str) -> bool {
            self.open.iter().any(|(_, n, w)| n == name && *w == what)
        }
    }

    struct FakeBackend(SharedWorld);

    struct FakeStream {
        world: SharedWorld,
        id: u64,
    }

    impl Drop for FakeStream {
        fn drop(&mut self) {
            let mut world = self.world.lock().unwrap();
            world.open.retain(|(id, _, _)| *id != self.id);
        }
    }

    impl FakeBackend {
        fn open(
            &mut self,
            name: &str,
            what: &'static str,
            errors: ErrorSink,
        ) -> Result<FakeStream, OpenError> {
            let mut world = self.0.lock().unwrap();
            if let Some(kind) = world.broken.get(name) {
                return Err(OpenError {
                    kind: kind.clone(),
                    message: format!("broken: {kind:?}"),
                });
            }
            world.next_id += 1;
            let id = world.next_id;
            world.open.push((id, name.to_string(), what));
            world.sinks.insert(format!("{what}:{name}"), errors);
            Ok(FakeStream {
                world: self.0.clone(),
                id,
            })
        }
    }

    impl Backend for FakeBackend {
        type Device = String;
        type Stream = FakeStream;

        fn default_output_name(&mut self) -> Option<String> {
            self.0.lock().unwrap().default_output.clone()
        }

        fn find_source(
            &mut self,
            name: &str,
            kind: Option<SourceKind>,
        ) -> Result<(Found<String>, SourceKind), OpenError> {
            let mut world = self.0.lock().unwrap();
            world.attempts.push(name.to_string());
            let output = world.outputs.get(name).map(|&r| (r, SourceKind::Loopback));
            let input = world.inputs.get(name).map(|&r| (r, SourceKind::Input));
            let (sample_rate, found_kind) = output
                .into_iter()
                .chain(input)
                .find(|(_, k)| kind.is_none_or(|wanted| wanted == *k))
                .ok_or_else(OpenError::not_found)?;
            Ok((
                Found {
                    device: name.to_string(),
                    sample_rate,
                },
                found_kind,
            ))
        }

        fn find_output(&mut self, name: &str) -> Result<Found<String>, OpenError> {
            let mut world = self.0.lock().unwrap();
            world.attempts.push(name.to_string());
            let sample_rate = *world.outputs.get(name).ok_or_else(OpenError::not_found)?;
            Ok(Found {
                device: name.to_string(),
                sample_rate,
            })
        }

        fn open_capture(
            &mut self,
            found: &Found<String>,
            _fanout: Arc<FanOut>,
            errors: ErrorSink,
        ) -> Result<FakeStream, OpenError> {
            self.open(&found.device, "capture", errors)
        }

        fn open_playback(
            &mut self,
            found: &Found<String>,
            speaker: Arc<SpeakerShared>,
            errors: ErrorSink,
        ) -> Result<FakeStream, OpenError> {
            // Capture keeps running while a real device takes its time to open.
            speaker.push(&[[0.1, 0.1]; 480], Instant::now());
            self.open(&found.device, "playback", errors)
        }

        fn open_keep_alive(
            &mut self,
            found: &Found<String>,
            errors: ErrorSink,
        ) -> Result<FakeStream, OpenError> {
            self.open(&found.device, "keep-alive", errors)
        }

        fn open_microphone(
            &mut self,
            found: &Found<String>,
            recorder: Arc<Recorder>,
            errors: ErrorSink,
        ) -> Result<FakeStream, OpenError> {
            let stream = self.open(&found.device, "microphone", errors)?;
            self.0.lock().unwrap().microphone = Some(recorder);
            Ok(stream)
        }
    }

    // ----- harness: drives the core like the engine thread, with a made-up clock -----

    struct Harness {
        core: Option<Core<FakeBackend>>,
        events: Receiver<Message>,
        world: SharedWorld,
        shared: Arc<Shared>,
        now: Instant,
    }

    fn world_with(outputs: &[(&str, u32)]) -> SharedWorld {
        let world = World {
            outputs: outputs.iter().map(|(n, r)| (n.to_string(), *r)).collect(),
            ..World::default()
        };
        Arc::new(Mutex::new(world))
    }

    fn config(source: Option<&str>, speakers: &[&str]) -> EngineConfig {
        EngineConfig {
            source: source.map(str::to_string),
            speakers: speakers
                .iter()
                .map(|name| SpeakerConfig {
                    name: name.to_string(),
                    delay_ms: 0,
                    volume: 1.0,
                })
                .collect(),
            keep_alive: true,
        }
    }

    impl Harness {
        fn start(world: SharedWorld, config: EngineConfig) -> Self {
            let shared = Arc::new(Shared::new(&config));
            let (sender, events) = mpsc::channel();
            let core = Core::new(FakeBackend(world.clone()), config, shared.clone(), sender);
            let mut harness = Harness {
                core: Some(core),
                events,
                world,
                shared,
                now: Instant::now(),
            };
            let now = harness.now;
            harness.core().start(now);
            harness.settle();
            harness
        }

        fn core(&mut self) -> &mut Core<FakeBackend> {
            self.core.as_mut().expect("core already shut down")
        }

        /// Handles queued messages, then performs every open that is due now.
        fn settle(&mut self) {
            let now = self.now;
            while let Ok(message) = self.events.try_recv() {
                self.core().handle(message, now);
            }
            for _ in 0..100 {
                if self.core().first_due(now).is_none() {
                    break;
                }
                self.core().step(now);
            }
            self.core().step(now);
        }

        fn advance(&mut self, duration: Duration) {
            self.now += duration;
            self.settle();
        }

        /// A stream reports an error now; the engine handles it at the current time.
        fn report(&mut self, key: &str, kind: ErrorKind) {
            self.world.lock().unwrap().sinks[key].report(cpal::Error::new(kind));
            self.settle();
        }

        fn status(&self) -> Status {
            self.shared.status()
        }

        fn speaker_state(&self, index: usize) -> DeviceState {
            self.status().speakers[index].state.clone()
        }

        fn source_state(&self) -> DeviceState {
            self.status().source.state
        }

        fn log_texts(&self) -> Vec<String> {
            self.status()
                .log
                .iter()
                .map(|l| l.text.to_string())
                .collect()
        }
    }

    fn is_reconnecting(state: &DeviceState) -> bool {
        matches!(state, DeviceState::Reconnecting { .. })
    }

    fn is_failed(state: &DeviceState) -> bool {
        matches!(state, DeviceState::Failed { .. })
    }

    // ----- error classification -----

    #[test]
    fn xrun_is_counted_not_reconnected() {
        assert_eq!(
            classify_stream_error(ErrorKind::Xrun),
            StreamErrorAction::CountXrun
        );
    }

    #[test]
    fn realtime_denied_only_warns() {
        assert_eq!(
            classify_stream_error(ErrorKind::RealtimeDenied),
            StreamErrorAction::Warn
        );
    }

    #[test]
    fn device_and_stream_errors_reconnect() {
        for kind in [
            ErrorKind::DeviceNotAvailable,
            ErrorKind::StreamInvalidated,
            ErrorKind::DeviceChanged,
            ErrorKind::DeviceBusy,
            ErrorKind::BackendError,
            ErrorKind::HostUnavailable,
            ErrorKind::ResourceExhausted,
            ErrorKind::Other,
        ] {
            assert_eq!(
                classify_stream_error(kind),
                StreamErrorAction::Reconnect,
                "{kind:?}"
            );
        }
    }

    #[test]
    fn open_errors_that_retrying_cannot_fix_are_permanent() {
        let permanent = [
            OpenErrorKind::UnsupportedFormat,
            OpenErrorKind::Cpal(ErrorKind::PermissionDenied),
            OpenErrorKind::Cpal(ErrorKind::UnsupportedOperation),
            OpenErrorKind::Cpal(ErrorKind::InvalidInput),
            OpenErrorKind::Cpal(ErrorKind::Other),
        ];
        for kind in permanent {
            assert!(is_permanent(&kind), "{kind:?}");
        }
        let transient = [
            OpenErrorKind::NotFound,
            OpenErrorKind::Cpal(ErrorKind::DeviceNotAvailable),
            OpenErrorKind::Cpal(ErrorKind::DeviceBusy),
            OpenErrorKind::Cpal(ErrorKind::UnsupportedConfig),
            OpenErrorKind::Cpal(ErrorKind::BackendError),
        ];
        for kind in transient {
            assert!(!is_permanent(&kind), "{kind:?}");
        }
    }

    // ----- start -----

    #[test]
    fn starts_source_speakers_and_keep_alive() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE), (SONY, 44_100)]);
        let h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL, SONY]));
        let status = h.status();
        assert_eq!(status.source.state, DeviceState::Playing);
        assert_eq!(status.source.sample_rate, Some(RATE));
        assert_eq!(status.speakers[0].state, DeviceState::Playing);
        assert_eq!(status.speakers[1].sample_rate, Some(44_100));
        let world = world.lock().unwrap();
        assert!(world.is_open(SOURCE, "capture"));
        assert!(world.is_open(SOURCE, "keep-alive"));
        assert!(world.is_open(JBL, "playback") && world.is_open(SONY, "playback"));
    }

    #[test]
    fn keep_alive_can_be_switched_off() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut config = config(Some(SOURCE), &[JBL]);
        config.keep_alive = false;
        Harness::start(world.clone(), config);
        assert!(!world.lock().unwrap().is_open(SOURCE, "keep-alive"));
    }

    #[test]
    fn input_source_gets_no_keep_alive() {
        let world = world_with(&[(JBL, RATE)]);
        world
            .lock()
            .unwrap()
            .inputs
            .insert("BlackHole 2ch".into(), RATE);
        let h = Harness::start(world.clone(), config(Some("BlackHole 2ch"), &[JBL]));
        assert_eq!(h.source_state(), DeviceState::Playing);
        let world = world.lock().unwrap();
        assert!(world.is_open("BlackHole 2ch", "capture"));
        assert!(!world.open.iter().any(|(_, _, what)| *what == "keep-alive"));
    }

    #[test]
    fn speaker_missing_at_start_does_not_stop_the_others() {
        let world = world_with(&[(SOURCE, RATE), (SONY, RATE)]);
        let h = Harness::start(world, config(Some(SOURCE), &[JBL, SONY]));
        assert!(is_reconnecting(&h.speaker_state(0)));
        assert_eq!(h.speaker_state(1), DeviceState::Playing);
        assert_eq!(h.source_state(), DeviceState::Playing);
    }

    #[test]
    fn speaker_missing_at_start_plays_once_it_appears() {
        let world = world_with(&[(SOURCE, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        world.lock().unwrap().outputs.insert(JBL.into(), RATE);
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
    }

    #[test]
    fn missing_source_at_start_is_retried() {
        let world = world_with(&[(JBL, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        assert!(is_reconnecting(&h.source_state()));
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
        world.lock().unwrap().outputs.insert(SOURCE.into(), RATE);
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.source_state(), DeviceState::Playing);
    }

    #[test]
    fn source_that_is_also_a_speaker_is_refused() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let h = Harness::start(world.clone(), config(Some(SOURCE), &[SOURCE, JBL]));
        assert!(is_failed(&h.speaker_state(0)));
        assert_eq!(h.speaker_state(1), DeviceState::Playing);
        assert!(!world.lock().unwrap().is_open(SOURCE, "playback"));
    }

    #[test]
    fn speaker_listed_twice_is_opened_once() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL, JBL]));
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
        assert!(is_failed(&h.speaker_state(1)));
        let world = world.lock().unwrap();
        assert_eq!(world.open.iter().filter(|(_, n, _)| n == JBL).count(), 1);
    }

    #[test]
    fn default_source_is_resolved_once_and_pinned() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        world.lock().unwrap().default_output = Some(SOURCE.into());
        let mut h = Harness::start(world.clone(), config(None, &[JBL]));
        assert_eq!(h.status().source.name, SOURCE);
        // The user makes the speaker the default, then the source stream fails.
        world.lock().unwrap().default_output = Some(JBL.into());
        h.report(&format!("capture:{SOURCE}"), ErrorKind::StreamInvalidated);
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.status().source.name, SOURCE);
        assert_eq!(h.source_state(), DeviceState::Playing);
        assert!(!world.lock().unwrap().is_open(JBL, "capture"));
    }

    #[test]
    fn default_source_that_is_a_speaker_fails_that_speaker() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        world.lock().unwrap().default_output = Some(JBL.into());
        let h = Harness::start(world, config(None, &[JBL]));
        assert!(is_failed(&h.speaker_state(0)));
    }

    #[test]
    fn no_default_output_fails_the_source() {
        let world = world_with(&[(JBL, RATE)]);
        let h = Harness::start(world, config(None, &[JBL]));
        assert!(is_failed(&h.source_state()));
    }

    // ----- losing and regaining devices -----

    #[test]
    fn lost_speaker_reconnects_while_others_keep_playing() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE), (SONY, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL, SONY]));
        world.lock().unwrap().outputs.remove(JBL);
        h.report(&format!("playback:{JBL}"), ErrorKind::DeviceNotAvailable);
        h.settle();
        assert!(is_reconnecting(&h.speaker_state(0)));
        assert_eq!(h.speaker_state(1), DeviceState::Playing);
        {
            let world = world.lock().unwrap();
            assert!(!world.is_open(JBL, "playback"));
            assert!(world.is_open(SONY, "playback"));
            assert_eq!(world.attempts_for(SONY), 1, "other speaker was reopened");
        }
        world.lock().unwrap().outputs.insert(JBL.into(), RATE);
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
        assert!(world.lock().unwrap().is_open(JBL, "playback"));
    }

    #[test]
    fn retries_about_every_two_seconds() {
        let world = world_with(&[(SOURCE, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        assert_eq!(world.lock().unwrap().attempts_for(JBL), 1);
        h.advance(RETRY_INTERVAL - Duration::from_millis(100));
        assert_eq!(world.lock().unwrap().attempts_for(JBL), 1);
        h.advance(Duration::from_millis(100));
        assert_eq!(world.lock().unwrap().attempts_for(JBL), 2);
        h.advance(RETRY_INTERVAL);
        assert_eq!(world.lock().unwrap().attempts_for(JBL), 3);
    }

    #[test]
    fn next_deadline_is_the_next_retry() {
        let world = world_with(&[(SOURCE, RATE)]);
        let mut h = Harness::start(world, config(Some(SOURCE), &[JBL]));
        let now = h.now;
        assert_eq!(h.core().next_deadline(), Some(now + RETRY_INTERVAL));
    }

    #[test]
    fn nothing_to_do_when_everything_plays() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world, config(Some(SOURCE), &[JBL]));
        assert_eq!(h.core().next_deadline(), None);
    }

    #[test]
    fn repeated_failed_retries_log_once() {
        let world = world_with(&[(SOURCE, RATE)]);
        let mut h = Harness::start(world, config(Some(SOURCE), &[JBL]));
        let lines = h.log_texts().len();
        h.advance(RETRY_INTERVAL);
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.log_texts().len(), lines);
    }

    #[test]
    fn each_state_change_logs_one_line() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world, config(Some(SOURCE), &[JBL]));
        let before = h.status().log.last().unwrap().seq;
        h.report(&format!("playback:{JBL}"), ErrorKind::DeviceNotAvailable);
        h.advance(RETRY_INTERVAL);
        let new: Vec<LogLine> = h
            .status()
            .log
            .into_iter()
            .filter(|l| l.seq > before)
            .collect();
        assert_eq!(new.len(), 2, "{new:?}");
        assert!(new[0].text.contains("reconnecting") && new[0].level == LogLevel::Warning);
        assert!(new[1].text.contains("playing") && new[1].text.contains(JBL));
    }

    #[test]
    fn source_loss_keeps_speakers_open_and_recovers() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        h.report(&format!("capture:{SOURCE}"), ErrorKind::DeviceNotAvailable);
        h.settle();
        assert!(is_reconnecting(&h.source_state()));
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
        {
            let world = world.lock().unwrap();
            assert!(!world.is_open(SOURCE, "capture"));
            assert!(!world.is_open(SOURCE, "keep-alive"));
            assert!(world.is_open(JBL, "playback"));
        }
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.source_state(), DeviceState::Playing);
        let world = world.lock().unwrap();
        assert!(world.is_open(SOURCE, "capture") && world.is_open(SOURCE, "keep-alive"));
    }

    #[test]
    fn speaker_back_with_new_rate_gets_matching_buffer() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        h.shared.fanout.speakers()[0].set_delay_ms(120);
        h.shared.fanout.speakers()[0].set_volume(0.5);
        world.lock().unwrap().outputs.insert(JBL.into(), 16_000);
        h.report(&format!("playback:{JBL}"), ErrorKind::StreamInvalidated);
        h.advance(RETRY_INTERVAL);
        let speaker = &h.status().speakers[0];
        assert_eq!(speaker.state, DeviceState::Playing);
        assert_eq!(speaker.sample_rate, Some(16_000));
        assert_eq!((speaker.delay_ms, speaker.volume), (120, 0.5));
        assert_eq!(h.core().speakers[0].built_rates, Some((RATE, 16_000)));
    }

    #[test]
    fn source_back_with_new_rate_rebuilds_every_speaker_buffer() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE), (SONY, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL, SONY]));
        world.lock().unwrap().outputs.insert(SOURCE.into(), 44_100);
        h.report(&format!("capture:{SOURCE}"), ErrorKind::StreamInvalidated);
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.status().source.sample_rate, Some(44_100));
        // 4410 frames are 100 ms only in a buffer built for a 44.1 kHz source.
        h.shared.fanout.push(&vec![[0.0, 0.0]; 4_410], h.now);
        for speaker in h.shared.fanout.speakers() {
            assert!(
                (speaker.buffered_ms() - 100.0).abs() < 1.0,
                "{}",
                speaker.buffered_ms()
            );
        }
    }

    #[test]
    fn reopened_speaker_starts_with_an_empty_buffer() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world, config(Some(SOURCE), &[JBL]));
        h.shared.fanout.push(&vec![[0.1, 0.1]; 4_800], h.now);
        h.report(&format!("playback:{JBL}"), ErrorKind::DeviceNotAvailable);
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.shared.fanout.speakers()[0].buffered_ms(), 0.0);
    }

    #[test]
    fn late_error_from_a_replaced_stream_is_ignored() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        let old_sink = world
            .lock()
            .unwrap()
            .sinks
            .remove(&format!("playback:{JBL}"))
            .unwrap();
        old_sink.report(cpal::Error::new(ErrorKind::DeviceNotAvailable));
        h.settle();
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
        old_sink.report(cpal::Error::new(ErrorKind::DeviceNotAvailable));
        h.settle();
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
    }

    #[test]
    fn xruns_are_counted_per_speaker_without_state_change() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE), (SONY, RATE)]);
        let mut h = Harness::start(world, config(Some(SOURCE), &[JBL, SONY]));
        h.report(&format!("playback:{JBL}"), ErrorKind::Xrun);
        h.report(&format!("playback:{JBL}"), ErrorKind::Xrun);
        h.report(&format!("capture:{SOURCE}"), ErrorKind::Xrun);
        h.settle();
        let status = h.status();
        assert_eq!(status.speakers[0].xruns, 2);
        assert_eq!(status.speakers[1].xruns, 0);
        assert_eq!(status.source.xruns, 1);
        assert_eq!(status.speakers[0].state, DeviceState::Playing);
    }

    #[test]
    fn permanent_open_error_fails_without_retrying() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        world
            .lock()
            .unwrap()
            .broken
            .insert(JBL.into(), OpenErrorKind::UnsupportedFormat);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        assert!(is_failed(&h.speaker_state(0)));
        h.advance(RETRY_INTERVAL * 3);
        assert_eq!(world.lock().unwrap().attempts_for(JBL), 1);
    }

    #[test]
    fn transient_open_error_keeps_retrying() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        world
            .lock()
            .unwrap()
            .broken
            .insert(JBL.into(), OpenErrorKind::Cpal(ErrorKind::DeviceBusy));
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        assert!(is_reconnecting(&h.speaker_state(0)));
        world.lock().unwrap().broken.clear();
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
    }

    #[test]
    fn lost_keep_alive_is_reopened_without_touching_the_source() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        h.report(&format!("keep-alive:{SOURCE}"), ErrorKind::BackendError);
        h.settle();
        assert_eq!(h.source_state(), DeviceState::Playing);
        assert!(!world.lock().unwrap().is_open(SOURCE, "keep-alive"));
        h.advance(RETRY_INTERVAL);
        assert!(world.lock().unwrap().is_open(SOURCE, "keep-alive"));
    }

    #[test]
    fn poisoned_buffer_fails_that_speaker() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        let speaker = h.shared.fanout.speakers()[0].clone();
        let _ = std::thread::spawn(move || speaker.panic_holding_lock()).join();
        h.settle();
        assert!(is_failed(&h.speaker_state(0)));
        assert!(!world.lock().unwrap().is_open(JBL, "playback"));
    }

    #[cfg(debug_assertions)]
    #[test]
    fn simulated_loss_goes_through_reconnect() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL]));
        let now = h.now;
        h.core()
            .handle(Message::SimulateLoss(Role::Speaker(0)), now);
        assert!(is_reconnecting(&h.speaker_state(0)));
        h.core().handle(Message::SimulateLoss(Role::Source), now);
        assert!(is_reconnecting(&h.source_state()));
        h.advance(RETRY_INTERVAL);
        assert_eq!(h.speaker_state(0), DeviceState::Playing);
        assert_eq!(h.source_state(), DeviceState::Playing);
        assert_eq!(world.lock().unwrap().attempts_for(JBL), 2);
    }

    #[test]
    fn shutdown_while_reconnecting_closes_everything() {
        let world = world_with(&[(SOURCE, RATE), (SONY, RATE)]);
        let mut h = Harness::start(world.clone(), config(Some(SOURCE), &[JBL, SONY]));
        assert!(is_reconnecting(&h.speaker_state(0)));
        h.core.take().unwrap().shutdown();
        assert!(world.lock().unwrap().open.is_empty());
    }

    // ----- calibration, with simulated audio in simulated time -----

    const MIC: &str = "Microphone (USB Audio)";
    const BOSE: &str = "Bose SoundLink";
    const BLOCK: usize = 480;
    const BLOCK_TIME: Duration = Duration::from_millis(10);
    const MUSIC: Frame = [0.1, 0.1];
    /// Delays in effect before calibrating, so restoring them can be checked.
    const OLD_DELAYS: [u32; 3] = [250, 40, 700];

    /// How one speaker's sound reaches the microphone.
    #[derive(Clone, Copy)]
    struct Path {
        latency_ms: u32,
        gain: f32,
    }

    fn path(latency_ms: u32, gain: f32) -> Path {
        Path { latency_ms, gain }
    }

    /// Plays the engine's speakers in simulated time and records what they actually
    /// played through a simulated room into the calibration microphone.
    struct Room {
        paths: Vec<Path>,
        ramps: Vec<GainRamp>,
        /// What each speaker played (mono), one sample per output frame since the start.
        played: Vec<Vec<f32>>,
        /// The microphone delivers nothing (a dead device).
        microphone_dead: bool,
        /// The source delivers nothing (capture stalled).
        source_stalled: bool,
        noise: u32,
    }

    impl Room {
        fn new(paths: &[Path]) -> Self {
            Self {
                paths: paths.to_vec(),
                ramps: paths.iter().map(|_| GainRamp::new(RATE, 1.0)).collect(),
                played: vec![Vec::new(); paths.len()],
                microphone_dead: false,
                source_stalled: false,
                noise: 1,
            }
        }

        /// Quiet room noise, so the microphone never records digital silence.
        fn noise(&mut self) -> f32 {
            self.noise = self
                .noise
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            (self.noise >> 8) as f32 / (1u32 << 24) as f32 * 2e-3 - 1e-3
        }

        /// The microphone's samples for output frames `start..start + BLOCK`: every
        /// speaker's output delayed and attenuated by its path, summed, plus noise.
        fn microphone_block(&mut self, start: usize) -> Vec<f32> {
            (start..start + BLOCK)
                .map(|frame| {
                    let heard: f32 = self
                        .paths
                        .iter()
                        .zip(&self.played)
                        .map(|(path, played)| {
                            let lag = (path.latency_ms * RATE / 1000) as usize;
                            frame
                                .checked_sub(lag)
                                .and_then(|f| played.get(f))
                                .map_or(0.0, |s| s * path.gain)
                        })
                        .sum();
                    heard + self.noise()
                })
                .collect()
        }
    }

    fn calibration_world(speakers: &[&str]) -> SharedWorld {
        let mut outputs = vec![(SOURCE, RATE)];
        outputs.extend(speakers.iter().map(|name| (*name, RATE)));
        let world = world_with(&outputs);
        world.lock().unwrap().inputs.insert(MIC.into(), RATE);
        world
    }

    impl Harness {
        /// Starts the engine on `world` with the old delays set, and plays one second.
        fn playing(world: SharedWorld, speakers: &[&str], room: &mut Room) -> Self {
            let mut h = Harness::start(world, config(Some(SOURCE), speakers));
            for (speaker, delay) in h.shared.fanout.speakers().iter().zip(OLD_DELAYS) {
                speaker.set_delay_ms(delay);
            }
            h.play(room, 100);
            h
        }

        /// One 10 ms block per iteration, all at the same simulated time: the microphone
        /// delivers the block that just ended, capture pushes, every speaker renders the
        /// next block, then the engine steps.
        fn play(&mut self, room: &mut Room, blocks: usize) {
            for _ in 0..blocks {
                let now = self.now;
                let recorded = room.played[0].len();
                let microphone = self.world.lock().unwrap().microphone.clone();
                if let Some(recorder) = microphone
                    && recorded >= BLOCK
                    && !room.microphone_dead
                {
                    recorder.record(&room.microphone_block(recorded - BLOCK), now);
                }
                if !room.source_stalled {
                    self.shared.fanout.push(&[MUSIC; BLOCK], now);
                }
                let mut data = vec![0.0f32; BLOCK * 2];
                for (index, speaker) in self.shared.fanout.speakers().iter().enumerate() {
                    speaker.render(&mut room.ramps[index], &mut data, 2, now);
                    room.played[index].extend(data.chunks(2).map(|f| (f[0] + f[1]) / 2.0));
                }
                self.settle();
                self.now += BLOCK_TIME;
            }
        }

        fn start_calibration(&mut self, level: f32) {
            let now = self.now;
            let message = Message::StartCalibration {
                microphone: MIC.into(),
                level,
            };
            self.core().handle(message, now);
        }

        fn calibrate(&mut self, room: &mut Room) -> CalibrationStatus {
            self.start_calibration(1.0);
            self.calibrate_to_end(room)
        }

        /// Plays until the calibration is no longer running (at most 20 s).
        fn calibrate_to_end(&mut self, room: &mut Room) -> CalibrationStatus {
            for _ in 0..2_000 {
                let status = self.status().calibration;
                if !matches!(status.state, CalibrationState::Running { .. }) {
                    return status;
                }
                self.play(room, 1);
            }
            panic!("calibration still running: {:?}", self.status().calibration);
        }

        fn delays(&self) -> Vec<u32> {
            self.status().speakers.iter().map(|s| s.delay_ms).collect()
        }

        fn microphone_open(&self) -> bool {
            self.world.lock().unwrap().is_open(MIC, "microphone")
        }
    }

    fn done(status: &CalibrationStatus) -> &CalibrationResult {
        match &status.state {
            CalibrationState::Done(result) => result,
            other => panic!("not done: {other:?}"),
        }
    }

    fn failure(status: &CalibrationStatus) -> &str {
        match &status.state {
            CalibrationState::Failed { reason } => reason,
            other => panic!("not failed: {other:?}"),
        }
    }

    fn assert_delays_near(actual: &[u32], expected: &[u32]) {
        let near = actual
            .iter()
            .zip(expected)
            .all(|(a, e)| a.abs_diff(*e) <= 1);
        assert!(
            near && actual.len() == expected.len(),
            "{actual:?} vs {expected:?}"
        );
    }

    #[test]
    fn two_speakers_are_aligned() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        let status = h.calibrate(&mut room);
        let result = done(&status);
        assert_eq!(status.run, 1);
        assert!(result.applied);
        let new: Vec<u32> = result.speakers.iter().map(|s| s.new_delay_ms).collect();
        assert_delays_near(&new, &[120, 0]);
        assert_eq!(h.delays(), new);
        let old: Vec<u32> = result.speakers.iter().map(|s| s.old_delay_ms).collect();
        assert_eq!(old, OLD_DELAYS[..2]);
        assert!(!h.microphone_open());
        assert!(h.shared.fanout.plan_progress().is_none());
        // The simulated microphone and source share one clock.
        let log = h.log_texts();
        let clock = log.iter().find(|t| t.starts_with("Calibration clock:"));
        assert!(clock.is_some_and(|t| t.ends_with("; corrected")), "{log:?}");
    }

    #[test]
    fn three_speakers_are_aligned() {
        let speakers = [JBL, SONY, BOSE];
        let mut room = Room::new(&[path(20, 0.5), path(260, 0.3), path(95, 0.2)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        let status = h.calibrate(&mut room);
        assert!(done(&status).applied);
        assert_delays_near(&h.delays(), &[240, 0, 165]);
    }

    #[test]
    fn latencies_are_reported_up_to_a_common_offset() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        let status = h.calibrate(&mut room);
        let latency = |index: usize| match done(&status).speakers[index].heard {
            Heard::Yes { latency_ms } => latency_ms,
            ref other => panic!("{other:?}"),
        };
        assert!((latency(1) - latency(0) - 120.0).abs() < 1.0);
    }

    #[test]
    fn silent_speaker_keeps_its_delay_while_the_others_are_set() {
        let speakers = [JBL, SONY, BOSE];
        let mut room = Room::new(&[path(20, 0.5), path(260, 0.0), path(95, 0.2)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        let status = h.calibrate(&mut room);
        let result = done(&status);
        assert!(result.applied);
        assert!(matches!(result.speakers[1].heard, Heard::No { .. }));
        assert_delays_near(&h.delays(), &[75, OLD_DELAYS[1], 0]);
    }

    #[test]
    fn one_heard_speaker_restores_every_delay_but_reports_its_latency() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.0)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        let status = h.calibrate(&mut room);
        let result = done(&status);
        assert!(!result.applied);
        assert!(matches!(result.speakers[0].heard, Heard::Yes { .. }));
        assert!(matches!(result.speakers[1].heard, Heard::No { .. }));
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
    }

    #[test]
    fn muted_speaker_is_not_heard() {
        let speakers = [JBL, SONY, BOSE];
        let mut room = Room::new(&[path(20, 0.5), path(260, 0.3), path(95, 0.2)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        h.shared.fanout.speakers()[1].set_volume(0.0);
        let status = h.calibrate(&mut room);
        let result = done(&status);
        assert!(matches!(result.speakers[1].heard, Heard::No { .. }));
        assert_delays_near(&h.delays(), &[75, OLD_DELAYS[1], 0]);
    }

    #[test]
    fn missing_microphone_fails_and_keeps_the_delays() {
        let speakers = [JBL, SONY];
        let world = calibration_world(&speakers);
        world.lock().unwrap().inputs.clear();
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(world, &speakers, &mut room);
        let status = h.calibrate(&mut room);
        assert!(failure(&status).contains("not connected"), "{status:?}");
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
    }

    #[test]
    fn silent_microphone_fails_and_closes_it() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        room.microphone_dead = true;
        let status = h.calibrate(&mut room);
        assert!(failure(&status).contains("no audio"), "{status:?}");
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
        assert!(!h.microphone_open());
    }

    #[test]
    fn slow_microphone_open_does_not_count_against_its_start_timeout() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        room.microphone_dead = true;
        h.start_calibration(1.0);
        // The first step after the (slow) open comes 5 s later.
        h.advance(Duration::from_secs(5));
        h.advance(Duration::from_millis(2_900));
        assert!(matches!(
            h.status().calibration.state,
            CalibrationState::Running { .. }
        ));
        h.advance(Duration::from_millis(200));
        assert!(failure(&h.status().calibration).contains("no audio"));
    }

    #[test]
    fn microphone_dropout_mid_run_fails() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        h.start_calibration(1.0);
        h.play(&mut room, 300);
        h.report(&format!("microphone:{MIC}"), ErrorKind::Xrun);
        let status = h.calibrate_to_end(&mut room);
        assert!(failure(&status).contains("dropped audio"), "{status:?}");
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
    }

    #[test]
    fn source_stall_mid_run_times_out_and_restores_the_delays() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        h.start_calibration(1.0);
        h.play(&mut room, 300);
        room.source_stalled = true;
        let status = h.calibrate_to_end(&mut room);
        assert!(failure(&status).contains("source stopped"), "{status:?}");
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
        assert!(!h.microphone_open());
    }

    #[test]
    fn engine_stop_mid_run_restores_the_delays() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        h.start_calibration(1.0);
        h.play(&mut room, 300);
        assert_eq!(h.delays(), [0, 0]);
        h.core.take().unwrap().shutdown();
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
        assert!(h.world.lock().unwrap().open.is_empty());
    }

    #[test]
    fn microphone_lost_mid_run_restores_the_delays() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        h.start_calibration(1.0);
        h.play(&mut room, 300);
        assert_eq!(h.delays(), [0, 0]);
        h.report(&format!("microphone:{MIC}"), ErrorKind::DeviceNotAvailable);
        let status = h.status().calibration;
        assert!(failure(&status).contains("microphone"), "{status:?}");
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
        assert!(!h.microphone_open());
    }

    #[test]
    fn cancel_mid_run_restores_the_delays_and_the_music() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        h.start_calibration(1.0);
        h.play(&mut room, 300);
        let now = h.now;
        h.core().handle(Message::CancelCalibration, now);
        assert_eq!(failure(&h.status().calibration), "cancelled");
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
        assert!(!h.microphone_open());
        assert!(h.shared.fanout.plan_progress().is_none());
        h.play(&mut room, 100);
        let last = &room.played[0][room.played[0].len() - BLOCK..];
        assert!(last.iter().all(|s| (s - MUSIC[0]).abs() < 1e-4));
    }

    #[test]
    fn source_lost_mid_run_restores_the_delays() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        h.start_calibration(1.0);
        h.play(&mut room, 300);
        h.report(&format!("capture:{SOURCE}"), ErrorKind::DeviceNotAvailable);
        let status = h.status().calibration;
        assert!(failure(&status).contains("source"), "{status:?}");
        assert_eq!(h.delays(), OLD_DELAYS[..2]);
    }

    #[test]
    fn calibration_needs_a_recording_source() {
        let speakers = [JBL, SONY];
        let world = calibration_world(&speakers);
        world.lock().unwrap().outputs.remove(SOURCE);
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(world, &speakers, &mut room);
        let status = h.calibrate(&mut room);
        assert_eq!(failure(&status), "the source is not recording");
        assert!(!h.microphone_open());
    }

    #[test]
    fn calibration_needs_a_playing_speaker() {
        let speakers = [JBL];
        let world = calibration_world(&[]);
        let mut room = Room::new(&[path(30, 0.5)]);
        let mut h = Harness::playing(world, &speakers, &mut room);
        let status = h.calibrate(&mut room);
        assert_eq!(failure(&status), "no speaker is playing");
    }

    #[test]
    fn music_resumes_after_the_test_sounds() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        done(&h.calibrate(&mut room));
        h.play(&mut room, 100);
        for played in &room.played {
            let last = &played[played.len() - BLOCK..];
            assert!(last.iter().all(|s| (s - MUSIC[0]).abs() < 1e-4));
        }
    }

    #[test]
    fn second_start_while_running_is_ignored() {
        let speakers = [JBL, SONY];
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(calibration_world(&speakers), &speakers, &mut room);
        h.start_calibration(1.0);
        h.play(&mut room, 10);
        h.start_calibration(1.0);
        assert_eq!(h.status().calibration.run, 1);
        assert!(h.log_texts().iter().any(|t| t.contains("already running")));
        let status = h.calibrate_to_end(&mut room);
        assert!(done(&status).applied);
        assert_eq!(status.run, 1);
    }

    #[test]
    fn lost_speaker_is_not_reopened_while_a_calibration_runs() {
        let speakers = [JBL, SONY];
        let world = calibration_world(&speakers);
        let mut room = Room::new(&[path(30, 0.5), path(150, 0.3)]);
        let mut h = Harness::playing(world.clone(), &speakers, &mut room);
        world.lock().unwrap().outputs.remove(SONY);
        h.report(&format!("playback:{SONY}"), ErrorKind::DeviceNotAvailable);
        let attempts = || world.lock().unwrap().attempts_for(SONY);
        let before = attempts();

        h.start_calibration(1.0);
        h.play(&mut room, 500);
        assert!(matches!(
            h.status().calibration.state,
            CalibrationState::Running { .. }
        ));
        assert_eq!(attempts(), before);

        // The first step after the run looks for the speaker again.
        done(&h.calibrate_to_end(&mut room));
        assert!(attempts() > before);
    }

    // ----- the handle, on a real engine thread with fake devices -----

    fn start_engine(world: &SharedWorld, config: EngineConfig) -> Engine {
        let backend_world = world.clone();
        Engine::spawn(config, move || FakeBackend(backend_world))
    }

    fn wait_until(engine: &Engine, done: impl Fn(&Status) -> bool) -> Status {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let status = engine.status();
            if done(&status) {
                return status;
            }
            assert!(Instant::now() < deadline, "timed out: {status:?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn engine_handle_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Engine>();
    }

    #[test]
    fn engine_starts_devices_on_its_thread() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let engine = start_engine(&world, config(Some(SOURCE), &[JBL]));
        wait_until(&engine, |s| s.speakers[0].state == DeviceState::Playing);
        engine.stop();
        assert!(world.lock().unwrap().open.is_empty());
    }

    #[test]
    fn engine_stops_promptly_while_reconnecting() {
        let world = world_with(&[(SOURCE, RATE)]);
        let engine = start_engine(&world, config(Some(SOURCE), &[JBL]));
        wait_until(&engine, |s| is_reconnecting(&s.speakers[0].state));
        let started = Instant::now();
        engine.stop();
        assert!(started.elapsed() < Duration::from_millis(500));
        let world = world.lock().unwrap();
        assert!(world.open.is_empty());
        assert_eq!(world.attempts_for(JBL), 1);
    }

    #[test]
    fn delay_and_volume_apply_at_once_and_are_clamped() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let engine = start_engine(&world, config(Some(SOURCE), &[JBL]));
        engine.set_delay_ms(0, 5_000);
        engine.set_volume(0, 1.7);
        let speaker = &engine.status().speakers[0];
        assert_eq!((speaker.delay_ms, speaker.volume), (2_000, 1.0));
        engine.set_volume(0, 0.25);
        assert_eq!(engine.status().speakers[0].volume, 0.25);
    }

    #[test]
    fn unknown_speaker_number_is_logged() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let engine = start_engine(&world, config(Some(SOURCE), &[JBL]));
        engine.set_delay_ms(7, 100);
        let status = engine.status();
        assert!(status.log.iter().any(|l| l.text.contains("no speaker 8")));
    }

    #[test]
    fn log_lines_are_numbered_in_order() {
        let world = world_with(&[(SOURCE, RATE), (JBL, RATE)]);
        let engine = start_engine(&world, config(Some(SOURCE), &[JBL]));
        let status = wait_until(&engine, |s| s.speakers[0].state == DeviceState::Playing);
        let seqs: Vec<u64> = status.log.iter().map(|l| l.seq).collect();
        assert!(!seqs.is_empty());
        assert!(seqs.windows(2).all(|pair| pair[1] == pair[0] + 1));
    }
}
