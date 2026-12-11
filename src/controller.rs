//! What the window shows and does, without any egui: the settings and their file, the
//! latest device list and the rules that turn both into a source picker, speaker rows and
//! a warning. The rules are plain functions over `Settings` and `DeviceList`.
//!
//! The device list is read on a helper thread, so a slow device query never freezes the
//! window. The function that reads it is passed in, so tests never touch real devices.
//!
//! The engine is started through a function that is passed in too, for the same reason.
//! Stopping an engine can block while a device is being opened, so it is dropped on a
//! helper thread; a new engine starts only once the old one is gone.
//!
//! "Sync with microphone" runs the engine's calibration. While it runs the engine sets
//! every delay itself, so the controller ignores changes to the setup until it ends.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::audio::DeviceList;
use crate::engine::{
    CalibrationResult, CalibrationState, DeviceState, Engine, EngineConfig, SpeakerConfig, Status,
};
use crate::level::clamp_volume;
use crate::profiles::{self, Settings};
use crate::speaker::MAX_DELAY_MS;

/// How often the device list is read again on its own.
const REFRESH_INTERVAL: Duration = Duration::from_secs(3);
/// How often to look for the answer while a device query runs.
const QUERY_POLL_INTERVAL: Duration = Duration::from_millis(100);
/// How often the running engine's status is read.
const STATUS_INTERVAL: Duration = Duration::from_millis(100);
/// Lines kept in the log; older ones are dropped.
const MAX_LOG_LINES: usize = 200;
/// A level meter is empty at this peak level and below, and full at full scale.
const LEVEL_FLOOR_DB: f32 = -60.0;

/// Why Start is not possible.
const WAITING_FOR_DEVICES: &str = "Waiting for the list of audio devices.";
const NOTHING_TICKED: &str = "Tick a speaker to start.";
const NO_SOURCE: &str = "No source: Windows has no default output.";

/// The test sound level slider, in dB relative to the built-in level. Starts at the top.
pub const MIN_SYNC_LEVEL_DB: i32 = -40;
pub const MAX_SYNC_LEVEL_DB: i32 = 0;

/// Why a sync is not possible.
/// A recording source that stays below the level meter's floor this long gets a hint.
const SILENT_HINT_AFTER: Duration = Duration::from_secs(3);
const SILENT_SOURCE: &str = "The source is silent. If something is playing, check that this      output is not muted or at 0% in Windows.";
const NO_MICROPHONES: &str = "No microphone found. Connect one and press Refresh.";
const NO_MICROPHONE: &str = "Choose a microphone to sync.";
const NOT_PLAYING: &str = "Start playing to sync.";
const SYNC_RUNNING: &str = "A sync is running.";
/// First line of a finished sync's outcome.
const SYNC_RESULT: &str = "Sync result:";

/// Reads the devices now connected. `audio::list_devices` in the app.
pub type ListDevices = fn() -> Result<DeviceList, String>;

/// What the controller needs from a running engine. Dropping it stops it, which can block,
/// so it must be able to move to a helper thread.
pub trait RunningEngine: Send {
    fn status(&self) -> Status;
    /// `speaker` is the index in the engine's config.
    fn set_delay_ms(&self, speaker: usize, delay_ms: u32);
    /// Slider position 0.0..=1.0.
    fn set_volume(&self, speaker: usize, volume: f32);
    /// `microphone` is an exact device name; `level` scales the test sound (1.0 = built in).
    fn start_calibration(&self, microphone: String, level: f32);
    fn cancel_calibration(&self);
}

impl RunningEngine for Engine {
    fn status(&self) -> Status {
        Engine::status(self)
    }

    fn set_delay_ms(&self, speaker: usize, delay_ms: u32) {
        Engine::set_delay_ms(self, speaker, delay_ms);
    }

    fn set_volume(&self, speaker: usize, volume: f32) {
        Engine::set_volume(self, speaker, volume);
    }

    fn start_calibration(&self, microphone: String, level: f32) {
        Engine::start_calibration(self, microphone, level);
    }

    fn cancel_calibration(&self) {
        Engine::cancel_calibration(self);
    }
}

/// Starts an engine. `Engine::start` in the app; a closure, so a test's fake can record
/// what it was started with.
pub type StartEngine = Box<dyn Fn(EngineConfig) -> Box<dyn RunningEngine>>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Playback {
    Stopped,
    Playing,
    /// The old engine is stopping and a new one with the latest setup follows.
    Restarting,
    /// The engine is stopping and nothing follows.
    Stopping,
}

struct Running {
    engine: Box<dyn RunningEngine>,
    config: EngineConfig,
    /// `None` until the first status has been read.
    status: Option<Status>,
    /// `seq` of the last engine log line put in the log.
    log_seen: u64,
    /// The last calibration run whose end has been acted on. Each engine counts from 0.
    sync_handled: u64,
    /// After a sync request: the run number the status showed then, until the status shows
    /// a newer run. The engine takes a moment to start it; meanwhile it counts as running.
    sync_requested: Option<u64>,
    /// Since when the recording source has been below the level meter's floor.
    silent_since: Option<Instant>,
    /// True once that has lasted `SILENT_HINT_AFTER`.
    silent: bool,
}

/// One entry of the source picker.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceChoice {
    /// The value for `Settings::source`; `None` is the Windows default output.
    pub source: Option<String>,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SourcePicker {
    pub choices: Vec<SourceChoice>,
    /// Index into `choices` of the current setting.
    pub selected: usize,
}

/// One entry of the microphone picker.
#[derive(Clone, Debug, PartialEq)]
pub struct MicrophoneChoice {
    /// Exact device name, the value for `Settings::microphone`.
    pub name: String,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MicrophonePicker {
    pub choices: Vec<MicrophoneChoice>,
    /// Index into `choices` of the saved microphone; `None` before one is chosen.
    pub selected: Option<usize>,
}

/// One speaker tick box, with its saved delay and volume.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerRow {
    /// Exact device name.
    pub name: String,
    pub enabled: bool,
    pub connected: bool,
    pub delay_ms: u32,
    /// 0 to 100.
    pub volume_percent: u32,
    /// State in words while the row plays in the running engine, `None` otherwise.
    pub status: Option<String>,
    /// Level meter fill (0.0..=1.0) while the row plays in the running engine.
    pub level: Option<f32>,
}

pub struct Controller {
    /// Where changes are saved; `None` when they cannot be (the reason is in `messages`).
    settings_path: Option<PathBuf>,
    settings: Settings,
    /// `None` until the first list arrives.
    devices: Option<DeviceList>,
    /// The log for the user, oldest first: the controller's messages and the engine's
    /// log lines.
    messages: Vec<String>,
    list_devices: ListDevices,
    /// The answer of the device query that is running, if one is.
    query: Option<Receiver<Result<DeviceList, String>>>,
    last_query_start: Option<Instant>,
    start_engine: StartEngine,
    /// True from Start until Stop (or until a restart is not possible).
    wanted_playing: bool,
    engine: Option<Running>,
    /// The helper thread that drops the previous engine, while it runs.
    stopping: Option<JoinHandle<()>>,
    last_status_read: Option<Instant>,
    /// Test sound level for the next sync, in dB relative to the built-in level. Not saved.
    sync_level_db: i32,
    /// The last finished sync in words. Kept until the next sync starts.
    sync_outcome: Vec<String>,
}

impl Controller {
    /// Loads the settings once. If the path is unknown or the file cannot be read, the
    /// window still works with default settings, says why, and saves nothing: an
    /// unreadable file is never overwritten.
    pub fn new(
        settings_path: Result<PathBuf, String>,
        list_devices: ListDevices,
        start_engine: StartEngine,
    ) -> Controller {
        let mut controller = Controller {
            settings_path: None,
            settings: Settings::default(),
            devices: None,
            messages: Vec::new(),
            list_devices,
            query: None,
            last_query_start: None,
            start_engine,
            wanted_playing: false,
            engine: None,
            stopping: None,
            last_status_read: None,
            sync_level_db: MAX_SYNC_LEVEL_DB,
            sync_outcome: Vec::new(),
        };
        let path = match settings_path {
            Ok(path) => path,
            Err(e) => {
                controller.add_message(format!("Settings will not be saved: {e}"));
                return controller;
            }
        };
        match profiles::load(&path) {
            Ok((settings, warnings)) => {
                for warning in warnings {
                    controller.add_message(format!("{}: {warning}", path.display()));
                }
                controller.settings = settings;
                controller.settings_path = Some(path);
            }
            Err(e) => controller.add_message(format!(
                "Could not read the settings ({e}). Using defaults; changes will not be saved."
            )),
        }
        controller
    }

    /// Called often by the window. Starts a device query when one is due and takes in a
    /// finished one, finishes a stop, starts a wanted engine and reads the running
    /// engine's status. Returns how soon it wants to be called again.
    pub fn tick(&mut self, now: Instant) -> Duration {
        self.take_query_result();
        self.take_finished_stop();
        self.start_if_wanted();
        self.read_status(now);
        if self.auto_refresh_due(now) {
            self.start_query(now);
        }
        if self.engine_busy() {
            return STATUS_INTERVAL;
        }
        if self.query.is_some() {
            return QUERY_POLL_INTERVAL;
        }
        let last = self.last_query_start.unwrap_or(now);
        REFRESH_INTERVAL.saturating_sub(now.duration_since(last))
    }

    /// Starts copying the source to the ticked speakers; while the previous engine is still
    /// stopping, once it is gone. A refused start says why in the log.
    pub fn start(&mut self) {
        self.wanted_playing = true;
        self.start_if_wanted();
    }

    /// Stops the engine, and cancels a restart that has not happened yet.
    pub fn stop(&mut self) {
        self.wanted_playing = false;
        self.begin_stop();
    }

    pub fn playback(&self) -> Playback {
        match (&self.engine, &self.stopping) {
            (Some(_), _) => Playback::Playing,
            (None, Some(_)) if self.wanted_playing => Playback::Restarting,
            (None, Some(_)) => Playback::Stopping,
            (None, None) => Playback::Stopped,
        }
    }

    /// Why Start is not possible now, or `None` when it is.
    pub fn start_problem(&self) -> Option<&'static str> {
        self.next_config().err()
    }

    /// The running engine's source and its state in words, once it is known.
    pub fn source_status(&self) -> Option<String> {
        let status = self.engine.as_ref()?.status.as_ref()?;
        let source = &status.source;
        let state = with_dropouts(crate::source_state_text(&source.state), source.xruns);
        Some(format!("{}, {state}", source.name))
    }

    /// The source's level meter fill while an engine runs, once its status is known.
    pub fn source_level(&self) -> Option<f32> {
        let status = self.engine.as_ref()?.status.as_ref()?;
        Some(level_fraction(status.source.peak))
    }

    /// A hint while the source records but has carried no sound for a while. Not during a
    /// sync, which asks for silence.
    pub fn silent_source_hint(&self) -> Option<&'static str> {
        let silent = self.engine.as_ref()?.silent;
        (silent && !self.syncing()).then_some(SILENT_SOURCE)
    }

    /// Reads the device list again now, unless a query is already running.
    pub fn refresh(&mut self) {
        if self.query.is_none() {
            self.start_query(Instant::now());
        }
    }

    /// Takes in the result of a device query. A failure keeps the previous list.
    pub fn devices_arrived(&mut self, result: Result<DeviceList, String>) {
        match result {
            Ok(devices) => self.devices = Some(devices),
            Err(e) => self.add_message(format!("Could not read the audio devices: {e}")),
        }
    }

    pub fn source_picker(&self) -> SourcePicker {
        source_picker(&self.settings, self.devices.as_ref())
    }

    /// The speaker rows, or `None` while no device list has arrived yet. Rows that play in
    /// the running engine carry its state.
    pub fn speaker_rows(&self) -> Option<Vec<SpeakerRow>> {
        let devices = self.devices.as_ref()?;
        let source = self.source(devices);
        let mut rows = speaker_rows(&self.settings, devices, source.as_deref());
        if let Some(status) = self.engine.as_ref().and_then(|r| r.status.as_ref()) {
            for row in &mut rows {
                row.status = speaker_status(status, &row.name);
                row.level = speaker_level(status, &row.name);
            }
        }
        Some(rows)
    }

    pub fn source_warning(&self) -> Option<&'static str> {
        let devices = self.devices.as_ref()?;
        source_warning(self.source(devices).as_deref(), devices)
    }

    /// Says which connected output is missing from the speaker rows because it is the
    /// source, and how to get it back.
    pub fn source_not_listed_note(&self) -> Option<String> {
        let devices = self.devices.as_ref()?;
        source_not_listed_note(&self.settings, devices)
    }

    pub fn messages(&self) -> &[String] {
        &self.messages
    }

    /// `None` means the Windows default output. Saved at once. Ignored during a sync.
    pub fn choose_source(&mut self, source: Option<String>) {
        if self.syncing() {
            return;
        }
        self.settings.source = source;
        self.save();
        self.restart_if_changed();
    }

    /// Ticks or unticks a speaker. Saved at once. Ignored during a sync.
    pub fn set_speaker_enabled(&mut self, name: &str, enabled: bool) {
        if self.syncing() {
            return;
        }
        self.speaker_settings(name).enabled = enabled;
        self.save();
        self.restart_if_changed();
    }

    /// Sets a speaker's delay, clamped to 0..=`MAX_DELAY_MS`. Takes effect at once when the
    /// speaker plays in the running engine. Not saved: call `save` when the edit is done.
    /// Ignored during a sync, which sets the delays itself.
    pub fn set_delay_ms(&mut self, name: &str, delay_ms: u32) {
        if self.syncing() {
            return;
        }
        let delay_ms = delay_ms.min(MAX_DELAY_MS);
        self.speaker_settings(name).delay_ms = delay_ms;
        if let Some((engine, index)) = self.engine_speaker(name) {
            engine.set_delay_ms(index, delay_ms);
        }
    }

    /// Sets a speaker's volume, clamped to 0..=100 %. Like `set_delay_ms`.
    pub fn set_volume_percent(&mut self, name: &str, percent: u32) {
        if self.syncing() {
            return;
        }
        let volume =
            percent.min(crate::MAX_VOLUME_PERCENT) as f32 / crate::MAX_VOLUME_PERCENT as f32;
        self.speaker_settings(name).volume = volume;
        if let Some((engine, index)) = self.engine_speaker(name) {
            engine.set_volume(index, volume);
        }
    }

    /// Writes the settings file. A failure is reported in the log.
    pub fn save(&mut self) {
        let Some(path) = &self.settings_path else {
            return;
        };
        if let Err(e) = profiles::save(path, &self.settings) {
            self.add_message(format!("Could not save the settings: {e}"));
        }
    }

    pub fn microphone_picker(&self) -> MicrophonePicker {
        microphone_picker(&self.settings, self.devices.as_ref())
    }

    /// Saved at once. Opens nothing: the engine opens the microphone when a sync starts.
    /// Ignored during a sync.
    pub fn choose_microphone(&mut self, name: String) {
        if self.syncing() {
            return;
        }
        self.settings.microphone = Some(name);
        self.save();
    }

    pub fn sync_level_db(&self) -> i32 {
        self.sync_level_db
    }

    /// Clamped to `MIN_SYNC_LEVEL_DB..=MAX_SYNC_LEVEL_DB`.
    pub fn set_sync_level_db(&mut self, level_db: i32) {
        self.sync_level_db = level_db.clamp(MIN_SYNC_LEVEL_DB, MAX_SYNC_LEVEL_DB);
    }

    /// Why a sync is not possible now, or `None` when it is.
    pub fn sync_problem(&self) -> Option<&'static str> {
        if self.settings.microphone.is_none() {
            let none_found = self.devices.as_ref().is_some_and(|d| d.inputs.is_empty());
            return Some(if none_found {
                NO_MICROPHONES
            } else {
                NO_MICROPHONE
            });
        }
        if self.engine.is_none() {
            return Some(NOT_PLAYING);
        }
        if self.syncing() {
            return Some(SYNC_RUNNING);
        }
        None
    }

    /// Every playing speaker plays a test sound in turn into the chosen microphone, and the
    /// engine sets the delays that line them up. A refused start says why in the log.
    pub fn start_sync(&mut self) {
        if let Some(problem) = self.sync_problem() {
            self.add_message(format!("Cannot sync. {problem}"));
            return;
        }
        let (Some(running), Some(microphone)) = (&mut self.engine, &self.settings.microphone)
        else {
            return;
        };
        let level = crate::db_to_gain(self.sync_level_db as f32);
        running.engine.start_calibration(microphone.clone(), level);
        let run = running.status.as_ref().map_or(0, |s| s.calibration.run);
        running.sync_requested = Some(run);
        self.sync_outcome.clear();
    }

    /// The engine restores the delays it had before the sync.
    pub fn cancel_sync(&mut self) {
        if let Some(running) = &self.engine {
            running.engine.cancel_calibration();
        }
    }

    /// True from a sync request until the engine reports its end.
    pub fn syncing(&self) -> bool {
        self.sync_progress().is_some()
    }

    /// How far a running sync is, 0.0 to 1.0; `None` when none runs.
    pub fn sync_progress(&self) -> Option<f32> {
        let running = self.engine.as_ref()?;
        let state = running.status.as_ref().map(|s| &s.calibration.state);
        match state {
            Some(CalibrationState::Running { progress }) => Some(*progress),
            _ if running.sync_requested.is_some() => Some(0.0),
            _ => None,
        }
    }

    /// What the last finished sync found, in lines; empty before the first one ends and
    /// while one runs.
    pub fn sync_outcome(&self) -> &[String] {
        &self.sync_outcome
    }

    fn speaker_settings(&mut self, name: &str) -> &mut profiles::SpeakerSettings {
        self.settings.speakers.entry(name.to_string()).or_default()
    }

    /// The running engine and the speaker's index in it, if the speaker plays there. The
    /// index comes from the engine's own config: the rows may have changed since it started.
    fn engine_speaker(&self, name: &str) -> Option<(&dyn RunningEngine, usize)> {
        let running = self.engine.as_ref()?;
        let index = running
            .config
            .speakers
            .iter()
            .position(|s| s.name == name)?;
        Some((running.engine.as_ref(), index))
    }

    /// While an engine runs, its source counts: it keeps it for its whole run, even when
    /// the Windows default output changes.
    fn source(&self, devices: &DeviceList) -> Option<String> {
        match &self.engine {
            Some(running) => running.config.source.clone(),
            None => effective_source(&self.settings, devices),
        }
    }

    /// The engine for the current settings and devices.
    fn next_config(&self) -> Result<EngineConfig, &'static str> {
        let devices = self.devices.as_ref().ok_or(WAITING_FOR_DEVICES)?;
        engine_config(&self.settings, devices)
    }

    fn engine_busy(&self) -> bool {
        self.engine.is_some() || self.stopping.is_some()
    }

    /// The device list is not read on its own while an engine runs or stops, so nothing
    /// touches the devices needlessly while audio plays.
    fn auto_refresh_due(&self, now: Instant) -> bool {
        self.query.is_none() && !self.engine_busy() && refresh_due(self.last_query_start, now)
    }

    /// Starts an engine when one is wanted and none is running or stopping. When the
    /// setup no longer allows it (for example nothing is ticked any more), playing ends.
    fn start_if_wanted(&mut self) {
        if !self.wanted_playing || self.engine_busy() {
            return;
        }
        match self.next_config() {
            Ok(config) => {
                let engine = (self.start_engine)(config.clone());
                self.engine = Some(Running {
                    engine,
                    config,
                    status: None,
                    log_seen: 0,
                    sync_handled: 0,
                    sync_requested: None,
                    silent_since: None,
                    silent: false,
                });
                self.last_status_read = None;
            }
            Err(reason) => {
                self.wanted_playing = false;
                self.add_message(format!("Stopped. {reason}"));
            }
        }
    }

    /// The engine's source and speakers are fixed per run, so a change restarts it. The
    /// restart itself happens in `tick` once the old engine has stopped, with the setup
    /// of that moment.
    fn restart_if_changed(&mut self) {
        let Some(running) = &self.engine else {
            return;
        };
        if self
            .next_config()
            .is_ok_and(|config| same_setup(&config, &running.config))
        {
            return;
        }
        self.begin_stop();
    }

    fn begin_stop(&mut self) {
        let Some(running) = self.engine.take() else {
            return;
        };
        let engine = running.engine;
        self.stopping = Some(std::thread::spawn(move || drop(engine)));
    }

    fn take_finished_stop(&mut self) {
        if !self.stopping.as_ref().is_some_and(JoinHandle::is_finished) {
            return;
        }
        let Some(stopping) = self.stopping.take() else {
            return;
        };
        if stopping.join().is_err() {
            self.add_message("Stopping the audio failed unexpectedly.".into());
        }
    }

    /// At most one `status()` call per `STATUS_INTERVAL`: each call resets the engine's
    /// level meters, so nothing else may call it.
    fn read_status(&mut self, now: Instant) {
        let due = self
            .last_status_read
            .is_none_or(|last| now.duration_since(last) >= STATUS_INTERVAL);
        if !due {
            return;
        }
        let Some(running) = &mut self.engine else {
            return;
        };
        self.last_status_read = Some(now);
        let status = running.engine.status();
        let lines = new_log_lines(&status, &mut running.log_seen);
        let quiet = status.source.state == DeviceState::Playing
            && level_fraction(status.source.peak) == 0.0;
        running.silent_since = match quiet {
            true => running.silent_since.or(Some(now)),
            false => None,
        };
        running.silent = running
            .silent_since
            .is_some_and(|since| now.duration_since(since) >= SILENT_HINT_AFTER);
        running.status = Some(status);
        for line in lines {
            self.push_log(line);
        }
        self.take_sync_end();
    }

    /// Acts once on the end of each sync run, keyed by its run number: a run can also end
    /// in the same step it starts (for example when the microphone is missing). Applied
    /// delays are already in use by the engine; they are copied into the settings and
    /// saved. Otherwise the engine kept or restored the old delays and nothing changes.
    fn take_sync_end(&mut self) {
        let Some(running) = &mut self.engine else {
            return;
        };
        let Some(status) = &running.status else {
            return;
        };
        let run = status.calibration.run;
        if running
            .sync_requested
            .is_some_and(|requested| run > requested)
        {
            running.sync_requested = None;
        }
        if run <= running.sync_handled {
            return;
        }
        let new_delays = match &status.calibration.state {
            CalibrationState::Done(result) => {
                self.sync_outcome = vec![SYNC_RESULT.to_string()];
                self.sync_outcome
                    .extend(crate::calibration_text(status, result));
                result
                    .applied
                    .then(|| applied_delays(&running.config, result))
            }
            CalibrationState::Failed { reason } => {
                self.sync_outcome = vec![sync_failed_text(reason)];
                None
            }
            CalibrationState::Idle | CalibrationState::Running { .. } => return,
        };
        running.sync_handled = run;
        let Some(new_delays) = new_delays else {
            return;
        };
        for (name, delay_ms) in new_delays {
            self.speaker_settings(&name).delay_ms = delay_ms;
        }
        self.save();
    }

    /// The same message twice in a row is shown once, so an error that repeats on every
    /// refresh does not fill the window.
    fn add_message(&mut self, message: String) {
        if self.messages.last() != Some(&message) {
            self.push_log(message);
        }
    }

    fn push_log(&mut self, line: String) {
        if self.messages.len() == MAX_LOG_LINES {
            self.messages.remove(0);
        }
        self.messages.push(line);
    }

    fn start_query(&mut self, now: Instant) {
        let (sender, receiver) = mpsc::channel();
        let list_devices = self.list_devices;
        std::thread::spawn(move || {
            // A send error only means the window has closed; nobody wants the list then.
            let _ = sender.send(list_devices());
        });
        self.query = Some(receiver);
        self.last_query_start = Some(now);
    }

    fn take_query_result(&mut self) {
        let Some(query) = &self.query else {
            return;
        };
        match query.try_recv() {
            Ok(result) => {
                self.query = None;
                self.devices_arrived(result);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.query = None;
                self.add_message("The device query stopped unexpectedly.".into());
            }
        }
    }
}

/// Due at the start and then every `REFRESH_INTERVAL`.
fn refresh_due(last_start: Option<Instant>, now: Instant) -> bool {
    last_start.is_none_or(|last| now.duration_since(last) >= REFRESH_INTERVAL)
}

/// The chosen source, or the Windows default output when none is chosen.
fn effective_source(settings: &Settings, devices: &DeviceList) -> Option<String> {
    settings
        .source
        .clone()
        .or_else(|| devices.default_output.clone())
}

/// The Windows default output first, then every current output. A saved source that is
/// not connected stays in the list, marked, so it can stay selected. Before the first
/// device list there is nothing to mark.
fn source_picker(settings: &Settings, devices: Option<&DeviceList>) -> SourcePicker {
    let default_label = match devices.and_then(|d| d.default_output.as_ref()) {
        Some(name) => format!("Windows default output ({name})"),
        None => "Windows default output".to_string(),
    };
    let mut choices = vec![SourceChoice {
        source: None,
        label: default_label,
    }];
    let outputs = devices.map_or(&[][..], |d| &d.outputs[..]);
    choices.extend(outputs.iter().map(|name| SourceChoice {
        source: Some(name.clone()),
        label: name.clone(),
    }));
    if let Some(saved) = &settings.source
        && !outputs.contains(saved)
    {
        let label = match devices {
            Some(_) => not_connected_label(saved),
            None => saved.clone(),
        };
        choices.push(SourceChoice {
            source: Some(saved.clone()),
            label,
        });
    }
    let selected = choices
        .iter()
        .position(|choice| choice.source == settings.source)
        .unwrap_or(0);
    SourcePicker { choices, selected }
}

/// The current outputs except the source, in device-list order, then the ticked saved
/// speakers that are not connected, by name. The source is never a row. Rows carry their
/// saved values but no state.
fn speaker_rows(
    settings: &Settings,
    devices: &DeviceList,
    source: Option<&str>,
) -> Vec<SpeakerRow> {
    let is_source = |name: &String| Some(name.as_str()) == source;
    let connected = devices
        .outputs
        .iter()
        .filter(|name| !is_source(name))
        .map(|name| SpeakerRow {
            connected: true,
            ..saved_row(settings, name)
        });
    let missing = settings
        .speakers
        .iter()
        .filter(|(name, saved)| {
            saved.enabled && !devices.outputs.contains(name) && !is_source(name)
        })
        .map(|(name, _)| SpeakerRow {
            connected: false,
            ..saved_row(settings, name)
        });
    connected.chain(missing).collect()
}

/// A row with the speaker's saved values, kept in range whatever the file held. Not
/// connected until the caller says otherwise.
fn saved_row(settings: &Settings, name: &str) -> SpeakerRow {
    let saved = settings.speaker(name);
    SpeakerRow {
        name: name.to_string(),
        enabled: saved.enabled,
        connected: false,
        delay_ms: saved.delay_ms.min(MAX_DELAY_MS),
        volume_percent: crate::percent(clamp_volume(saved.volume)),
        status: None,
        level: None,
    }
}

/// Windows plays to its default output, so a source that is not the default output only
/// carries sound when something plays on it.
fn source_warning(source: Option<&str>, devices: &DeviceList) -> Option<&'static str> {
    let source = source?;
    if devices.default_output.as_deref() == Some(source) {
        return None;
    }
    Some(
        "The source is not the Windows default output: amplify copies silence unless \
         something plays on the source.",
    )
}

/// The source is never a speaker row. When it is a connected output, the user may be
/// looking for it there, so this says where it went and how to make it a speaker.
fn source_not_listed_note(settings: &Settings, devices: &DeviceList) -> Option<String> {
    let source = effective_source(settings, devices)?;
    if !devices.outputs.contains(&source) {
        return None;
    }
    let remedy = match settings.source {
        Some(_) => "choose another source",
        None => "set the Windows output to another device, for example the monitor",
    };
    Some(format!(
        "\"{source}\" is the source, so it is not listed here. To use it as a speaker, {remedy}."
    ))
}

pub fn not_connected_label(name: &str) -> String {
    format!("{name} (not connected)")
}

/// Every ticked row is a speaker, connected or not (the engine keeps looking for a missing
/// one), in row order, with its saved delay and volume. The source is always passed as an
/// exact name: the rows were computed against it, so it can never be a speaker too.
fn engine_config(settings: &Settings, devices: &DeviceList) -> Result<EngineConfig, &'static str> {
    let source = effective_source(settings, devices);
    let speakers: Vec<SpeakerConfig> = speaker_rows(settings, devices, source.as_deref())
        .into_iter()
        .filter(|row| row.enabled)
        .map(|row| {
            let saved = settings.speaker(&row.name);
            SpeakerConfig {
                name: row.name,
                delay_ms: saved.delay_ms,
                volume: saved.volume,
            }
        })
        .collect();
    if speakers.is_empty() {
        return Err(NOTHING_TICKED);
    }
    let source = source.ok_or(NO_SOURCE)?;
    Ok(EngineConfig {
        source: Some(source),
        speakers,
        keep_alive: true,
    })
}

/// The current inputs. A saved microphone that is not among them stays in the list, so it
/// can stay selected: under its plain name when it is an output (the engine records an
/// output in loopback), otherwise marked as not connected. Before the first device list
/// there is nothing to mark.
fn microphone_picker(settings: &Settings, devices: Option<&DeviceList>) -> MicrophonePicker {
    let inputs = devices.map_or(&[][..], |d| &d.inputs[..]);
    let mut choices: Vec<MicrophoneChoice> = inputs
        .iter()
        .map(|name| MicrophoneChoice {
            name: name.clone(),
            label: name.clone(),
        })
        .collect();
    if let Some(saved) = &settings.microphone
        && !inputs.contains(saved)
    {
        let known = devices.is_none_or(|d| d.outputs.contains(saved));
        let label = if known {
            saved.clone()
        } else {
            not_connected_label(saved)
        };
        choices.push(MicrophoneChoice {
            name: saved.clone(),
            label,
        });
    }
    let selected = settings
        .microphone
        .as_ref()
        .and_then(|saved| choices.iter().position(|choice| &choice.name == saved));
    MicrophonePicker { choices, selected }
}

/// Each speaker's new delay, by name. The result lists the speakers in the engine's
/// configuration order.
fn applied_delays(config: &EngineConfig, result: &CalibrationResult) -> Vec<(String, u32)> {
    config
        .speakers
        .iter()
        .zip(&result.speakers)
        .map(|(speaker, measured)| (speaker.name.clone(), measured.new_delay_ms))
        .collect()
}

/// For every way a sync ends without a result, Cancel included.
fn sync_failed_text(reason: &str) -> String {
    format!("Sync did not finish: {reason}. The delays were kept.")
}

/// Same source and same speakers in the same order: no restart needed.
fn same_setup(a: &EngineConfig, b: &EngineConfig) -> bool {
    let names = |config: &EngineConfig| -> Vec<String> {
        config.speakers.iter().map(|s| s.name.clone()).collect()
    };
    a.source == b.source && names(a) == names(b)
}

/// The engine log lines not shown yet, marked as the CLI marks them.
fn new_log_lines(status: &Status, log_seen: &mut u64) -> Vec<String> {
    let already_shown = *log_seen;
    let mut lines = Vec::new();
    for line in status.log.iter().filter(|l| l.seq > already_shown) {
        lines.push(crate::log_text(line));
        *log_seen = line.seq;
    }
    lines
}

/// The state of the speaker `name` in the running engine, if it plays there.
fn speaker_status(status: &Status, name: &str) -> Option<String> {
    let speaker = status.speakers.iter().find(|s| s.name == name)?;
    Some(with_dropouts(
        crate::state_text(&speaker.state),
        speaker.xruns,
    ))
}

/// The level meter fill of the speaker `name` in the running engine, if it plays there.
fn speaker_level(status: &Status, name: &str) -> Option<f32> {
    let speaker = status.speakers.iter().find(|s| s.name == name)?;
    Some(level_fraction(speaker.peak))
}

/// A peak (1.0 = full scale) as a level meter fill on a decibel scale: 0.0 at
/// `LEVEL_FLOOR_DB` and below, 1.0 at full scale and above.
fn level_fraction(peak: f32) -> f32 {
    if peak.is_nan() || peak <= 0.0 {
        return 0.0;
    }
    let db = 20.0 * peak.log10();
    ((db - LEVEL_FLOOR_DB) / -LEVEL_FLOOR_DB).clamp(0.0, 1.0)
}

/// The dropout count is only worth showing once there are any.
fn with_dropouts(state: String, xruns: u64) -> String {
    match xruns {
        0 => state,
        1 => format!("{state}, 1 dropout"),
        n => format!("{state}, {n} dropouts"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        CalibrationStatus, DeviceState, Heard, LogLevel, LogLine, SourceStatus, SpeakerCalibration,
        SpeakerStatus,
    };
    use crate::profiles::SpeakerSettings;
    use std::fs;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    const SPEAKERS: &str = "Speakers (Realtek(R) Audio)";
    const JBL: &str = "Headphones (JBL Flip 6)";
    const SONY: &str = "Headphones (Sony SRS-XB13)";
    const MIC: &str = "Microphone (Realtek(R) Audio)";

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn devices() -> DeviceList {
        DeviceList {
            outputs: names(&[SPEAKERS, JBL, SONY]),
            inputs: names(&[MIC]),
            default_output: Some(SPEAKERS.into()),
        }
    }

    fn settings_with_source(source: Option<&str>) -> Settings {
        Settings {
            source: source.map(str::to_string),
            ..Settings::default()
        }
    }

    fn enabled_speaker() -> SpeakerSettings {
        SpeakerSettings {
            enabled: true,
            ..SpeakerSettings::default()
        }
    }

    fn row_names(rows: &[SpeakerRow]) -> Vec<&str> {
        rows.iter().map(|row| row.name.as_str()).collect()
    }

    fn no_devices() -> Result<DeviceList, String> {
        panic!("tests never query devices")
    }

    fn no_engine() -> StartEngine {
        Box::new(|_: EngineConfig| -> Box<dyn RunningEngine> {
            panic!("this test never starts an engine")
        })
    }

    /// For tests that tick: the automatic refresh then reads the same list again.
    fn same_devices() -> Result<DeviceList, String> {
        Ok(devices())
    }

    fn rows_for(settings: &Settings, devices: &DeviceList) -> Vec<SpeakerRow> {
        speaker_rows(
            settings,
            devices,
            effective_source(settings, devices).as_deref(),
        )
    }

    fn warning_for(settings: &Settings, devices: &DeviceList) -> Option<&'static str> {
        source_warning(effective_source(settings, devices).as_deref(), devices)
    }

    /// What the fake engines share with the test.
    #[derive(Default)]
    struct Fake {
        /// Every config an engine was started with, in order.
        started: Mutex<Vec<EngineConfig>>,
        /// What `status()` returns; a status without speakers when `None`.
        status: Mutex<Option<Status>>,
        /// A test holds it to keep a stop from finishing, like a device open that cannot
        /// be interrupted.
        stop_gate: Mutex<()>,
        stopped: AtomicUsize,
        /// Every delay and volume set on a running engine, in order.
        sets: Mutex<Vec<Set>>,
        /// Every calibration call, in order.
        calibrations: Mutex<Vec<Calibration>>,
    }

    /// A calibration call: microphone and level, or a cancel.
    #[derive(Clone, Debug, PartialEq)]
    enum Calibration {
        Start(String, f32),
        Cancel,
    }

    /// One call that sets a value on a running engine: speaker index and value.
    #[derive(Clone, Debug, PartialEq)]
    enum Set {
        Delay(usize, u32),
        Volume(usize, f32),
    }

    impl Fake {
        fn start_engine(self: &Arc<Self>) -> StartEngine {
            let fake = self.clone();
            Box::new(move |config: EngineConfig| -> Box<dyn RunningEngine> {
                fake.started.lock().unwrap().push(config);
                Box::new(FakeEngine { fake: fake.clone() })
            })
        }

        /// The speaker names of every start, in order.
        fn starts(&self) -> Vec<Vec<String>> {
            let started = self.started.lock().unwrap();
            started.iter().map(speaker_names).collect()
        }
    }

    struct FakeEngine {
        fake: Arc<Fake>,
    }

    impl RunningEngine for FakeEngine {
        fn status(&self) -> Status {
            let prepared = self.fake.status.lock().unwrap().clone();
            prepared.unwrap_or_else(|| status_of(&[], DeviceState::Connecting))
        }

        fn set_delay_ms(&self, speaker: usize, delay_ms: u32) {
            self.fake
                .sets
                .lock()
                .unwrap()
                .push(Set::Delay(speaker, delay_ms));
        }

        fn set_volume(&self, speaker: usize, volume: f32) {
            self.fake
                .sets
                .lock()
                .unwrap()
                .push(Set::Volume(speaker, volume));
        }

        fn start_calibration(&self, microphone: String, level: f32) {
            self.fake
                .calibrations
                .lock()
                .unwrap()
                .push(Calibration::Start(microphone, level));
        }

        fn cancel_calibration(&self) {
            self.fake
                .calibrations
                .lock()
                .unwrap()
                .push(Calibration::Cancel);
        }
    }

    impl Drop for FakeEngine {
        fn drop(&mut self) {
            // A poisoned gate only means a test failed; the stop still counts.
            let _gate = self.fake.stop_gate.lock();
            self.fake.stopped.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn speaker_names(config: &EngineConfig) -> Vec<String> {
        config.speakers.iter().map(|s| s.name.clone()).collect()
    }

    fn status_of(speakers: &[&str], state: DeviceState) -> Status {
        Status {
            source: SourceStatus {
                name: SPEAKERS.into(),
                state: state.clone(),
                sample_rate: None,
                peak: 0.0,
                xruns: 0,
            },
            speakers: speakers
                .iter()
                .map(|name| SpeakerStatus {
                    name: name.to_string(),
                    state: state.clone(),
                    sample_rate: None,
                    delay_ms: 0,
                    volume: 1.0,
                    peak: 0.0,
                    buffered_ms: 0.0,
                    xruns: 0,
                })
                .collect(),
            log: Vec::new(),
            calibration: CalibrationStatus {
                run: 0,
                state: CalibrationState::Idle,
            },
        }
    }

    /// The test devices, JBL ticked and fake engines. No settings file: the first
    /// message says so.
    fn ready_to_play(fake: &Arc<Fake>, list_devices: ListDevices) -> Controller {
        let mut controller = Controller::new(
            Err("not in tests".into()),
            list_devices,
            fake.start_engine(),
        );
        controller.devices_arrived(Ok(devices()));
        controller.set_speaker_enabled(JBL, true);
        controller
    }

    /// The longest a test waits for the helper thread that stops an engine.
    const WAIT_LIMIT: Duration = Duration::from_secs(5);
    const WAIT_STEP: Duration = Duration::from_millis(1);

    fn wait_until(controller: &mut Controller, what: &str, done: impl Fn(&Controller) -> bool) {
        let deadline = Instant::now() + WAIT_LIMIT;
        while !done(controller) {
            assert!(Instant::now() < deadline, "timed out waiting until {what}");
            std::thread::sleep(WAIT_STEP);
            controller.tick(Instant::now());
        }
    }

    fn is_playing(controller: &Controller) -> bool {
        controller.playback() == Playback::Playing
    }

    fn is_stopped(controller: &Controller) -> bool {
        controller.playback() == Playback::Stopped
    }

    /// A folder of its own per test, so tests running at the same time never share files.
    fn temp_dir(test: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("amplify-controller-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn load_saved(path: &Path) -> Settings {
        let (settings, warnings) = profiles::load(path).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        settings
    }

    #[test]
    fn effective_source_is_the_default_output_when_none_is_chosen() {
        let source = effective_source(&settings_with_source(None), &devices());
        assert_eq!(source.as_deref(), Some(SPEAKERS));
    }

    #[test]
    fn effective_source_is_the_chosen_one() {
        let source = effective_source(&settings_with_source(Some(JBL)), &devices());
        assert_eq!(source.as_deref(), Some(JBL));
    }

    #[test]
    fn no_effective_source_without_a_choice_or_a_default_output() {
        let devices = DeviceList {
            default_output: None,
            ..devices()
        };
        assert_eq!(
            effective_source(&settings_with_source(None), &devices),
            None
        );
    }

    #[test]
    fn rows_are_the_outputs_except_the_source_in_list_order() {
        let rows = rows_for(&settings_with_source(None), &devices());
        assert_eq!(row_names(&rows), [JBL, SONY]);
        assert!(rows.iter().all(|row| row.connected && !row.enabled));
    }

    #[test]
    fn rows_exclude_a_chosen_source() {
        let rows = rows_for(&settings_with_source(Some(SONY)), &devices());
        assert_eq!(row_names(&rows), [SPEAKERS, JBL]);
    }

    #[test]
    fn no_rows_without_outputs() {
        let devices = DeviceList::default();
        assert!(rows_for(&settings_with_source(None), &devices).is_empty());
    }

    #[test]
    fn ticked_saved_speaker_that_is_not_connected_is_a_marked_row() {
        let mut settings = settings_with_source(None);
        settings
            .speakers
            .insert("Headphones (JBL Charge 5)".into(), enabled_speaker());
        let rows = rows_for(&settings, &devices());
        assert_eq!(
            rows.last(),
            Some(&SpeakerRow {
                name: "Headphones (JBL Charge 5)".into(),
                enabled: true,
                connected: false,
                delay_ms: 0,
                volume_percent: 100,
                status: None,
                level: None,
            })
        );
    }

    #[test]
    fn unticked_saved_speaker_that_is_not_connected_is_not_a_row() {
        let mut settings = settings_with_source(None);
        settings.speakers.insert(
            "Headphones (JBL Charge 5)".into(),
            SpeakerSettings::default(),
        );
        let rows = rows_for(&settings, &devices());
        assert_eq!(row_names(&rows), [JBL, SONY]);
    }

    #[test]
    fn missing_speakers_follow_the_connected_ones_by_name() {
        let mut settings = settings_with_source(None);
        for name in ["Speaker B", "Speaker A"] {
            settings.speakers.insert(name.into(), enabled_speaker());
        }
        settings.speakers.insert(SONY.into(), enabled_speaker());
        let rows = rows_for(&settings, &devices());
        assert_eq!(row_names(&rows), [JBL, SONY, "Speaker A", "Speaker B"]);
        assert!(rows[1].enabled && rows[1].connected);
    }

    #[test]
    fn a_ticked_source_that_is_not_connected_is_not_a_row() {
        let mut settings = settings_with_source(Some("Headphones (JBL Charge 5)"));
        settings
            .speakers
            .insert("Headphones (JBL Charge 5)".into(), enabled_speaker());
        let rows = rows_for(&settings, &devices());
        assert_eq!(row_names(&rows), [SPEAKERS, JBL, SONY]);
    }

    #[test]
    fn the_note_names_the_default_output_and_points_to_windows() {
        let note = source_not_listed_note(&settings_with_source(None), &devices()).unwrap();
        assert!(note.contains(SPEAKERS), "{note}");
        assert!(note.contains("Windows output"), "{note}");
    }

    #[test]
    fn the_note_for_a_chosen_source_points_to_the_source_list() {
        let note = source_not_listed_note(&settings_with_source(Some(JBL)), &devices()).unwrap();
        assert!(note.contains(JBL), "{note}");
        assert!(note.contains("choose another source"), "{note}");
    }

    #[test]
    fn no_note_when_the_source_is_not_a_connected_output() {
        let mut devices = devices();
        devices.default_output = None;
        assert_eq!(
            source_not_listed_note(&settings_with_source(None), &devices),
            None
        );
        let gone = settings_with_source(Some("Headphones (JBL Charge 5)"));
        assert_eq!(source_not_listed_note(&gone, &devices), None);
    }

    #[test]
    fn no_warning_with_the_default_output() {
        assert_eq!(warning_for(&settings_with_source(None), &devices()), None);
        assert_eq!(
            warning_for(&settings_with_source(Some(SPEAKERS)), &devices()),
            None
        );
    }

    #[test]
    fn warning_when_the_chosen_source_is_not_the_default_output() {
        assert!(warning_for(&settings_with_source(Some(JBL)), &devices()).is_some());
    }

    #[test]
    fn picker_starts_with_the_default_output_then_every_output() {
        let picker = source_picker(&settings_with_source(None), Some(&devices()));
        let labels: Vec<&str> = picker.choices.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "Windows default output (Speakers (Realtek(R) Audio))",
                SPEAKERS,
                JBL,
                SONY
            ]
        );
        assert_eq!(picker.selected, 0);
        assert_eq!(picker.choices[0].source, None);
    }

    #[test]
    fn picker_keeps_a_saved_source_that_is_not_connected() {
        let picker = source_picker(
            &settings_with_source(Some("Headphones (JBL Charge 5)")),
            Some(&devices()),
        );
        let selected = &picker.choices[picker.selected];
        assert_eq!(
            selected.source.as_deref(),
            Some("Headphones (JBL Charge 5)")
        );
        assert_eq!(selected.label, "Headphones (JBL Charge 5) (not connected)");
    }

    #[test]
    fn picker_marks_nothing_before_the_first_device_list() {
        let picker = source_picker(&settings_with_source(Some(JBL)), None);
        assert_eq!(picker.choices.len(), 2);
        assert_eq!(picker.choices[picker.selected].label, JBL);
        assert_eq!(picker.choices[0].label, "Windows default output");
    }

    #[test]
    fn refresh_is_due_at_start_and_after_the_interval() {
        let start = Instant::now();
        assert!(refresh_due(None, start));
        assert!(!refresh_due(Some(start), start + Duration::from_secs(1)));
        assert!(refresh_due(Some(start), start + REFRESH_INTERVAL));
    }

    #[test]
    fn nothing_is_shown_as_rows_before_the_first_device_list() {
        let dir = temp_dir("no-list");
        let controller = Controller::new(Ok(dir.join("settings.txt")), no_devices, no_engine());
        let rows = controller.speaker_rows();
        let warning = controller.source_warning();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(rows, None);
        assert_eq!(warning, None);
    }

    #[test]
    fn ticking_a_row_creates_the_speaker_and_saves_it() {
        let dir = temp_dir("tick-new");
        let path = dir.join("settings.txt");
        let mut controller = Controller::new(Ok(path.clone()), no_devices, no_engine());
        controller.devices_arrived(Ok(devices()));
        controller.set_speaker_enabled(JBL, true);
        let saved = load_saved(&path);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(saved.speaker(JBL), enabled_speaker());
        assert!(controller.speaker_rows().unwrap()[0].enabled);
        assert!(
            controller.messages().is_empty(),
            "{:?}",
            controller.messages()
        );
    }

    #[test]
    fn unticking_a_row_keeps_its_delay_and_volume() {
        let dir = temp_dir("tick-update");
        let path = dir.join("settings.txt");
        fs::write(
            &path,
            format!("[speaker]\nname = {JBL}\ndelay_ms = 120\nvolume = 0.5\nenabled = true\n"),
        )
        .unwrap();
        let mut controller = Controller::new(Ok(path.clone()), no_devices, no_engine());
        controller.set_speaker_enabled(JBL, false);
        let saved = load_saved(&path);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            saved.speaker(JBL),
            SpeakerSettings {
                delay_ms: 120,
                volume: 0.5,
                enabled: false
            }
        );
    }

    #[test]
    fn choosing_a_source_saves_it_and_removes_it_from_the_rows() {
        let dir = temp_dir("choose-source");
        let path = dir.join("settings.txt");
        let mut controller = Controller::new(Ok(path.clone()), no_devices, no_engine());
        controller.devices_arrived(Ok(devices()));
        controller.choose_source(Some(JBL.into()));
        let saved = load_saved(&path);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(saved.source.as_deref(), Some(JBL));
        assert_eq!(
            row_names(&controller.speaker_rows().unwrap()),
            [SPEAKERS, SONY]
        );
        assert!(controller.source_warning().is_some());
    }

    #[test]
    fn failed_device_query_keeps_the_old_list_and_reports_once() {
        let dir = temp_dir("query-fails");
        let mut controller = Controller::new(Ok(dir.join("settings.txt")), no_devices, no_engine());
        controller.devices_arrived(Ok(devices()));
        controller.devices_arrived(Err("device service stopped".into()));
        controller.devices_arrived(Err("device service stopped".into()));
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(row_names(&controller.speaker_rows().unwrap()), [JBL, SONY]);
        assert_eq!(
            controller.messages(),
            ["Could not read the audio devices: device service stopped"]
        );
    }

    #[test]
    fn settings_warnings_reach_the_messages() {
        let dir = temp_dir("load-warnings");
        let path = dir.join("settings.txt");
        fs::write(&path, "colour = red\n").unwrap();
        let controller = Controller::new(Ok(path), no_devices, no_engine());
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(controller.messages().len(), 1);
        assert!(
            controller.messages()[0].contains("unknown setting \"colour\""),
            "{:?}",
            controller.messages()
        );
    }

    #[test]
    fn unknown_settings_path_is_reported() {
        let mut controller =
            Controller::new(Err("APPDATA is not set".into()), no_devices, no_engine());
        controller.set_speaker_enabled(JBL, true);
        assert_eq!(
            controller.messages(),
            ["Settings will not be saved: APPDATA is not set"]
        );
    }

    #[test]
    fn unreadable_settings_file_is_reported_and_never_overwritten() {
        let dir = temp_dir("unreadable");
        let path = dir.join("settings.txt");
        // Not UTF-8, so it cannot be read as text.
        fs::write(&path, [0xff, 0xfe, 0x00]).unwrap();
        let mut controller = Controller::new(Ok(path.clone()), no_devices, no_engine());
        controller.set_speaker_enabled(JBL, true);
        let bytes = fs::read(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(bytes, [0xff, 0xfe, 0x00]);
        assert_eq!(controller.messages().len(), 1);
        assert!(controller.messages()[0].starts_with("Could not read the settings"));
    }

    #[test]
    fn engine_config_has_the_ticked_rows_in_row_order_with_saved_values() {
        let mut settings = settings_with_source(None);
        let saved = [
            (JBL, 0, 1.0),
            (SONY, 120, 0.5),
            ("Headphones (JBL Charge 5)", 30, 0.8),
        ];
        for (name, delay_ms, volume) in saved {
            let speaker = SpeakerSettings {
                delay_ms,
                volume,
                enabled: true,
            };
            settings.speakers.insert(name.into(), speaker);
        }
        let config = engine_config(&settings, &devices()).unwrap();
        let speakers: Vec<(&str, u32, f32)> = config
            .speakers
            .iter()
            .map(|s| (s.name.as_str(), s.delay_ms, s.volume))
            .collect();
        // The not connected speaker is included, after the connected ones.
        assert_eq!(speakers, saved);
        assert_eq!(config.source.as_deref(), Some(SPEAKERS));
        assert!(config.keep_alive);
    }

    #[test]
    fn engine_config_leaves_out_unticked_rows() {
        let mut settings = settings_with_source(Some(SPEAKERS));
        settings.speakers.insert(JBL.into(), enabled_speaker());
        settings
            .speakers
            .insert(SONY.into(), SpeakerSettings::default());
        let config = engine_config(&settings, &devices()).unwrap();
        assert_eq!(speaker_names(&config), [JBL]);
    }

    #[test]
    fn start_is_refused_with_nothing_ticked() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.set_speaker_enabled(JBL, false);
        assert_eq!(controller.start_problem(), Some(NOTHING_TICKED));
        controller.start();
        assert!(fake.starts().is_empty());
        assert_eq!(controller.playback(), Playback::Stopped);
    }

    #[test]
    fn start_is_refused_without_a_device_list() {
        let fake = Arc::new(Fake::default());
        let mut controller =
            Controller::new(Err("not in tests".into()), no_devices, fake.start_engine());
        controller.set_speaker_enabled(JBL, true);
        assert_eq!(controller.start_problem(), Some(WAITING_FOR_DEVICES));
        controller.start();
        assert!(fake.starts().is_empty());
    }

    #[test]
    fn start_is_refused_without_a_source() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.devices_arrived(Ok(DeviceList {
            default_output: None,
            ..devices()
        }));
        assert_eq!(controller.start_problem(), Some(NO_SOURCE));
        controller.start();
        assert!(fake.starts().is_empty());
    }

    #[test]
    fn start_then_stop_ends_with_no_engine() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        assert_eq!(controller.start_problem(), None);
        controller.start();
        assert_eq!(controller.playback(), Playback::Playing);
        controller.stop();
        wait_until(&mut controller, "stopped", is_stopped);
        assert_eq!(fake.starts(), [[JBL]]);
        assert_eq!(fake.stopped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn ticking_while_playing_restarts_with_the_new_speakers() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        controller.set_speaker_enabled(SONY, true);
        wait_until(&mut controller, "playing again", |c| {
            is_playing(c) && fake.starts().len() == 2
        });
        assert_eq!(fake.starts(), [vec![JBL], vec![JBL, SONY]]);
    }

    #[test]
    fn a_change_that_keeps_the_setup_does_not_restart() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        // The Windows default output is the source already.
        controller.choose_source(Some(SPEAKERS.into()));
        assert_eq!(controller.playback(), Playback::Playing);
        assert_eq!(fake.starts().len(), 1);
    }

    #[test]
    fn two_changes_during_one_stop_give_one_restart_with_the_latest_setup() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        let gate = fake.stop_gate.lock().unwrap();
        controller.start();
        controller.set_speaker_enabled(SONY, true);
        controller.set_speaker_enabled(JBL, false);
        controller.tick(Instant::now());
        assert_eq!(controller.playback(), Playback::Restarting);
        assert_eq!(
            fake.starts().len(),
            1,
            "no start before the old engine is gone"
        );
        drop(gate);
        wait_until(&mut controller, "playing again", is_playing);
        controller.tick(Instant::now());
        assert_eq!(fake.starts(), [[JBL], [SONY]]);
    }

    #[test]
    fn unticking_the_last_speaker_stops() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        controller.set_speaker_enabled(JBL, false);
        wait_until(&mut controller, "stopped", is_stopped);
        assert_eq!(fake.starts().len(), 1);
        assert_eq!(
            controller.messages().last().map(String::as_str),
            Some("Stopped. Tick a speaker to start.")
        );
    }

    #[test]
    fn stop_during_a_pending_restart_leaves_it_stopped() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        let gate = fake.stop_gate.lock().unwrap();
        controller.start();
        controller.set_speaker_enabled(SONY, true);
        controller.stop();
        assert_eq!(controller.playback(), Playback::Stopping);
        drop(gate);
        wait_until(&mut controller, "stopped", is_stopped);
        assert_eq!(fake.starts().len(), 1);
    }

    #[test]
    fn a_new_default_output_while_playing_changes_neither_rows_nor_source() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        controller.devices_arrived(Ok(DeviceList {
            default_output: Some(JBL.into()),
            ..devices()
        }));
        let rows = controller.speaker_rows().unwrap();
        assert_eq!(row_names(&rows), [JBL, SONY]);
        assert!(rows[0].enabled);
        // The engine still records the old default output, which no longer gets the sound.
        assert!(controller.source_warning().is_some());
        assert_eq!(controller.playback(), Playback::Playing);
        assert_eq!(fake.starts().len(), 1);
    }

    #[test]
    fn automatic_refresh_pauses_while_playing() {
        fn more_devices() -> Result<DeviceList, String> {
            let mut devices = devices();
            devices.outputs.push("Speakers (USB Audio)".into());
            Ok(devices)
        }
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, more_devices);
        controller.start();
        let later = Instant::now() + REFRESH_INTERVAL * 2;
        assert_eq!(controller.tick(later), STATUS_INTERVAL);
        assert!(!controller.auto_refresh_due(later));
        assert!(controller.query.is_none());
        controller.stop();
        wait_until(&mut controller, "the new list arrives", |c| {
            c.speaker_rows().unwrap().len() == 3
        });
    }

    #[test]
    fn engine_log_lines_appear_once_marked_and_stay_after_stop() {
        let fake = Arc::new(Fake::default());
        let mut status = status_of(&[JBL], DeviceState::Playing);
        let line = |seq, level, text: &str| LogLine {
            seq,
            level,
            text: text.into(),
        };
        status.log = vec![
            line(1, LogLevel::Info, "source opened"),
            line(2, LogLevel::Warning, "speaker is slow"),
            line(3, LogLevel::Error, "speaker failed"),
        ];
        *fake.status.lock().unwrap() = Some(status);
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        let start = Instant::now();
        for step in 0..3 {
            controller.tick(start + STATUS_INTERVAL * step);
        }
        let expected = [
            "source opened",
            "warning: speaker is slow",
            "error: speaker failed",
        ];
        // The first message says the settings are not saved.
        assert_eq!(controller.messages()[1..], expected);
        controller.stop();
        wait_until(&mut controller, "stopped", is_stopped);
        assert_eq!(controller.messages()[1..], expected);
    }

    #[test]
    fn the_log_is_capped() {
        let mut controller = Controller::new(Err("not in tests".into()), no_devices, no_engine());
        let extra = 5;
        for i in 0..MAX_LOG_LINES + extra {
            controller.devices_arrived(Err(format!("error {i}")));
        }
        let messages = controller.messages();
        assert_eq!(messages.len(), MAX_LOG_LINES);
        // The settings message and the first errors are gone.
        assert_eq!(
            messages[0],
            format!("Could not read the audio devices: error {extra}")
        );
        assert_eq!(
            messages.last().unwrap(),
            &format!(
                "Could not read the audio devices: error {}",
                MAX_LOG_LINES + extra - 1
            )
        );
    }

    #[test]
    fn a_playing_speaker_shows_its_state_and_dropouts() {
        let fake = Arc::new(Fake::default());
        let mut status = status_of(&[JBL], DeviceState::Playing);
        status.speakers[0].state = DeviceState::Reconnecting {
            reason: "device gone".into(),
        };
        status.speakers[0].xruns = 2;
        status.source.xruns = 1;
        *fake.status.lock().unwrap() = Some(status);
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        assert_eq!(controller.speaker_rows().unwrap()[0].status, None);
        controller.tick(Instant::now());
        let rows = controller.speaker_rows().unwrap();
        assert_eq!(
            rows[0].status.as_deref(),
            Some("reconnecting (device gone), 2 dropouts")
        );
        assert_eq!(rows[1].name, SONY);
        assert_eq!(rows[1].status, None, "not part of the engine");
        assert_eq!(
            controller.source_status().as_deref(),
            Some("Speakers (Realtek(R) Audio), recording, 1 dropout")
        );
    }

    #[test]
    fn a_source_that_stays_silent_gets_a_hint_until_it_carries_sound() {
        let fake = Arc::new(Fake::default());
        *fake.status.lock().unwrap() = Some(status_of(&[JBL], DeviceState::Playing));
        let mut controller = ready_to_play(&fake, same_devices);
        assert_eq!(controller.silent_source_hint(), None);
        controller.start();
        let start = Instant::now();
        controller.tick(start);
        assert_eq!(controller.silent_source_hint(), None, "not yet");
        controller.tick(start + SILENT_HINT_AFTER);
        assert_eq!(controller.silent_source_hint(), Some(SILENT_SOURCE));
        let mut loud = status_of(&[JBL], DeviceState::Playing);
        loud.source.peak = 0.5;
        *fake.status.lock().unwrap() = Some(loud);
        controller.tick(start + SILENT_HINT_AFTER + STATUS_INTERVAL);
        assert_eq!(controller.silent_source_hint(), None);
    }

    #[test]
    fn a_source_that_is_not_recording_yet_gets_no_silence_hint() {
        let fake = Arc::new(Fake::default());
        *fake.status.lock().unwrap() = Some(status_of(&[JBL], DeviceState::Connecting));
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        let start = Instant::now();
        controller.tick(start);
        controller.tick(start + SILENT_HINT_AFTER);
        assert_eq!(controller.silent_source_hint(), None);
    }

    #[test]
    fn dropping_the_controller_stops_the_engine() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        drop(controller);
        assert_eq!(fake.stopped.load(Ordering::SeqCst), 1);
    }

    /// A settings file with JBL ticked at 120 ms and half volume.
    fn jbl_settings_file(dir: &Path) -> PathBuf {
        let path = dir.join("settings.txt");
        fs::write(
            &path,
            format!("[speaker]\nname = {JBL}\ndelay_ms = 120\nvolume = 0.5\nenabled = true\n"),
        )
        .unwrap();
        path
    }

    fn sets(fake: &Fake) -> Vec<Set> {
        fake.sets.lock().unwrap().clone()
    }

    #[test]
    fn a_row_carries_its_saved_delay_and_volume() {
        let dir = temp_dir("row-values");
        let path = jbl_settings_file(&dir);
        let mut controller = Controller::new(Ok(path), no_devices, no_engine());
        controller.devices_arrived(Ok(devices()));
        fs::remove_dir_all(&dir).unwrap();
        let rows = controller.speaker_rows().unwrap();
        assert_eq!((rows[0].delay_ms, rows[0].volume_percent), (120, 50));
        assert_eq!((rows[1].delay_ms, rows[1].volume_percent), (0, 100));
    }

    #[test]
    fn a_change_while_stopped_changes_the_row_but_not_the_file() {
        let dir = temp_dir("change-unsaved");
        let path = jbl_settings_file(&dir);
        let mut controller = Controller::new(Ok(path.clone()), no_devices, no_engine());
        controller.devices_arrived(Ok(devices()));
        controller.set_delay_ms(JBL, 300);
        controller.set_volume_percent(JBL, 80);
        let saved = load_saved(&path);
        fs::remove_dir_all(&dir).unwrap();
        let row = &controller.speaker_rows().unwrap()[0];
        assert_eq!((row.delay_ms, row.volume_percent), (300, 80));
        assert_eq!(
            (saved.speaker(JBL).delay_ms, saved.speaker(JBL).volume),
            (120, 0.5)
        );
    }

    #[test]
    fn saving_writes_the_changed_values() {
        let dir = temp_dir("change-saved");
        let path = jbl_settings_file(&dir);
        let mut controller = Controller::new(Ok(path.clone()), no_devices, no_engine());
        controller.set_delay_ms(JBL, 300);
        controller.set_volume_percent(JBL, 80);
        controller.save();
        let saved = load_saved(&path);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            saved.speaker(JBL),
            SpeakerSettings {
                delay_ms: 300,
                volume: 0.8,
                enabled: true
            }
        );
        assert!(
            controller.messages().is_empty(),
            "{:?}",
            controller.messages()
        );
    }

    #[test]
    fn a_failed_save_is_reported() {
        let dir = temp_dir("save-fails");
        // A file where the settings folder should be, so the folder cannot be made.
        let blocker = dir.join("blocker");
        fs::write(&blocker, "").unwrap();
        let mut controller =
            Controller::new(Ok(blocker.join("settings.txt")), no_devices, no_engine());
        controller.set_delay_ms(JBL, 120);
        controller.save();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            controller.messages().len(),
            1,
            "{:?}",
            controller.messages()
        );
        assert!(controller.messages()[0].starts_with("Could not save the settings"));
    }

    #[test]
    fn delay_and_volume_are_clamped() {
        let mut controller = Controller::new(Err("not in tests".into()), no_devices, no_engine());
        controller.devices_arrived(Ok(devices()));
        controller.set_delay_ms(JBL, MAX_DELAY_MS + 1);
        controller.set_volume_percent(JBL, 150);
        let row = &controller.speaker_rows().unwrap()[0];
        assert_eq!((row.delay_ms, row.volume_percent), (MAX_DELAY_MS, 100));
    }

    #[test]
    fn while_playing_a_change_reaches_the_engine_by_its_index() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.set_speaker_enabled(SONY, true);
        controller.start();
        controller.set_delay_ms(SONY, 120);
        controller.set_volume_percent(SONY, 50);
        assert_eq!(fake.starts(), [[JBL, SONY]]);
        assert_eq!(sets(&fake), [Set::Delay(1, 120), Set::Volume(1, 0.5)]);
    }

    #[test]
    fn a_row_that_is_not_in_the_running_engine_reaches_no_engine() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        let gate = fake.stop_gate.lock().unwrap();
        controller.start();
        // Ticking restarts; until the old engine is gone, SONY plays nowhere.
        controller.set_speaker_enabled(SONY, true);
        controller.set_delay_ms(SONY, 120);
        assert!(sets(&fake).is_empty(), "{:?}", sets(&fake));
        drop(gate);
        wait_until(&mut controller, "playing again", |c| {
            is_playing(c) && fake.starts().len() == 2
        });
        // The new engine starts with the new delay instead.
        let started = fake.started.lock().unwrap();
        assert_eq!(started[1].speakers[1].name, SONY);
        assert_eq!(started[1].speakers[1].delay_ms, 120);
        assert!(sets(&fake).is_empty(), "{:?}", sets(&fake));
    }

    #[test]
    fn an_unticked_row_reaches_no_engine() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        controller.set_delay_ms(SONY, 120);
        controller.set_volume_percent(SONY, 50);
        assert!(sets(&fake).is_empty(), "{:?}", sets(&fake));
        assert_eq!(controller.speaker_rows().unwrap()[1].delay_ms, 120);
    }

    #[test]
    fn a_slider_change_does_not_restart() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        controller.set_delay_ms(JBL, 120);
        controller.set_volume_percent(JBL, 50);
        controller.tick(Instant::now());
        assert_eq!(controller.playback(), Playback::Playing);
        assert_eq!(fake.starts().len(), 1);
        assert_eq!(fake.stopped.load(Ordering::SeqCst), 0);
    }

    /// Peaks below full scale are not exact in `f32` decibels.
    const LEVEL_TOLERANCE: f32 = 1e-4;

    #[test]
    fn level_is_full_at_full_scale_and_above() {
        assert_eq!(level_fraction(1.0), 1.0);
        assert_eq!(level_fraction(2.0), 1.0);
    }

    #[test]
    fn level_is_empty_at_the_floor_and_below() {
        assert!(level_fraction(0.001).abs() < LEVEL_TOLERANCE);
        assert_eq!(level_fraction(0.0001), 0.0);
    }

    #[test]
    fn level_is_empty_at_zero_and_for_nonsense() {
        assert_eq!(level_fraction(0.0), 0.0);
        assert_eq!(level_fraction(-0.5), 0.0);
        assert_eq!(level_fraction(f32::NAN), 0.0);
    }

    #[test]
    fn level_is_half_at_minus_30_db() {
        let minus_30_db = 10f32.powf(-30.0 / 20.0);
        assert!((level_fraction(minus_30_db) - 0.5).abs() < LEVEL_TOLERANCE);
    }

    #[test]
    fn levels_show_only_while_playing_in_the_running_engine() {
        let fake = Arc::new(Fake::default());
        let mut status = status_of(&[JBL], DeviceState::Playing);
        status.speakers[0].peak = 1.0;
        status.source.peak = 1.0;
        *fake.status.lock().unwrap() = Some(status);
        let mut controller = ready_to_play(&fake, same_devices);
        let levels = |c: &Controller| -> Vec<Option<f32>> {
            c.speaker_rows().unwrap().iter().map(|r| r.level).collect()
        };
        assert_eq!(levels(&controller), [None, None]);
        assert_eq!(controller.source_level(), None);
        controller.start();
        controller.tick(Instant::now());
        // SONY is not part of the engine.
        assert_eq!(levels(&controller), [Some(1.0), None]);
        assert_eq!(controller.source_level(), Some(1.0));
        controller.stop();
        wait_until(&mut controller, "stopped", is_stopped);
        assert_eq!(levels(&controller), [None, None]);
        assert_eq!(controller.source_level(), None);
    }

    #[test]
    fn microphone_choices_are_the_inputs_with_nothing_selected() {
        let picker = microphone_picker(&settings_with_source(None), Some(&devices()));
        let labels: Vec<&str> = picker.choices.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, [MIC]);
        assert_eq!(picker.selected, None);
    }

    #[test]
    fn no_microphone_choices_without_inputs() {
        let picker = microphone_picker(&settings_with_source(None), Some(&DeviceList::default()));
        assert!(picker.choices.is_empty());
        assert_eq!(picker.selected, None);
    }

    #[test]
    fn a_saved_output_stays_a_microphone_choice_under_its_name() {
        let settings = Settings {
            microphone: Some(SONY.into()),
            ..Settings::default()
        };
        let picker = microphone_picker(&settings, Some(&devices()));
        assert_eq!(picker.choices.len(), 2);
        let selected = &picker.choices[picker.selected.unwrap()];
        assert_eq!(
            (selected.name.as_str(), selected.label.as_str()),
            (SONY, SONY)
        );
    }

    #[test]
    fn a_saved_unknown_microphone_is_selected_and_marked() {
        let settings = Settings {
            microphone: Some("Microphone (USB Audio)".into()),
            ..Settings::default()
        };
        let picker = microphone_picker(&settings, Some(&devices()));
        let selected = &picker.choices[picker.selected.unwrap()];
        assert_eq!(selected.name, "Microphone (USB Audio)");
        assert_eq!(selected.label, "Microphone (USB Audio) (not connected)");
    }

    #[test]
    fn choosing_a_microphone_saves_it_and_selects_it() {
        let dir = temp_dir("choose-microphone");
        let path = dir.join("settings.txt");
        let mut controller = Controller::new(Ok(path.clone()), no_devices, no_engine());
        controller.devices_arrived(Ok(devices()));
        controller.choose_microphone(MIC.into());
        let saved = load_saved(&path);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(saved.microphone.as_deref(), Some(MIC));
        assert_eq!(controller.microphone_picker().selected, Some(0));
    }

    fn calibrations(fake: &Fake) -> Vec<Calibration> {
        fake.calibrations.lock().unwrap().clone()
    }

    #[test]
    fn sync_is_refused_without_a_microphone() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.start();
        assert_eq!(controller.sync_problem(), Some(NO_MICROPHONE));
        controller.start_sync();
        assert!(calibrations(&fake).is_empty());
        assert_eq!(
            controller.messages().last().map(String::as_str),
            Some("Cannot sync. Choose a microphone to sync.")
        );
    }

    #[test]
    fn without_any_microphone_the_reason_says_to_connect_one() {
        let mut controller = Controller::new(Err("not in tests".into()), no_devices, no_engine());
        assert_eq!(controller.sync_problem(), Some(NO_MICROPHONE));
        controller.devices_arrived(Ok(DeviceList {
            inputs: Vec::new(),
            ..devices()
        }));
        assert_eq!(controller.sync_problem(), Some(NO_MICROPHONES));
        controller.devices_arrived(Ok(devices()));
        assert_eq!(controller.sync_problem(), Some(NO_MICROPHONE));
    }

    #[test]
    fn sync_is_refused_while_stopped() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.choose_microphone(MIC.into());
        assert_eq!(controller.sync_problem(), Some(NOT_PLAYING));
        controller.start_sync();
        assert!(calibrations(&fake).is_empty());
        assert!(!controller.syncing());
    }

    /// JBL ticked, the microphone chosen and playing; no settings file.
    fn ready_to_sync(fake: &Arc<Fake>) -> Controller {
        let mut controller = ready_to_play(fake, same_devices);
        controller.choose_microphone(MIC.into());
        controller.start();
        controller
    }

    #[test]
    fn a_sync_gets_the_microphone_and_full_level_by_default() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_sync(&fake);
        assert_eq!(controller.sync_problem(), None);
        controller.start_sync();
        assert_eq!(calibrations(&fake), [Calibration::Start(MIC.into(), 1.0)]);
    }

    #[test]
    fn a_sync_gets_the_gain_for_the_chosen_level() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_sync(&fake);
        controller.set_sync_level_db(-20);
        controller.start_sync();
        let Calibration::Start(_, level) = calibrations(&fake)[0] else {
            panic!("no start: {:?}", calibrations(&fake));
        };
        assert!((level - 0.1).abs() < 1e-6, "{level}");
    }

    #[test]
    fn the_sync_level_is_clamped() {
        let mut controller = Controller::new(Err("not in tests".into()), no_devices, no_engine());
        controller.set_sync_level_db(MIN_SYNC_LEVEL_DB - 10);
        assert_eq!(controller.sync_level_db(), MIN_SYNC_LEVEL_DB);
        controller.set_sync_level_db(MAX_SYNC_LEVEL_DB + 10);
        assert_eq!(controller.sync_level_db(), MAX_SYNC_LEVEL_DB);
    }

    /// What the fake engines report: JBL and SONY playing and the given calibration.
    fn set_calibration(fake: &Fake, run: u64, state: CalibrationState) {
        let mut status = status_of(&[JBL, SONY], DeviceState::Playing);
        status.calibration = CalibrationStatus { run, state };
        *fake.status.lock().unwrap() = Some(status);
    }

    fn heard(latency_ms: f64, old_delay_ms: u32, new_delay_ms: u32) -> SpeakerCalibration {
        SpeakerCalibration {
            heard: Heard::Yes { latency_ms },
            old_delay_ms,
            new_delay_ms,
        }
    }

    fn not_heard(reason: &str, delay_ms: u32) -> SpeakerCalibration {
        SpeakerCalibration {
            heard: Heard::No {
                reason: reason.into(),
            },
            old_delay_ms: delay_ms,
            new_delay_ms: delay_ms,
        }
    }

    /// JBL lags 40 ms behind SONY, so SONY gets 40 ms of delay.
    fn applied_result() -> CalibrationState {
        CalibrationState::Done(CalibrationResult {
            speakers: vec![heard(250.0, 0, 0), heard(210.0, 0, 40)],
            applied: true,
        })
    }

    /// JBL and SONY ticked and the microphone chosen, saved in a settings file, playing.
    fn ready_to_sync_with_file(fake: &Arc<Fake>, path: &Path) -> Controller {
        let mut controller = Controller::new(Ok(path.into()), same_devices, fake.start_engine());
        controller.devices_arrived(Ok(devices()));
        controller.set_speaker_enabled(JBL, true);
        controller.set_speaker_enabled(SONY, true);
        controller.choose_microphone(MIC.into());
        controller.start();
        controller
    }

    fn row_delays(controller: &Controller) -> Vec<u32> {
        let rows = controller.speaker_rows().unwrap();
        rows.iter().map(|row| row.delay_ms).collect()
    }

    #[test]
    fn during_a_sync_its_progress_shows_and_changes_are_ignored() {
        let fake = Arc::new(Fake::default());
        set_calibration(&fake, 1, CalibrationState::Running { progress: 0.5 });
        let mut controller = ready_to_sync(&fake);
        controller.tick(Instant::now());
        assert_eq!(controller.sync_progress(), Some(0.5));
        assert_eq!(controller.sync_problem(), Some(SYNC_RUNNING));
        controller.set_delay_ms(JBL, 120);
        controller.set_volume_percent(JBL, 50);
        controller.set_speaker_enabled(SONY, true);
        controller.choose_source(Some(JBL.into()));
        controller.choose_microphone(SONY.into());
        controller.start_sync();
        assert!(sets(&fake).is_empty(), "{:?}", sets(&fake));
        assert!(calibrations(&fake).is_empty(), "{:?}", calibrations(&fake));
        let rows = controller.speaker_rows().unwrap();
        assert_eq!(row_names(&rows), [JBL, SONY]);
        assert_eq!((rows[0].delay_ms, rows[0].volume_percent), (0, 100));
        assert!(!rows[1].enabled);
        assert_eq!(controller.microphone_picker().selected, Some(0));
        assert_eq!(controller.source_picker().selected, 0);
        assert_eq!(controller.playback(), Playback::Playing);
        assert_eq!(fake.starts().len(), 1);
    }

    #[test]
    fn a_requested_sync_counts_as_running_before_the_engine_shows_it() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_sync(&fake);
        controller.tick(Instant::now());
        controller.start_sync();
        // The fake still reports run 0, as the engine does until it takes the request.
        controller.tick(Instant::now() + STATUS_INTERVAL);
        assert_eq!(controller.sync_progress(), Some(0.0));
        controller.set_speaker_enabled(SONY, true);
        assert_eq!(controller.playback(), Playback::Playing);
        assert!(!controller.speaker_rows().unwrap()[1].enabled);
        controller.start_sync();
        assert_eq!(fake.starts().len(), 1);
        assert_eq!(calibrations(&fake).len(), 1);
    }

    #[test]
    fn an_applied_sync_updates_the_settings_and_saves_once() {
        let dir = temp_dir("sync-applied");
        let path = dir.join("settings.txt");
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_sync_with_file(&fake, &path);
        controller.start_sync();
        set_calibration(&fake, 1, applied_result());
        let start = Instant::now();
        controller.tick(start);
        let saved = load_saved(&path);
        // Read again on later ticks, the same result must not be saved again.
        fs::remove_file(&path).unwrap();
        controller.tick(start + STATUS_INTERVAL);
        controller.tick(start + STATUS_INTERVAL * 2);
        let saved_again = path.exists();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(row_delays(&controller), [0, 40]);
        assert_eq!(
            (saved.speaker(JBL).delay_ms, saved.speaker(SONY).delay_ms),
            (0, 40)
        );
        assert!(!saved_again, "saved a second time");
        assert!(!controller.syncing());
        assert_eq!(controller.sync_problem(), None);
    }

    /// Runs one sync that ends in `state` and returns the settings file before and after.
    fn file_around_a_sync(test: &str, state: CalibrationState) -> (Controller, String, String) {
        let dir = temp_dir(test);
        let path = dir.join("settings.txt");
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_sync_with_file(&fake, &path);
        let before = fs::read_to_string(&path).unwrap();
        controller.start_sync();
        set_calibration(&fake, 1, state);
        controller.tick(Instant::now());
        let after = fs::read_to_string(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        (controller, before, after)
    }

    #[test]
    fn a_sync_that_applied_nothing_changes_nothing_and_says_why() {
        let state = CalibrationState::Done(CalibrationResult {
            speakers: vec![heard(250.0, 30, 30), not_heard("too quiet", 0)],
            applied: false,
        });
        let (controller, before, after) = file_around_a_sync("sync-not-applied", state);
        assert_eq!(after, before);
        assert_eq!(row_delays(&controller), [0, 0]);
        assert_eq!(
            controller.sync_outcome().last().map(String::as_str),
            Some("Fewer than two speakers were heard, so every delay was kept.")
        );
    }

    #[test]
    fn a_sync_that_fails_as_it_starts_changes_nothing_and_says_why() {
        // The engine moves from run 0 straight to a failed run 1 when, for example, the
        // microphone cannot be opened.
        let state = CalibrationState::Failed {
            reason: "microphone not found".into(),
        };
        let (controller, before, after) = file_around_a_sync("sync-failed", state);
        assert_eq!(after, before);
        assert_eq!(
            controller.sync_outcome(),
            ["Sync did not finish: microphone not found. The delays were kept."]
        );
        assert!(!controller.syncing());
    }

    #[test]
    fn the_outcome_shows_heard_and_not_heard_speakers() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_sync(&fake);
        controller.start_sync();
        let state = CalibrationState::Done(CalibrationResult {
            speakers: vec![heard(212.34, 0, 0), not_heard("no test sound found", 0)],
            applied: false,
        });
        set_calibration(&fake, 1, state);
        controller.tick(Instant::now());
        assert_eq!(
            controller.sync_outcome(),
            [
                "Sync result:",
                "  1. Headphones (JBL Flip 6)  latency 212.3 ms  delay 0 -> 0 ms",
                "  2. Headphones (Sony SRS-XB13)  not heard: no test sound found  delay 0 -> 0 ms",
                "Fewer than two speakers were heard, so every delay was kept.",
            ]
        );
    }

    #[test]
    fn the_outcome_stays_after_stop_until_the_next_sync_starts() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_sync(&fake);
        controller.start_sync();
        set_calibration(&fake, 1, applied_result());
        controller.tick(Instant::now());
        assert_eq!(controller.sync_outcome().len(), 3);
        controller.stop();
        wait_until(&mut controller, "stopped", is_stopped);
        assert_eq!(controller.sync_outcome().len(), 3);
        set_calibration(&fake, 0, CalibrationState::Idle);
        controller.start();
        controller.tick(Instant::now());
        assert_eq!(controller.sync_outcome().len(), 3);
        controller.start_sync();
        assert!(controller.sync_outcome().is_empty());
    }

    #[test]
    fn a_new_engine_does_not_apply_the_old_engines_result_again() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_play(&fake, same_devices);
        controller.set_speaker_enabled(SONY, true);
        controller.choose_microphone(MIC.into());
        controller.start();
        controller.start_sync();
        set_calibration(&fake, 1, applied_result());
        controller.tick(Instant::now());
        assert_eq!(row_delays(&controller), [0, 40]);
        controller.stop();
        wait_until(&mut controller, "stopped", is_stopped);
        controller.set_delay_ms(SONY, 100);
        // The new engine counts its runs from 0 again.
        set_calibration(&fake, 0, CalibrationState::Idle);
        controller.start();
        controller.tick(Instant::now());
        assert_eq!(row_delays(&controller), [0, 100]);
        // Its own first run is applied.
        set_calibration(&fake, 1, applied_result());
        controller.tick(Instant::now() + STATUS_INTERVAL);
        assert_eq!(row_delays(&controller), [0, 40]);
    }

    #[test]
    fn cancel_reaches_the_engine() {
        let fake = Arc::new(Fake::default());
        let mut controller = ready_to_sync(&fake);
        controller.start_sync();
        controller.cancel_sync();
        assert_eq!(
            calibrations(&fake),
            [Calibration::Start(MIC.into(), 1.0), Calibration::Cancel]
        );
    }
}
