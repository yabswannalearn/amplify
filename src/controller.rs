//! What the window shows and does, without any egui: the settings and their file, the
//! latest device list and the rules that turn both into a source picker, speaker rows and
//! a warning. The rules are plain functions over `Settings` and `DeviceList`.
//!
//! The device list is read on a helper thread, so a slow device query never freezes the
//! window. The function that reads it is passed in, so tests never touch real devices.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use crate::audio::DeviceList;
use crate::profiles::{self, Settings};

/// How often the device list is read again on its own.
const REFRESH_INTERVAL: Duration = Duration::from_secs(3);
/// How often to look for the answer while a device query runs.
const QUERY_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Reads the devices now connected. `audio::list_devices` in the app.
pub type ListDevices = fn() -> Result<DeviceList, String>;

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

/// One speaker tick box.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerRow {
    /// Exact device name.
    pub name: String,
    pub enabled: bool,
    pub connected: bool,
}

pub struct Controller {
    /// Where changes are saved; `None` when they cannot be (the reason is in `messages`).
    settings_path: Option<PathBuf>,
    settings: Settings,
    /// `None` until the first list arrives.
    devices: Option<DeviceList>,
    /// For the user, oldest first.
    messages: Vec<String>,
    list_devices: ListDevices,
    /// The answer of the device query that is running, if one is.
    query: Option<Receiver<Result<DeviceList, String>>>,
    last_query_start: Option<Instant>,
}

impl Controller {
    /// Loads the settings once. If the path is unknown or the file cannot be read, the
    /// window still works with default settings, says why, and saves nothing: an
    /// unreadable file is never overwritten.
    pub fn new(settings_path: Result<PathBuf, String>, list_devices: ListDevices) -> Controller {
        let mut controller = Controller {
            settings_path: None,
            settings: Settings::default(),
            devices: None,
            messages: Vec::new(),
            list_devices,
            query: None,
            last_query_start: None,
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
    /// finished one. Returns how soon it wants to be called again.
    pub fn tick(&mut self, now: Instant) -> Duration {
        self.take_query_result();
        if self.query.is_none() && refresh_due(self.last_query_start, now) {
            self.start_query(now);
        }
        if self.query.is_some() {
            return QUERY_POLL_INTERVAL;
        }
        let last = self.last_query_start.unwrap_or(now);
        REFRESH_INTERVAL.saturating_sub(now.duration_since(last))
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

    /// The speaker rows, or `None` while no device list has arrived yet.
    pub fn speaker_rows(&self) -> Option<Vec<SpeakerRow>> {
        self.devices
            .as_ref()
            .map(|devices| speaker_rows(&self.settings, devices))
    }

    pub fn source_warning(&self) -> Option<&'static str> {
        self.devices
            .as_ref()
            .and_then(|devices| source_warning(&self.settings, devices))
    }

    pub fn messages(&self) -> &[String] {
        &self.messages
    }

    /// `None` means the Windows default output. Saved at once.
    pub fn choose_source(&mut self, source: Option<String>) {
        self.settings.source = source;
        self.save();
    }

    /// Ticks or unticks a speaker. Saved at once.
    pub fn set_speaker_enabled(&mut self, name: &str, enabled: bool) {
        self.settings
            .speakers
            .entry(name.to_string())
            .or_default()
            .enabled = enabled;
        self.save();
    }

    fn save(&mut self) {
        let Some(path) = &self.settings_path else {
            return;
        };
        if let Err(e) = profiles::save(path, &self.settings) {
            self.add_message(format!("Could not save the settings: {e}"));
        }
    }

    /// The same message twice in a row is shown once, so an error that repeats on every
    /// refresh does not fill the window.
    fn add_message(&mut self, message: String) {
        if self.messages.last() != Some(&message) {
            self.messages.push(message);
        }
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
/// speakers that are not connected, by name. The source is never a row.
fn speaker_rows(settings: &Settings, devices: &DeviceList) -> Vec<SpeakerRow> {
    let source = effective_source(settings, devices);
    let is_source = |name: &String| Some(name) == source.as_ref();
    let connected = devices
        .outputs
        .iter()
        .filter(|name| !is_source(name))
        .map(|name| SpeakerRow {
            name: name.clone(),
            enabled: settings.speaker(name).enabled,
            connected: true,
        });
    let missing = settings
        .speakers
        .iter()
        .filter(|(name, saved)| {
            saved.enabled && !devices.outputs.contains(name) && !is_source(name)
        })
        .map(|(name, _)| SpeakerRow {
            name: name.clone(),
            enabled: true,
            connected: false,
        });
    connected.chain(missing).collect()
}

/// Windows plays to its default output, so a different chosen source only carries sound
/// when something plays on it.
fn source_warning(settings: &Settings, devices: &DeviceList) -> Option<&'static str> {
    let source = settings.source.as_ref()?;
    if devices.default_output.as_ref() == Some(source) {
        return None;
    }
    Some(
        "The source is not the Windows default output: amplify copies silence unless \
         something plays on the source.",
    )
}

pub fn not_connected_label(name: &str) -> String {
    format!("{name} (not connected)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::SpeakerSettings;
    use std::fs;
    use std::path::Path;

    const SPEAKERS: &str = "Speakers (Realtek(R) Audio)";
    const JBL: &str = "Headphones (JBL Flip 6)";
    const SONY: &str = "Headphones (Sony SRS-XB13)";

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn devices() -> DeviceList {
        DeviceList {
            outputs: names(&[SPEAKERS, JBL, SONY]),
            inputs: names(&["Microphone (Realtek(R) Audio)"]),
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
        let rows = speaker_rows(&settings_with_source(None), &devices());
        assert_eq!(row_names(&rows), [JBL, SONY]);
        assert!(rows.iter().all(|row| row.connected && !row.enabled));
    }

    #[test]
    fn rows_exclude_a_chosen_source() {
        let rows = speaker_rows(&settings_with_source(Some(SONY)), &devices());
        assert_eq!(row_names(&rows), [SPEAKERS, JBL]);
    }

    #[test]
    fn no_rows_without_outputs() {
        let devices = DeviceList::default();
        assert!(speaker_rows(&settings_with_source(None), &devices).is_empty());
    }

    #[test]
    fn ticked_saved_speaker_that_is_not_connected_is_a_marked_row() {
        let mut settings = settings_with_source(None);
        settings
            .speakers
            .insert("Headphones (JBL Charge 5)".into(), enabled_speaker());
        let rows = speaker_rows(&settings, &devices());
        assert_eq!(
            rows.last(),
            Some(&SpeakerRow {
                name: "Headphones (JBL Charge 5)".into(),
                enabled: true,
                connected: false,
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
        let rows = speaker_rows(&settings, &devices());
        assert_eq!(row_names(&rows), [JBL, SONY]);
    }

    #[test]
    fn missing_speakers_follow_the_connected_ones_by_name() {
        let mut settings = settings_with_source(None);
        for name in ["Speaker B", "Speaker A"] {
            settings.speakers.insert(name.into(), enabled_speaker());
        }
        settings.speakers.insert(SONY.into(), enabled_speaker());
        let rows = speaker_rows(&settings, &devices());
        assert_eq!(row_names(&rows), [JBL, SONY, "Speaker A", "Speaker B"]);
        assert!(rows[1].enabled && rows[1].connected);
    }

    #[test]
    fn a_ticked_source_that_is_not_connected_is_not_a_row() {
        let mut settings = settings_with_source(Some("Headphones (JBL Charge 5)"));
        settings
            .speakers
            .insert("Headphones (JBL Charge 5)".into(), enabled_speaker());
        let rows = speaker_rows(&settings, &devices());
        assert_eq!(row_names(&rows), [SPEAKERS, JBL, SONY]);
    }

    #[test]
    fn no_warning_with_the_default_output() {
        assert_eq!(
            source_warning(&settings_with_source(None), &devices()),
            None
        );
        assert_eq!(
            source_warning(&settings_with_source(Some(SPEAKERS)), &devices()),
            None
        );
    }

    #[test]
    fn warning_when_the_chosen_source_is_not_the_default_output() {
        assert!(source_warning(&settings_with_source(Some(JBL)), &devices()).is_some());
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
        let controller = Controller::new(Ok(dir.join("settings.txt")), no_devices);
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
        let mut controller = Controller::new(Ok(path.clone()), no_devices);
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
        let mut controller = Controller::new(Ok(path.clone()), no_devices);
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
        let mut controller = Controller::new(Ok(path.clone()), no_devices);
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
        let mut controller = Controller::new(Ok(dir.join("settings.txt")), no_devices);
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
        let controller = Controller::new(Ok(path), no_devices);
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
        let mut controller = Controller::new(Err("APPDATA is not set".into()), no_devices);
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
        let mut controller = Controller::new(Ok(path.clone()), no_devices);
        controller.set_speaker_enabled(JBL, true);
        let bytes = fs::read(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(bytes, [0xff, 0xfe, 0x00]);
        assert_eq!(controller.messages().len(), 1);
        assert!(controller.messages()[0].starts_with("Could not read the settings"));
    }
}
