//! Saved settings: the window's source and microphone, and per speaker (keyed by exact
//! device name) delay, volume and whether the window has it ticked.
//!
//! Plain text, one `key = value` per line, a `[speaker]` line starting each speaker:
//!
//! ```text
//! # amplify settings
//! source = Speakers (Realtek(R) Audio)
//! microphone = Microphone (Realtek(R) Audio)
//!
//! [speaker]
//! name = Speaker (JBL Flip 6)
//! delay_ms = 120
//! volume = 0.8
//! enabled = true
//! ```
//!
//! Lines before the first section are global settings. A missing or empty `source` means
//! the Windows default output; a missing or empty `microphone` means none chosen. A
//! missing `enabled` means false. Values are written with `\\`, `\t`, `\n` and `\r`
//! escaped, so any device name survives a round trip. Bad lines produce a warning and are
//! skipped. So does a section with any other name, together with all its lines.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::level::clamp_volume;
use crate::speaker::MAX_DELAY_MS;

/// The latency probe (examples/latency_probe.rs) removes this file to start each run
/// at delay 0. Rename it there and in the README too.
const FILE_NAME: &str = "settings.txt";
const SPEAKER_SECTION: &str = "[speaker]";

#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerSettings {
    pub delay_ms: u32,
    /// Slider position 0.0..=1.0, not the gain.
    pub volume: f32,
    /// Ticked in the window. The CLI does not use it.
    pub enabled: bool,
}

impl Default for SpeakerSettings {
    fn default() -> Self {
        Self {
            delay_ms: 0,
            volume: 1.0,
            enabled: false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    /// The window's source; `None` means the Windows default output.
    pub source: Option<String>,
    /// The window's calibration microphone.
    pub microphone: Option<String>,
    pub speakers: BTreeMap<String, SpeakerSettings>,
}

impl Settings {
    pub fn speaker(&self, name: &str) -> SpeakerSettings {
        self.speakers.get(name).cloned().unwrap_or_default()
    }
}

/// `%APPDATA%\amplify\settings.txt` on Windows, `$HOME/.config/amplify/settings.txt`
/// elsewhere. Read from the environment each time, so tests can redirect it.
pub fn default_path() -> Result<PathBuf, String> {
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
        .ok_or("can't find a config folder (APPDATA or HOME is not set)")?;
    Ok(base.join("amplify").join(FILE_NAME))
}

/// Settings plus a warning for every line that was skipped. A missing file is empty settings.
pub fn load(path: &Path) -> Result<(Settings, Vec<String>), String> {
    if !path.exists() {
        return Ok((Settings::default(), Vec::new()));
    }
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(parse(&text))
}

/// Writes to a temporary file first and then replaces the old one, so a crash or full
/// disk never leaves a half-written settings file behind.
pub fn save(path: &Path, settings: &Settings) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let temporary = path.with_extension("txt.tmp");
    write_to_disk(&temporary, &format_settings(settings))
        .map_err(|e| format!("{}: {e}", temporary.display()))?;
    fs::rename(&temporary, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Returns once the text is on the disk itself. Without that, a power cut soon after the
/// rename could leave the settings file empty: the new name is stored before the text is.
fn write_to_disk(path: &Path, text: &str) -> std::io::Result<()> {
    let mut file = fs::File::create(path)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()
}

/// A speaker section being read: its name arrives as one of its lines.
struct PendingSpeaker {
    line_number: usize,
    name: Option<String>,
    settings: SpeakerSettings,
}

/// What the lines being read belong to.
enum Section {
    Global,
    Speaker(PendingSpeaker),
    /// A section this version does not know. Its lines are skipped: they must not change
    /// the speaker or the global settings above it.
    Unknown,
}

fn parse(text: &str) -> (Settings, Vec<String>) {
    let mut settings = Settings::default();
    let mut warnings = Vec::new();
    let mut section = Section::Global;
    for (index, raw_line) in text.lines().enumerate() {
        let line_number = index + 1;
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            let ended = std::mem::replace(&mut section, Section::Unknown);
            finish_speaker(ended, &mut settings, &mut warnings);
            if trimmed == SPEAKER_SECTION {
                section = Section::Speaker(PendingSpeaker {
                    line_number,
                    name: None,
                    settings: SpeakerSettings::default(),
                });
            } else {
                warnings.push(format!(
                    "line {line_number}: unknown section {trimmed}, its lines are ignored"
                ));
            }
            continue;
        }
        let speaker = match &mut section {
            Section::Unknown => continue,
            Section::Global => None,
            Section::Speaker(speaker) => Some(speaker),
        };
        let mut warn = |message: String| warnings.push(format!("line {line_number}: {message}"));
        let Some((key, value)) = split_key_value(line) else {
            warn(format!("expected `key = value`, got \"{trimmed}\""));
            continue;
        };
        let applied = match speaker {
            Some(speaker) => apply_speaker_value(speaker, key, value),
            None => apply_global_value(&mut settings, key, value),
        };
        if let Err(message) = applied {
            warn(message);
        }
    }
    finish_speaker(section, &mut settings, &mut warnings);
    (settings, warnings)
}

fn split_key_value(line: &str) -> Option<(&str, String)> {
    let (key, value) = line.split_once('=')?;
    let key = key.trim();
    if key.is_empty() {
        return None;
    }
    // Only the single space the writer puts after `=` is formatting; the rest is the value.
    let value = value.strip_prefix(' ').unwrap_or(value);
    Some((key, unescape(value)))
}

fn apply_global_value(settings: &mut Settings, key: &str, value: String) -> Result<(), String> {
    match key {
        "source" => settings.source = device_name(value),
        "microphone" => settings.microphone = device_name(value),
        other => return Err(format!("unknown setting \"{other}\", ignored")),
    }
    Ok(())
}

/// An empty value means "not set".
fn device_name(value: String) -> Option<String> {
    if value.trim().is_empty() {
        None
    } else {
        Some(value)
    }
}

fn apply_speaker_value(
    speaker: &mut PendingSpeaker,
    key: &str,
    value: String,
) -> Result<(), String> {
    match key {
        "name" => speaker.name = Some(value),
        "delay_ms" => {
            let ms: u32 = value
                .trim()
                .parse()
                .map_err(|_| format!("delay_ms \"{value}\" is not a whole number"))?;
            if ms > MAX_DELAY_MS {
                return Err(format!("delay_ms {ms} is above {MAX_DELAY_MS}, ignored"));
            }
            speaker.settings.delay_ms = ms;
        }
        "volume" => {
            let volume: f32 = value
                .trim()
                .parse()
                .map_err(|_| format!("volume \"{value}\" is not a number"))?;
            if clamp_volume(volume) != volume {
                return Err(format!("volume {volume} is outside 0 to 1, ignored"));
            }
            speaker.settings.volume = volume;
        }
        "enabled" => {
            speaker.settings.enabled = match value.trim() {
                "true" => true,
                "false" => false,
                _ => return Err(format!("enabled \"{value}\" is not true or false, ignored")),
            };
        }
        other => return Err(format!("unknown speaker setting \"{other}\", ignored")),
    }
    Ok(())
}

/// Stores the speaker of a section that has ended. Other sections have nothing to store.
fn finish_speaker(ended: Section, settings: &mut Settings, warnings: &mut Vec<String>) {
    let Section::Speaker(pending) = ended else {
        return;
    };
    let Some(name) = pending.name else {
        warnings.push(format!(
            "line {}: speaker has no name, ignored",
            pending.line_number
        ));
        return;
    };
    if settings
        .speakers
        .insert(name.clone(), pending.settings)
        .is_some()
    {
        warnings.push(format!(
            "line {}: \"{name}\" appears twice, the later one is used",
            pending.line_number
        ));
    }
}

fn format_settings(settings: &Settings) -> String {
    let mut text = String::from("# amplify settings\n");
    if let Some(source) = &settings.source {
        text.push_str(&format!("source = {}\n", escape(source)));
    }
    if let Some(microphone) = &settings.microphone {
        text.push_str(&format!("microphone = {}\n", escape(microphone)));
    }
    for (name, speaker) in &settings.speakers {
        text.push_str(&format!(
            "\n{SPEAKER_SECTION}\nname = {}\ndelay_ms = {}\nvolume = {}\nenabled = {}\n",
            escape(name),
            speaker.delay_ms,
            speaker.volume,
            speaker.enabled
        ));
    }
    text
}

fn escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => escaped.push_str("\\\\"),
            '\t' => escaped.push_str("\\t"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            other => escaped.push(other),
        }
    }
    escaped
}

/// Reverses `escape`. An unknown escape is kept as written rather than rejected.
fn unescape(value: &str) -> String {
    let mut plain = String::with_capacity(value.len());
    let mut chars = value.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            plain.push(c);
            continue;
        }
        match chars.next() {
            Some('\\') => plain.push('\\'),
            Some('t') => plain.push('\t'),
            Some('n') => plain.push('\n'),
            Some('r') => plain.push('\r'),
            Some(other) => {
                plain.push('\\');
                plain.push(other);
            }
            None => plain.push('\\'),
        }
    }
    plain
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings_with(entries: &[(&str, u32, f32)]) -> Settings {
        let mut settings = Settings::default();
        for &(name, delay_ms, volume) in entries {
            settings.speakers.insert(
                name.to_string(),
                SpeakerSettings {
                    delay_ms,
                    volume,
                    enabled: false,
                },
            );
        }
        settings
    }

    /// Every new value set, with a name that needs escaping as the source.
    fn window_settings() -> Settings {
        let mut settings = settings_with(&[("Headphones (JBL Flip 6)", 120, 0.8)]);
        settings.source = Some("tab\there, back\\slash".into());
        settings.microphone = Some("Microphone (Realtek(R) Audio)".into());
        settings
            .speakers
            .get_mut("Headphones (JBL Flip 6)")
            .unwrap()
            .enabled = true;
        settings
    }

    #[test]
    fn empty_text_gives_defaults_without_warnings() {
        let (settings, warnings) = parse("");
        assert_eq!(settings, Settings::default());
        assert!(warnings.is_empty());
    }

    #[test]
    fn unknown_speaker_gets_default_delay_and_full_volume() {
        assert_eq!(
            Settings::default().speaker("Nope"),
            SpeakerSettings {
                delay_ms: 0,
                volume: 1.0,
                enabled: false
            }
        );
    }

    #[test]
    fn round_trips_source_microphone_and_enabled() {
        let settings = window_settings();
        let (parsed, warnings) = parse(&format_settings(&settings));
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(parsed, settings);
    }

    #[test]
    fn source_name_is_written_escaped() {
        let text = format_settings(&window_settings());
        assert!(
            text.contains("source = tab\\there, back\\\\slash\n"),
            "{text}"
        );
    }

    #[test]
    fn file_without_the_new_keys_loads_as_before() {
        let text = "\
# amplify settings

[speaker]
name = Speaker A
delay_ms = 120
volume = 0.8
";
        let (settings, warnings) = parse(text);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(settings.source, None);
        assert_eq!(settings.microphone, None);
        assert_eq!(
            settings.speaker("Speaker A"),
            SpeakerSettings {
                delay_ms: 120,
                volume: 0.8,
                enabled: false
            }
        );
    }

    #[test]
    fn empty_source_and_microphone_mean_not_set() {
        let (settings, warnings) = parse("source =\nmicrophone = \n");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(settings.source, None);
        assert_eq!(settings.microphone, None);
    }

    #[test]
    fn invalid_enabled_warns_and_stays_off() {
        let (settings, warnings) = parse("[speaker]\nname = A\nenabled = yes\n");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].starts_with("line 3:"), "{warnings:?}");
        assert!(!settings.speaker("A").enabled);
    }

    #[test]
    fn unknown_global_setting_warns() {
        let (settings, warnings) = parse("speaker = A\nsource = B\n");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("unknown setting \"speaker\""));
        assert_eq!(settings.source.as_deref(), Some("B"));
    }

    #[test]
    fn round_trips_awkward_names() {
        let settings = settings_with(&[
            ("Headphones (JBL Flip 6)", 120, 0.8),
            ("Lautsprecher (Bose® Färbe) [2]", 0, 1.0),
            ("name = with equals", 5, 0.0),
            ("tab\there, new\nline, back\\slash, \\t literal", 7, 0.25),
            (" leading and trailing spaces ", 9, 0.5),
        ]);
        let (parsed, warnings) = parse(&format_settings(&settings));
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(parsed, settings);
    }

    #[test]
    fn written_file_keeps_one_setting_per_line() {
        let text = format_settings(&settings_with(&[("a\nb", 1, 1.0)]));
        assert!(text.contains("name = a\\nb\n"));
    }

    #[test]
    fn bad_lines_warn_and_keep_the_good_ones() {
        let text = "\
garbage
[speaker]
name = Speaker A
delay_ms = abc
volume = 0.5
[speaker]
name = Speaker B
delay_ms = 80
colour = red
";
        let (settings, warnings) = parse(text);
        assert_eq!(warnings.len(), 3, "{warnings:?}");
        assert!(warnings[0].starts_with("line 1:"));
        assert_eq!(settings.speaker("Speaker A").delay_ms, 0);
        assert_eq!(settings.speaker("Speaker A").volume, 0.5);
        assert_eq!(settings.speaker("Speaker B").delay_ms, 80);
    }

    #[test]
    fn unknown_section_does_not_change_the_speaker_before_it() {
        let text = "\
[speaker]
name = Speaker A
delay_ms = 10
[future]
name = Speaker B
delay_ms = 99
not a setting
[speaker]
name = Speaker C
delay_ms = 30
";
        let (settings, warnings) = parse(text);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].starts_with("line 4:"), "{warnings:?}");
        assert_eq!(settings.speakers.len(), 2, "{settings:?}");
        assert_eq!(settings.speaker("Speaker A").delay_ms, 10);
        assert_eq!(settings.speaker("Speaker C").delay_ms, 30);
    }

    #[test]
    fn unknown_section_does_not_change_the_global_settings() {
        let (settings, warnings) = parse("source = A\n[future]\nsource = B\nmicrophone = M\n");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert_eq!(settings.source.as_deref(), Some("A"));
        assert_eq!(settings.microphone, None);
    }

    #[test]
    fn out_of_range_values_are_rejected() {
        let text = "[speaker]\nname = A\ndelay_ms = 9000\nvolume = 1.5\n";
        let (settings, warnings) = parse(text);
        assert_eq!(warnings.len(), 2);
        assert_eq!(settings.speaker("A"), SpeakerSettings::default());
    }

    #[test]
    fn speaker_without_name_is_skipped() {
        let (settings, warnings) = parse("[speaker]\ndelay_ms = 10\n");
        assert!(settings.speakers.is_empty());
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn accepts_windows_line_endings_and_no_spaces() {
        let (settings, warnings) = parse("[speaker]\r\nname=A\r\ndelay_ms=15\r\n");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(settings.speaker("A").delay_ms, 15);
    }

    #[test]
    fn save_then_load_round_trips_through_a_file() {
        let dir =
            std::env::temp_dir().join(format!("amplify-settings-test-{}", std::process::id()));
        let path = dir.join("nested").join(FILE_NAME);
        let settings = settings_with(&[("Speaker (Sony SRS-XB13)", 250, 0.6)]);
        save(&path, &settings).unwrap();
        let (loaded, warnings) = load(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert!(warnings.is_empty());
        assert_eq!(loaded, settings);
    }

    #[test]
    fn missing_file_loads_as_empty() {
        let path = std::env::temp_dir().join("amplify-settings-test-does-not-exist.txt");
        let (settings, warnings) = load(&path).unwrap();
        assert!(settings.speakers.is_empty() && warnings.is_empty());
    }
}
