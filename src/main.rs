mod audio;
#[allow(dead_code)] // shared with examples/latency_probe.rs, which uses items the app does not
mod calibrate;

mod console;
mod controller;
mod engine;
mod fanout;
mod gui;
mod level;
mod microphone;
mod profiles;
mod resample;
mod speaker;
mod sync;

use std::io::BufRead;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

use audio::DeviceList;
use controller::{Controller, RunningEngine};
use engine::{
    CalibrationResult, CalibrationState, DeviceState, Engine, EngineConfig, Heard, LogLevel,
    LogLine, SpeakerConfig, SpeakerStatus, Status,
};
use profiles::Settings;

/// How often new log lines (state changes) are printed while waiting for input.
const POLL_INTERVAL: Duration = Duration::from_millis(100);
const MAX_VOLUME_PERCENT: u32 = 100;
/// Loudest test sound `c` accepts: +12 dB is about full scale; the engine clamps there.
const MAX_TEST_LEVEL_DB: f32 = 12.0;
/// Calibration progress is printed at every quarter.
const PROGRESS_STEPS: f32 = 4.0;

const USAGE: &str = "\
amplify - play your computer's audio on several speakers at once

USAGE:
  amplify
      Open the window.
  amplify list
      Show audio devices.
  amplify play --to <speaker> --to <speaker> [--source <device>] [--mic <device>] [--no-keepalive]
      Copy audio to each speaker. Names can be any unique part of the device name.
      --source defaults to the Windows default output (recorded in loopback mode).
      On macOS, pass a loopback input such as BlackHole.
      --mic: microphone for the `c` command, which lines the speakers up automatically.
      Any input, or an output recorded in loopback. Place it where you listen.
      --no-keepalive: don't keep a silent stream open on the source while recording it.";

const NO_MICROPHONE_HELP: &str = "\
To calibrate, start amplify with a microphone, for example
  amplify play --to JBL --to Sony --mic Microphone
and place the microphone where you listen. Every speaker then plays a short sweep in
turn, and amplify sets the delays so they all arrive together.";

#[cfg(not(debug_assertions))]
const COMMANDS_HELP: &str = "\
Commands (type, then Enter):
  <n> <ms>     set delay of speaker n, e.g. `1 120`
  <n> +<ms>    add delay, e.g. `2 +10`
  <n> -<ms>    remove delay, e.g. `2 -10`
  v <n> <%>    set volume of speaker n, 0 to 100, e.g. `v 1 80`
  c [dB]       calibrate the delays with the microphone (--mic); dB makes
               the test sound quieter, e.g. `c -20`
  s            show status
  q            quit";

#[cfg(debug_assertions)]
const COMMANDS_HELP: &str = "\
Commands (type, then Enter):
  <n> <ms>     set delay of speaker n, e.g. `1 120`
  <n> +<ms>    add delay, e.g. `2 +10`
  <n> -<ms>    remove delay, e.g. `2 -10`
  v <n> <%>    set volume of speaker n, 0 to 100, e.g. `v 1 80`
  c [dB]       calibrate the delays with the microphone (--mic); dB makes
               the test sound quieter, e.g. `c -20`
  s            show status
  q            quit
Debug build only:
  lose <n>     simulate losing speaker n (it reconnects)
  lose source  simulate losing the source (it reconnects)";

#[derive(Debug, PartialEq)]
struct PlayArgs {
    source: Option<String>,
    speakers: Vec<String>,
    microphone: Option<String>,
    keep_alive: bool,
}

#[derive(Debug, PartialEq)]
enum Command {
    Quit,
    Status,
    SetDelay {
        index: usize,
        ms: u32,
    },
    AdjustDelay {
        index: usize,
        delta_ms: i64,
    },
    SetVolume {
        index: usize,
        percent: u32,
    },
    /// Test sound level relative to the built-in one.
    Calibrate {
        level_db: f32,
    },
    #[cfg(debug_assertions)]
    LoseSpeaker {
        index: usize,
    },
    #[cfg(debug_assertions)]
    LoseSource,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => open_window(),
        Some("list") => {
            print_devices(&audio::list_devices()?);
            Ok(())
        }
        Some("play") => play(parse_play_args(&args[1..])?),
        _ => {
            println!("{USAGE}");
            Ok(())
        }
    }
}

/// Opens the window and returns when it is closed. Started by double-click, amplify has a
/// console window to itself and closes it; errors then go into a message box, because
/// printed text would be lost.
fn open_window() -> Result<(), String> {
    let no_console = console::close_own();
    if no_console {
        std::panic::set_hook(Box::new(|panic| {
            console::show_error(&format!("amplify hit an internal error.\n\n{panic}"));
        }));
    }
    let result = gui::run(Controller::new(
        profiles::default_path(),
        audio::list_devices,
        Box::new(start_engine),
    ));
    if no_console && let Err(e) = &result {
        console::show_error(e);
    }
    result
}

/// How the window starts a real engine.
fn start_engine(config: EngineConfig) -> Box<dyn RunningEngine> {
    Box::new(Engine::start(config))
}

fn parse_play_args(args: &[String]) -> Result<PlayArgs, String> {
    let mut play = PlayArgs {
        source: None,
        speakers: Vec::new(),
        microphone: None,
        keep_alive: true,
    };
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        let value = || format!("{flag} needs a device name");
        match flag.as_str() {
            "--to" => play.speakers.push(iter.next().ok_or_else(value)?.clone()),
            "--source" => play.source = Some(iter.next().ok_or_else(value)?.clone()),
            "--mic" => play.microphone = Some(iter.next().ok_or_else(value)?.clone()),
            "--no-keepalive" => play.keep_alive = false,
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    if play.speakers.is_empty() {
        return Err("add at least one --to <speaker>".into());
    }
    Ok(play)
}

fn print_devices(devices: &DeviceList) {
    println!("Outputs (use with --to):");
    for name in &devices.outputs {
        let marker = if Some(name) == devices.default_output.as_ref() {
            "  [default]"
        } else {
            ""
        };
        println!("  {name}{marker}");
    }
    println!("\nInputs (use with --mic or --source):");
    for name in &devices.inputs {
        println!("  {name}");
    }
}

/// Turns what the user typed into exact device names, with the same checks as before
/// the engine existed, so mistakes are reported before anything starts.
fn resolve_names(devices: &DeviceList, args: &PlayArgs) -> Result<(String, Vec<String>), String> {
    let source = match &args.source {
        Some(query) => audio::match_device_name(&devices.all(), query)?,
        None => default_source(devices)?,
    };
    let mut speakers: Vec<String> = Vec::new();
    for query in &args.speakers {
        let name = audio::match_device_name(&devices.outputs, query)?;
        if name == source {
            let other_source = match args.source {
                Some(_) => "choose a different --source",
                None => "set a different Windows default output",
            };
            return Err(format!(
                "\"{name}\" is the audio source, so it already plays the sound. \
                 Remove it from --to, or {other_source}."
            ));
        }
        if speakers.contains(&name) {
            return Err(format!("\"{name}\" is listed twice"));
        }
        speakers.push(name);
    }
    Ok((source, speakers))
}

fn default_source(devices: &DeviceList) -> Result<String, String> {
    if !cfg!(windows) {
        return Err(
            "pass --source <device>, for example a BlackHole loopback input on macOS".into(),
        );
    }
    devices
        .default_output
        .clone()
        .ok_or_else(|| "no default output device".into())
}

fn play(args: PlayArgs) -> Result<(), String> {
    let devices = audio::list_devices()?;
    let (source, speakers) = resolve_names(&devices, &args)?;
    // Any device that can be recorded, like the source.
    let microphone = match &args.microphone {
        Some(query) => Some(audio::match_device_name(&devices.all(), query)?),
        None => None,
    };
    let settings_path = profiles::default_path()?;
    let (mut settings, warnings) = profiles::load(&settings_path)?;
    for warning in warnings {
        eprintln!("warning: {}: {warning}", settings_path.display());
    }

    let engine = Engine::start(EngineConfig {
        source: Some(source.clone()),
        speakers: speakers
            .iter()
            .map(|name| {
                let saved = settings.speaker(name);
                SpeakerConfig {
                    name: name.clone(),
                    delay_ms: saved.delay_ms,
                    volume: saved.volume,
                }
            })
            .collect(),
        keep_alive: args.keep_alive,
    });

    println!("Source: {source}");
    if let Some(microphone) = &microphone {
        println!("Microphone: {microphone}");
    }
    print_delays(&engine.status());
    println!("{COMMANDS_HELP}");

    let lines = read_lines_in_background();
    let mut log_seen = 0;
    let mut calibration_seen = CalibrationSeen::default();
    let result = loop {
        match lines.recv_timeout(POLL_INTERVAL) {
            Ok(Ok(line)) => {
                let session = Session {
                    engine: &engine,
                    speaker_count: speakers.len(),
                    settings_path: &settings_path,
                    microphone: microphone.as_deref(),
                };
                if run_line(&session, &line, &mut settings, &mut log_seen) {
                    break Ok(());
                }
            }
            Ok(Err(e)) => break Err(e),
            Err(RecvTimeoutError::Timeout) => {}
            // End of input.
            Err(RecvTimeoutError::Disconnected) => break Ok(()),
        }
        let status = engine.status();
        print_new_log(&status, &mut log_seen);
        report_calibration(
            &status,
            &mut calibration_seen,
            &mut settings,
            &settings_path,
        );
    };
    engine.stop();
    result
}

/// Reads stdin on its own thread, so state changes can be printed while waiting for input.
/// The channel closes at end of input.
fn read_lines_in_background() -> Receiver<Result<String, String>> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let line = line.map_err(|e| e.to_string());
            let failed = line.is_err();
            if sender.send(line).is_err() || failed {
                return;
            }
        }
    });
    receiver
}

/// What a typed command acts on.
struct Session<'a> {
    engine: &'a Engine,
    speaker_count: usize,
    settings_path: &'a Path,
    /// Exact name of the calibration microphone (`--mic`).
    microphone: Option<&'a str>,
}

/// Runs one typed line. Returns true to quit.
fn run_line(session: &Session, line: &str, settings: &mut Settings, log_seen: &mut u64) -> bool {
    if line.trim().is_empty() {
        return false;
    }
    let Session {
        engine,
        speaker_count,
        settings_path,
        microphone,
    } = *session;
    // Exactly one `status()` per command that prints levels: reading it resets the peaks.
    let command = match parse_command(line, speaker_count) {
        Ok(command) => command,
        Err(e) => {
            println!("{e}\n{COMMANDS_HELP}");
            return false;
        }
    };
    let changes_settings = matches!(
        command,
        Command::SetDelay { .. } | Command::AdjustDelay { .. } | Command::SetVolume { .. }
    );
    if changes_settings && calibrating(engine) {
        println!("Wait for the calibration to finish (or quit to cancel it).");
        return false;
    }
    match command {
        Command::Quit => return true,
        Command::Status => print_status(&engine.status(), log_seen),
        Command::SetDelay { index, ms } => {
            engine.set_delay_ms(index, ms);
            save_speaker(engine, index, settings, settings_path);
            print_delays(&engine.status());
        }
        Command::AdjustDelay { index, delta_ms } => {
            let current = engine.status().speakers[index].delay_ms;
            engine.set_delay_ms(index, adjusted_delay(current, delta_ms));
            save_speaker(engine, index, settings, settings_path);
            print_delays(&engine.status());
        }
        Command::SetVolume { index, percent } => {
            engine.set_volume(index, percent as f32 / MAX_VOLUME_PERCENT as f32);
            save_speaker(engine, index, settings, settings_path);
            print_volume(&engine.status(), index);
        }
        Command::Calibrate { level_db } => match microphone {
            None => println!("{NO_MICROPHONE_HELP}"),
            // The engine would ignore the request.
            Some(_) if calibrating(engine) => println!("A calibration is already running."),
            Some(name) => {
                println!(
                    "Calibrating with \"{name}\": each speaker plays a short sweep in turn. \
                     Keep the room quiet."
                );
                engine.start_calibration(name.to_string(), db_to_gain(level_db));
            }
        },
        #[cfg(debug_assertions)]
        Command::LoseSpeaker { index } => engine.simulate_speaker_loss(index),
        #[cfg(debug_assertions)]
        Command::LoseSource => engine.simulate_source_loss(),
    }
    false
}

/// A delay after `+ms` or `-ms`: never below 0, and any typed number is safe to add. The
/// engine applies its own upper limit.
fn adjusted_delay(current_ms: u32, delta_ms: i64) -> u32 {
    i64::from(current_ms)
        .saturating_add(delta_ms)
        .clamp(0, i64::from(u32::MAX)) as u32
}

/// While calibrating, every delay is 0 for the measurement: changing or saving one then
/// would end up wrong.
fn calibrating(engine: &Engine) -> bool {
    matches!(
        engine.status().calibration.state,
        CalibrationState::Running { .. }
    )
}

/// Stores the speaker's current delay and volume. A failed save is reported but does
/// not stop playback.
fn save_speaker(engine: &Engine, index: usize, settings: &mut Settings, path: &Path) {
    let status = engine.status();
    remember(settings, &status.speakers[index]);
    save_settings(settings, path);
}

fn remember(settings: &mut Settings, speaker: &SpeakerStatus) {
    let saved = settings.speakers.entry(speaker.name.clone()).or_default();
    saved.delay_ms = speaker.delay_ms;
    saved.volume = speaker.volume;
}

fn save_settings(settings: &Settings, path: &Path) {
    if let Err(e) = profiles::save(path, settings) {
        eprintln!("warning: could not save settings: {e}");
    }
}

/// What has been printed about the latest calibration run.
#[derive(Default)]
struct CalibrationSeen {
    run: u64,
    /// Quarters of progress already printed.
    steps: u32,
    finished: bool,
}

/// Prints calibration progress sparingly and, once per run, the result; a finished run's
/// delays are then saved (all speakers, one save). A failure is printed by the log.
fn report_calibration(
    status: &Status,
    seen: &mut CalibrationSeen,
    settings: &mut Settings,
    path: &Path,
) {
    let calibration = &status.calibration;
    if calibration.run != seen.run {
        *seen = CalibrationSeen {
            run: calibration.run,
            ..CalibrationSeen::default()
        };
    }
    if seen.finished {
        return;
    }
    match &calibration.state {
        CalibrationState::Idle => {}
        CalibrationState::Running { progress } => {
            let steps = (progress * PROGRESS_STEPS) as u32;
            if steps > seen.steps && (steps as f32) < PROGRESS_STEPS {
                println!("Calibration: {}%", steps * 100 / PROGRESS_STEPS as u32);
                seen.steps = steps;
            }
        }
        CalibrationState::Done(result) => {
            seen.finished = true;
            print_calibration(status, result);
            for speaker in &status.speakers {
                remember(settings, speaker);
            }
            save_settings(settings, path);
            print_delays(status);
        }
        CalibrationState::Failed { .. } => seen.finished = true,
    }
}

fn print_calibration(status: &Status, result: &CalibrationResult) {
    println!("Calibration result:");
    for line in calibration_text(status, result) {
        println!("{line}");
    }
}

/// A finished calibration in words: one line per speaker, and a note when nothing was
/// applied. Shared with the window.
fn calibration_text(status: &Status, result: &CalibrationResult) -> Vec<String> {
    let mut lines = Vec::new();
    for (i, (speaker, measured)) in status.speakers.iter().zip(&result.speakers).enumerate() {
        let delay = format!(
            "delay {} -> {} ms",
            measured.old_delay_ms, measured.new_delay_ms
        );
        let line = match &measured.heard {
            Heard::Yes { latency_ms } => {
                format!(
                    "  {}. {}  latency {latency_ms:.1} ms  {delay}",
                    i + 1,
                    speaker.name
                )
            }
            Heard::No { reason } => {
                format!(
                    "  {}. {}  not heard: {reason}  {delay}",
                    i + 1,
                    speaker.name
                )
            }
        };
        lines.push(line);
    }
    if !result.applied {
        lines.push("Fewer than two speakers were heard, so every delay was kept.".into());
    }
    lines
}

fn db_to_gain(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

fn parse_command(line: &str, speaker_count: usize) -> Result<Command, String> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    match parts.as_slice() {
        ["q"] => Ok(Command::Quit),
        ["s"] => Ok(Command::Status),
        ["v", number, percent] => parse_volume(number, percent, speaker_count),
        ["c"] => Ok(Command::Calibrate { level_db: 0.0 }),
        ["c", db] => parse_level(db),
        #[cfg(debug_assertions)]
        ["lose", "source"] => Ok(Command::LoseSource),
        #[cfg(debug_assertions)]
        ["lose", number] => Ok(Command::LoseSpeaker {
            index: parse_speaker(number, speaker_count)?,
        }),
        [number, amount] => parse_delay(number, amount, speaker_count),
        _ => Err(format!("didn't understand \"{line}\"")),
    }
}

fn parse_speaker(number: &str, speaker_count: usize) -> Result<usize, String> {
    number
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=speaker_count).contains(n))
        .map(|n| n - 1)
        .ok_or_else(|| format!("speaker number must be 1 to {speaker_count}"))
}

fn parse_delay(number: &str, amount: &str, speaker_count: usize) -> Result<Command, String> {
    let index = parse_speaker(number, speaker_count)?;
    let bad_amount = || format!("\"{amount}\" is not a number of milliseconds");
    if amount.starts_with('+') || amount.starts_with('-') {
        let delta_ms = amount.parse::<i64>().map_err(|_| bad_amount())?;
        Ok(Command::AdjustDelay { index, delta_ms })
    } else {
        let ms = amount.parse::<u32>().map_err(|_| bad_amount())?;
        Ok(Command::SetDelay { index, ms })
    }
}

fn parse_level(db: &str) -> Result<Command, String> {
    db.parse::<f32>()
        .ok()
        .filter(|db| db.is_finite() && *db <= MAX_TEST_LEVEL_DB)
        .map(|level_db| Command::Calibrate { level_db })
        .ok_or_else(|| {
            format!("test sound level must be dB up to {MAX_TEST_LEVEL_DB}, e.g. `c -20`")
        })
}

fn parse_volume(number: &str, percent: &str, speaker_count: usize) -> Result<Command, String> {
    let index = parse_speaker(number, speaker_count)?;
    let percent = percent
        .parse::<u32>()
        .ok()
        .filter(|p| *p <= MAX_VOLUME_PERCENT)
        .ok_or_else(|| format!("volume must be 0 to {MAX_VOLUME_PERCENT}"))?;
    Ok(Command::SetVolume { index, percent })
}

/// The v0.1 lines, unchanged: other tools read them.
fn print_delays(status: &Status) {
    println!("Speakers:");
    for (i, s) in status.speakers.iter().enumerate() {
        println!("  {}. {}  delay {} ms", i + 1, s.name, s.delay_ms);
    }
}

fn print_volume(status: &Status, index: usize) {
    let speaker = &status.speakers[index];
    println!(
        "  {}. {}  volume {}%",
        index + 1,
        speaker.name,
        percent(speaker.volume)
    );
}

fn print_status(status: &Status, log_seen: &mut u64) {
    let source = &status.source;
    println!(
        "Source: {}  {}  {}  level {}  xruns {}",
        source.name,
        source_state_text(&source.state),
        rate_text(source.sample_rate),
        level_text(source.peak),
        source.xruns
    );
    println!("Speakers:");
    for (i, s) in status.speakers.iter().enumerate() {
        println!(
            "  {}. {}  delay {} ms  volume {}%  {}  {}  level {}  buffered {:.0} ms  xruns {}",
            i + 1,
            s.name,
            s.delay_ms,
            percent(s.volume),
            state_text(&s.state),
            rate_text(s.sample_rate),
            level_text(s.peak),
            s.buffered_ms,
            s.xruns
        );
    }
    print_new_log(status, log_seen);
}

fn print_new_log(status: &Status, log_seen: &mut u64) {
    let already_shown = *log_seen;
    for line in status.log.iter().filter(|l| l.seq > already_shown) {
        println!("{}", log_text(line));
        *log_seen = line.seq;
    }
}

/// One engine log line, marked when it is a warning or an error. Shared with the window.
fn log_text(line: &LogLine) -> String {
    match line.level {
        LogLevel::Info => line.text.to_string(),
        LogLevel::Warning => format!("warning: {}", line.text),
        LogLevel::Error => format!("error: {}", line.text),
    }
}

fn percent(volume: f32) -> u32 {
    (volume * MAX_VOLUME_PERCENT as f32).round() as u32
}

/// The engine has one "running" state; for the source that means recording. Shared with
/// the window.
fn source_state_text(state: &DeviceState) -> String {
    match state {
        DeviceState::Playing => "recording".into(),
        other => state_text(other),
    }
}

/// Shared with the window.
fn state_text(state: &DeviceState) -> String {
    match state {
        DeviceState::Connecting => "connecting".into(),
        DeviceState::Playing => "playing".into(),
        DeviceState::Reconnecting { reason } => format!("reconnecting ({reason})"),
        DeviceState::Failed { reason } => format!("failed ({reason})"),
    }
}

fn rate_text(sample_rate: Option<u32>) -> String {
    sample_rate.map_or_else(|| "- Hz".into(), |rate| format!("{rate} Hz"))
}

/// Peak in dB below full scale.
fn level_text(peak: f32) -> String {
    if peak <= 0.0 {
        return "-inf dB".into();
    }
    format!("{:.1} dB", 20.0 * peak.log10())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn devices() -> DeviceList {
        DeviceList {
            outputs: args(&[
                "Speakers (Realtek(R) Audio)",
                "Headphones (JBL Flip 6)",
                "Headphones (Sony SRS-XB13)",
            ]),
            inputs: args(&["Microphone (Realtek(R) Audio)"]),
            default_output: Some("Speakers (Realtek(R) Audio)".into()),
        }
    }

    fn play_args(source: Option<&str>, speakers: &[&str]) -> PlayArgs {
        PlayArgs {
            source: source.map(str::to_string),
            speakers: args(speakers),
            microphone: None,
            keep_alive: true,
        }
    }

    #[test]
    fn parses_set_and_adjust_commands() {
        assert_eq!(
            parse_command("1 120", 2),
            Ok(Command::SetDelay { index: 0, ms: 120 })
        );
        assert_eq!(
            parse_command("2 +10", 2),
            Ok(Command::AdjustDelay {
                index: 1,
                delta_ms: 10
            })
        );
        assert_eq!(
            parse_command("2 -15", 2),
            Ok(Command::AdjustDelay {
                index: 1,
                delta_ms: -15
            })
        );
        assert_eq!(parse_command(" q ", 2), Ok(Command::Quit));
    }

    #[test]
    fn relative_delay_stays_in_range_for_any_number() {
        assert_eq!(adjusted_delay(100, 20), 120);
        assert_eq!(adjusted_delay(100, -20), 80);
        assert_eq!(adjusted_delay(100, -200), 0);
        assert_eq!(adjusted_delay(100, i64::MAX), u32::MAX);
        assert_eq!(adjusted_delay(100, i64::MIN), 0);
    }

    #[test]
    fn rejects_bad_commands() {
        assert!(parse_command("3 100", 2).is_err());
        assert!(parse_command("0 100", 2).is_err());
        assert!(parse_command("1 abc", 2).is_err());
        assert!(parse_command("1", 2).is_err());
        assert!(parse_command("x", 2).is_err());
    }

    #[test]
    fn parses_volume_and_status_commands() {
        assert_eq!(
            parse_command("v 2 80", 2),
            Ok(Command::SetVolume {
                index: 1,
                percent: 80
            })
        );
        assert_eq!(parse_command("s", 2), Ok(Command::Status));
    }

    #[test]
    fn parses_calibrate_command() {
        assert_eq!(
            parse_command("c", 2),
            Ok(Command::Calibrate { level_db: 0.0 })
        );
        assert_eq!(
            parse_command("c -40", 2),
            Ok(Command::Calibrate { level_db: -40.0 })
        );
        assert!(parse_command("c loud", 2).is_err());
        assert!(parse_command("c 20", 2).is_err());
        assert!((db_to_gain(-20.0) - 0.1).abs() < 1e-6);
        assert_eq!(db_to_gain(0.0), 1.0);
    }

    #[test]
    fn mic_option_takes_a_device() {
        let play = parse_play_args(&args(&["--to", "JBL", "--mic", "USB"])).unwrap();
        assert_eq!(play.microphone.as_deref(), Some("USB"));
        assert!(parse_play_args(&args(&["--to", "JBL", "--mic"])).is_err());
    }

    #[test]
    fn rejects_bad_volume() {
        assert!(parse_command("v 1 101", 2).is_err());
        assert!(parse_command("v 1 -5", 2).is_err());
        assert!(parse_command("v 3 50", 2).is_err());
        assert!(parse_command("v 1", 2).is_err());
    }

    #[cfg(debug_assertions)]
    #[test]
    fn parses_debug_loss_commands() {
        assert_eq!(
            parse_command("lose 2", 2),
            Ok(Command::LoseSpeaker { index: 1 })
        );
        assert_eq!(parse_command("lose source", 2), Ok(Command::LoseSource));
        assert!(parse_command("lose 3", 2).is_err());
    }

    #[test]
    fn play_args_need_a_speaker() {
        assert!(parse_play_args(&args(&[])).is_err());
        assert!(parse_play_args(&args(&["--to"])).is_err());
        let play = parse_play_args(&args(&["--to", "JBL", "--source", "BlackHole"])).unwrap();
        assert_eq!(play, play_args(Some("BlackHole"), &["JBL"]));
    }

    #[test]
    fn keep_alive_is_on_unless_switched_off() {
        assert!(parse_play_args(&args(&["--to", "JBL"])).unwrap().keep_alive);
        let play = parse_play_args(&args(&["--no-keepalive", "--to", "JBL"])).unwrap();
        assert!(!play.keep_alive);
    }

    #[test]
    fn rejects_unknown_option() {
        let error = parse_play_args(&args(&["--to", "JBL", "--loud"])).unwrap_err();
        assert!(error.starts_with("unknown option --loud"));
    }

    #[cfg(windows)]
    #[test]
    fn source_defaults_to_the_default_output() {
        let (source, speakers) =
            resolve_names(&devices(), &play_args(None, &["jbl", "sony"])).unwrap();
        assert_eq!(source, "Speakers (Realtek(R) Audio)");
        assert_eq!(
            speakers,
            ["Headphones (JBL Flip 6)", "Headphones (Sony SRS-XB13)"]
        );
    }

    #[test]
    fn source_can_be_an_input() {
        let (source, _) =
            resolve_names(&devices(), &play_args(Some("microphone"), &["jbl"])).unwrap();
        assert_eq!(source, "Microphone (Realtek(R) Audio)");
    }

    #[test]
    fn speaker_must_be_an_output() {
        assert!(resolve_names(&devices(), &play_args(Some("jbl"), &["microphone"])).is_err());
    }

    #[test]
    fn refuses_the_source_as_a_speaker() {
        let error =
            resolve_names(&devices(), &play_args(Some("Speakers"), &["Speakers"])).unwrap_err();
        assert!(error.contains("is the audio source"), "{error}");
        assert!(error.contains("a different --source"), "{error}");
    }

    #[cfg(windows)]
    #[test]
    fn refusing_the_default_output_as_a_speaker_names_the_windows_setting() {
        let error = resolve_names(&devices(), &play_args(None, &["Speakers"])).unwrap_err();
        assert!(error.contains("is the audio source"), "{error}");
        assert!(error.contains("Windows default output"), "{error}");
    }

    #[test]
    fn refuses_a_speaker_listed_twice() {
        let error =
            resolve_names(&devices(), &play_args(Some("Speakers"), &["JBL", "flip"])).unwrap_err();
        assert_eq!(error, "\"Headphones (JBL Flip 6)\" is listed twice");
    }

    #[test]
    fn saving_a_delay_keeps_the_window_settings() {
        let dir = std::env::temp_dir().join(format!("amplify-cli-save-{}", std::process::id()));
        let path = dir.join("settings.txt");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            "source = Speakers (Realtek(R) Audio)\n\
             microphone = Microphone (Realtek(R) Audio)\n\
             [speaker]\nname = Headphones (JBL Flip 6)\nenabled = true\n",
        )
        .unwrap();
        let (mut settings, _) = profiles::load(&path).unwrap();
        let speaker = SpeakerStatus {
            name: "Headphones (JBL Flip 6)".into(),
            state: DeviceState::Playing,
            sample_rate: Some(48_000),
            delay_ms: 120,
            volume: 0.5,
            peak: 0.0,
            buffered_ms: 0.0,
            xruns: 0,
        };
        remember(&mut settings, &speaker);
        save_settings(&settings, &path);
        let (loaded, warnings) = profiles::load(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(
            loaded.source.as_deref(),
            Some("Speakers (Realtek(R) Audio)")
        );
        assert_eq!(
            loaded.microphone.as_deref(),
            Some("Microphone (Realtek(R) Audio)")
        );
        let saved = loaded.speaker("Headphones (JBL Flip 6)");
        assert!(saved.enabled);
        assert_eq!((saved.delay_ms, saved.volume), (120, 0.5));
    }

    #[test]
    fn level_is_shown_in_decibels() {
        assert_eq!(level_text(0.0), "-inf dB");
        assert_eq!(level_text(1.0), "0.0 dB");
        assert_eq!(level_text(0.5), "-6.0 dB");
    }
}
