#[path = "../src/calibrate.rs"]
#[allow(dead_code)]
mod calibrate;

// latency_probe: measures what an amplify binary does to timing, on real devices.
//
// The probe plays quiet markers on SOURCE, records SOURCE and TARGET in loopback, runs
// `<exe> play --source SOURCE --to TARGET` as a child, and reports per marker
// offset = TARGET arrival - SOURCE arrival on the common QPC clock.
//
// Common clock: WASAPI stamps every capture packet with the QPC time of its first frame
// (cpal `InputCallbackInfo::timestamp().capture`). Per stream the probe fits a line
// (packet start frame -> capture time) over +-5 s around each marker, within one
// uninterrupted segment, and maps the marker's sub-sample position through it.
//
// Sub-commands (details in USAGE below):
//   idle-check  loopback and render frame rates against QPC, callback timing
//   selfloop    SOURCE recorded twice, no child: arithmetic check of the pipeline
//   crosscheck  probe plays on SOURCE and TARGET itself: cross-device noise floor
//   steady      offset over minutes with the child running (wander, drift, dropouts)
//   repeat      one child, probe streams reopened per run: probe repeatability
//   gap         offset before and after a pause in SOURCE audio
//   restart     offset spread from one child start to the next
//   step        where delay changes land, how fast, and any overshoot
//
// Run (Windows, WASAPI):
//   cargo build --release --example latency_probe
//   latency_probe step --exe amplify.exe --source "Speakers" --target "Monitor" --out results
//       --steps +50,-50
// Markers stay at -60 dBFS by default and are refused above -40 dBFS. Before every run and
// child start the probe checks that TARGET is silent and stops if it is not. Children get
// their own APPDATA under --out so saved settings never touch the real ones.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, ErrorKind, FromSample, Host, SampleFormat, SizedSample, Stream, StreamConfig};

use calibrate::{Detection, NotHeard, find_arrival, sweep};

/// Markers are rendered at -60 dBFS peak: loopback is digital, so that is plenty.
const DEFAULT_LEVEL_DBFS: f64 = -60.0;
/// Hard limit: the probe refuses anything louder.
const MAX_LEVEL_DBFS: f64 = -40.0;
/// Short marker: v0.1 time-stretches by up to 0.5 % while correcting, which shifts a sweep's
/// correlation peak in proportion to its length (0.06 ms for 20 ms, 0.6 ms for 200 ms).
const MARKER_SECONDS: f64 = 0.02;
/// Detection window per `find_arrival` call.
const SEARCH_SECONDS: f64 = 0.5;
/// Loopback is noise-free: a real marker correlates at about 1.0.
const MIN_MARKER_CORRELATION: f64 = 0.5;
/// After a marker, skip its length plus this before looking for the next.
const MARKER_GUARD_SECONDS: f64 = 0.05;
/// Half-width of the local line fit (frame index -> QPC time) around each marker.
const FIT_HALF_WINDOW_SECONDS: f64 = 5.0;
const MIN_FIT_PACKETS: usize = 20;
/// A packet whose capture time misses the previous packet's end by more than this starts a
/// new segment (stall, lost data). About half a 10 ms period.
const SEGMENT_BREAK_SECONDS: f64 = 0.005;
/// A TARGET marker pairs with the SOURCE marker it follows, allowing this much before it
/// (the self-loop gives offsets around 0).
const PAIR_EARLY_SECONDS: f64 = 0.1;
/// Callback intervals shorter than this count as a burst (back-to-back delivery).
const BURST_SECONDS: f64 = 0.001;
/// Markers start this long after the render stream opens.
const RENDER_LEAD_SECONDS: f64 = 0.5;
/// Time given to the child to start and fill its buffers before measuring.
const CHILD_WARMUP_SECONDS: f64 = 8.0;
const CHILD_QUIT_TIMEOUT: Duration = Duration::from_secs(5);
/// "Settled" means within this of the final value for `SETTLED_RUN` markers in a row.
const SETTLED_MS: f64 = 0.5;
const SETTLED_RUN: usize = 5;
/// Final value after a step or gap: mean of this many last markers.
const FINAL_MARKERS: usize = 15;
const POLL: Duration = Duration::from_millis(20);
/// The target must be this quiet before every run and child start (-80 dBFS): louder means
/// someone is listening to it, or something would spoil the measurement.
const SILENT_PEAK: f32 = 1e-4;
const SILENCE_CHECK_SECONDS: f64 = 1.0;
const SILENCE_ATTEMPTS: usize = 5;
const SILENCE_RETRY_WAIT: Duration = Duration::from_secs(10);
/// How often `--status-command` goes to the child.
const STATUS_EVERY: Duration = Duration::from_secs(30);
const DETECT_EVERY: Duration = Duration::from_millis(250);
const PAIR_EVERY: Duration = Duration::from_secs(5);

const USAGE: &str = "\
latency_probe - measure what an amplify binary does to timing

USAGE: latency_probe <scenario> --out <dir> [options]

Scenarios:
  idle-check   loopback frame rates with nothing rendering, then with silent render streams;
               callback statistics for SOURCE/TARGET loopback and rendering
  selfloop     two loopback recordings of SOURCE (no child): detection and fit check
  crosscheck   the probe plays markers on SOURCE and TARGET itself (no child): the
               cross-device noise floor (scatter around the clock-drift line)
  steady       markers every --period-ms for --minutes with the child running
  repeat       --runs short runs of --measure-s against one child, reopening the probe's
               loopback streams each time
  gap          steady --before-s, stop rendering to SOURCE for --gap-s, resume for --after-s
  restart      --restarts times: start child, measure --measure-s, quit child
  step         send each delay change in --steps, wait --settle-s after each

Options:
  --out <dir>          folder for CSV, summary and child log (required)
  --label <name>       file name prefix (default: scenario name)
  --exe <path>         amplify binary (required except idle-check, selfloop and crosscheck)
  --source <name>      output device whose loopback amplify records, e.g. \"Speakers\" (required)
  --target <name>      output device amplify plays to, e.g. \"Monitor\" (required except selfloop)
  --allow-default-target
                       allow the Windows default output as target (refused otherwise). The
                       probe still checks before every run and child start that the target
                       is silent (peak below -80 dBFS) and stops if it is not
  --child-arg <arg>    extra argument for `amplify play`, repeatable (e.g. --no-keepalive)
  --status-command <c> send this line to the child every 30 s and before quitting, so its
                       status output lands in the child log (e.g. s)
  --level-dbfs <x>     marker peak, default -60, refused above -40
  --period-ms <n>      marker interval, default 1000
  --minutes <x>        steady and selfloop length, default 1
  --phase-s <x>        idle-check phase length, default 10
  --measure-s <x>      repeat/restart measuring time, default 20
  --runs <n>           repeat runs, default 5
  --restarts <n>       restart count, default 10
  --gap-s <x>          gap length, default 5
  --before-s <x>       gap: steady time before, default 60
  --after-s <x>        gap: time after, default 60
  --steps <list>       step: commands for speaker 1, default +50 (e.g. +50,-50,+10,+300)
  --settle-s <x>       step: time after each command, default 90
  --timestamps <kind>  capture (default) or callback: which cpal time the clock fit uses";

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let options = parse_args(&args)?;
    fs::create_dir_all(&options.out).map_err(|e| format!("{}: {e}", options.out.display()))?;
    let host = cpal::default_host();
    let devices = Devices::find(&host, &options)?;
    let mut report = Report::create(&options)?;
    report.line(format!(
        "scenario {} ({})",
        options.scenario.name(),
        options.label
    ));
    report.line(format!("source: {}", devices.source));
    report.line(format!("target: {}", devices.target_label()));
    if let Some(target) = &devices.target {
        wait_for_silence(target)?;
    }
    match options.scenario {
        Scenario::IdleCheck => idle_check(&options, &devices, &mut report),
        Scenario::SelfLoop => self_loop(&options, &devices, &mut report),
        Scenario::CrossCheck => cross_check(&options, &devices, &mut report),
        Scenario::Steady => steady(&options, &devices, &mut report),
        Scenario::Repeat => repeat(&options, &devices, &mut report),
        Scenario::Gap => gap(&options, &devices, &mut report),
        Scenario::Restart => restart(&options, &devices, &mut report),
        Scenario::Step => step(&options, &devices, &mut report),
    }
}

// ---------------------------------------------------------------------------------------------
// Command line

#[derive(Clone, Copy, PartialEq)]
enum Scenario {
    IdleCheck,
    SelfLoop,
    CrossCheck,
    Steady,
    Repeat,
    Gap,
    Restart,
    Step,
}

impl Scenario {
    fn parse(name: &str) -> Result<Self, String> {
        Ok(match name {
            "idle-check" => Self::IdleCheck,
            "selfloop" => Self::SelfLoop,
            "crosscheck" => Self::CrossCheck,
            "steady" => Self::Steady,
            "repeat" => Self::Repeat,
            "gap" => Self::Gap,
            "restart" => Self::Restart,
            "step" => Self::Step,
            other => return Err(format!("unknown scenario \"{other}\"\n\n{USAGE}")),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::IdleCheck => "idle-check",
            Self::SelfLoop => "selfloop",
            Self::CrossCheck => "crosscheck",
            Self::Steady => "steady",
            Self::Repeat => "repeat",
            Self::Gap => "gap",
            Self::Restart => "restart",
            Self::Step => "step",
        }
    }

    fn needs_child(self) -> bool {
        !matches!(self, Self::IdleCheck | Self::SelfLoop | Self::CrossCheck)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum TimestampKind {
    Capture,
    Callback,
}

struct Options {
    scenario: Scenario,
    out: PathBuf,
    label: String,
    exe: Option<PathBuf>,
    source: String,
    target: String,
    allow_default_target: bool,
    child_args: Vec<String>,
    status_command: Option<String>,
    level: f32,
    period_s: f64,
    minutes: f64,
    phase_s: f64,
    measure_s: f64,
    runs: usize,
    restarts: usize,
    gap_s: f64,
    before_s: f64,
    after_s: f64,
    steps: Vec<i64>,
    settle_s: f64,
    timestamps: TimestampKind,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let Some(scenario) = args.first() else {
        return Err(USAGE.into());
    };
    let scenario = Scenario::parse(scenario)?;
    let mut options = Options {
        scenario,
        out: PathBuf::new(),
        label: scenario.name().to_string(),
        exe: None,
        source: String::new(),
        target: String::new(),
        allow_default_target: false,
        child_args: Vec::new(),
        status_command: None,
        level: level_from_dbfs(DEFAULT_LEVEL_DBFS)?,
        period_s: 1.0,
        minutes: 1.0,
        phase_s: 10.0,
        measure_s: 20.0,
        runs: 5,
        restarts: 10,
        gap_s: 5.0,
        before_s: 60.0,
        after_s: 60.0,
        steps: vec![50],
        settle_s: 90.0,
        timestamps: TimestampKind::Capture,
    };
    let mut out = None;
    let mut rest = args[1..].iter();
    while let Some(flag) = rest.next() {
        if flag == "--allow-default-target" {
            options.allow_default_target = true;
            continue;
        }
        let value = rest
            .next()
            .ok_or_else(|| format!("{flag} needs a value"))?
            .as_str();
        match flag.as_str() {
            "--out" => out = Some(PathBuf::from(value)),
            "--label" => options.label = value.to_string(),
            "--exe" => options.exe = Some(PathBuf::from(value)),
            "--source" => options.source = value.to_string(),
            "--target" => options.target = value.to_string(),
            "--child-arg" => options.child_args.push(value.to_string()),
            "--status-command" => options.status_command = Some(value.to_string()),
            "--level-dbfs" => options.level = level_from_dbfs(parse_number(flag, value)?)?,
            "--period-ms" => options.period_s = parse_positive(flag, value)? / 1000.0,
            "--minutes" => options.minutes = parse_positive(flag, value)?,
            "--phase-s" => options.phase_s = parse_positive(flag, value)?,
            "--measure-s" => options.measure_s = parse_positive(flag, value)?,
            "--runs" => options.runs = parse_count(flag, value)?,
            "--restarts" => options.restarts = parse_count(flag, value)?,
            "--gap-s" => options.gap_s = parse_positive(flag, value)?,
            "--before-s" => options.before_s = parse_positive(flag, value)?,
            "--after-s" => options.after_s = parse_positive(flag, value)?,
            "--steps" => options.steps = parse_steps(value)?,
            "--settle-s" => options.settle_s = parse_positive(flag, value)?,
            "--timestamps" => {
                options.timestamps = match value {
                    "capture" => TimestampKind::Capture,
                    "callback" => TimestampKind::Callback,
                    other => return Err(format!("--timestamps: unknown kind \"{other}\"")),
                }
            }
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    options.out = out.ok_or("--out <dir> is required")?;
    if options.source.is_empty() {
        return Err("--source <device> is required".into());
    }
    if options.target.is_empty() && options.scenario != Scenario::SelfLoop {
        return Err("--target <device> is required".into());
    }
    if options.scenario.needs_child() {
        let exe = options
            .exe
            .as_ref()
            .ok_or("this scenario needs --exe <amplify binary>")?;
        if !exe.is_file() {
            return Err(format!("{}: no such file", exe.display()));
        }
    }
    let marker_room = MARKER_SECONDS + MARKER_GUARD_SECONDS + PAIR_EARLY_SECONDS;
    if options.period_s <= 2.0 * marker_room {
        return Err(format!(
            "--period-ms must be above {:.0}",
            2000.0 * marker_room
        ));
    }
    Ok(options)
}

fn level_from_dbfs(dbfs: f64) -> Result<f32, String> {
    if !dbfs.is_finite() || dbfs > MAX_LEVEL_DBFS {
        return Err(format!(
            "level {dbfs} dBFS refused: the probe never renders above {MAX_LEVEL_DBFS} dBFS"
        ));
    }
    Ok(10f64.powf(dbfs / 20.0) as f32)
}

fn parse_number(flag: &str, value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{flag}: \"{value}\" is not a number"))
}

fn parse_positive(flag: &str, value: &str) -> Result<f64, String> {
    let number = parse_number(flag, value)?;
    if number <= 0.0 {
        return Err(format!("{flag} must be positive"));
    }
    Ok(number)
}

fn parse_count(flag: &str, value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("{flag}: \"{value}\" is not a positive whole number"))
}

/// "+50,-50,+10" -> [50, -50, 10]. Each must carry a sign: they are relative changes.
fn parse_steps(value: &str) -> Result<Vec<i64>, String> {
    value
        .split(',')
        .map(|step| {
            let step = step.trim();
            if !(step.starts_with('+') || step.starts_with('-')) {
                return Err(format!("--steps: \"{step}\" needs a + or - sign"));
            }
            step.parse::<i64>()
                .map_err(|_| format!("--steps: \"{step}\" is not a whole number of ms"))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Devices

struct Devices {
    source: String,
    source_device: Device,
    /// `None` for the self-loop, and for idle-check when TARGET is not present.
    target: Option<Target>,
}

struct Target {
    name: String,
    device: Device,
}

impl Devices {
    /// Finds SOURCE and TARGET and enforces the safety rules: never the default output (the
    /// owner listens there), never a source that is also a target.
    fn find(host: &Host, options: &Options) -> Result<Self, String> {
        let outputs: Vec<Device> = host.output_devices().map_err(|e| e.to_string())?.collect();
        let default = host.default_output_device().map(|d| d.to_string());
        let refuse_default = |name: &String| {
            if Some(name) == default.as_ref() {
                return Err(format!(
                    "\"{name}\" is the default output; the probe refuses it (as target only with --allow-default-target)"
                ));
            }
            Ok(())
        };
        let source_device = find_device(&outputs, &options.source)?;
        let source = source_device.to_string();
        refuse_default(&source)?;
        let target = match (options.scenario, find_device(&outputs, &options.target)) {
            (Scenario::SelfLoop, _) => None,
            (Scenario::IdleCheck, Err(e)) => {
                eprintln!("TARGET not present ({e}); idle-check covers SOURCE only");
                None
            }
            (_, Err(e)) => return Err(format!("TARGET: {e}")),
            (_, Ok(device)) => Some(Target {
                name: device.to_string(),
                device,
            }),
        };
        if let Some(target) = &target {
            // The default output is what the owner listens to. As target it is
            // allowed only on request, and every run first checks it is silent.
            if !options.allow_default_target {
                refuse_default(&target.name)?;
            }
            if target.name == source {
                return Err(format!(
                    "source and target are both \"{source}\"; the probe refuses a source that is also a target"
                ));
            }
        }
        Ok(Self {
            source,
            source_device,
            target,
        })
    }

    fn target(&self) -> Result<&Target, String> {
        self.target
            .as_ref()
            .ok_or_else(|| "TARGET is not present".to_string())
    }

    fn target_label(&self) -> &str {
        self.target.as_ref().map_or("(none)", |t| t.name.as_str())
    }
}

fn find_device(devices: &[Device], query: &str) -> Result<Device, String> {
    let query_lower = query.to_lowercase();
    if let Some(device) = devices
        .iter()
        .find(|d| d.to_string().to_lowercase() == query_lower)
    {
        return Ok(device.clone());
    }
    let matches: Vec<&Device> = devices
        .iter()
        .filter(|d| d.to_string().to_lowercase().contains(&query_lower))
        .collect();
    match matches.as_slice() {
        [device] => Ok((*device).clone()),
        [] => Err(format!("no output device matches \"{query}\"")),
        _ => Err(format!("\"{query}\" matches several devices")),
    }
}

// ---------------------------------------------------------------------------------------------
// Streams: everything the callbacks report goes through one channel to the main thread.

enum Event {
    /// One capture packet. `delivered` is when the callback ran: cpal's own `callback`
    /// stamp on WASAPI loopback is the engine's last position update, not the call time.
    Packet {
        track: usize,
        capture_ns: u64,
        delivered: Instant,
        samples: Vec<f32>,
    },
    Rendered {
        output: usize,
        frames: u32,
        delivered: Instant,
        callback_ns: u64,
        playback_ns: u64,
    },
    StreamError {
        track: Option<usize>,
        xrun: bool,
        /// The device is gone or the stream is dead: the run cannot continue.
        fatal: bool,
        text: String,
    },
}

fn is_fatal(kind: ErrorKind) -> bool {
    matches!(
        kind,
        ErrorKind::DeviceNotAvailable | ErrorKind::StreamInvalidated
    )
}

fn nanos_to_seconds(nanos: u128) -> f64 {
    nanos as f64 * 1e-9
}

fn open_loopback(
    device: &Device,
    track: usize,
    events: &Sender<Event>,
) -> Result<(Stream, f64), String> {
    let config = device
        .default_output_config()
        .map_err(|e| format!("{device}: {e}"))?;
    let rate = config.sample_rate() as f64;
    let stream_config = config.config();
    let stream = match config.sample_format() {
        SampleFormat::F32 => build_loopback::<f32>(device, stream_config, track, events.clone()),
        SampleFormat::I16 => build_loopback::<i16>(device, stream_config, track, events.clone()),
        SampleFormat::I32 => build_loopback::<i32>(device, stream_config, track, events.clone()),
        other => Err(format!("{device}: unsupported sample format {other:?}")),
    }?;
    stream.play().map_err(|e| format!("{device}: {e}"))?;
    Ok((stream, rate))
}

fn build_loopback<T>(
    device: &Device,
    config: StreamConfig,
    track: usize,
    events: Sender<Event>,
) -> Result<Stream, String>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    let error_events = events.clone();
    device
        .build_input_stream::<T, _, _>(
            config,
            move |data: &[T], info: &cpal::InputCallbackInfo| {
                let delivered = Instant::now();
                let stamp = info.timestamp();
                let samples = data
                    .chunks(channels)
                    .map(|frame| {
                        frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() / channels as f32
                    })
                    .collect();
                // A send only fails once the main thread has stopped listening (shutting down).
                let _ = events.send(Event::Packet {
                    track,
                    capture_ns: stamp.capture.as_nanos() as u64,
                    delivered,
                    samples,
                });
            },
            move |e| {
                let _ = error_events.send(Event::StreamError {
                    track: Some(track),
                    xrun: e.kind() == ErrorKind::Xrun,
                    fatal: is_fatal(e.kind()),
                    text: e.to_string(),
                });
            },
            None,
        )
        .map_err(|e| format!("{device}: {e}"))
}

/// What the render stream plays: `marker` every `period` frames, starting at `first`.
struct Schedule {
    marker: Vec<f32>,
    period: u64,
    first: u64,
}

impl Schedule {
    fn markers(rate: f64, level: f32, period_s: f64) -> Self {
        let marker = sweep(rate, MARKER_SECONDS, level);
        let peak = marker.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(
            peak <= level_from_dbfs(MAX_LEVEL_DBFS).expect("limit is valid"),
            "marker peak {peak} above the level limit"
        );
        Self {
            marker,
            period: (period_s * rate).round() as u64,
            first: (RENDER_LEAD_SECONDS * rate) as u64,
        }
    }

    fn silence() -> Self {
        Self {
            marker: Vec::new(),
            period: 1,
            first: 0,
        }
    }

    fn sample(&self, frame: u64) -> f32 {
        if frame < self.first {
            return 0.0;
        }
        let offset = (frame - self.first) % self.period;
        self.marker.get(offset as usize).copied().unwrap_or(0.0)
    }
}

/// Output ids for render statistics.
const RENDER_SOURCE: usize = 0;
const RENDER_TARGET: usize = 1;

fn open_render(
    device: &Device,
    output: usize,
    schedule: Schedule,
    events: &Sender<Event>,
) -> Result<Stream, String> {
    let config = device
        .default_output_config()
        .map_err(|e| format!("{device}: {e}"))?;
    let stream_config = config.config();
    let stream = match config.sample_format() {
        SampleFormat::F32 => {
            build_render::<f32>(device, stream_config, output, schedule, events.clone())
        }
        SampleFormat::I16 => {
            build_render::<i16>(device, stream_config, output, schedule, events.clone())
        }
        SampleFormat::I32 => {
            build_render::<i32>(device, stream_config, output, schedule, events.clone())
        }
        other => Err(format!("{device}: unsupported sample format {other:?}")),
    }?;
    stream.play().map_err(|e| format!("{device}: {e}"))?;
    Ok(stream)
}

fn render_rate(device: &Device) -> Result<f64, String> {
    let config = device
        .default_output_config()
        .map_err(|e| format!("{device}: {e}"))?;
    Ok(config.sample_rate() as f64)
}

fn build_render<T>(
    device: &Device,
    config: StreamConfig,
    output: usize,
    schedule: Schedule,
    events: Sender<Event>,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let error_events = events.clone();
    let mut frame_index: u64 = 0;
    device
        .build_output_stream::<T, _, _>(
            config,
            move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
                let delivered = Instant::now();
                let stamp = info.timestamp();
                let frames = data.len() / channels;
                for frame in data.chunks_mut(channels) {
                    let value = T::from_sample(schedule.sample(frame_index));
                    frame.fill(value);
                    frame_index += 1;
                }
                let _ = events.send(Event::Rendered {
                    output,
                    frames: frames as u32,
                    delivered,
                    callback_ns: stamp.callback.as_nanos() as u64,
                    playback_ns: stamp.playback.as_nanos() as u64,
                });
            },
            move |e| {
                let _ = error_events.send(Event::StreamError {
                    track: None,
                    xrun: e.kind() == ErrorKind::Xrun,
                    fatal: is_fatal(e.kind()),
                    text: e.to_string(),
                });
            },
            None,
        )
        .map_err(|e| format!("{device}: {e}"))
}

// ---------------------------------------------------------------------------------------------
// Track: one loopback recording, its packet timeline and the markers found in it.

#[derive(Clone, Copy)]
struct Packet {
    start: u64,
    frames: u32,
    capture_s: f64,
    callback_s: f64,
    segment: u32,
}

#[derive(Clone, Copy)]
struct Found {
    position: f64,
    correlation: f64,
}

struct Track {
    name: String,
    rate: f64,
    reference: Vec<f32>,
    packets: Vec<Packet>,
    segment: u32,
    xrun_pending: bool,
    xruns: usize,
    samples: Vec<f32>,
    /// Frame index of `samples[0]`.
    base: u64,
    received: u64,
    cursor: u64,
    found: Vec<Found>,
    rejected: usize,
    /// Largest absolute sample seen: tells silence from someone else's audio.
    peak: f32,
}

impl Track {
    fn new(name: String, rate: f64) -> Self {
        Self {
            name,
            rate,
            reference: sweep(rate, MARKER_SECONDS, 1.0),
            packets: Vec::new(),
            segment: 0,
            xrun_pending: false,
            xruns: 0,
            samples: Vec::new(),
            base: 0,
            received: 0,
            cursor: 0,
            found: Vec::new(),
            rejected: 0,
            peak: 0.0,
        }
    }

    fn push(&mut self, capture_s: f64, callback_s: f64, samples: &[f32]) {
        if let Some(last) = self.packets.last() {
            let expected = last.capture_s + last.frames as f64 / self.rate;
            if self.xrun_pending || (capture_s - expected).abs() > SEGMENT_BREAK_SECONDS {
                self.segment += 1;
            }
        }
        self.xrun_pending = false;
        self.packets.push(Packet {
            start: self.received,
            frames: samples.len() as u32,
            capture_s,
            callback_s,
            segment: self.segment,
        });
        self.peak = samples.iter().fold(self.peak, |m, s| m.max(s.abs()));
        self.samples.extend_from_slice(samples);
        self.received += samples.len() as u64;
    }

    fn mark_xrun(&mut self) {
        self.xruns += 1;
        self.xrun_pending = true;
    }

    /// Finds markers in the samples received so far, then drops samples it no longer needs.
    fn detect(&mut self) {
        let window = (SEARCH_SECONDS * self.rate) as u64;
        let span = window + self.reference.len() as u64;
        let skip = ((MARKER_SECONDS + MARKER_GUARD_SECONDS) * self.rate) as u64;
        while self.received >= self.cursor + span {
            let from = (self.cursor - self.base) as usize;
            let slice = &self.samples[from..from + span as usize];
            match find_arrival(slice, &self.reference, self.rate, 0..window as usize) {
                Detection::Heard(a) if a.correlation >= MIN_MARKER_CORRELATION => {
                    self.found.push(Found {
                        position: self.cursor as f64 + a.position,
                        correlation: a.correlation,
                    });
                    self.cursor += a.position as u64 + skip;
                }
                Detection::Heard(a) => {
                    self.rejected += 1;
                    self.cursor += a.position as u64 + 1;
                }
                // The marker straddles the window end: look again from mid-window.
                Detection::NotHeard(NotHeard::AtEdge) => self.cursor += window / 2,
                Detection::NotHeard(_) => self.cursor += window,
            }
        }
        let keep_from = (self.cursor - self.base) as usize;
        if keep_from > self.rate as usize * 10 {
            self.samples.drain(..keep_from);
            self.base = self.cursor;
        }
    }

    fn packet_time(&self, packet: &Packet, kind: TimestampKind) -> f64 {
        match kind {
            TimestampKind::Capture => packet.capture_s,
            TimestampKind::Callback => packet.callback_s,
        }
    }

    /// QPC time (s) of fractional frame `position`, from a local line fit over the packets
    /// within +-FIT_HALF_WINDOW_SECONDS in the same segment. `None` if too few packets.
    fn time_at(&self, position: f64, kind: TimestampKind) -> Option<f64> {
        let index = self
            .packets
            .partition_point(|p| p.start as f64 <= position)
            .checked_sub(1)?;
        let segment = self.packets[index].segment;
        let half = FIT_HALF_WINDOW_SECONDS * self.rate;
        let in_window =
            |p: &&Packet| p.segment == segment && (p.start as f64 - position).abs() <= half;
        let before = self.packets[..index]
            .iter()
            .rev()
            .take_while(|p| in_window(p));
        let after = self.packets[index..].iter().take_while(|p| in_window(p));
        let points: Vec<(f64, f64)> = before
            .chain(after)
            .map(|p| {
                (
                    p.start as f64 - position,
                    self.packet_time(p, kind) - self.packet_time(&self.packets[index], kind),
                )
            })
            .collect();
        if points.len() < MIN_FIT_PACKETS {
            return None;
        }
        let (intercept, _) = linear_fit(&points)?;
        Some(self.packet_time(&self.packets[index], kind) + intercept)
    }

    /// Capture time of the packet holding `position`, without a fit.
    fn rough_time(&self, position: f64) -> Option<f64> {
        let index = self
            .packets
            .partition_point(|p| p.start as f64 <= position)
            .checked_sub(1)?;
        Some(self.packets[index].capture_s)
    }

    /// QPC time of the newest packet, or 0 before any data.
    fn latest_time(&self) -> f64 {
        self.packets.last().map_or(0.0, |p| p.capture_s)
    }

    /// Measured sample rate against QPC over the longest segment (frames per second).
    fn measured_rate(&self) -> Option<f64> {
        let longest = (0..=self.segment)
            .max_by_key(|&s| self.packets.iter().filter(|p| p.segment == s).count())?;
        let points: Vec<(f64, f64)> = self
            .packets
            .iter()
            .filter(|p| p.segment == longest)
            .map(|p| (p.capture_s, p.start as f64))
            .collect();
        if points.len() < MIN_FIT_PACKETS {
            return None;
        }
        let (x0, y0) = points[0];
        let centred: Vec<(f64, f64)> = points.iter().map(|(x, y)| (x - x0, y - y0)).collect();
        linear_fit(&centred).map(|(_, slope)| slope)
    }
}

/// Least squares y = a + b x. `None` if x does not vary.
fn linear_fit(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    let n = points.len() as f64;
    let mean_x = points.iter().map(|p| p.0).sum::<f64>() / n;
    let mean_y = points.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx: f64 = points.iter().map(|p| (p.0 - mean_x).powi(2)).sum();
    if sxx <= 0.0 {
        return None;
    }
    let sxy: f64 = points.iter().map(|p| (p.0 - mean_x) * (p.1 - mean_y)).sum();
    let slope = sxy / sxx;
    Some((mean_y - slope * mean_x, slope))
}

// ---------------------------------------------------------------------------------------------
// Session: open streams, pump events, pair markers into offsets.

#[derive(Clone, Copy)]
struct Rendered {
    frames: u32,
    /// When the callback ran, QPC seconds.
    callback_s: f64,
    /// cpal's estimate of when the block plays, minus its own callback stamp.
    playback_lead_s: f64,
}

#[derive(Clone, Copy)]
struct Offset {
    /// SOURCE arrival, QPC seconds.
    time_s: f64,
    offset_ms: f64,
}

struct Session<'a> {
    devices: &'a Devices,
    options: &'a Options,
    events_tx: Sender<Event>,
    events_rx: Receiver<Event>,
    tracks: Vec<Track>,
    loopbacks: Vec<Stream>,
    render: Option<Stream>,
    target_render: Option<Stream>,
    /// Render callbacks per output (RENDER_SOURCE, RENDER_TARGET).
    rendered: [Vec<Rendered>; 2],
    render_errors: Vec<String>,
    stream_errors: Vec<String>,
    fatal: Option<String>,
    offsets: Vec<Offset>,
    next_source: usize,
    next_target: usize,
    unpaired: usize,
    csv: BufWriter<File>,
    /// (Instant, QPC seconds) read together; see `anchor_clock`.
    clock: Option<(Instant, f64)>,
    start_s: f64,
    last_detect: Instant,
    last_pair: Instant,
}

/// Which device the second track records.
#[derive(Clone, Copy, PartialEq)]
enum SecondTrack {
    Target,
    SourceAgain,
}

impl<'a> Session<'a> {
    fn new(devices: &'a Devices, options: &'a Options) -> Result<Self, String> {
        let (events_tx, events_rx) = mpsc::channel();
        let path = options.out.join(format!("{}.csv", options.label));
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut csv = BufWriter::new(file);
        writeln!(
            csv,
            "t_s,offset_ms,source_pos,target_pos,source_corr,target_corr"
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            devices,
            options,
            events_tx,
            events_rx,
            tracks: Vec::new(),
            loopbacks: Vec::new(),
            render: None,
            target_render: None,
            rendered: [Vec::new(), Vec::new()],
            render_errors: Vec::new(),
            stream_errors: Vec::new(),
            fatal: None,
            offsets: Vec::new(),
            next_source: 0,
            next_target: 0,
            unpaired: 0,
            csv,
            clock: None,
            start_s: 0.0,
            last_detect: Instant::now(),
            last_pair: Instant::now(),
        })
    }

    fn open_loopbacks(&mut self, second: SecondTrack) -> Result<(), String> {
        let devices = self.devices;
        let (source_stream, source_rate) =
            open_loopback(&devices.source_device, 0, &self.events_tx)?;
        let (second_device, second_name) = match second {
            SecondTrack::Target => {
                let target = devices.target()?;
                (&target.device, target.name.clone())
            }
            SecondTrack::SourceAgain => {
                (&devices.source_device, format!("{} (2nd)", devices.source))
            }
        };
        let (second_stream, second_rate) = open_loopback(second_device, 1, &self.events_tx)?;
        self.tracks = vec![
            Track::new(devices.source.clone(), source_rate),
            Track::new(second_name, second_rate),
        ];
        self.next_source = 0;
        self.next_target = 0;
        self.loopbacks = vec![source_stream, second_stream];
        self.anchor_clock();
        Ok(())
    }

    /// Pairs `Instant` with QPC once a stream exists. On Windows both read the same counter,
    /// so the pair converts callback `Instant`s to QPC seconds to within a microsecond.
    fn anchor_clock(&mut self) {
        if self.clock.is_some() {
            return;
        }
        let instant = Instant::now();
        let qpc = self.now_s();
        self.clock = Some((instant, qpc));
        self.start_s = qpc;
    }

    fn instant_to_qpc(&self, t: Instant) -> f64 {
        let (anchor, qpc) = self
            .clock
            .expect("clock is anchored when the first stream opens");
        match t.checked_duration_since(anchor) {
            Some(after) => qpc + after.as_secs_f64(),
            None => qpc - anchor.duration_since(t).as_secs_f64(),
        }
    }

    /// Closes the loopback streams, then finishes detection and pairing.
    fn close_loopbacks(&mut self) -> Result<(), String> {
        // Dropping a stream joins its thread, so after this no packet can reach new tracks.
        self.loopbacks.clear();
        self.drain_events();
        for track in &mut self.tracks {
            track.detect();
        }
        self.pair(true)
    }

    fn start_markers(&mut self) -> Result<(), String> {
        let device = &self.devices.source_device;
        let schedule = Schedule::markers(
            render_rate(device)?,
            self.options.level,
            self.options.period_s,
        );
        self.render = Some(open_render(
            device,
            RENDER_SOURCE,
            schedule,
            &self.events_tx,
        )?);
        self.anchor_clock();
        Ok(())
    }

    /// The probe itself plays markers on TARGET too (cross-device check, no child).
    fn start_target_markers(&mut self) -> Result<(), String> {
        let device = &self.devices.target()?.device;
        let schedule = Schedule::markers(
            render_rate(device)?,
            self.options.level,
            self.options.period_s,
        );
        self.target_render = Some(open_render(
            device,
            RENDER_TARGET,
            schedule,
            &self.events_tx,
        )?);
        Ok(())
    }

    fn stop_markers(&mut self) {
        self.render = None;
    }

    /// Current QPC time in seconds, from any open stream (all share the QPC clock).
    fn now_s(&self) -> f64 {
        let stream = self.render.as_ref().or(self.loopbacks.first());
        let stream = stream.expect("a stream is open whenever the probe asks for the time");
        nanos_to_seconds(stream.now().as_nanos())
    }

    /// Processes stream events for `seconds`, checking that the child (if any) still runs.
    fn pump(&mut self, seconds: f64, mut child: Option<&mut ChildGuard>) -> Result<(), String> {
        let end = Instant::now() + Duration::from_secs_f64(seconds);
        while Instant::now() < end {
            match self.events_rx.recv_timeout(POLL) {
                Ok(event) => self.handle(event),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err("event channel closed".into()),
            }
            self.drain_events();
            if let Some(fatal) = &self.fatal {
                // Rows paired so far are already in the CSV.
                return Err(format!(
                    "{fatal}; run stopped, CSV holds the offsets so far"
                ));
            }
            if self.last_detect.elapsed() >= DETECT_EVERY {
                self.last_detect = Instant::now();
                for track in &mut self.tracks {
                    track.detect();
                }
                if let Some(child) = child.as_deref_mut() {
                    child.check_alive()?;
                }
            }
            if self.last_pair.elapsed() >= PAIR_EVERY {
                self.last_pair = Instant::now();
                self.pair(false)?;
            }
        }
        Ok(())
    }

    fn drain_events(&mut self) {
        while let Ok(event) = self.events_rx.try_recv() {
            self.handle(event);
        }
    }

    fn handle(&mut self, event: Event) {
        match event {
            Event::Packet {
                track,
                capture_ns,
                delivered,
                samples,
            } => {
                let delivered_s = self.instant_to_qpc(delivered);
                if let Some(t) = self.tracks.get_mut(track) {
                    t.push(nanos_to_seconds(capture_ns as u128), delivered_s, &samples);
                }
            }
            Event::Rendered {
                output,
                frames,
                delivered,
                callback_ns,
                playback_ns,
            } => {
                let rendered = Rendered {
                    frames,
                    callback_s: self.instant_to_qpc(delivered),
                    playback_lead_s: (playback_ns as f64 - callback_ns as f64) * 1e-9,
                };
                self.rendered[output].push(rendered);
            }
            Event::StreamError {
                track,
                xrun,
                fatal,
                text,
            } => {
                let name = match track.and_then(|t| self.tracks.get_mut(t)) {
                    Some(t) => {
                        if xrun {
                            t.mark_xrun();
                        }
                        t.name.clone()
                    }
                    None => "render".to_string(),
                };
                let line = format!("stream error ({name}): {text}");
                if fatal && self.fatal.is_none() {
                    self.fatal = Some(line.clone());
                }
                eprintln!("{line}");
                match track {
                    Some(_) => self.stream_errors.push(line),
                    None => self.render_errors.push(line),
                }
            }
        }
    }

    /// Pairs SOURCE markers with TARGET markers, maps both to QPC time and appends offsets.
    /// Unless `final_pass`, only markers whose fit window is complete on both tracks.
    fn pair(&mut self, final_pass: bool) -> Result<(), String> {
        let [source, target] = self.tracks.as_slice() else {
            return Ok(());
        };
        let kind = self.options.timestamps;
        let wait = FIT_HALF_WINDOW_SECONDS + self.options.period_s + 1.0;
        let horizon = target.latest_time().min(source.latest_time()) - wait;
        while let Some(s) = source.found.get(self.next_source) {
            let Some(source_time) = source.time_at(s.position, kind) else {
                // Too few packets around it (segment edge): wait for more data unless it is old.
                let rough = source.rough_time(s.position).unwrap_or(f64::NEG_INFINITY);
                if final_pass || rough < horizon {
                    self.next_source += 1;
                    self.unpaired += 1;
                    continue;
                }
                break;
            };
            if !final_pass && source_time > horizon {
                break;
            }
            self.next_source += 1;
            let earliest = source_time - PAIR_EARLY_SECONDS;
            let latest = earliest + self.options.period_s;
            let mut matched = None;
            while let Some(t) = target.found.get(self.next_target) {
                let Some(target_time) = target.time_at(t.position, kind) else {
                    // Unmappable (segment edge). Skip it unless it may still get data.
                    let rough = target.rough_time(t.position).unwrap_or(f64::NEG_INFINITY);
                    if !final_pass && rough > horizon {
                        break;
                    }
                    self.next_target += 1;
                    continue;
                };
                if target_time < earliest {
                    self.next_target += 1;
                    continue;
                }
                if target_time < latest {
                    self.next_target += 1;
                    matched = Some((t, target_time));
                }
                break;
            }
            let Some((t, target_time)) = matched else {
                self.unpaired += 1;
                continue;
            };
            let offset = Offset {
                time_s: source_time,
                offset_ms: (target_time - source_time) * 1000.0,
            };
            self.offsets.push(offset);
            writeln!(
                self.csv,
                "{:.4},{:.4},{:.3},{:.3},{:.4},{:.4}",
                source_time - self.start_s,
                offset.offset_ms,
                s.position,
                t.position,
                s.correlation,
                t.correlation
            )
            .map_err(|e| e.to_string())?;
        }
        self.csv.flush().map_err(|e| e.to_string())
    }

    fn offsets_between(&self, from_s: f64, to_s: f64) -> Vec<Offset> {
        self.offsets
            .iter()
            .filter(|o| o.time_s >= from_s && o.time_s < to_s)
            .copied()
            .collect()
    }

    fn track_summary(&self, report: &mut Report) {
        for track in &self.tracks {
            let ppm = track.measured_rate().map_or("n/a".to_string(), |r| {
                format!("{:+.1} ppm", (r / track.rate - 1.0) * 1e6)
            });
            report.line(format!(
                "  track {}: {} Hz, rate vs QPC {ppm}, {} markers, {} rejected peaks, {} segments, {} xruns",
                track.name,
                track.rate,
                track.found.len(),
                track.rejected,
                track.segment + 1,
                track.xruns
            ));
            // A distorted or partly dropped marker shows up as a lower correlation.
            let correlations: Vec<f64> = track.found.iter().map(|f| f.correlation).collect();
            if !correlations.is_empty() {
                report.line(format!(
                    "    marker correlation: {}",
                    distribution(&correlations, 1.0, "")
                ));
            }
        }
        report.line(format!(
            "  paired offsets {}, unpaired source markers {}, stream errors {}, render errors {}",
            self.offsets.len(),
            self.unpaired,
            self.stream_errors.len(),
            self.render_errors.len()
        ));
    }

    /// TARGET-versus-SOURCE clock mismatch in ppm, from each track's rate against QPC.
    fn clock_mismatch_ppm(&self) -> Option<f64> {
        let [source, target] = self.tracks.as_slice() else {
            return None;
        };
        let s = source.measured_rate()? / source.rate;
        let t = target.measured_rate()? / target.rate;
        Some((t / s - 1.0) * 1e6)
    }
}

/// Records the target's loopback for a moment and fails unless it is silent. Retries a few
/// times in case a sound was just ending; never plays anything itself.
fn wait_for_silence(target: &Target) -> Result<(), String> {
    let mut peak = 0.0;
    for attempt in 1..=SILENCE_ATTEMPTS {
        peak = target_peak(&target.device)?;
        if peak <= SILENT_PEAK {
            return Ok(());
        }
        eprintln!(
            "target \"{}\" is not silent (peak {:.1} dBFS), attempt {attempt}/{SILENCE_ATTEMPTS}",
            target.name,
            20.0 * peak.log10()
        );
        if attempt < SILENCE_ATTEMPTS {
            std::thread::sleep(SILENCE_RETRY_WAIT);
        }
    }
    Err(format!(
        "target \"{}\" is still not silent (peak {:.1} dBFS, limit {:.0} dBFS); something is \
         playing on it, so the probe stops rather than disturb it",
        target.name,
        20.0 * peak.log10(),
        20.0 * SILENT_PEAK.log10()
    ))
}

/// Peak sample of the device's loopback over `SILENCE_CHECK_SECONDS`.
fn target_peak(device: &Device) -> Result<f32, String> {
    let (tx, rx) = mpsc::channel();
    // Some outputs deliver no loopback packets while nothing renders to them. Rendering
    // digital silence keeps the loopback running without changing what is audible, and
    // the loopback still contains everything other programs play on the device.
    let keep_running = open_render(device, RENDER_TARGET, Schedule::silence(), &tx)?;
    let (stream, rate) = open_loopback(device, 0, &tx)?;
    let end = Instant::now() + Duration::from_secs_f64(SILENCE_CHECK_SECONDS);
    let mut peak = 0.0f32;
    let mut frames = 0usize;
    while Instant::now() < end {
        match rx.recv_timeout(POLL) {
            Ok(Event::Packet { samples, .. }) => {
                frames += samples.len();
                peak = samples.iter().fold(peak, |p, s| p.max(s.abs()));
            }
            Ok(Event::StreamError {
                fatal: true, text, ..
            }) => return Err(text),
            Ok(_) | Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                return Err("silence check: stream closed".into());
            }
        }
    }
    drop(stream);
    drop(keep_running);
    // No data at all means we cannot tell.
    let needed = (rate * SILENCE_CHECK_SECONDS / 2.0) as usize;
    if frames < needed {
        return Err(format!(
            "silence check got {frames} frames in {SILENCE_CHECK_SECONDS} s, expected about {}; cannot tell if the target is silent",
            (rate * SILENCE_CHECK_SECONDS) as usize
        ));
    }
    Ok(peak)
}

// ---------------------------------------------------------------------------------------------
// Child process

/// The amplify child. Killed on drop unless it already quit, so no error path leaves it running.
struct ChildGuard {
    child: Child,
    stdin: Option<ChildStdin>,
    /// Line sent now and then so the child logs its status (xruns etc.).
    status: Option<String>,
    last_status: Instant,
}

impl ChildGuard {
    fn spawn(options: &Options, devices: &Devices) -> Result<Self, String> {
        let exe = options.exe.as_ref().ok_or("no --exe given")?;
        let target = devices.target()?;
        wait_for_silence(target)?;
        // Keep the owner's real settings untouched, and start every child at delay 0.
        let appdata = options.out.join("appdata");
        // v0.1 saves `delays.txt`, later builds `settings.txt`: drop whichever is there.
        let saved = appdata.join("amplify");
        if saved.exists() {
            fs::remove_dir_all(&saved).map_err(|e| format!("{}: {e}", saved.display()))?;
        }
        fs::create_dir_all(&appdata).map_err(|e| format!("{}: {e}", appdata.display()))?;
        let log_path = options.out.join(format!("{}-child.log", options.label));
        let log = File::options()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("{}: {e}", log_path.display()))?;
        let log_err = log.try_clone().map_err(|e| e.to_string())?;
        let mut child = Command::new(exe)
            .args(["play", "--source", &devices.source, "--to", &target.name])
            .args(&options.child_args)
            .env("APPDATA", &appdata)
            .stdin(Stdio::piped())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log_err))
            .spawn()
            .map_err(|e| format!("{}: {e}", exe.display()))?;
        let stdin = child.stdin.take();
        Ok(Self {
            child,
            stdin,
            status: options.status_command.clone(),
            last_status: Instant::now(),
        })
    }

    fn send(&mut self, line: &str) -> Result<(), String> {
        let stdin = self.stdin.as_mut().ok_or("child stdin is closed")?;
        writeln!(stdin, "{line}")
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("sending \"{line}\" to amplify: {e}"))
    }

    /// Checks the child still runs and sends the status command when it is due.
    fn check_alive(&mut self) -> Result<(), String> {
        if let Some(line) = self.status.clone()
            && self.last_status.elapsed() >= STATUS_EVERY
        {
            self.last_status = Instant::now();
            self.send(&line)?;
        }
        match self.child.try_wait() {
            Ok(None) => Ok(()),
            Ok(Some(status)) => Err(format!(
                "amplify exited early ({status}); see the child log"
            )),
            Err(e) => Err(format!("checking amplify: {e}")),
        }
    }

    /// Sends `q` and waits; kills the child if it does not quit in time.
    fn quit(mut self) -> Result<(), String> {
        if let Some(line) = self.status.clone() {
            self.send(&line)?;
        }
        self.send("q")?;
        self.stdin = None;
        let deadline = Instant::now() + CHILD_QUIT_TIMEOUT;
        while Instant::now() < deadline {
            if let Some(status) = self.child.try_wait().map_err(|e| e.to_string())? {
                if !status.success() {
                    return Err(format!("amplify quit with {status}; see the child log"));
                }
                return Ok(());
            }
            std::thread::sleep(POLL);
        }
        Err("amplify did not quit within 5 s; killed it".into())
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            if let Err(e) = self.child.kill() {
                eprintln!("could not kill amplify (pid {}): {e}", self.child.id());
            }
            let _ = self.child.wait();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Report

struct Report {
    file: File,
}

impl Report {
    fn create(options: &Options) -> Result<Self, String> {
        let path = options.out.join(format!("{}-summary.txt", options.label));
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self { file })
    }

    /// Prints a line and writes it to the summary file.
    fn line(&mut self, text: impl AsRef<str>) {
        println!("{}", text.as_ref());
        if let Err(e) = writeln!(self.file, "{}", text.as_ref()) {
            eprintln!("could not write summary file: {e}");
        }
    }
}

struct Stats {
    count: usize,
    mean: f64,
    std: f64,
    min: f64,
    max: f64,
}

impl Stats {
    fn of(values: &[f64]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        Some(Self {
            count: values.len(),
            mean,
            std: var.sqrt(),
            min: values.iter().copied().fold(f64::INFINITY, f64::min),
            max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        })
    }

    fn describe(&self, unit: &str) -> String {
        format!(
            "n {} mean {:.3} std {:.3} min {:.3} max {:.3} p2p {:.3} {unit}",
            self.count,
            self.mean,
            self.std,
            self.min,
            self.max,
            self.max - self.min
        )
    }
}

/// "min p50 p95 p99 max" of `values`.
fn distribution(values: &[f64], scale: f64, unit: &str) -> String {
    if values.is_empty() {
        return "no data".into();
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize] * scale;
    format!(
        "min {:.3} p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} {unit}",
        at(0.0),
        at(0.5),
        at(0.95),
        at(0.99),
        at(1.0)
    )
}

fn offset_values(offsets: &[Offset]) -> Vec<f64> {
    offsets.iter().map(|o| o.offset_ms).collect()
}

/// Offset summary plus slope (ms per minute) over time.
fn summarize_offsets(report: &mut Report, title: &str, offsets: &[Offset]) -> Option<Stats> {
    let stats = Stats::of(&offset_values(offsets));
    let Some(stats) = stats else {
        report.line(format!("{title}: no offsets"));
        return None;
    };
    let points: Vec<(f64, f64)> = offsets
        .iter()
        .map(|o| (o.time_s - offsets[0].time_s, o.offset_ms))
        .collect();
    let slope =
        linear_fit(&points).map_or("n/a".into(), |(_, b)| format!("{:+.4} ms/min", b * 60.0));
    report.line(format!("{title}: {} slope {slope}", stats.describe("ms")));
    Some(stats)
}

/// Mean and p2p per minute, to show slow wander.
fn per_minute(report: &mut Report, offsets: &[Offset]) {
    let Some(first) = offsets.first() else {
        return;
    };
    let mut minute = 0;
    loop {
        let from = first.time_s + minute as f64 * 60.0;
        let chunk: Vec<f64> = offsets
            .iter()
            .filter(|o| o.time_s >= from && o.time_s < from + 60.0)
            .map(|o| o.offset_ms)
            .collect();
        let Some(stats) = Stats::of(&chunk) else {
            break;
        };
        report.line(format!(
            "    minute {minute:>3}: mean {:.3} std {:.3} p2p {:.3} ms (n {})",
            stats.mean,
            stats.std,
            stats.max - stats.min,
            stats.count
        ));
        minute += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// Scenarios

fn idle_check(options: &Options, devices: &Devices, report: &mut Report) -> Result<(), String> {
    let phases = [
        ("A: nothing rendered by the probe", false, false),
        ("B: silent render stream on SOURCE", true, false),
        ("C: silent render streams on SOURCE and TARGET", true, true),
    ];
    // Without TARGET the second track records SOURCE again and phase C is skipped.
    let second = match devices.target {
        Some(_) => SecondTrack::Target,
        None => SecondTrack::SourceAgain,
    };
    for (title, render_source, render_target) in phases {
        if render_target && devices.target.is_none() {
            report.line(format!("--- phase {title}: skipped, TARGET not present"));
            continue;
        }
        report.line(format!("--- phase {title}, {} s", options.phase_s));
        let mut session = Session::new(devices, options)?;
        session.open_loopbacks(second)?;
        let _source_render = render_source
            .then(|| {
                let device = &devices.source_device;
                open_render(
                    device,
                    RENDER_SOURCE,
                    Schedule::silence(),
                    &session.events_tx,
                )
            })
            .transpose()?;
        let _target_render = render_target
            .then(|| {
                let device = &devices.target()?.device;
                open_render(
                    device,
                    RENDER_TARGET,
                    Schedule::silence(),
                    &session.events_tx,
                )
            })
            .transpose()?;
        let mut per_second = [Vec::new(), Vec::new()];
        let mut last = [0u64, 0u64];
        for _ in 0..options.phase_s.ceil() as usize {
            session.pump(1.0, None)?;
            for (i, track) in session.tracks.iter().enumerate() {
                per_second[i].push(track.received - last[i]);
                last[i] = track.received;
            }
        }
        for (i, track) in session.tracks.iter().enumerate() {
            report.line(format!(
                "  loopback {} frames per second: {:?}",
                track.name, per_second[i]
            ));
            capture_stats(report, track);
        }
        let outputs = [("SOURCE", render_source), ("TARGET", render_target)];
        for (output, (name, rendering)) in outputs.into_iter().enumerate() {
            if rendering {
                let device = if output == RENDER_SOURCE {
                    &devices.source_device
                } else {
                    &devices.target()?.device
                };
                let nominal = render_rate(device)?;
                render_stats(report, name, &session.rendered[output], nominal);
            }
        }
        for line in session.stream_errors.iter().chain(&session.render_errors) {
            report.line(format!("  {line}"));
        }
    }
    Ok(())
}

fn capture_stats(report: &mut Report, track: &Track) {
    let packets = &track.packets;
    if packets.len() < 2 {
        report.line(format!(
            "    {} packets: too few for statistics",
            packets.len()
        ));
        return;
    }
    let frames: Vec<f64> = packets.iter().map(|p| p.frames as f64).collect();
    let intervals: Vec<f64> = packets
        .windows(2)
        .map(|w| w[1].callback_s - w[0].callback_s)
        .collect();
    let bursts = intervals.iter().filter(|&&i| i < BURST_SECONDS).count();
    let delivery: Vec<f64> = packets
        .iter()
        .map(|p| p.callback_s - (p.capture_s + p.frames as f64 / track.rate))
        .collect();
    report.line(format!("    peak sample {:.6}", track.peak));
    // Frames per QPC second from the capture-time line, unlike the per-second counts
    // above, which depend on how long each 1 s pump really took.
    match track.measured_rate() {
        Some(rate) => report.line(format!(
            "    rate vs QPC (line fit, longest segment): {rate:.2} frames/s, {:+.1} ppm",
            (rate / track.rate - 1.0) * 1e6
        )),
        None => report.line("    rate vs QPC: n/a"),
    }
    report.line(format!(
        "    packets {}, segments {}, xruns {}",
        packets.len(),
        track.segment + 1,
        track.xruns
    ));
    report.line(format!(
        "    frames per packet: {}",
        distribution(&frames, 1.0, "frames")
    ));
    report.line(format!(
        "    callback interval: {}",
        distribution(&intervals, 1000.0, "ms")
    ));
    report.line(format!(
        "    bursts (interval < 1 ms): {bursts} of {}",
        intervals.len()
    ));
    report.line(format!(
        "    delivery delay (callback ran - end of packet capture): {}",
        distribution(&delivery, 1000.0, "ms")
    ));
    for (name, kind) in [
        ("capture", TimestampKind::Capture),
        ("callback", TimestampKind::Callback),
    ] {
        let residuals = fit_residuals(track, kind);
        report.line(format!(
            "    {name} time vs frame-index line, residual: {}",
            distribution(&residuals, 1000.0, "ms")
        ));
    }
}

/// Residual of each packet's time against one line per segment (frame index -> time).
fn fit_residuals(track: &Track, kind: TimestampKind) -> Vec<f64> {
    let mut residuals = Vec::new();
    for segment in 0..=track.segment {
        let packets: Vec<&Packet> = track
            .packets
            .iter()
            .filter(|p| p.segment == segment)
            .collect();
        let Some(first) = packets.first() else {
            continue;
        };
        let t0 = track.packet_time(first, kind);
        let points: Vec<(f64, f64)> = packets
            .iter()
            .map(|p| {
                (
                    (p.start - first.start) as f64,
                    track.packet_time(p, kind) - t0,
                )
            })
            .collect();
        if let Some((a, b)) = linear_fit(&points) {
            residuals.extend(points.iter().map(|(x, y)| y - (a + b * x)));
        }
    }
    residuals
}

fn render_stats(report: &mut Report, name: &str, rendered: &[Rendered], nominal_rate: f64) {
    let label = format!("render {name}");
    if rendered.len() < 2 {
        report.line(format!(
            "  {label}: {} callbacks, too few for statistics",
            rendered.len()
        ));
        return;
    }
    let frames: Vec<f64> = rendered.iter().map(|r| r.frames as f64).collect();
    let intervals: Vec<f64> = rendered
        .windows(2)
        .map(|w| w[1].callback_s - w[0].callback_s)
        .collect();
    let bursts = intervals.iter().filter(|&&i| i < BURST_SECONDS).count();
    let lead: Vec<f64> = rendered.iter().map(|r| r.playback_lead_s).collect();
    report.line(format!("  {label}: {} callbacks", rendered.len()));
    report.line(format!(
        "    frames per callback: {}",
        distribution(&frames, 1.0, "frames")
    ));
    report.line(format!(
        "    callback interval: {}",
        distribution(&intervals, 1000.0, "ms")
    ));
    report.line(format!(
        "    bursts (interval < 1 ms): {bursts} of {}",
        intervals.len()
    ));
    report.line(format!(
        "    playback - callback (cpal estimate): {}",
        distribution(&lead, 1000.0, "ms")
    ));
    let mut written = 0.0;
    let points: Vec<(f64, f64)> = rendered
        .iter()
        .map(|r| {
            let point = (written, r.callback_s);
            written += r.frames as f64;
            point
        })
        .collect();
    if let Some((a, b)) = linear_fit(&points) {
        // The device pulls frames at its true rate, so the slope (seconds per frame) gives
        // it against QPC; callback jitter only adds noise around the line.
        report.line(format!(
            "    render rate vs QPC (callback time vs frames written): {:.2} frames/s, {:+.1} ppm",
            1.0 / b,
            (1.0 / b / nominal_rate - 1.0) * 1e6
        ));
        let lateness: Vec<f64> = points.iter().map(|(x, y)| y - (a + b * x)).collect();
        report.line(format!(
            "    callback time vs frames-written line, residual: {}",
            distribution(&lateness, 1000.0, "ms")
        ));
    }
}

/// The probe plays markers on both SOURCE and TARGET itself (no child). The offset is a
/// constant plus clock drift; its scatter around a straight line is the cross-device noise
/// floor of the whole measurement chain.
fn cross_check(options: &Options, devices: &Devices, report: &mut Report) -> Result<(), String> {
    let mut session = Session::new(devices, options)?;
    session.open_loopbacks(SecondTrack::Target)?;
    session.start_markers()?;
    session.start_target_markers()?;
    session.pump(options.minutes * 60.0, None)?;
    session.close_loopbacks()?;
    let offsets = session.offsets.clone();
    summarize_offsets(report, "cross-check offset", &offsets);
    let points: Vec<(f64, f64)> = offsets
        .iter()
        .map(|o| (o.time_s - offsets[0].time_s, o.offset_ms))
        .collect();
    if let Some((a, b)) = linear_fit(&points) {
        let residuals: Vec<f64> = points.iter().map(|(x, y)| y - (a + b * x)).collect();
        if let Some(stats) = Stats::of(&residuals) {
            report.line(format!(
                "residual around the drift line: {}",
                stats.describe("ms")
            ));
        }
    }
    match session.clock_mismatch_ppm() {
        Some(ppm) => report.line(format!("TARGET vs SOURCE clock: {ppm:+.1} ppm")),
        None => report.line("TARGET vs SOURCE clock: n/a"),
    }
    session.track_summary(report);
    Ok(())
}

fn self_loop(options: &Options, devices: &Devices, report: &mut Report) -> Result<(), String> {
    let mut session = Session::new(devices, options)?;
    session.open_loopbacks(SecondTrack::SourceAgain)?;
    session.start_markers()?;
    session.pump(options.minutes * 60.0, None)?;
    session.close_loopbacks()?;
    let offsets = session.offsets.clone();
    summarize_offsets(report, "self-loop offset", &offsets);
    per_minute(report, &offsets);
    session.track_summary(report);
    Ok(())
}

/// Opens loopbacks and markers, starts the child and waits for it to settle.
fn start_measuring<'a>(
    options: &'a Options,
    devices: &'a Devices,
) -> Result<(Session<'a>, ChildGuard), String> {
    let mut session = Session::new(devices, options)?;
    session.open_loopbacks(SecondTrack::Target)?;
    session.start_markers()?;
    session.pump(1.0, None)?;
    let mut child = ChildGuard::spawn(options, devices)?;
    session.pump(CHILD_WARMUP_SECONDS, Some(&mut child))?;
    Ok((session, child))
}

fn steady(options: &Options, devices: &Devices, report: &mut Report) -> Result<(), String> {
    let (mut session, mut child) = start_measuring(options, devices)?;
    let from = session.now_s();
    session.pump(options.minutes * 60.0, Some(&mut child))?;
    let to = session.now_s();
    child.quit()?;
    session.close_loopbacks()?;
    let offsets = session.offsets_between(from, to);
    summarize_offsets(report, "steady offset", &offsets);
    match session.clock_mismatch_ppm() {
        Some(ppm) => report.line(format!("TARGET vs SOURCE clock: {ppm:+.1} ppm")),
        None => report.line("TARGET vs SOURCE clock: n/a"),
    }
    per_minute(report, &offsets);
    session.track_summary(report);
    Ok(())
}

fn repeat(options: &Options, devices: &Devices, report: &mut Report) -> Result<(), String> {
    let (mut session, mut child) = start_measuring(options, devices)?;
    session.close_loopbacks()?;
    let mut means = Vec::new();
    for run in 1..=options.runs {
        session.open_loopbacks(SecondTrack::Target)?;
        session.pump(1.0, Some(&mut child))?;
        let from = session.now_s();
        session.pump(options.measure_s, Some(&mut child))?;
        let to = session.now_s();
        session.close_loopbacks()?;
        let offsets = session.offsets_between(from, to);
        if let Some(stats) = summarize_offsets(report, &format!("run {run}"), &offsets) {
            means.push(stats.mean);
        }
    }
    child.quit()?;
    if let Some(stats) = Stats::of(&means) {
        report.line(format!("means across runs: {}", stats.describe("ms")));
    }
    session.track_summary(report);
    Ok(())
}

fn gap(options: &Options, devices: &Devices, report: &mut Report) -> Result<(), String> {
    let (mut session, mut child) = start_measuring(options, devices)?;
    let start = session.now_s();
    session.pump(options.before_s, Some(&mut child))?;
    let stopped = session.now_s();
    session.stop_markers();
    session.pump(options.gap_s, Some(&mut child))?;
    session.start_markers()?;
    let resumed = session.now_s();
    session.pump(options.after_s, Some(&mut child))?;
    let end = session.now_s();
    child.quit()?;
    session.close_loopbacks()?;
    report.line(format!("gap of {} s", options.gap_s));
    let before = session.offsets_between(start, stopped);
    let Some(before_stats) = summarize_offsets(report, "before gap", &before) else {
        return Err("no offsets before the gap".into());
    };
    let after = session.offsets_between(resumed, end);
    report_settling(
        report,
        "after gap",
        &after,
        resumed,
        before_stats.mean,
        None,
    );
    session.track_summary(report);
    Ok(())
}

/// Offsets after an event at `event_s`: change against `before_ms`, final value, settling.
fn report_settling(
    report: &mut Report,
    title: &str,
    after: &[Offset],
    event_s: f64,
    before_ms: f64,
    commanded_ms: Option<f64>,
) {
    if after.len() < FINAL_MARKERS {
        report.line(format!("{title}: only {} offsets, too few", after.len()));
        return;
    }
    let final_ms = Stats::of(&offset_values(&after[after.len() - FINAL_MARKERS..]))
        .expect("enough offsets")
        .mean;
    let change = final_ms - before_ms;
    report.line(format!(
        "{title}: before {before_ms:.3} ms, final {final_ms:.3} ms, change {change:+.3} ms"
    ));
    if let Some(commanded) = commanded_ms {
        report.line(format!(
            "  commanded {commanded:+.0} ms, settled change minus command {:+.3} ms",
            change - commanded
        ));
        let overshoot = after
            .iter()
            .map(|o| (o.offset_ms - final_ms) * commanded.signum())
            .fold(0.0, f64::max);
        report.line(format!("  overshoot beyond final value {overshoot:.3} ms"));
    }
    let settled_at = (0..after.len().saturating_sub(SETTLED_RUN)).find(|&i| {
        after[i..i + SETTLED_RUN]
            .iter()
            .all(|o| (o.offset_ms - final_ms).abs() <= SETTLED_MS)
    });
    match settled_at {
        Some(i) => report.line(format!(
            "  within {SETTLED_MS} ms of final from {:.1} s after the event",
            after[i].time_s - event_s
        )),
        None => report.line(format!(
            "  never within {SETTLED_MS} ms of final for {SETTLED_RUN} markers"
        )),
    }
    let shown: Vec<String> = after
        .iter()
        .take(40)
        .map(|o| format!("{:.1}s:{:+.2}", o.time_s - event_s, o.offset_ms - before_ms))
        .collect();
    report.line(format!(
        "  first markers (time after event: offset - before, ms): {}",
        shown.join(" ")
    ));
}

fn restart(options: &Options, devices: &Devices, report: &mut Report) -> Result<(), String> {
    let mut session = Session::new(devices, options)?;
    session.open_loopbacks(SecondTrack::Target)?;
    session.start_markers()?;
    session.pump(1.0, None)?;
    let mut windows = Vec::new();
    for _ in 0..options.restarts {
        let mut child = ChildGuard::spawn(options, devices)?;
        session.pump(CHILD_WARMUP_SECONDS, Some(&mut child))?;
        let from = session.now_s();
        session.pump(options.measure_s, Some(&mut child))?;
        let to = session.now_s();
        child.quit()?;
        windows.push((from, to));
        session.pump(2.0, None)?;
    }
    session.pump(FIT_HALF_WINDOW_SECONDS, None)?;
    session.close_loopbacks()?;
    let mut means = Vec::new();
    for (i, (from, to)) in windows.into_iter().enumerate() {
        let offsets = session.offsets_between(from, to);
        if let Some(stats) = summarize_offsets(report, &format!("restart {}", i + 1), &offsets) {
            means.push(stats.mean);
        }
    }
    if let Some(stats) = Stats::of(&means) {
        report.line(format!("means across restarts: {}", stats.describe("ms")));
    }
    session.track_summary(report);
    Ok(())
}

fn step(options: &Options, devices: &Devices, report: &mut Report) -> Result<(), String> {
    let (mut session, mut child) = start_measuring(options, devices)?;
    let baseline_s = 30.0;
    session.pump(baseline_s, Some(&mut child))?;
    let mut commands = Vec::new();
    for &step in &options.steps {
        let sent = session.now_s();
        child.send(&format!("1 {step:+}"))?;
        commands.push((sent, step));
        session.pump(options.settle_s, Some(&mut child))?;
    }
    let end = session.now_s();
    child.quit()?;
    session.close_loopbacks()?;
    for (i, &(sent, step)) in commands.iter().enumerate() {
        let before = session.offsets_between(sent - 20.0, sent);
        let Some(before_stats) = Stats::of(&offset_values(&before)) else {
            report.line(format!("step {step:+}: no offsets before the command"));
            continue;
        };
        let until = commands.get(i + 1).map_or(end, |next| next.0);
        let after = session.offsets_between(sent, until);
        report_settling(
            report,
            &format!("step {step:+} ms"),
            &after,
            sent,
            before_stats.mean,
            Some(step as f64),
        );
    }
    session.track_summary(report);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_levels_above_minus_40_dbfs() {
        assert!(level_from_dbfs(-39.9).is_err());
        assert!(level_from_dbfs(0.0).is_err());
        assert!(level_from_dbfs(f64::NAN).is_err());
        assert!((level_from_dbfs(-60.0).unwrap() - 0.001).abs() < 1e-7);
    }

    #[test]
    fn steps_need_a_sign() {
        assert_eq!(parse_steps("+50,-50,+10,+300"), Ok(vec![50, -50, 10, 300]));
        assert!(parse_steps("50").is_err());
        assert!(parse_steps("+5x").is_err());
    }

    #[test]
    fn marker_schedule_repeats_and_stays_below_level() {
        let schedule = Schedule::markers(48_000.0, 0.001, 1.0);
        let first = schedule.first;
        assert_eq!(schedule.sample(first - 1), 0.0);
        assert_eq!(schedule.sample(first + 10), schedule.sample(first + 48_010));
        let peak = (0..96_000)
            .map(|i| schedule.sample(i).abs())
            .fold(0.0, f32::max);
        assert!(peak > 0.0 && peak <= 0.001);
    }

    /// A track whose packets follow `rate` exactly, starting at `t0`, 480 frames each.
    fn synthetic_track(rate: f64, t0: f64, packets: usize) -> Track {
        let mut track = Track::new("test".into(), rate);
        for i in 0..packets {
            let t = t0 + (i * 480) as f64 / rate;
            track.push(t, t + 0.01, &[0.0; 480]);
        }
        track
    }

    #[test]
    fn time_mapping_is_exact_for_a_steady_clock() {
        let rate = 48_000.0 * (1.0 + 100e-6);
        let track = synthetic_track(rate, 1000.0, 3000);
        let position = 500_000.25;
        let time = track.time_at(position, TimestampKind::Capture).unwrap();
        assert!((time - (1000.0 + position / rate)).abs() < 1e-9);
    }

    #[test]
    fn a_stall_starts_a_new_segment_and_fits_do_not_cross_it() {
        let rate = 48_000.0;
        let mut track = synthetic_track(rate, 10.0, 1000);
        // Stall: 3 s without data, then packets resume.
        for i in 0..1000 {
            let t = 10.0 + (1000 * 480) as f64 / rate + 3.0 + (i * 480) as f64 / rate;
            track.push(t, t, &[0.0; 480]);
        }
        assert_eq!(track.segment, 1);
        let position = 1000.0 * 480.0 + 1000.0;
        let time = track.time_at(position, TimestampKind::Capture).unwrap();
        assert!((time - (10.0 + position / rate + 3.0)).abs() < 1e-9);
    }
}
