mod audio;
mod profiles;
mod sync;

use std::io::BufRead;
use std::sync::{Arc, Mutex};

use cpal::traits::HostTrait;
use cpal::{Device, Host, Stream};

use audio::SharedBuffer;
use sync::SpeakerBuffer;

const MAX_DELAY_MS: u32 = 2_000;

const USAGE: &str = "\
amplify - play your computer's audio on several speakers at once

USAGE:
  amplify list
      Show audio devices.
  amplify play --to <speaker> --to <speaker> [--source <device>]
      Copy audio to each speaker. Names can be any unique part of the device name.
      --source defaults to the Windows default output (recorded in loopback mode).
      On macOS, pass a loopback input such as BlackHole.";

const COMMANDS_HELP: &str = "\
Commands (type, then Enter):
  <n> <ms>     set delay of speaker n, e.g. `1 120`
  <n> +<ms>    add delay, e.g. `2 +10`
  <n> -<ms>    remove delay, e.g. `2 -10`
  q            quit";

struct Speaker {
    name: String,
    delay_ms: u32,
    buffer: SharedBuffer,
    _stream: Stream,
}

#[derive(Debug, PartialEq)]
enum Command {
    Quit,
    SetDelay { index: usize, ms: u32 },
    AdjustDelay { index: usize, delta_ms: i64 },
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let host = cpal::default_host();
    match args.first().map(String::as_str) {
        Some("list") => list_devices(&host),
        Some("play") => {
            let (source, speakers) = parse_play_args(&args[1..])?;
            play(&host, source.as_deref(), &speakers)
        }
        _ => {
            println!("{USAGE}");
            Ok(())
        }
    }
}

fn parse_play_args(args: &[String]) -> Result<(Option<String>, Vec<String>), String> {
    let mut source = None;
    let mut speakers = Vec::new();
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        let value = || format!("{flag} needs a device name");
        match flag.as_str() {
            "--to" => speakers.push(iter.next().ok_or_else(value)?.clone()),
            "--source" => source = Some(iter.next().ok_or_else(value)?.clone()),
            other => return Err(format!("unknown option {other}\n\n{USAGE}")),
        }
    }
    if speakers.is_empty() {
        return Err("add at least one --to <speaker>".into());
    }
    Ok((source, speakers))
}

fn list_devices(host: &Host) -> Result<(), String> {
    let default = host.default_output_device().map(|d| d.to_string());
    println!("Outputs (use with --to):");
    for device in host.output_devices().map_err(|e| e.to_string())? {
        let name = device.to_string();
        let marker = if Some(&name) == default.as_ref() {
            "  [default]"
        } else {
            ""
        };
        println!("  {name}{marker}");
    }
    println!("\nInputs (use with --source):");
    for device in host.input_devices().map_err(|e| e.to_string())? {
        println!("  {device}");
    }
    Ok(())
}

fn play(host: &Host, source_query: Option<&str>, speaker_queries: &[String]) -> Result<(), String> {
    let source = match source_query {
        Some(query) => audio::find_device(host.devices().map_err(|e| e.to_string())?, query)?,
        None => default_source(host)?,
    };
    let source_name = source.to_string();
    let source_config = audio::source_config(&source)?;

    let delays_path = profiles::default_path()?;
    let mut saved_delays = profiles::load(&delays_path)?;

    let mut speakers: Vec<Speaker> = Vec::new();
    for query in speaker_queries {
        let device = audio::find_device(host.output_devices().map_err(|e| e.to_string())?, query)?;
        let name = device.to_string();
        if name == source_name {
            return Err(format!(
                "\"{name}\" is the audio source, so it already plays the sound. \
                 Remove it from --to, or set a different Windows default output."
            ));
        }
        if speakers.iter().any(|s| s.name == name) {
            return Err(format!("\"{name}\" is listed twice"));
        }
        let delay_ms = saved_delays.get(&name).copied().unwrap_or(0);
        speakers.push(open_speaker(
            &device,
            source_config.sample_rate(),
            delay_ms,
        )?);
    }

    let buffers = speakers.iter().map(|s| s.buffer.clone()).collect();
    let _capture = audio::start_capture(&source, &source_config, buffers)?;

    println!("Source: {source_name}");
    print_status(&speakers);
    println!("{COMMANDS_HELP}");

    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        match parse_command(&line, speakers.len()) {
            Ok(Command::Quit) => break,
            Ok(command) => {
                apply_delay_command(&mut speakers, command);
                for s in &speakers {
                    saved_delays.insert(s.name.clone(), s.delay_ms);
                }
                profiles::save(&delays_path, &saved_delays)?;
                print_status(&speakers);
            }
            Err(e) => println!("{e}\n{COMMANDS_HELP}"),
        }
    }
    Ok(())
}

fn default_source(host: &Host) -> Result<Device, String> {
    if !cfg!(windows) {
        return Err(
            "pass --source <device>, for example a BlackHole loopback input on macOS".into(),
        );
    }
    host.default_output_device()
        .ok_or_else(|| "no default output device".into())
}

fn open_speaker(device: &Device, source_rate: u32, delay_ms: u32) -> Result<Speaker, String> {
    let config = audio::output_config(device)?;
    let buffer = Arc::new(Mutex::new(SpeakerBuffer::new(
        source_rate,
        config.sample_rate(),
        delay_ms,
    )));
    let stream = audio::start_playback(device, &config, buffer.clone())?;
    Ok(Speaker {
        name: device.to_string(),
        delay_ms,
        buffer,
        _stream: stream,
    })
}

fn parse_command(line: &str, speaker_count: usize) -> Result<Command, String> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts == ["q"] {
        return Ok(Command::Quit);
    }
    let [number, amount] = parts.as_slice() else {
        return Err(format!("didn't understand \"{line}\""));
    };
    let index = number
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=speaker_count).contains(n))
        .ok_or_else(|| format!("speaker number must be 1 to {speaker_count}"))?
        - 1;
    let bad_amount = || format!("\"{amount}\" is not a number of milliseconds");
    if amount.starts_with('+') || amount.starts_with('-') {
        let delta_ms = amount.parse::<i64>().map_err(|_| bad_amount())?;
        Ok(Command::AdjustDelay { index, delta_ms })
    } else {
        let ms = amount.parse::<u32>().map_err(|_| bad_amount())?;
        Ok(Command::SetDelay { index, ms })
    }
}

fn apply_delay_command(speakers: &mut [Speaker], command: Command) {
    let (index, ms) = match command {
        Command::SetDelay { index, ms } => (index, ms as i64),
        Command::AdjustDelay { index, delta_ms } => {
            (index, speakers[index].delay_ms as i64 + delta_ms)
        }
        Command::Quit => return,
    };
    let speaker = &mut speakers[index];
    speaker.delay_ms = ms.clamp(0, MAX_DELAY_MS as i64) as u32;
    if let Ok(mut buffer) = speaker.buffer.lock() {
        buffer.set_delay_ms(speaker.delay_ms);
    }
}

fn print_status(speakers: &[Speaker]) {
    println!("Speakers:");
    for (i, s) in speakers.iter().enumerate() {
        println!("  {}. {}  delay {} ms", i + 1, s.name, s.delay_ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn rejects_bad_commands() {
        assert!(parse_command("3 100", 2).is_err());
        assert!(parse_command("0 100", 2).is_err());
        assert!(parse_command("1 abc", 2).is_err());
        assert!(parse_command("1", 2).is_err());
    }

    #[test]
    fn play_args_need_a_speaker() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(parse_play_args(&args(&[])).is_err());
        assert!(parse_play_args(&args(&["--to"])).is_err());
        let (source, speakers) =
            parse_play_args(&args(&["--to", "JBL", "--source", "BlackHole"])).unwrap();
        assert_eq!(source.as_deref(), Some("BlackHole"));
        assert_eq!(speakers, ["JBL"]);
    }
}
