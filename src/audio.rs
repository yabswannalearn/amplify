//! Device lookup and cpal streams: one capture stream feeding one playback stream per speaker.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{
    Device, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig,
    SupportedStreamConfig,
};

use crate::sync::{Frame, SpeakerBuffer};

pub type SharedBuffer = Arc<Mutex<SpeakerBuffer>>;

/// Finds a device by exact name, or by a unique case-insensitive part of its name.
pub fn find_device(devices: impl Iterator<Item = Device>, query: &str) -> Result<Device, String> {
    let all: Vec<Device> = devices.collect();
    let query_lower = query.to_lowercase();
    if let Some(device) = all
        .iter()
        .find(|d| d.to_string().to_lowercase() == query_lower)
    {
        return Ok(device.clone());
    }
    let matches: Vec<&Device> = all
        .iter()
        .filter(|d| d.to_string().to_lowercase().contains(&query_lower))
        .collect();
    match matches.as_slice() {
        [] => Err(format!(
            "no audio device matches \"{query}\". Run `amplify list`."
        )),
        [device] => Ok((*device).clone()),
        many => {
            let names: Vec<String> = many.iter().map(|d| format!("\"{d}\"")).collect();
            Err(format!(
                "\"{query}\" matches several devices: {}. Use a longer name.",
                names.join(", ")
            ))
        }
    }
}

/// Input devices record normally. On Windows an output device records in loopback mode.
pub fn source_config(device: &Device) -> Result<SupportedStreamConfig, String> {
    let config = if device.supports_input() {
        device.default_input_config()
    } else {
        device.default_output_config()
    };
    config.map_err(|e| format!("{device}: {e}"))
}

pub fn output_config(device: &Device) -> Result<SupportedStreamConfig, String> {
    device
        .default_output_config()
        .map_err(|e| format!("{device}: {e}"))
}

pub fn start_capture(
    device: &Device,
    config: &SupportedStreamConfig,
    speakers: Vec<SharedBuffer>,
) -> Result<Stream, String> {
    let stream_config = config.config();
    let stream = match config.sample_format() {
        SampleFormat::F32 => build_capture::<f32>(device, stream_config, speakers),
        SampleFormat::I16 => build_capture::<i16>(device, stream_config, speakers),
        SampleFormat::I32 => build_capture::<i32>(device, stream_config, speakers),
        other => Err(format!("{device}: unsupported sample format {other:?}")),
    }?;
    stream.play().map_err(|e| format!("{device}: {e}"))?;
    Ok(stream)
}

pub fn start_playback(
    device: &Device,
    config: &SupportedStreamConfig,
    buffer: SharedBuffer,
) -> Result<Stream, String> {
    let stream_config = config.config();
    let stream = match config.sample_format() {
        SampleFormat::F32 => build_playback::<f32>(device, stream_config, buffer),
        SampleFormat::I16 => build_playback::<i16>(device, stream_config, buffer),
        SampleFormat::I32 => build_playback::<i32>(device, stream_config, buffer),
        other => Err(format!("{device}: unsupported sample format {other:?}")),
    }?;
    stream.play().map_err(|e| format!("{device}: {e}"))?;
    Ok(stream)
}

fn build_capture<T>(
    device: &Device,
    config: StreamConfig,
    speakers: Vec<SharedBuffer>,
) -> Result<Stream, String>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    let name = device.to_string();
    let mut frames: Vec<Frame> = Vec::new();
    device
        .build_input_stream::<T, _, _>(
            config,
            move |data: &[T], _| {
                let now = Instant::now();
                frames.clear();
                frames.extend(data.chunks(channels).map(to_stereo));
                for speaker in &speakers {
                    if let Ok(mut buffer) = speaker.lock() {
                        buffer.push(&frames, now);
                    }
                }
            },
            move |e| eprintln!("capture error ({name}): {e}"),
            None,
        )
        .map_err(|e| format!("{device}: {e}"))
}

fn build_playback<T>(
    device: &Device,
    config: StreamConfig,
    buffer: SharedBuffer,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let name = device.to_string();
    device
        .build_output_stream::<T, _, _>(
            config,
            move |data: &mut [T], _| {
                let Ok(mut buffer) = buffer.lock() else {
                    return;
                };
                buffer.start_block(Instant::now());
                for out in data.chunks_mut(channels) {
                    let [left, right] = buffer.next_frame();
                    if channels == 1 {
                        out[0] = T::from_sample((left + right) * 0.5);
                    } else {
                        out[0] = T::from_sample(left);
                        out[1] = T::from_sample(right);
                    }
                }
            },
            move |e| eprintln!("playback error ({name}): {e}"),
            None,
        )
        .map_err(|e| format!("{device}: {e}"))
}

fn to_stereo<T>(samples: &[T]) -> Frame
where
    T: Sample,
    f32: FromSample<T>,
{
    let left = samples[0].to_sample::<f32>();
    let right = samples.get(1).map_or(left, |s| s.to_sample::<f32>());
    [left, right]
}
