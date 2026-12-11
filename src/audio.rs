//! Everything that touches cpal: device listing, finding devices by exact name, and the
//! capture, playback and keep-alive streams with their callbacks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    Device, FromSample, Host, Sample, SampleFormat, SizedSample, Stream, StreamConfig,
    SupportedStreamConfig,
};

use crate::engine::{Backend, ErrorSink, Found, OpenError, OpenErrorKind, SourceKind};
use crate::fanout::FanOut;
use crate::level::{GainRamp, volume_to_gain};
use crate::microphone::{Recorder, fold_to_mono};
use crate::speaker::SpeakerShared;
use crate::sync::Frame;

/// How long a backend may take to set up a stream. Generous because Bluetooth devices
/// can take seconds; not every backend honours it.
const OPEN_TIMEOUT: Duration = Duration::from_secs(10);

/// Plain device names, safe to pass to any thread.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceList {
    pub outputs: Vec<String>,
    pub inputs: Vec<String>,
    pub default_output: Option<String>,
}

impl DeviceList {
    /// Every device that can be a source: outputs (loopback) and inputs.
    pub fn all(&self) -> Vec<String> {
        self.outputs.iter().chain(&self.inputs).cloned().collect()
    }
}

/// Lists the devices now connected. Usable from any thread; opens nothing.
pub fn list_devices() -> Result<DeviceList, String> {
    let host = cpal::default_host();
    let outputs = host.output_devices().map_err(|e| e.to_string())?;
    let inputs = host.input_devices().map_err(|e| e.to_string())?;
    Ok(DeviceList {
        outputs: outputs.filter_map(|d| device_name(&d)).collect(),
        inputs: inputs.filter_map(|d| device_name(&d)).collect(),
        default_output: host.default_output_device().and_then(|d| device_name(&d)),
    })
}

/// Finds a name by exact match (ignoring case), or by a unique case-insensitive part of it.
pub fn match_device_name(names: &[String], query: &str) -> Result<String, String> {
    let query_lower = query.to_lowercase();
    if let Some(name) = names.iter().find(|n| n.to_lowercase() == query_lower) {
        return Ok(name.clone());
    }
    let matches: Vec<&String> = names
        .iter()
        .filter(|n| n.to_lowercase().contains(&query_lower))
        .collect();
    match matches.as_slice() {
        [] => Err(format!(
            "no audio device matches \"{query}\". Run `amplify list`."
        )),
        [name] => Ok((*name).clone()),
        many => {
            let names: Vec<String> = many.iter().map(|n| format!("\"{n}\"")).collect();
            Err(format!(
                "\"{query}\" matches several devices: {}. Use a longer name.",
                names.join(", ")
            ))
        }
    }
}

/// The device's name, or `None` if it vanished. (`device.to_string()` would panic then.)
fn device_name(device: &Device) -> Option<String> {
    device.description().ok().map(|d| d.name().to_string())
}

/// A device found by name, with the configuration it will be opened with.
pub struct CpalDevice {
    device: Device,
    name: String,
    config: SupportedStreamConfig,
}

/// Opens devices with cpal. Lives on the engine thread only.
pub struct CpalBackend {
    host: Host,
}

impl CpalBackend {
    pub fn new() -> Self {
        Self {
            host: cpal::default_host(),
        }
    }

    fn find(
        &self,
        devices: Result<impl Iterator<Item = Device>, cpal::Error>,
        name: &str,
    ) -> Result<Device, OpenError> {
        devices
            .map_err(|e| cpal_error(name, e))?
            .find(|d| device_name(d).as_deref() == Some(name))
            .ok_or_else(OpenError::not_found)
    }
}

impl Backend for CpalBackend {
    type Device = CpalDevice;
    type Stream = Stream;

    /// Only Windows can record an output device (loopback), so elsewhere there is no
    /// default source.
    fn default_output_name(&mut self) -> Option<String> {
        if !cfg!(windows) {
            return None;
        }
        // Only the name is used. A stream built on this handle would follow whatever
        // becomes the default later, which could be one of the speakers.
        self.host
            .default_output_device()
            .and_then(|d| device_name(&d))
    }

    fn find_source(
        &mut self,
        name: &str,
        kind: Option<SourceKind>,
    ) -> Result<(Found<CpalDevice>, SourceKind), OpenError> {
        let devices = self.host.devices().map_err(|e| cpal_error(name, e))?;
        let (device, found_kind) = devices
            .filter(|d| device_name(d).as_deref() == Some(name))
            .map(|d| {
                let kind = source_kind(&d);
                (d, kind)
            })
            .find(|(_, found_kind)| kind.is_none_or(|wanted| wanted == *found_kind))
            .ok_or_else(OpenError::not_found)?;
        let config = match found_kind {
            SourceKind::Input => device.default_input_config(),
            SourceKind::Loopback => device.default_output_config(),
        }
        .map_err(|e| cpal_error(name, e))?;
        Ok((found(device, name, config), found_kind))
    }

    fn find_output(&mut self, name: &str) -> Result<Found<CpalDevice>, OpenError> {
        let device = self.find(self.host.output_devices(), name)?;
        let config = device
            .default_output_config()
            .map_err(|e| cpal_error(name, e))?;
        Ok(found(device, name, config))
    }

    fn open_capture(
        &mut self,
        found: &Found<CpalDevice>,
        fanout: Arc<FanOut>,
        errors: ErrorSink,
    ) -> Result<Stream, OpenError> {
        let CpalDevice {
            device,
            name,
            config,
        } = &found.device;
        let stream_config = checked_config(name, config)?;
        let stream = match config.sample_format() {
            SampleFormat::F32 => build_capture::<f32>(device, stream_config, fanout, errors),
            SampleFormat::I16 => build_capture::<i16>(device, stream_config, fanout, errors),
            SampleFormat::I32 => build_capture::<i32>(device, stream_config, fanout, errors),
            other => return Err(unsupported_format(name, other)),
        }
        .map_err(|e| cpal_error(name, e))?;
        stream.play().map_err(|e| cpal_error(name, e))?;
        Ok(stream)
    }

    fn open_playback(
        &mut self,
        found: &Found<CpalDevice>,
        speaker: Arc<SpeakerShared>,
        errors: ErrorSink,
    ) -> Result<Stream, OpenError> {
        let CpalDevice {
            device,
            name,
            config,
        } = &found.device;
        let stream_config = checked_config(name, config)?;
        let stream = match config.sample_format() {
            SampleFormat::F32 => build_playback::<f32>(device, stream_config, speaker, errors),
            SampleFormat::I16 => build_playback::<i16>(device, stream_config, speaker, errors),
            SampleFormat::I32 => build_playback::<i32>(device, stream_config, speaker, errors),
            other => return Err(unsupported_format(name, other)),
        }
        .map_err(|e| cpal_error(name, e))?;
        stream.play().map_err(|e| cpal_error(name, e))?;
        Ok(stream)
    }

    /// cpal fills every output buffer with silence before calling back, so the callback
    /// does nothing and the device plays silence.
    fn open_keep_alive(
        &mut self,
        found: &Found<CpalDevice>,
        errors: ErrorSink,
    ) -> Result<Stream, OpenError> {
        let CpalDevice {
            device,
            name,
            config,
        } = &found.device;
        let stream = device
            .build_output_stream_raw(
                config.config(),
                config.sample_format(),
                |_data, _info| {},
                move |error| errors.report(error),
                Some(OPEN_TIMEOUT),
            )
            .map_err(|e| cpal_error(name, e))?;
        stream.play().map_err(|e| cpal_error(name, e))?;
        Ok(stream)
    }

    fn open_microphone(
        &mut self,
        found: &Found<CpalDevice>,
        recorder: Arc<Recorder>,
        errors: ErrorSink,
    ) -> Result<Stream, OpenError> {
        let CpalDevice {
            device,
            name,
            config,
        } = &found.device;
        let stream_config = checked_config(name, config)?;
        let stream = match config.sample_format() {
            SampleFormat::F32 => build_microphone::<f32>(device, stream_config, recorder, errors),
            SampleFormat::I16 => build_microphone::<i16>(device, stream_config, recorder, errors),
            SampleFormat::I32 => build_microphone::<i32>(device, stream_config, recorder, errors),
            other => return Err(unsupported_format(name, other)),
        }
        .map_err(|e| cpal_error(name, e))?;
        stream.play().map_err(|e| cpal_error(name, e))?;
        Ok(stream)
    }
}

/// Inputs record normally; an output device opened for recording records in loopback mode.
fn source_kind(device: &Device) -> SourceKind {
    if device.supports_input() {
        SourceKind::Input
    } else {
        SourceKind::Loopback
    }
}

fn found(device: Device, name: &str, config: SupportedStreamConfig) -> Found<CpalDevice> {
    Found {
        sample_rate: config.sample_rate(),
        device: CpalDevice {
            device,
            name: name.to_string(),
            config,
        },
    }
}

fn checked_config(name: &str, config: &SupportedStreamConfig) -> Result<StreamConfig, OpenError> {
    if config.channels() == 0 {
        return Err(OpenError {
            kind: OpenErrorKind::UnsupportedFormat,
            message: format!("{name}: device reports zero channels"),
        });
    }
    Ok(config.config())
}

fn cpal_error(name: &str, error: cpal::Error) -> OpenError {
    OpenError {
        kind: OpenErrorKind::Cpal(error.kind()),
        message: format!("{name}: {error}"),
    }
}

fn unsupported_format(name: &str, format: SampleFormat) -> OpenError {
    OpenError {
        kind: OpenErrorKind::UnsupportedFormat,
        message: format!("{name}: unsupported sample format {format:?}"),
    }
}

fn build_capture<T>(
    device: &Device,
    config: StreamConfig,
    fanout: Arc<FanOut>,
    errors: ErrorSink,
) -> Result<Stream, cpal::Error>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    // One second of room, so the callback never needs to grow it.
    let mut frames: Vec<Frame> = Vec::with_capacity(config.sample_rate as usize);
    let delivered = Arc::new(AtomicBool::new(false));
    let has_delivered = delivered.clone();
    device.build_input_stream::<T, _, _>(
        config,
        move |data: &[T], _| {
            let now = Instant::now();
            delivered.store(true, Ordering::Relaxed);
            frames.clear();
            frames.extend(data.chunks(channels).map(to_stereo));
            fanout.push(&frames, now);
        },
        move |error| {
            // Windows marks the first packet of a loopback recording as a break in the
            // audio, and cpal reports that as an xrun just before the first callback.
            // Nothing was lost, so it is not a dropout.
            let start_of_stream = !has_delivered.load(Ordering::Relaxed);
            if start_of_stream && error.kind() == cpal::ErrorKind::Xrun {
                return;
            }
            errors.report(error)
        },
        Some(OPEN_TIMEOUT),
    )
}

fn build_microphone<T>(
    device: &Device,
    config: StreamConfig,
    recorder: Arc<Recorder>,
    errors: ErrorSink,
) -> Result<Stream, cpal::Error>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    // One second of room, so the callback never needs to grow it.
    let mut mono: Vec<f32> = Vec::with_capacity(config.sample_rate as usize);
    device.build_input_stream::<T, _, _>(
        config,
        move |data: &[T], _| {
            let now = Instant::now();
            mono.clear();
            mono.extend(data.chunks(channels).map(fold_to_mono));
            recorder.record(&mono, now);
        },
        move |error| errors.report(error),
        Some(OPEN_TIMEOUT),
    )
}

fn build_playback<T>(
    device: &Device,
    config: StreamConfig,
    speaker: Arc<SpeakerShared>,
    errors: ErrorSink,
) -> Result<Stream, cpal::Error>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let mut ramp = GainRamp::new(config.sample_rate, volume_to_gain(speaker.volume()));
    device.build_output_stream::<T, _, _>(
        config,
        move |data: &mut [T], _| {
            let now = Instant::now();
            speaker.render(&mut ramp, data, channels, now);
        },
        move |error| errors.report(error),
        Some(OPEN_TIMEOUT),
    )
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

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    const DEVICES: [&str; 3] = [
        "Speakers (Realtek(R) Audio)",
        "Headphones (JBL Flip 6)",
        "Headphones (JBL Charge 5)",
    ];

    #[test]
    fn no_devices_matches_nothing() {
        assert!(match_device_name(&[], "JBL").is_err());
    }

    #[test]
    fn unique_part_matches_ignoring_case() {
        assert_eq!(
            match_device_name(&names(&DEVICES), "flip"),
            Ok("Headphones (JBL Flip 6)".to_string())
        );
    }

    #[test]
    fn exact_name_wins_over_longer_names_containing_it() {
        let list = names(&["JBL", "JBL Flip 6"]);
        assert_eq!(match_device_name(&list, "jbl"), Ok("JBL".to_string()));
    }

    #[test]
    fn ambiguous_part_lists_the_candidates() {
        let error = match_device_name(&names(&DEVICES), "JBL").unwrap_err();
        assert!(error.contains("matches several devices"), "{error}");
        assert!(error.contains("\"Headphones (JBL Charge 5)\""), "{error}");
    }

    #[test]
    fn unknown_name_points_to_list() {
        let error = match_device_name(&names(&DEVICES), "Sony").unwrap_err();
        assert_eq!(
            error,
            "no audio device matches \"Sony\". Run `amplify list`."
        );
    }

    #[test]
    fn mono_and_stereo_samples_become_stereo_frames() {
        assert_eq!(to_stereo(&[0.5f32]), [0.5, 0.5]);
        assert_eq!(to_stereo(&[0.25f32, -0.25, 0.9]), [0.25, -0.25]);
        assert_eq!(to_stereo(&[i16::MIN, 0]), [-1.0, 0.0]);
    }
}
