//! The calibration microphone's recording, kept in memory only (never written to disk).
//!
//! Channels are folded to mono by averaging them: the test sound reaches every channel of
//! a microphone (or of an output recorded in loopback) at the same moment, so the average
//! keeps it, and a silent channel only lowers the level.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use cpal::{FromSample, Sample};

use crate::fanout::Timeline;

/// Shared by the microphone callback (which calls `record`) and the engine thread.
pub struct Recorder {
    sample_rate: u32,
    recording: Mutex<Recording>,
}

struct Recording {
    /// Reserved up front; never grows.
    samples: Vec<f32>,
    /// Frames delivered by the device, including any that did not fit.
    received: u64,
    timeline: Timeline,
}

impl Recorder {
    /// Room for `capacity` mono samples, allocated here (on the engine thread).
    pub fn new(sample_rate: u32, capacity: usize) -> Self {
        Self {
            sample_rate,
            recording: Mutex::new(Recording {
                samples: Vec::with_capacity(capacity),
                received: 0,
                timeline: Timeline::default(),
            }),
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Called by the microphone callback with mono samples and the callback's time.
    /// No allocation: samples beyond the reserved room are counted but dropped.
    pub fn record(&self, samples: &[f32], now: Instant) {
        let mut recording = self.lock();
        let room = recording.samples.capacity() - recording.samples.len();
        let kept = samples.len().min(room);
        recording.samples.extend_from_slice(&samples[..kept]);
        recording.received += samples.len() as u64;
        let received = recording.received;
        recording.timeline.observe(now, received, self.sample_rate);
    }

    /// Frames the device has delivered so far.
    pub fn received(&self) -> u64 {
        self.lock().received
    }

    /// Wall time of the recording's frame 0, estimated from every callback so far.
    pub fn timeline(&self) -> Timeline {
        self.lock().timeline
    }

    /// The recording so far. Called once the stream is closed.
    pub fn take(&self) -> Vec<f32> {
        std::mem::take(&mut self.lock().samples)
    }

    fn lock(&self) -> MutexGuard<'_, Recording> {
        self.recording
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// One frame of any channel count as a mono sample: the average of its channels.
pub fn fold_to_mono<T>(frame: &[T]) -> f32
where
    T: Sample,
    f32: FromSample<T>,
{
    if frame.is_empty() {
        return 0.0;
    }
    let sum: f32 = frame.iter().map(|s| s.to_sample::<f32>()).sum();
    sum / frame.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn channels_are_averaged() {
        assert_eq!(fold_to_mono(&[0.5]), 0.5);
        assert_eq!(fold_to_mono(&[0.5, 0.0]), 0.25);
        assert_eq!(fold_to_mono(&[0.3, 0.3, 0.3, 0.3]), 0.3);
        assert_eq!(fold_to_mono::<f32>(&[]), 0.0);
        assert_eq!(fold_to_mono(&[i16::MIN, 0]), -0.5);
    }

    #[test]
    fn recording_never_grows_past_its_room() {
        let recorder = Recorder::new(48_000, 1000);
        let now = Instant::now();
        for _ in 0..3 {
            recorder.record(&[0.1; 480], now);
        }
        assert_eq!(recorder.received(), 1440);
        let samples = recorder.take();
        assert_eq!(samples.len(), 1000);
        assert_eq!(samples.capacity(), 1000);
    }

    #[test]
    fn timeline_dates_frame_zero() {
        let recorder = Recorder::new(48_000, 4800);
        let start = Instant::now();
        recorder.record(&[0.0; 480], start + Duration::from_millis(10));
        recorder.record(&[0.0; 480], start + Duration::from_millis(25));
        assert_eq!(recorder.timeline().start(), Some(start));
    }
}
