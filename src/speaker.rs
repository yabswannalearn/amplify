//! State one speaker shares between the engine, its handle, the capture callback
//! (through the fan-out) and its own playback callback.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use cpal::{FromSample, Sample};

use crate::level::{AtomicF32, GainRamp, PeakMeter, peak_of, volume_to_gain};
use crate::sync::{Frame, SpeakerBuffer};

pub const MAX_DELAY_MS: u32 = 2_000;

/// Rate used for a speaker's buffer until its device has been opened and its real rate is known.
const PLACEHOLDER_RATE: u32 = 48_000;

pub struct SpeakerShared {
    buffer: Mutex<SpeakerBuffer>,
    /// Source of truth for the delay, so a rebuilt buffer keeps it.
    delay_ms: AtomicU32,
    /// Slider position 0.0..=1.0 (not the gain).
    volume: AtomicF32,
    /// Output level after volume.
    pub peak: PeakMeter,
    pub xruns: Arc<AtomicU64>,
}

impl SpeakerShared {
    pub fn new(delay_ms: u32, volume: f32) -> Self {
        let delay_ms = delay_ms.min(MAX_DELAY_MS);
        Self {
            buffer: Mutex::new(SpeakerBuffer::new(
                PLACEHOLDER_RATE,
                PLACEHOLDER_RATE,
                delay_ms,
            )),
            delay_ms: AtomicU32::new(delay_ms),
            volume: AtomicF32::new(crate::level::clamp_volume(volume)),
            peak: PeakMeter::default(),
            xruns: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn delay_ms(&self) -> u32 {
        self.delay_ms.load(Ordering::Relaxed)
    }

    pub fn volume(&self) -> f32 {
        self.volume.load()
    }

    /// True after a panic while the buffer was locked. Audio callbacks cannot report it,
    /// so the engine checks this regularly.
    pub fn is_poisoned(&self) -> bool {
        self.buffer.is_poisoned()
    }

    /// Stores the delay first, then applies it under the lock, so a buffer rebuilt
    /// concurrently by the engine ends up with the newest delay either way.
    pub fn set_delay_ms(&self, delay_ms: u32) -> u32 {
        let delay_ms = delay_ms.min(MAX_DELAY_MS);
        self.delay_ms.store(delay_ms, Ordering::Relaxed);
        if let Some(mut buffer) = self.lock() {
            buffer.set_delay_ms(delay_ms);
        }
        delay_ms
    }

    pub fn set_volume(&self, volume: f32) -> f32 {
        let volume = crate::level::clamp_volume(volume);
        self.volume.store(volume);
        volume
    }

    /// Replaces the buffer with one for new sample rates, keeping the delay.
    pub fn rebuild_buffer(&self, source_rate: u32, output_rate: u32) {
        let fresh = SpeakerBuffer::new(source_rate, output_rate, self.delay_ms());
        let Some(mut buffer) = self.lock() else {
            return;
        };
        let old = std::mem::replace(&mut *buffer, fresh);
        // The delay may have changed between building and locking.
        buffer.set_delay_ms(self.delay_ms());
        drop(buffer);
        // Freed only now: the audio callbacks wait for the lock, and freeing takes time.
        drop(old);
    }

    pub fn reset_buffer(&self) {
        if let Some(mut buffer) = self.lock() {
            buffer.reset();
        }
    }

    pub fn buffered_ms(&self) -> f32 {
        self.lock().map_or(0.0, |buffer| buffer.buffered_ms())
    }

    /// Captured audio for this speaker. Called only by the fan-out.
    pub fn push(&self, frames: &[Frame], now: Instant) {
        if let Some(mut buffer) = self.lock() {
            buffer.push(frames, now);
        }
    }

    /// Fills one output block. `now` must be taken first thing in the callback, before
    /// any lock. Channels beyond the first two stay as cpal pre-filled them (silent).
    pub fn render<T>(&self, ramp: &mut GainRamp, data: &mut [T], channels: usize, now: Instant)
    where
        T: Sample + FromSample<f32>,
    {
        let Some(mut buffer) = self.lock() else {
            return;
        };
        buffer.start_block(now);
        let target = volume_to_gain(self.volume.load());
        let mut peak = 0.0f32;
        for out in data.chunks_mut(channels) {
            let gain = ramp.next(target);
            let [left, right] = buffer.next_frame();
            let frame = [left * gain, right * gain];
            peak = peak.max(peak_of(&[frame]));
            write_frame(out, frame);
        }
        drop(buffer);
        self.peak.record(peak);
    }

    /// Panics while holding the buffer lock, leaving it poisoned. Call on a spare thread.
    #[cfg(test)]
    pub fn panic_holding_lock(&self) {
        let _guard = self.buffer.lock();
        panic!("simulated panic while holding the buffer lock");
    }

    /// Locks the buffer. A poisoned lock means a panic happened while it was held; the
    /// buffer may be inconsistent, so it is not used (silence), and `is_poisoned` tells
    /// the engine.
    fn lock(&self) -> Option<MutexGuard<'_, SpeakerBuffer>> {
        self.buffer.lock().ok()
    }
}

fn write_frame<T: Sample + FromSample<f32>>(out: &mut [T], [left, right]: Frame) {
    match out {
        [mono] => *mono = T::from_sample((left + right) * 0.5),
        [first, second, ..] => {
            *first = T::from_sample(left);
            *second = T::from_sample(right);
        }
        [] => {}
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    const RATE: u32 = 48_000;
    const BLOCK_TIME: Duration = Duration::from_millis(10);
    /// Half a second: well past the buffer's base latency and its fade-in.
    const WARM_UP_BLOCKS: u32 = 50;
    /// The resampler passes a constant level to within rounding.
    const TOLERANCE: f32 = 1e-4;

    /// Feeds and plays `blocks` 10 ms blocks of a constant signal in simulated time,
    /// starting at `start`. Returns the last block played (stereo).
    fn run(
        speaker: &SpeakerShared,
        ramp: &mut GainRamp,
        signal: Frame,
        source_rate: u32,
        start: Instant,
        blocks: u32,
    ) -> Vec<f32> {
        let chunk = vec![signal; (source_rate / 100) as usize];
        let mut data = vec![0.0f32; (RATE / 100) as usize * 2];
        for block in 0..blocks {
            let now = start + BLOCK_TIME * block;
            speaker.push(&chunk, now);
            speaker.render(ramp, &mut data, 2, now);
        }
        data
    }

    /// A speaker whose buffer is already playing `signal`, and the time of its next block.
    fn playing_speaker(signal: Frame, volume: f32) -> (SpeakerShared, Instant) {
        let speaker = SpeakerShared::new(0, volume);
        speaker.rebuild_buffer(RATE, RATE);
        let start = Instant::now();
        let mut ramp = GainRamp::new(RATE, volume_to_gain(volume));
        run(&speaker, &mut ramp, signal, RATE, start, WARM_UP_BLOCKS);
        speaker.peak.take();
        (speaker, start + BLOCK_TIME * WARM_UP_BLOCKS)
    }

    fn render(
        speaker: &SpeakerShared,
        ramp: &mut GainRamp,
        frames: usize,
        channels: usize,
        now: Instant,
    ) -> Vec<f32> {
        let mut data = vec![0.0f32; frames * channels];
        speaker.render(ramp, &mut data, channels, now);
        data
    }

    fn all_near(data: &[f32], expected: f32) -> bool {
        data.iter().all(|&s| (s - expected).abs() < TOLERANCE)
    }

    #[test]
    fn full_volume_plays_audio_unchanged() {
        let (speaker, now) = playing_speaker([0.5, 0.5], 1.0);
        let data = render(&speaker, &mut GainRamp::new(RATE, 1.0), 64, 2, now);
        assert!(all_near(&data, 0.5), "{data:?}");
    }

    #[test]
    fn volume_is_applied_with_taper() {
        let (speaker, now) = playing_speaker([1.0, 1.0], 0.5);
        let mut ramp = GainRamp::new(RATE, volume_to_gain(0.5));
        let data = render(&speaker, &mut ramp, 64, 2, now);
        assert!(all_near(&data, 0.125), "{data:?}");
    }

    #[test]
    fn volume_change_fades_instead_of_jumping() {
        let (speaker, now) = playing_speaker([1.0, 1.0], 1.0);
        let mut ramp = GainRamp::new(RATE, 1.0);
        speaker.set_volume(0.0);
        let data = render(&speaker, &mut ramp, 4, 2, now);
        assert!(data[0] > 0.99, "jumped to {}", data[0]);
    }

    #[test]
    fn volume_is_clamped_to_unity() {
        let speaker = SpeakerShared::new(0, 3.0);
        assert_eq!(speaker.volume(), 1.0);
        assert_eq!(speaker.set_volume(-1.0), 0.0);
    }

    #[test]
    fn meter_reports_level_after_volume() {
        let (speaker, now) = playing_speaker([0.8, 0.8], 0.5);
        let mut ramp = GainRamp::new(RATE, volume_to_gain(0.5));
        render(&speaker, &mut ramp, 64, 2, now);
        assert!((speaker.peak.take() - 0.1).abs() < TOLERANCE);
    }

    #[test]
    fn mono_output_gets_both_channels_mixed() {
        let (speaker, now) = playing_speaker([1.0, 0.0], 1.0);
        let data = render(&speaker, &mut GainRamp::new(RATE, 1.0), 8, 1, now);
        assert!(all_near(&data, 0.5), "{data:?}");
    }

    #[test]
    fn extra_output_channels_stay_silent() {
        let (speaker, now) = playing_speaker([0.5, 0.5], 1.0);
        let data = render(&speaker, &mut GainRamp::new(RATE, 1.0), 4, 6, now);
        for frame in data.chunks(6) {
            assert!(all_near(&frame[..2], 0.5), "{frame:?}");
            assert_eq!(frame[2..], [0.0; 4]);
        }
    }

    #[test]
    fn delay_is_clamped_and_survives_rebuild() {
        let speaker = SpeakerShared::new(0, 1.0);
        assert_eq!(speaker.set_delay_ms(5_000), MAX_DELAY_MS);
        speaker.set_delay_ms(300);
        speaker.rebuild_buffer(44_100, RATE);
        assert_eq!(speaker.delay_ms(), 300);
        // With the 300 ms delay kept, nothing plays in the first 250 ms...
        let start = Instant::now();
        let mut ramp = GainRamp::new(RATE, 1.0);
        let early = run(&speaker, &mut ramp, [0.5, 0.5], 44_100, start, 25);
        assert!(early.iter().all(|&s| s == 0.0), "{early:?}");
        // ...and half a second later the audio is there.
        let resume = start + BLOCK_TIME * 25;
        let late = run(&speaker, &mut ramp, [0.5, 0.5], 44_100, resume, 50);
        assert!(all_near(&late, 0.5), "{late:?}");
    }

    #[test]
    fn poisoned_lock_is_flagged_and_output_stays_silent() {
        let (speaker, now) = playing_speaker([0.5, 0.5], 1.0);
        let speaker = Arc::new(speaker);
        let clone = speaker.clone();
        let _ = std::thread::spawn(move || clone.panic_holding_lock()).join();
        let data = render(&speaker, &mut GainRamp::new(RATE, 1.0), 4, 2, now);
        assert!(data.iter().all(|&s| s == 0.0));
        assert!(speaker.is_poisoned());
    }
}
