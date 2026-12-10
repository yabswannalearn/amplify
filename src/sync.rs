//! Per-speaker buffer: adds the speaker's delay, converts sample rate and
//! corrects clock drift so every speaker stays in sync with the source.

use std::collections::VecDeque;
use std::time::Instant;

pub type Frame = [f32; 2];
pub const SILENCE: Frame = [0.0, 0.0];

/// Buffering on top of the user delay. Absorbs uneven capture/playback chunk timing.
const BASE_LATENCY_MS: f64 = 50.0;
/// Fill errors larger than this are fixed at once instead of by slow rate correction.
const JUMP_THRESHOLD_MS: f64 = 100.0;
/// Rate correction aims to remove the current fill error over this many seconds.
const CORRECTION_SECONDS: f64 = 5.0;
/// Largest playback speed change (0.5%), too small to hear as a pitch change.
const MAX_CORRECTION: f64 = 0.005;
/// Smoothing for the fill level, which jumps as audio arrives in chunks.
const FILL_SMOOTHING: f64 = 0.05;
/// Hard cap so a stalled speaker can't grow its queue forever.
const MAX_BUFFER_SECONDS: f64 = 3.0;

pub struct SpeakerBuffer {
    queue: VecDeque<Frame>,
    source_rate: f64,
    /// Source frames consumed per output frame at nominal clock speed.
    base_ratio: f64,
    ratio: f64,
    /// Fractional read position between queue[0] and queue[1].
    pos: f64,
    /// Wanted queue length, in source frames.
    target_fill: f64,
    smoothed_error: f64,
    primed: bool,
}

impl SpeakerBuffer {
    pub fn new(source_rate: u32, output_rate: u32, delay_ms: u32) -> Self {
        let base_ratio = source_rate as f64 / output_rate as f64;
        let mut buffer = Self {
            queue: VecDeque::new(),
            source_rate: source_rate as f64,
            base_ratio,
            ratio: base_ratio,
            pos: 0.0,
            target_fill: 0.0,
            smoothed_error: 0.0,
            primed: false,
        };
        buffer.set_delay_ms(delay_ms);
        buffer
    }

    pub fn set_delay_ms(&mut self, delay_ms: u32) {
        self.target_fill = self.ms_to_frames(BASE_LATENCY_MS + delay_ms as f64);
    }

    /// Called by the capture side with new source audio. `now` is when the capture
    /// callback ran; the current drift control does not use it yet.
    pub fn push(&mut self, frames: &[Frame], _now: Instant) {
        self.queue.extend(frames);
        let max = (self.source_rate * MAX_BUFFER_SECONDS) as usize;
        if self.queue.len() > max {
            let excess = self.queue.len() - max;
            self.queue.drain(..excess);
        }
    }

    #[cfg(test)]
    pub fn buffered_frames(&self) -> usize {
        self.queue.len()
    }

    /// Drops all buffered audio and rebuffers, for example after a speaker reconnects.
    #[allow(dead_code)] // called by the engine's reconnect handling, which lands next
    pub fn reset(&mut self) {
        self.queue.clear();
        self.primed = false;
        self.pos = 0.0;
        self.smoothed_error = 0.0;
        self.ratio = self.base_ratio;
    }

    /// Audio currently buffered for this speaker, in milliseconds.
    #[allow(dead_code)] // shown in the engine status, which lands next
    pub fn buffered_ms(&self) -> f32 {
        (self.queue.len() as f64 / self.source_rate * 1000.0) as f32
    }

    /// Called once at the start of every output callback to adjust playback speed.
    /// `now` is when the playback callback ran; the current drift control does not
    /// use it yet.
    pub fn start_block(&mut self, _now: Instant) {
        if !self.primed {
            return;
        }
        let error = self.queue.len() as f64 - self.target_fill;
        let jump = self.ms_to_frames(JUMP_THRESHOLD_MS);
        if error > jump {
            // Delay was reduced (or audio piled up): skip ahead to the target.
            self.queue.drain(..error as usize);
            self.smoothed_error = 0.0;
        } else if error < -jump {
            // Delay was increased: go silent until the longer delay is buffered.
            self.primed = false;
            return;
        }
        self.smoothed_error += (error - self.smoothed_error) * FILL_SMOOTHING;
        let correction = (self.smoothed_error / (self.source_rate * CORRECTION_SECONDS))
            .clamp(-MAX_CORRECTION, MAX_CORRECTION);
        self.ratio = self.base_ratio * (1.0 + correction);
    }

    /// Next output frame, resampled with linear interpolation.
    pub fn next_frame(&mut self) -> Frame {
        if !self.primed {
            if (self.queue.len() as f64) < self.target_fill {
                return SILENCE;
            }
            self.primed = true;
            self.pos = 0.0;
            self.smoothed_error = 0.0;
        }
        if self.queue.len() < 2 {
            // Ran dry (source stopped playing): rebuffer before playing again.
            self.primed = false;
            return SILENCE;
        }
        let (a, b) = (self.queue[0], self.queue[1]);
        let t = self.pos as f32;
        let out = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        self.pos += self.ratio;
        while self.pos >= 1.0 && !self.queue.is_empty() {
            self.queue.pop_front();
            self.pos -= 1.0;
        }
        out
    }

    fn ms_to_frames(&self, ms: f64) -> f64 {
        ms * self.source_rate / 1000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    fn frames(count: usize, value: f32) -> Vec<Frame> {
        vec![[value, value]; count]
    }

    fn ms(ms: f64) -> usize {
        (ms * RATE as f64 / 1000.0) as usize
    }

    #[test]
    fn silent_until_base_latency_plus_delay_is_buffered() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 100);
        buf.push(&frames(ms(150.0) - 10, 0.5), Instant::now());
        assert_eq!(buf.next_frame(), SILENCE);
        buf.push(&frames(10, 0.5), Instant::now());
        assert_eq!(buf.next_frame(), [0.5, 0.5]);
    }

    #[test]
    fn same_rate_passes_audio_through_unchanged() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        let input: Vec<Frame> = (0..ms(100.0)).map(|i| [i as f32, -(i as f32)]).collect();
        buf.push(&input, Instant::now());
        let output: Vec<Frame> = (0..100).map(|_| buf.next_frame()).collect();
        assert_eq!(output, input[..100]);
    }

    #[test]
    fn converts_sample_rate() {
        let mut buf = SpeakerBuffer::new(44_100, RATE, 0);
        buf.push(&frames(44_100, 0.5), Instant::now());
        let mut played = 0;
        while buf.next_frame() != SILENCE {
            played += 1;
        }
        // One second of 44.1 kHz audio plays as about one second at 48 kHz.
        assert!((47_900..=48_000).contains(&played), "played {played}");
    }

    #[test]
    fn drift_correction_keeps_buffer_near_target_without_dropouts() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        let target = ms(50.0) as i64;
        let mut dropouts = 0;
        let mut error = 0;
        // Speaker clock runs 0.1% fast: it pulls 1001 frames per 1000 captured.
        for step in 0..3_000 {
            buf.push(&frames(1_000, 0.5), Instant::now());
            // Measure where the controller does: after new audio arrives.
            error = buf.buffered_frames() as i64 - target;
            buf.start_block(Instant::now());
            for _ in 0..1_001 {
                if buf.next_frame() == SILENCE && step > 10 {
                    dropouts += 1;
                }
            }
        }
        assert_eq!(dropouts, 0);
        assert!(error.abs() < ms(15.0) as i64, "fill error {error} frames");
    }

    #[test]
    fn increasing_delay_rebuffers_then_plays() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        buf.push(&frames(ms(60.0), 0.5), Instant::now());
        assert_eq!(buf.next_frame(), [0.5, 0.5]);
        buf.set_delay_ms(300);
        buf.start_block(Instant::now());
        assert_eq!(buf.next_frame(), SILENCE);
        buf.push(&frames(ms(300.0), 0.5), Instant::now());
        assert_eq!(buf.next_frame(), [0.5, 0.5]);
    }

    #[test]
    fn reducing_delay_skips_ahead_to_new_target() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 500);
        buf.push(&frames(ms(550.0), 0.5), Instant::now());
        buf.next_frame();
        buf.set_delay_ms(0);
        buf.start_block(Instant::now());
        let error = buf.buffered_frames() as i64 - ms(50.0) as i64;
        assert!(error.abs() < 10, "fill error {error} frames");
    }

    #[test]
    fn reset_drops_buffered_audio_then_rebuffers() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        buf.push(&frames(ms(60.0), 0.5), Instant::now());
        assert_eq!(buf.next_frame(), [0.5, 0.5]);
        buf.reset();
        assert_eq!(buf.buffered_ms(), 0.0);
        assert_eq!(buf.next_frame(), SILENCE);
        buf.push(&frames(ms(60.0), 0.5), Instant::now());
        assert_eq!(buf.next_frame(), [0.5, 0.5]);
    }

    #[test]
    fn reports_buffered_audio_in_milliseconds() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        buf.push(&frames(ms(40.0), 0.5), Instant::now());
        assert!((buf.buffered_ms() - 40.0).abs() < 0.1);
    }
}
