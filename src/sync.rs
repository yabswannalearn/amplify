//! Per-speaker buffer: adds the speaker's delay, converts sample rate and
//! corrects clock drift so every speaker stays in sync with the source.
//!
//! Latency is steered in time, not by queue length. Two clock models turn
//! callback timestamps into "when did the source produce frame k" and "when
//! will the speaker play output frame n". At the start of every output block
//! the buffer works out which source position should play at that moment (its
//! play time minus base + delay) and steers the read position there. The
//! result does not depend on where the capture and playback callbacks happen
//! to fall relative to each other.

use std::time::Instant;

use crate::resample::Kernel;

pub type Frame = [f32; 2];
pub const SILENCE: Frame = [0.0, 0.0];

/// Latency on top of the user delay. It must cover the longest wait for source
/// audio: a 20 ms capture chunk held back by one chunk period, 5 ms of extra
/// scheduling delay, and a 1024-frame output block that is filled all at once.
const BASE_LATENCY_MS: f64 = 80.0;
/// Largest user delay; larger requests are clamped.
const MAX_DELAY_MS: u32 = 2_000;
/// Source audio kept for reading. Covers base + the largest delay with room to spare.
const MAX_BUFFER_SECONDS: f64 = 3.0;
/// A capture callback this much later than the source clock predicts means the
/// source stopped delivering (nothing was playing) and resumed, not scheduling delay.
const GAP_SECONDS: f64 = 0.050;
/// Latency errors above this are fixed by a short fade and a jump. Speed changes
/// capped at 0.5% would take seconds.
const JUMP_SECONDS: f64 = 0.010;
/// Smallest re-positioning worth a fade after a delay change.
const MIN_JUMP_FRAMES: f64 = 1.0;
/// Speed correction removes a latency error over about this long: slow enough
/// that timing noise turns into inaudibly small speed changes.
const CORRECTION_SECONDS: f64 = 2.0;
/// Largest speed correction (0.5%), too small to hear as a pitch change.
const MAX_CORRECTION: f64 = 0.005;
/// Fade around jumps: long enough not to click, short enough to sound like a blip.
const FADE_MS: f64 = 5.0;

/// Clock models keep the earliest callback of each bucket of this length...
const BUCKET_SECONDS: f64 = 0.5;
/// ...for this many buckets (16 s), and fit the clock rate through them.
const HISTORY_BUCKETS: usize = 32;
/// A whole bucket of callbacks this much later than the model means the
/// timeline shifted (a short gap in the stream), not scheduling delay.
const STEP_SECONDS: f64 = 0.005;
/// One callback this much earlier than the model means the same: callbacks are
/// never early. Either the timeline moved earlier, or every callback so far was
/// late (a stream that is still starting up).
const EARLY_SECONDS: f64 = 0.001;
/// Clock rate estimates stay within this of nominal; real crystals are within 0.05%.
const MAX_CLOCK_DEVIATION: f64 = 0.002;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Envelope {
    Steady,
    FadeIn,
    /// Fading out before moving the read position by `jump` source frames.
    FadeOut {
        jump: f64,
    },
    /// Moved back after a delay increase: silent until the read position
    /// reaches `until`, the first frame that was not played yet.
    Mute {
        until: u64,
    },
}

pub struct SpeakerBuffer {
    kernel: Kernel,
    /// Kernel half width in frames: how far past the read position it reads.
    half: u64,
    /// Source frames by absolute index modulo `capacity`. The first `taps - 1`
    /// slots are mirrored past the end so every kernel window is contiguous.
    ring: Vec<Frame>,
    capacity: u64,
    /// Absolute index of the next source frame to arrive.
    written: u64,
    source_rate: f64,
    /// Base + delay, in seconds.
    target_latency: f64,
    /// Reference for turning `Instant`s into seconds.
    epoch: Option<Instant>,
    source_clock: ClockModel,
    output_clock: ClockModel,
    /// Output frames handed out so far; the index of the next one.
    frames_out: u64,
    read_index: u64,
    read_frac: f64,
    /// Source frames advanced per output frame.
    ratio: f64,
    primed: bool,
    /// The delay changed: move to the new position at the next block.
    retarget: bool,
    envelope: Envelope,
    gain: f32,
    fade_step: f32,
    /// Source frames in `silence_from..silence_until` are known to be silence
    /// (before the first push, after `reset`, or a gap in the source).
    silence_from: u64,
    silence_until: u64,
    /// Where the queue was last empty, for `buffered_ms` while not playing.
    fill_start: u64,
}

impl SpeakerBuffer {
    pub fn new(source_rate: u32, output_rate: u32, delay_ms: u32) -> Self {
        assert!(
            source_rate > 0 && output_rate > 0,
            "sample rates must be positive"
        );
        let kernel = Kernel::new(source_rate, output_rate);
        let capacity = (source_rate as f64 * MAX_BUFFER_SECONDS).ceil() as u64;
        let fade_frames = (FADE_MS / 1000.0 * output_rate as f64).max(1.0);
        let mut buffer = Self {
            half: kernel.half_width() as u64,
            ring: vec![SILENCE; capacity as usize + kernel.taps() - 1],
            kernel,
            capacity,
            // Start one full ring in, so everything before the first push reads as silence.
            written: capacity,
            source_rate: source_rate as f64,
            target_latency: 0.0,
            epoch: None,
            source_clock: ClockModel::new(source_rate),
            output_clock: ClockModel::new(output_rate),
            frames_out: 0,
            read_index: 0,
            read_frac: 0.0,
            ratio: source_rate as f64 / output_rate as f64,
            primed: false,
            retarget: false,
            envelope: Envelope::Steady,
            gain: 1.0,
            fade_step: (1.0 / fade_frames) as f32,
            silence_from: 0,
            silence_until: capacity,
            fill_start: capacity,
        };
        buffer.set_delay_ms(delay_ms);
        buffer
    }

    /// Sets the user delay (0..=2000 ms). Takes effect at the next output block
    /// with a short fade: skipping ahead for a decrease, holding silence for an
    /// increase.
    pub fn set_delay_ms(&mut self, delay_ms: u32) {
        let delay_ms = delay_ms.min(MAX_DELAY_MS);
        self.target_latency = (BASE_LATENCY_MS + delay_ms as f64) / 1000.0;
        self.retarget = self.primed;
    }

    /// Called by the capture side with new source audio. `now` is when the
    /// capture callback started.
    pub fn push(&mut self, frames: &[Frame], now: Instant) {
        if frames.is_empty() {
            return;
        }
        let time = self.seconds(now);
        let end = self.written + frames.len() as u64;
        if let Some(late) = self.source_clock.lateness(end, time)
            && late > GAP_SECONDS
        {
            // The source stopped delivering and resumed. Count the missing time
            // as silence so source positions still map to the times they played.
            let missing = (late / self.source_clock.period).round() as u64;
            self.insert_silence(missing);
            self.source_clock.restart();
        }
        self.write(frames);
        self.source_clock.observe(self.written, time);
    }

    /// Drops all buffered audio and rebuffers, for example after a speaker reconnects.
    pub fn reset(&mut self) {
        self.ring.fill(SILENCE);
        self.silence_from = 0;
        self.silence_until = self.written;
        self.fill_start = self.written;
        // The clock rates are those of the same devices, so their estimates are kept.
        self.source_clock.restart();
        self.output_clock.restart();
        self.primed = false;
        self.retarget = false;
        self.envelope = Envelope::Steady;
        self.gain = 1.0;
    }

    /// Audio currently buffered for this speaker, in milliseconds.
    pub fn buffered_ms(&self) -> f32 {
        let start = if self.primed {
            self.read_index
        } else {
            self.fill_start
        };
        let frames = self.written.saturating_sub(start).min(self.capacity);
        (frames as f64 / self.source_rate * 1000.0) as f32
    }

    /// Called once at the start of every output callback, before its frames.
    /// `now` is when the playback callback started.
    pub fn start_block(&mut self, now: Instant) {
        let time = self.seconds(now);
        self.output_clock.observe(self.frames_out, time);
        let Some(target) = self.target_offset() else {
            return;
        };
        if !self.primed {
            self.prime(target);
            return;
        }
        let error = target - self.read_offset();
        if self.window_is_silent() || !self.window_is_valid() {
            // Nothing audible here (or the audio was overwritten): move freely.
            self.set_read_offset(target);
            self.retarget = false;
            self.ratio = self.feedforward_ratio();
            return;
        }
        let retarget = std::mem::take(&mut self.retarget);
        if (retarget && error.abs() >= MIN_JUMP_FRAMES)
            || error.abs() * self.source_clock.period > JUMP_SECONDS
        {
            self.begin_jump(error);
            return;
        }
        let latency_error = error * self.source_clock.period;
        let correction =
            (latency_error / CORRECTION_SECONDS).clamp(-MAX_CORRECTION, MAX_CORRECTION);
        self.ratio = self.feedforward_ratio() * (1.0 + correction);
    }

    /// Next output frame, band-limited interpolation of the source at the read position.
    pub fn next_frame(&mut self) -> Frame {
        self.frames_out += 1;
        if !self.primed {
            return SILENCE;
        }
        if self.read_index + self.half >= self.written || !self.window_is_valid() {
            // Ran dry (the source stopped or fell behind): rebuffer.
            self.primed = false;
            self.fill_start = self.written;
            return SILENCE;
        }
        let out = match self.envelope {
            Envelope::Mute { .. } => SILENCE,
            _ => {
                let [left, right] = self.read_frame();
                [left * self.gain, right * self.gain]
            }
        };
        self.move_read(self.ratio);
        self.step_envelope();
        out
    }

    /// Source position (in frames relative to `written`) that should play at
    /// the start of the current output block, once both clocks are known.
    fn target_offset(&self) -> Option<f64> {
        let play_time = self.output_clock.time_of(self.frames_out)?;
        self.source_clock
            .offset_at(play_time - self.target_latency, self.written)
    }

    fn prime(&mut self, target: f64) {
        if target.floor() + self.half as f64 >= 0.0 {
            return; // The audio for this position has not arrived yet.
        }
        let oldest = self.half as f64 - self.capacity as f64;
        self.set_read_offset(target.max(oldest));
        self.primed = true;
        self.retarget = false;
        self.ratio = self.feedforward_ratio();
        self.envelope = Envelope::FadeIn;
        self.gain = 0.0;
    }

    /// Source frames per output frame at the estimated true clock rates.
    fn feedforward_ratio(&self) -> f64 {
        self.output_clock.period / self.source_clock.period
    }

    fn begin_jump(&mut self, jump: f64) {
        self.ratio = self.feedforward_ratio();
        if let Envelope::Mute { until } = self.envelope {
            // Already silent: move at once.
            self.move_read(jump);
            if self.read_index >= until {
                self.envelope = Envelope::FadeIn;
            }
            return;
        }
        self.envelope = Envelope::FadeOut { jump };
    }

    fn step_envelope(&mut self) {
        match self.envelope {
            Envelope::Steady => {}
            Envelope::FadeIn => {
                self.gain += self.fade_step;
                if self.gain >= 1.0 {
                    self.gain = 1.0;
                    self.envelope = Envelope::Steady;
                }
            }
            Envelope::FadeOut { jump } => {
                self.gain -= self.fade_step;
                if self.gain <= 0.0 {
                    self.gain = 0.0;
                    self.finish_jump(jump);
                }
            }
            Envelope::Mute { until } => {
                if self.read_index >= until {
                    self.envelope = Envelope::FadeIn;
                }
            }
        }
    }

    fn finish_jump(&mut self, jump: f64) {
        let resume_at = self.read_index;
        self.move_read(jump);
        // Moving back must not replay audio: stay silent until we are back where we stopped.
        self.envelope = if jump < 0.0 {
            Envelope::Mute { until: resume_at }
        } else {
            Envelope::FadeIn
        };
    }

    /// Source position the next output frame reads, counted from the first
    /// frame ever pushed. Test-only: the exact reference for sound-quality
    /// measurements (latency is measured from the output itself).
    #[cfg(test)]
    pub fn read_position(&self) -> f64 {
        frames_between(self.read_index, self.capacity) + self.read_frac
    }

    fn read_frame(&self) -> Frame {
        let start = self.read_index + 1 - self.half;
        let slot = (start % self.capacity) as usize;
        let window = &self.ring[slot..slot + self.kernel.taps()];
        self.kernel.interpolate(window, self.read_frac)
    }

    fn read_offset(&self) -> f64 {
        frames_between(self.read_index, self.written) + self.read_frac
    }

    fn set_read_offset(&mut self, offset: f64) {
        let whole = offset.floor();
        self.read_index = self.written.wrapping_add_signed(whole as i64);
        self.read_frac = offset - whole;
    }

    fn move_read(&mut self, frames: f64) {
        let total = self.read_frac + frames;
        let whole = total.floor();
        self.read_index = self.read_index.wrapping_add_signed(whole as i64);
        self.read_frac = total - whole;
    }

    /// The kernel window at the read position lies in known silence.
    fn window_is_silent(&self) -> bool {
        self.read_index + 1 >= self.silence_from + self.half
            && self.read_index + self.half < self.silence_until
    }

    /// The kernel window at the read position has not been overwritten yet.
    fn window_is_valid(&self) -> bool {
        self.read_index + 1 + self.capacity >= self.written + self.half
    }

    fn write(&mut self, frames: &[Frame]) {
        let skip = frames.len().saturating_sub(self.capacity as usize);
        self.written += skip as u64;
        for &frame in &frames[skip..] {
            self.store(self.written, frame);
            self.written += 1;
        }
    }

    fn insert_silence(&mut self, frames: u64) {
        let end = self.written + frames;
        for index in end - frames.min(self.capacity)..end {
            self.store(index, SILENCE);
        }
        self.silence_from = self.written;
        self.silence_until = end;
        self.written = end;
    }

    fn store(&mut self, index: u64, frame: Frame) {
        let slot = (index % self.capacity) as usize;
        self.ring[slot] = frame;
        if slot < self.kernel.taps() - 1 {
            self.ring[self.capacity as usize + slot] = frame;
        }
    }

    /// Seconds since the first timestamp seen. Timestamps from the two callbacks
    /// are taken before the lock, so they can arrive slightly out of order.
    fn seconds(&mut self, now: Instant) -> f64 {
        let epoch = *self.epoch.get_or_insert(now);
        match now.checked_duration_since(epoch) {
            Some(after) => after.as_secs_f64(),
            None => -epoch.duration_since(now).as_secs_f64(),
        }
    }
}

/// Signed `a - b` for absolute frame indices.
fn frames_between(a: u64, b: u64) -> f64 {
    a.wrapping_sub(b) as i64 as f64
}

#[derive(Clone, Copy, Debug)]
struct Point {
    frame: u64,
    time: f64,
}

/// Maps a device's frame count to time, from callback timestamps that are
/// sometimes late but never early.
///
/// It keeps the earliest callback in each half-second bucket, fits the clock
/// rate through those minima (least squares over the last 16 s), and lays the
/// line under the earliest of them. So the model follows the on-time callbacks
/// and ignores late ones. When the timeline itself moves (one callback clearly
/// earlier than the line, or a whole bucket later), the older minima are dropped.
struct ClockModel {
    nominal_period: f64,
    /// Estimated seconds per frame.
    period: f64,
    bucket_frames: u64,
    /// A point on the model line; `None` until the first observation.
    line: Option<Point>,
    history: [Point; HISTORY_BUCKETS],
    history_len: usize,
    history_next: usize,
    bucket_start: u64,
    bucket_min: Point,
}

impl ClockModel {
    fn new(rate: u32) -> Self {
        let period = 1.0 / rate as f64;
        let origin = Point {
            frame: 0,
            time: 0.0,
        };
        Self {
            nominal_period: period,
            period,
            bucket_frames: (BUCKET_SECONDS * rate as f64) as u64,
            line: None,
            history: [origin; HISTORY_BUCKETS],
            history_len: 0,
            history_next: 0,
            bucket_start: 0,
            bucket_min: origin,
        }
    }

    fn is_ready(&self) -> bool {
        self.line.is_some()
    }

    /// Forgets the timeline (after a gap, or when it moved) but keeps the rate estimate.
    fn restart(&mut self) {
        self.line = None;
        self.history_len = 0;
        self.history_next = 0;
    }

    fn time_of(&self, frame: u64) -> Option<f64> {
        let line = self.line?;
        Some(line.time + frames_between(frame, line.frame) * self.period)
    }

    /// How much later than predicted `frame` was observed at `time`.
    fn lateness(&self, frame: u64, time: f64) -> Option<f64> {
        Some(time - self.time_of(frame)?)
    }

    /// Frames from `reference` to the (fractional) frame the clock reaches at `time`.
    fn offset_at(&self, time: f64, reference: u64) -> Option<f64> {
        let line = self.line?;
        Some(frames_between(line.frame, reference) + (time - line.time) / self.period)
    }

    fn observe(&mut self, frame: u64, time: f64) {
        let point = Point { frame, time };
        if self.residual(point) < -EARLY_SECONDS {
            // The older minima lie on another line. Kept, they would bend the rate
            // fit for as long as they stay in the history. So start again from here.
            self.restart();
        }
        if !self.is_ready() {
            self.line = Some(point);
            self.bucket_start = frame;
            self.bucket_min = point;
            return;
        }
        if frame.saturating_sub(self.bucket_start) >= self.bucket_frames {
            self.close_bucket();
            self.bucket_start = frame;
            self.bucket_min = point;
        } else if self.residual(point) < self.residual(self.bucket_min) {
            self.bucket_min = point;
        }
        self.refit();
    }

    fn residual(&self, point: Point) -> f64 {
        self.lateness(point.frame, point.time).unwrap_or(0.0)
    }

    fn close_bucket(&mut self) {
        if self.residual(self.bucket_min) > STEP_SECONDS {
            // Even the earliest callback of a whole bucket was late: the
            // timeline moved, so the older history no longer applies.
            self.history_len = 0;
            self.history_next = 0;
        }
        self.history[self.history_next] = self.bucket_min;
        self.history_next = (self.history_next + 1) % HISTORY_BUCKETS;
        self.history_len = (self.history_len + 1).min(HISTORY_BUCKETS);
    }

    fn refit(&mut self) {
        let reference = self.bucket_min;
        if let Some(period) = self.fit_period(reference) {
            self.period = period;
        }
        let height = |p: &Point| {
            (p.time - reference.time) - frames_between(p.frame, reference.frame) * self.period
        };
        let lowest = self.history[..self.history_len]
            .iter()
            .chain([&reference])
            .min_by(|a, b| height(a).total_cmp(&height(b)))
            .copied();
        self.line = lowest;
    }

    /// Least-squares slope through the bucket minima, once they span at least a bucket.
    fn fit_period(&self, reference: Point) -> Option<f64> {
        let points = &self.history[..self.history_len];
        if points.len() < 2 {
            return None;
        }
        let x = |p: &Point| frames_between(p.frame, reference.frame);
        let y = |p: &Point| p.time - reference.time;
        let n = points.len() as f64;
        let mean_x = points.iter().map(x).sum::<f64>() / n;
        let mean_y = points.iter().map(y).sum::<f64>() / n;
        let (mut sxx, mut sxy) = (0.0, 0.0);
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for p in points {
            let dx = x(p) - mean_x;
            sxx += dx * dx;
            sxy += dx * (y(p) - mean_y);
            lo = lo.min(x(p));
            hi = hi.max(x(p));
        }
        if hi - lo < self.bucket_frames as f64 {
            return None;
        }
        let limit = self.nominal_period * MAX_CLOCK_DEVIATION;
        Some((sxy / sxx).clamp(self.nominal_period - limit, self.nominal_period + limit))
    }
}

#[cfg(test)]
pub mod sim {
    //! Deterministic simulator: no real time, no threads, no hardware.
    //!
    //! Timeline (simulated seconds on the PC clock, which is the reference):
    //! - source frame k is produced at k / actual source rate; the capture
    //!   callback for a chunk ending at frame k is on time at that moment plus
    //!   `capture_delay_s`, and is late by a random amount, never early;
    //! - output frame n plays at `start_s` + n / actual output rate; the
    //!   callback for a block starting at frame n is on time `lead_s` before
    //!   that, and late by a random amount;
    //! - true latency of an output frame = its play time minus the production
    //!   time of the source position it carries, recovered from a quadrature
    //!   probe tone fed through an identical buffer in lockstep.

    use super::{BASE_LATENCY_MS, CORRECTION_SECONDS, Frame, MAX_DELAY_MS, SpeakerBuffer};
    use std::f64::consts::TAU;
    use std::time::{Duration, Instant};

    /// Statistics are kept per window of this many seconds of play time.
    pub const WINDOW_S: f64 = 0.010;
    /// Probe amplitude above which a frame counts as audible. Above the ~9%
    /// undershoot of a band-limited step, where the probe phase is inverted.
    const AUDIBLE: f32 = 0.2;
    /// Probe amplitude above which a frame is at full gain (not fading).
    const FULL: f32 = 0.99;
    /// Coarse probe period: 10.9 s at 48 kHz, so errors up to +-5.4 s decode.
    const COARSE_PERIOD: u64 = 1 << 19;
    /// Fine probe period. It resolves positions to about 3e-4 frames, limited
    /// by the kernel's own phase error at the probe frequency. That is enough
    /// for linear interpolation, but sound-quality references use the buffer's
    /// `read_position` when it has one.
    const FINE_PERIOD: u64 = 1 << 9;
    /// Simulated time starts this far after the real `Instant` used as origin,
    /// so slightly negative times still map to valid `Instant`s.
    const ORIGIN_S: f64 = 10.0;

    pub trait Buffer {
        fn base_latency_s(&self) -> f64;
        fn push(&mut self, frames: &[Frame], now: Instant);
        fn start_block(&mut self, now: Instant);
        fn next_frame(&mut self) -> Frame;
        fn set_delay_ms(&mut self, delay_ms: u32);
        fn reset(&mut self);
        /// The source position the next frame reads, if the buffer can tell.
        fn read_position(&self) -> Option<f64> {
            None
        }
    }

    pub type Factory = fn(u32, u32, u32) -> Box<dyn Buffer>;

    impl Buffer for SpeakerBuffer {
        fn base_latency_s(&self) -> f64 {
            BASE_LATENCY_MS / 1000.0
        }
        fn push(&mut self, frames: &[Frame], now: Instant) {
            SpeakerBuffer::push(self, frames, now);
        }
        fn start_block(&mut self, now: Instant) {
            SpeakerBuffer::start_block(self, now);
        }
        fn next_frame(&mut self) -> Frame {
            SpeakerBuffer::next_frame(self)
        }
        fn set_delay_ms(&mut self, delay_ms: u32) {
            SpeakerBuffer::set_delay_ms(self, delay_ms);
        }
        fn reset(&mut self) {
            SpeakerBuffer::reset(self);
        }
        fn read_position(&self) -> Option<f64> {
            Some(SpeakerBuffer::read_position(self))
        }
    }

    pub fn new_buffer(source_rate: u32, output_rate: u32, delay_ms: u32) -> Box<dyn Buffer> {
        Box::new(SpeakerBuffer::new(source_rate, output_rate, delay_ms))
    }

    /// xorshift64* generator.
    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self((seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xD1B5_4A32_D192_ED03) | 1)
        }

        /// Uniform in 0..1.
        pub fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let x = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (x >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// How late callbacks run.
    #[derive(Clone, Copy, Debug)]
    pub struct Timing {
        /// Usual lateness: uniform in 0..this.
        pub late_max_s: f64,
        /// Chance per callback of a spike instead: uniform in 0..`spike_max_s`.
        pub spike_prob: f64,
        pub spike_max_s: f64,
    }

    impl Timing {
        pub const EXACT: Timing = Timing {
            late_max_s: 0.0,
            spike_prob: 0.0,
            spike_max_s: 0.0,
        };
        pub const STEADY: Timing = Timing {
            late_max_s: 0.002,
            spike_prob: 0.0,
            spike_max_s: 0.0,
        };
        pub const ROUGH: Timing = Timing {
            late_max_s: 0.002,
            spike_prob: 0.02,
            spike_max_s: 0.005,
        };

        fn lateness(&self, rng: &mut Rng) -> f64 {
            let spike = rng.uniform() < self.spike_prob;
            let amount = rng.uniform();
            if spike {
                amount * self.spike_max_s
            } else {
                amount * self.late_max_s
            }
        }
    }

    /// A stream whose callbacks all run `late_s` later than usual until `until_s`, for
    /// example while it starts up. To a clock model that is the same as a timeline that
    /// moves `late_s` earlier at `until_s`.
    #[derive(Clone, Copy, Debug)]
    pub struct WarmUp {
        pub until_s: f64,
        pub late_s: f64,
    }

    /// Extra lateness of a callback that would be on time at `on_time`.
    fn warm_up_lateness(warm_up: Option<WarmUp>, on_time: f64) -> f64 {
        match warm_up {
            Some(warm_up) if on_time < warm_up.until_s => warm_up.late_s,
            _ => 0.0,
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct SourceCfg {
        pub rate: u32,
        pub ppm: f64,
        pub chunk: usize,
        pub timing: Timing,
        pub warm_up: Option<WarmUp>,
        /// Chance per chunk of being held back one chunk period, so it arrives
        /// back to back with the next one.
        pub burst_prob: f64,
        pub capture_delay_s: f64,
    }

    impl SourceCfg {
        pub fn new(rate: u32, chunk: usize) -> Self {
            Self {
                rate,
                ppm: 0.0,
                chunk,
                timing: Timing::STEADY,
                warm_up: None,
                burst_prob: 0.0,
                capture_delay_s: 0.0,
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct SpeakerCfg {
        pub rate: u32,
        pub ppm: f64,
        pub block: usize,
        pub timing: Timing,
        pub warm_up: Option<WarmUp>,
        pub delay_ms: u32,
        /// When output frame 0 plays (the phase against the capture callbacks).
        pub start_s: f64,
        pub lead_s: f64,
    }

    impl SpeakerCfg {
        pub fn new(rate: u32, block: usize) -> Self {
            Self {
                rate,
                ppm: 0.0,
                block,
                timing: Timing::STEADY,
                warm_up: None,
                delay_ms: 0,
                start_s: 0.0137,
                lead_s: 0.0,
            }
        }
    }

    /// No capture callbacks for chunks produced in `start_s..start_s + length_s`
    /// (that audio is never delivered). The first `burst_chunks` chunks after it
    /// arrive back to back.
    #[derive(Clone, Copy, Debug)]
    pub struct Stall {
        pub start_s: f64,
        pub length_s: f64,
        pub burst_chunks: u64,
    }

    #[derive(Clone, Copy, Debug)]
    pub enum Action {
        SetDelay(u32),
        Reset,
    }

    #[derive(Clone, Debug)]
    pub struct Scenario {
        pub source: SourceCfg,
        pub speakers: Vec<SpeakerCfg>,
        pub duration_s: f64,
        pub seed: u64,
        pub stall: Option<Stall>,
        /// (time, speaker, action), in time order.
        pub actions: Vec<(f64, usize, Action)>,
        /// Sine tones, each fed through its own buffer in lockstep.
        pub tones: Vec<f64>,
        pub tone_amp: f32,
        /// Tone output is recorded from this play time on.
        pub audio_from_s: f64,
    }

    impl Scenario {
        pub fn new(source: SourceCfg, speakers: Vec<SpeakerCfg>, duration_s: f64) -> Self {
            Self {
                source,
                speakers,
                duration_s,
                seed: 1,
                stall: None,
                actions: Vec::new(),
                tones: Vec::new(),
                tone_amp: 0.5,
                audio_from_s: 0.0,
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct Window {
        pub frames: u32,
        pub silent: u32,
        pub faded: u32,
        pub audible: u32,
        pub err_sum: f64,
        pub err_min: f64,
        pub err_max: f64,
        /// (play time, latency error) of the first audible frame.
        pub first: Option<(f64, f64)>,
        /// (output frame, source position) of the first and last full-gain frames.
        speed_from: Option<(u64, f64)>,
        speed_to: Option<(u64, f64)>,
    }

    impl Default for Window {
        fn default() -> Self {
            Self {
                frames: 0,
                silent: 0,
                faded: 0,
                audible: 0,
                err_sum: 0.0,
                err_min: f64::INFINITY,
                err_max: f64::NEG_INFINITY,
                first: None,
                speed_from: None,
                speed_to: None,
            }
        }
    }

    impl Window {
        fn is_clean(&self, tolerance_s: f64) -> bool {
            self.silent == 0
                && self.faded == 0
                && self.err_min >= -tolerance_s
                && self.err_max <= tolerance_s
        }

        fn speed(&self, nominal_ratio: f64) -> Option<f64> {
            let ((n0, p0), (n1, p1)) = (self.speed_from?, self.speed_to?);
            if self.silent > 0 || self.faded > 0 || n1 == n0 {
                return None;
            }
            Some((p1 - p0) / (n1 - n0) as f64 / nominal_ratio - 1.0)
        }
    }

    /// Latency error statistics over a time range, in milliseconds.
    #[derive(Clone, Copy, Debug)]
    pub struct Summary {
        pub mean_ms: f64,
        pub min_ms: f64,
        pub max_ms: f64,
        pub audible: u64,
        pub silent: u64,
        pub faded: u64,
        /// Largest |speed - 1| over 10 ms windows, as a fraction.
        pub max_speed: f64,
    }

    impl Summary {
        pub fn p2p_ms(&self) -> f64 {
            self.max_ms - self.min_ms
        }
    }

    pub struct Trace {
        pub windows: Vec<Window>,
        nominal_ratio: f64,
        /// Fine source positions of recorded full-gain frames...
        pub positions: Vec<f64>,
        /// ...and the left channel of each tone at those frames.
        pub tones: Vec<Vec<f32>>,
        /// Left channel of the first tone for every frame from `audio_from_s` on.
        pub raw: Vec<f32>,
    }

    impl Trace {
        fn slot(time: f64) -> usize {
            (time / WINDOW_S).max(0.0) as usize
        }

        fn range(&self, from_s: f64, to_s: f64) -> &[Window] {
            let end = Self::slot(to_s).min(self.windows.len());
            let start = Self::slot(from_s).min(end);
            &self.windows[start..end]
        }

        pub fn summary(&self, from_s: f64, to_s: f64) -> Summary {
            let mut s = Summary {
                mean_ms: f64::NAN,
                min_ms: f64::INFINITY,
                max_ms: f64::NEG_INFINITY,
                audible: 0,
                silent: 0,
                faded: 0,
                max_speed: 0.0,
            };
            let mut sum = 0.0;
            for w in self.range(from_s, to_s) {
                s.audible += w.audible as u64;
                s.silent += w.silent as u64;
                s.faded += w.faded as u64;
                sum += w.err_sum;
                s.min_ms = s.min_ms.min(w.err_min * 1000.0);
                s.max_ms = s.max_ms.max(w.err_max * 1000.0);
                if let Some(speed) = w.speed(self.nominal_ratio) {
                    s.max_speed = s.max_speed.max(speed.abs());
                }
            }
            if s.audible > 0 {
                s.mean_ms = sum / s.audible as f64 * 1000.0;
            }
            s
        }

        /// (play time, latency error in ms) of the first audible frame at or after `from_s`.
        pub fn first_audible_after(&self, from_s: f64) -> Option<(f64, f64)> {
            self.windows[Self::slot(from_s).min(self.windows.len())..]
                .iter()
                .find_map(|w| w.first)
                .map(|(time, err)| (time, err * 1000.0))
        }

        /// Seconds after `after_s` from which every frame to the end of the run
        /// plays at full gain within `tolerance_ms` of the target.
        pub fn landing_time(&self, after_s: f64, tolerance_ms: f64) -> f64 {
            let start = Self::slot(after_s);
            let last_bad = (start..self.windows.len()).rev().find(|&i| {
                let w = &self.windows[i];
                w.frames > 0 && !w.is_clean(tolerance_ms / 1000.0)
            });
            match last_bad {
                Some(i) => (i + 1) as f64 * WINDOW_S - after_s,
                None => 0.0,
            }
        }

        /// Mean latency error (ms) per window, `None` where nothing played cleanly.
        pub fn window_means(&self, from_s: f64, to_s: f64) -> Vec<Option<f64>> {
            self.range(from_s, to_s)
                .iter()
                .map(|w| {
                    (w.audible > 0 && w.silent == 0 && w.faded == 0)
                        .then(|| w.err_sum / w.audible as f64 * 1000.0)
                })
                .collect()
        }
    }

    struct SourceSim {
        cfg: SourceCfg,
        actual_rate: f64,
        stall: Option<Stall>,
        chunk_index: u64,
        last_time: f64,
        next_time: f64,
        next_first: u64,
    }

    impl SourceSim {
        fn new(cfg: SourceCfg, stall: Option<Stall>) -> Self {
            Self {
                cfg,
                actual_rate: cfg.rate as f64 * (1.0 + cfg.ppm * 1e-6),
                stall,
                chunk_index: 0,
                last_time: f64::MIN,
                next_time: 0.0,
                next_first: 0,
            }
        }

        fn on_time(&self, chunk_index: u64) -> f64 {
            ((chunk_index + 1) * self.cfg.chunk as u64) as f64 / self.actual_rate
                + self.cfg.capture_delay_s
        }

        /// Index of the first chunk delivered after the stall.
        fn resume_chunk(&self, stall: Stall) -> u64 {
            let end = stall.start_s + stall.length_s - self.cfg.capture_delay_s;
            (end * self.actual_rate / self.cfg.chunk as f64 - 1.0)
                .ceil()
                .max(0.0) as u64
        }

        fn schedule(&mut self, rng: &mut Rng) {
            loop {
                let chunk = self.chunk_index;
                self.chunk_index += 1;
                let on_time = self.on_time(chunk);
                let mut time = on_time
                    + self.cfg.timing.lateness(rng)
                    + warm_up_lateness(self.cfg.warm_up, on_time);
                if rng.uniform() < self.cfg.burst_prob {
                    time += self.cfg.chunk as f64 / self.actual_rate;
                }
                if let Some(stall) = self.stall {
                    if on_time >= stall.start_s && on_time < stall.start_s + stall.length_s {
                        continue;
                    }
                    let resume = self.resume_chunk(stall);
                    if stall.burst_chunks > 1
                        && chunk >= resume
                        && chunk < resume + stall.burst_chunks
                    {
                        time = time.max(self.on_time(resume + stall.burst_chunks - 1));
                    }
                }
                self.last_time = time.max(self.last_time);
                self.next_time = self.last_time;
                self.next_first = chunk * self.cfg.chunk as u64;
                return;
            }
        }
    }

    struct SpeakerSim {
        cfg: SpeakerCfg,
        actual_rate: f64,
        source_rate: f64,
        frames: u64,
        last_time: f64,
        next_time: f64,
        base_latency_s: f64,
        target_s: f64,
        probe: Box<dyn Buffer>,
        fine: Option<Box<dyn Buffer>>,
        tones: Vec<Box<dyn Buffer>>,
        tone_out: Vec<Frame>,
        audio_from_s: f64,
        trace: Trace,
    }

    impl SpeakerSim {
        fn new(factory: Factory, source: SourceCfg, cfg: SpeakerCfg, sc: &Scenario) -> Self {
            let make = || factory(source.rate, cfg.rate, cfg.delay_ms);
            let probe = make();
            let base_latency_s = probe.base_latency_s();
            Self {
                cfg,
                actual_rate: cfg.rate as f64 * (1.0 + cfg.ppm * 1e-6),
                source_rate: source.rate as f64 * (1.0 + source.ppm * 1e-6),
                frames: 0,
                last_time: f64::MIN,
                next_time: 0.0,
                base_latency_s,
                target_s: base_latency_s + cfg.delay_ms.min(MAX_DELAY_MS) as f64 / 1000.0,
                probe,
                fine: (!sc.tones.is_empty()).then(make),
                tones: sc.tones.iter().map(|_| make()).collect(),
                tone_out: vec![[0.0; 2]; sc.tones.len()],
                audio_from_s: sc.audio_from_s,
                trace: Trace {
                    windows: Vec::new(),
                    nominal_ratio: source.rate as f64 / cfg.rate as f64,
                    positions: Vec::new(),
                    tones: vec![Vec::new(); sc.tones.len()],
                    raw: Vec::new(),
                },
            }
        }

        fn buffers(&mut self) -> impl Iterator<Item = &mut Box<dyn Buffer>> {
            std::iter::once(&mut self.probe)
                .chain(self.fine.as_mut())
                .chain(self.tones.iter_mut())
        }

        fn schedule(&mut self, rng: &mut Rng) {
            let on_time =
                self.cfg.start_s + self.frames as f64 / self.actual_rate - self.cfg.lead_s;
            let late = self.cfg.timing.lateness(rng) + warm_up_lateness(self.cfg.warm_up, on_time);
            self.last_time = (on_time + late).max(self.last_time);
            self.next_time = self.last_time;
        }

        fn apply(&mut self, action: Action) {
            match action {
                Action::SetDelay(ms) => {
                    self.target_s = self.base_latency_s + ms.min(MAX_DELAY_MS) as f64 / 1000.0;
                    self.buffers().for_each(|b| b.set_delay_ms(ms));
                }
                Action::Reset => self.buffers().for_each(|b| b.reset()),
            }
        }

        fn run_block(&mut self, now: Instant) {
            self.buffers().for_each(|b| b.start_block(now));
            for _ in 0..self.cfg.block {
                let probe = self.probe.next_frame();
                let reference = self.tones.first().and_then(|b| b.read_position());
                let fine = self.fine.as_mut().map(|b| b.next_frame());
                for (out, buffer) in self.tone_out.iter_mut().zip(self.tones.iter_mut()) {
                    *out = buffer.next_frame();
                }
                self.record(probe, fine, reference);
                self.frames += 1;
            }
        }

        fn record(&mut self, probe: Frame, fine: Option<Frame>, reference: Option<f64>) {
            let play = self.cfg.start_s + self.frames as f64 / self.actual_rate;
            let slot = Trace::slot(play);
            if self.trace.windows.len() <= slot {
                self.trace.windows.resize(slot + 1, Window::default());
            }
            if let Some(out) = self.tone_out.first()
                && play >= self.audio_from_s
            {
                self.trace.raw.push(out[0]);
            }
            let window = &mut self.trace.windows[slot];
            window.frames += 1;
            let amp = probe[0].hypot(probe[1]);
            if amp < AUDIBLE {
                window.silent += 1;
                return;
            }
            let expected = (play - self.target_s) * self.source_rate;
            let position = unwrap(
                phase_position(probe, COARSE_PERIOD),
                expected,
                COARSE_PERIOD,
            );
            let err = play - position / self.source_rate - self.target_s;
            window.audible += 1;
            window.err_sum += err;
            window.err_min = window.err_min.min(err);
            window.err_max = window.err_max.max(err);
            window.first.get_or_insert((play, err));
            if amp < FULL {
                window.faded += 1;
                return;
            }
            window.speed_from.get_or_insert((self.frames, position));
            window.speed_to = Some((self.frames, position));
            if let Some(fine) = fine
                && play >= self.audio_from_s
                && fine[0].hypot(fine[1]) >= FULL
            {
                let precise = reference.unwrap_or_else(|| {
                    unwrap(phase_position(fine, FINE_PERIOD), position, FINE_PERIOD)
                });
                self.trace.positions.push(precise);
                for (track, out) in self.trace.tones.iter_mut().zip(&self.tone_out) {
                    track.push(out[0]);
                }
            }
        }
    }

    fn quadrature(frame: u64, period: u64) -> Frame {
        let angle = TAU * (frame % period) as f64 / period as f64;
        [angle.cos() as f32, angle.sin() as f32]
    }

    fn tone_value(position: f64, freq: f64, rate: u32, amp: f64) -> f64 {
        amp * (TAU * (freq * position / rate as f64).fract()).sin()
    }

    /// Source position modulo `period` encoded by a quadrature probe frame.
    fn phase_position(frame: Frame, period: u64) -> f64 {
        let angle = (frame[1] as f64).atan2(frame[0] as f64);
        (angle / TAU * period as f64).rem_euclid(period as f64)
    }

    /// The value congruent to `value` modulo `period` nearest to `expected`.
    fn unwrap(value: f64, expected: f64, period: u64) -> f64 {
        let period = period as f64;
        let diff = (value - expected).rem_euclid(period);
        let diff = if diff >= period / 2.0 {
            diff - period
        } else {
            diff
        };
        expected + diff
    }

    pub fn run(factory: Factory, sc: &Scenario) -> Vec<Trace> {
        let origin = Instant::now();
        let at = |t: f64| origin + Duration::from_secs_f64(t + ORIGIN_S);
        let mut rng = Rng::new(sc.seed);
        let mut source = SourceSim::new(sc.source, sc.stall);
        let mut speakers: Vec<SpeakerSim> = sc
            .speakers
            .iter()
            .map(|&cfg| SpeakerSim::new(factory, sc.source, cfg, sc))
            .collect();
        source.schedule(&mut rng);
        speakers.iter_mut().for_each(|s| s.schedule(&mut rng));
        let mut next_action = 0;
        loop {
            let (index, speaker_time) = speakers
                .iter()
                .enumerate()
                .map(|(i, s)| (i, s.next_time))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .expect("at least one speaker");
            let time = source.next_time.min(speaker_time);
            if time > sc.duration_s {
                break;
            }
            while let Some(&(when, speaker, action)) = sc.actions.get(next_action)
                && when <= time
            {
                speakers[speaker].apply(action);
                next_action += 1;
            }
            if source.next_time <= speaker_time {
                deliver_chunk(&source, &mut speakers, sc, at(time));
                source.schedule(&mut rng);
            } else {
                speakers[index].run_block(at(time));
                speakers[index].schedule(&mut rng);
            }
        }
        speakers.into_iter().map(|s| s.trace).collect()
    }

    fn deliver_chunk(source: &SourceSim, speakers: &mut [SpeakerSim], sc: &Scenario, now: Instant) {
        let frames = source.next_first..source.next_first + source.cfg.chunk as u64;
        let coarse: Vec<Frame> = frames
            .clone()
            .map(|k| quadrature(k, COARSE_PERIOD))
            .collect();
        let fine: Vec<Frame> = frames.clone().map(|k| quadrature(k, FINE_PERIOD)).collect();
        let tones: Vec<Vec<Frame>> = sc
            .tones
            .iter()
            .map(|&freq| {
                frames
                    .clone()
                    .map(|k| {
                        let v = tone_value(k as f64, freq, sc.source.rate, sc.tone_amp as f64);
                        [v as f32; 2]
                    })
                    .collect()
            })
            .collect();
        for speaker in speakers {
            speaker.probe.push(&coarse, now);
            if let Some(buffer) = speaker.fine.as_mut() {
                buffer.push(&fine, now);
            }
            for (buffer, chunk) in speaker.tones.iter_mut().zip(&tones) {
                buffer.push(chunk, now);
            }
        }
    }

    /// Gain (dB), signal-to-error ratio (dB) and output power relative to the
    /// input (dB) of tone `index` in a trace.
    pub fn tone_quality(
        trace: &Trace,
        index: usize,
        freq: f64,
        source_rate: u32,
        amp: f32,
    ) -> (f64, f64, f64) {
        let (mut signal, mut error, mut cross, mut power) = (0.0, 0.0, 0.0, 0.0);
        for (&position, &out) in trace.positions.iter().zip(&trace.tones[index]) {
            let exact = tone_value(position, freq, source_rate, amp as f64);
            let out = out as f64;
            signal += exact * exact;
            error += (out - exact) * (out - exact);
            cross += out * exact;
            power += out * out;
        }
        (
            20.0 * (cross / signal).abs().log10(),
            10.0 * (signal / error).log10(),
            10.0 * (power / signal).log10(),
        )
    }

    // ---- Scenarios shared by the regression tests and the before/after table ----

    pub const DRIFTS: [f64; 7] = [0.0, 20.0, -20.0, 100.0, -100.0, 500.0, -500.0];
    pub const RATE_PAIRS: [(u32, u32); 3] = [(48_000, 48_000), (44_100, 48_000), (48_000, 44_100)];

    /// Every combination of drift, rates, capture chunk (10/20 ms) and output
    /// block (10 ms / 1024 frames), 20 s each; `rough` adds bursts and spikes.
    pub fn sweep(factory: Factory, rough: bool) -> Vec<(String, Summary)> {
        let mut results = Vec::new();
        for (source, output) in RATE_PAIRS {
            for chunk_ms in [10, 20] {
                for block in [frames_in(output, 10), 1024] {
                    for drift in DRIFTS {
                        let chunk = frames_in(source, chunk_ms);
                        let mut sc = single(source, output, drift, chunk, block);
                        sc.seed = results.len() as u64;
                        if rough {
                            roughen(&mut sc);
                        }
                        let label = format!(
                            "{source}->{output} chunk {chunk_ms} ms block {block} drift {drift} ppm"
                        );
                        results.push((label, steady(factory, &sc)));
                    }
                }
            }
        }
        results
    }

    /// Steady state is measured after this much simulated time.
    pub const SETTLE_S: f64 = 5.0;

    /// Frames in `ms` milliseconds at `rate`.
    pub fn frames_in(rate: u32, ms: u32) -> usize {
        (rate as u64 * ms as u64 / 1000) as usize
    }

    /// One source and one speaker, with `drift_ppm` split between the two clocks.
    pub fn single(
        source_rate: u32,
        output_rate: u32,
        drift_ppm: f64,
        chunk: usize,
        block: usize,
    ) -> Scenario {
        let mut source = SourceCfg::new(source_rate, chunk);
        source.ppm = drift_ppm / 2.0;
        let mut speaker = SpeakerCfg::new(output_rate, block);
        speaker.ppm = -drift_ppm / 2.0;
        Scenario::new(source, vec![speaker], 20.0)
    }

    /// Rough callbacks: lateness spikes up to 5 ms and occasional double-chunk bursts.
    pub fn roughen(sc: &mut Scenario) {
        sc.source.timing = Timing::ROUGH;
        sc.source.burst_prob = 0.01;
        for speaker in &mut sc.speakers {
            speaker.timing = Timing::ROUGH;
        }
    }

    /// Steady-state summary of speaker 0.
    pub fn steady(factory: Factory, sc: &Scenario) -> Summary {
        run(factory, sc)[0].summary(SETTLE_S, sc.duration_s)
    }

    /// Per-seed (first audible error, settled mean error) in ms, with the output
    /// stream starting `join_s` after the source plus a random phase against
    /// the capture callbacks.
    pub fn start_and_settle(
        factory: Factory,
        seeds: u64,
        join_s: f64,
        duration_s: f64,
    ) -> Vec<(f64, f64)> {
        (0..seeds)
            .map(|seed| {
                let mut sc = single(48_000, 48_000, 0.0, 480, 480);
                sc.seed = seed + 100;
                sc.duration_s = duration_s;
                sc.speakers[0].start_s = join_s + Rng::new(seed).uniform() * 0.05;
                let trace = &run(factory, &sc)[0];
                let first = trace.first_audible_after(0.0).map_or(f64::NAN, |f| f.1);
                let settled = trace.summary(duration_s - 2.0, duration_s).mean_ms;
                (first, settled)
            })
            .collect()
    }

    /// Changes the delay from `from_ms` to `to_ms` at 3 s. Returns the landing
    /// time (s) and the error range (ms) from 1 s after landing to the end.
    pub fn delay_change(factory: Factory, from_ms: u32, to_ms: u32, seed: u64) -> (f64, Summary) {
        const CHANGE_S: f64 = 3.0;
        let mut sc = single(48_000, 48_000, 20.0, 480, 480);
        sc.seed = seed;
        sc.speakers[0].delay_ms = from_ms;
        sc.duration_s = CHANGE_S + to_ms.max(from_ms) as f64 / 1000.0 + 12.0;
        sc.actions = vec![(CHANGE_S, 0, Action::SetDelay(to_ms))];
        let trace = &run(factory, &sc)[0];
        let landing = trace.landing_time(CHANGE_S, 2.0);
        let after = trace.summary(CHANGE_S + landing + 1.0, sc.duration_s);
        (landing, after)
    }

    /// Largest amount in ms that the latency falls below its own settled value
    /// (mean of the last 2 s) from 0.2 s after a delay change to the end, so a
    /// skip that overshoots counts even when it stays inside the landing band.
    pub fn dip_after_change(factory: Factory, from_ms: u32, to_ms: u32, seed: u64) -> f64 {
        const CHANGE_S: f64 = 3.0;
        let mut sc = single(48_000, 48_000, 20.0, 480, 480);
        sc.seed = seed;
        sc.speakers[0].delay_ms = from_ms;
        sc.duration_s = 30.0;
        sc.actions = vec![(CHANGE_S, 0, Action::SetDelay(to_ms))];
        let trace = &run(factory, &sc)[0];
        let settled = trace.summary(sc.duration_s - 2.0, sc.duration_s).mean_ms;
        trace
            .window_means(CHANGE_S + 0.2, sc.duration_s)
            .iter()
            .flatten()
            .map(|m| settled - m)
            .fold(0.0, f64::max)
    }

    /// 3 s source stall at 6 s. Returns (first audible error after the stall in
    /// ms, summary from 2 s after resuming to the end).
    pub fn stall(factory: Factory, burst_chunks: u64) -> (f64, Summary) {
        let mut sc = single(48_000, 48_000, 20.0, 480, 480);
        sc.duration_s = 15.0;
        sc.stall = Some(Stall {
            start_s: 6.0,
            length_s: 3.0,
            burst_chunks,
        });
        let trace = &run(factory, &sc)[0];
        let first = trace.first_audible_after(9.0).map_or(f64::NAN, |f| f.1);
        (first, trace.summary(11.0, sc.duration_s))
    }

    /// Reset at 6 s. Returns (first audible error after the reset in ms,
    /// summary from 2 s after it to the end).
    pub fn reset(factory: Factory) -> (f64, Summary) {
        let mut sc = single(48_000, 48_000, 20.0, 480, 480);
        sc.duration_s = 12.0;
        sc.actions = vec![(6.0, 0, Action::Reset)];
        let trace = &run(factory, &sc)[0];
        let first = trace.first_audible_after(6.0).map_or(f64::NAN, |f| f.1);
        (first, trace.summary(8.0, sc.duration_s))
    }

    #[derive(Clone, Copy, Debug)]
    pub enum Stream {
        Capture,
        Playback,
    }

    /// Every callback of `stream` runs 4 ms late until `until_s`, then on time. Returns
    /// (seconds from `until_s` until the latency is back within 2 ms for good, summary
    /// from three time constants of the speed correction after it to the end; by then a
    /// 4 ms error is down to 0.2 ms).
    pub fn late_callbacks(
        factory: Factory,
        stream: Stream,
        until_s: f64,
        seed: u64,
    ) -> (f64, Summary) {
        let mut sc = single(48_000, 48_000, 20.0, 480, 480);
        sc.seed = seed;
        sc.duration_s = until_s + 20.0;
        let warm_up = Some(WarmUp {
            until_s,
            late_s: 0.004,
        });
        match stream {
            Stream::Capture => sc.source.warm_up = warm_up,
            Stream::Playback => sc.speakers[0].warm_up = warm_up,
        }
        let trace = &run(factory, &sc)[0];
        let landing = trace.landing_time(until_s, 2.0);
        let corrected = until_s + 3.0 * CORRECTION_SECONDS;
        (landing, trace.summary(corrected, sc.duration_s))
    }

    /// Two speakers on one capture stream: 48 kHz / 480 frames / +20 ppm and
    /// 44.1 kHz / 1024 frames / -80 ppm, the source at +10 ppm.
    pub fn two_speakers(duration_s: f64) -> Scenario {
        let mut source = SourceCfg::new(48_000, 480);
        source.ppm = 10.0;
        let mut a = SpeakerCfg::new(48_000, 480);
        a.ppm = 20.0;
        let mut b = SpeakerCfg::new(44_100, 1024);
        b.ppm = -80.0;
        b.start_s = 0.0311;
        Scenario::new(source, vec![a, b], duration_s)
    }

    /// Per-window offset between speaker 0 and speaker 1 (ms), where both play cleanly.
    pub fn offsets(traces: &[Trace], from_s: f64, to_s: f64) -> Vec<f64> {
        let a = traces[0].window_means(from_s, to_s);
        let b = traces[1].window_means(from_s, to_s);
        a.iter()
            .zip(&b)
            .filter_map(|(a, b)| Some((*a)? - (*b)?))
            .collect()
    }

    /// (mean, peak to peak) of a list of values.
    pub fn mean_p2p(values: &[f64]) -> (f64, f64) {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (mean, max - min)
    }

    /// Runs `tones` through the buffer (10 ms capture chunks, `block`-frame
    /// output blocks) and returns (gain, SER, power) per tone.
    pub fn tones(
        factory: Factory,
        source_rate: u32,
        output_rate: u32,
        drift_ppm: f64,
        block: usize,
        tones: &[f64],
    ) -> Vec<(f64, f64, f64)> {
        let chunk = frames_in(source_rate, 10);
        let mut sc = single(source_rate, output_rate, drift_ppm, chunk, block);
        sc.duration_s = 2.5;
        sc.audio_from_s = 1.0;
        sc.tones = tones.to_vec();
        let trace = &run(factory, &sc)[0];
        tones
            .iter()
            .enumerate()
            .map(|(i, &freq)| tone_quality(trace, i, freq, source_rate, sc.tone_amp))
            .collect()
    }

    /// Changes the delay at 3 s with a 997 Hz tone playing. Returns the largest
    /// sample-to-sample step around the change and the largest step of the clean tone.
    pub fn click(factory: Factory, from_ms: u32, to_ms: u32) -> (f32, f32) {
        const CHANGE_S: f64 = 3.0;
        // Not a divisor of 48 kHz, so a hard cut cannot land phase-continuous by luck.
        const FREQ: f64 = 997.0;
        let mut sc = single(48_000, 48_000, 20.0, 480, 480);
        sc.speakers[0].delay_ms = from_ms;
        sc.duration_s = CHANGE_S + to_ms.max(from_ms) as f64 / 1000.0 + 0.5;
        sc.actions = vec![(CHANGE_S, 0, Action::SetDelay(to_ms))];
        sc.tones = vec![FREQ];
        sc.audio_from_s = CHANGE_S - 0.1;
        let trace = &run(factory, &sc)[0];
        let step = trace
            .raw
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max);
        let natural = (TAU * FREQ / 48_000.0) as f32 * sc.tone_amp;
        (step, natural)
    }
}

#[cfg(test)]
mod tests {
    use super::sim::{self, Action, Buffer, Stall, Stream, Timing};
    use super::*;
    use std::collections::VecDeque;
    use std::time::Duration;

    const RATE: u32 = 48_000;
    const NEW: sim::Factory = sim::new_buffer;

    fn frames(count: usize, value: f32) -> Vec<Frame> {
        vec![[value, value]; count]
    }

    fn ms(ms: f64) -> usize {
        (ms * RATE as f64 / 1000.0) as usize
    }

    /// Plays source frames in order from the first output block after audio arrives.
    struct Fifo(VecDeque<Frame>, bool);

    impl Buffer for Fifo {
        fn base_latency_s(&self) -> f64 {
            0.010
        }
        fn push(&mut self, frames: &[Frame], _now: Instant) {
            self.0.extend(frames);
        }
        fn start_block(&mut self, _now: Instant) {
            self.1 |= !self.0.is_empty();
        }
        fn next_frame(&mut self) -> Frame {
            match self.1 {
                true => self.0.pop_front().unwrap_or(SILENCE),
                false => SILENCE,
            }
        }
        fn set_delay_ms(&mut self, _delay_ms: u32) {}
        fn reset(&mut self) {}
    }

    fn fifo(_: u32, _: u32, _: u32) -> Box<dyn Buffer> {
        Box::new(Fifo(VecDeque::new(), false))
    }

    // ---- edge cases ----

    #[test]
    fn simulator_measures_a_known_latency_exactly() {
        // Chunk 0 (frames 0..480) arrives at 10 ms, exactly when the block
        // starting at output frame 480 plays: every frame plays 10 ms late.
        let mut sc = sim::single(RATE, RATE, 0.0, 480, 480);
        sc.source.timing = Timing::EXACT;
        sc.speakers[0].timing = Timing::EXACT;
        sc.speakers[0].start_s = 0.0;
        sc.duration_s = 2.0;
        let s = sim::run(fifo, &sc)[0].summary(0.5, 2.0);
        assert!(s.min_ms.abs() < 1e-4 && s.max_ms.abs() < 1e-4, "{s:?}");
        assert_eq!(s.silent + s.faded, 0);
    }

    #[test]
    fn is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<SpeakerBuffer>();
    }

    #[test]
    fn silent_and_finite_before_any_audio_arrives() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        let now = Instant::now();
        buf.start_block(now);
        assert!((0..1_000).all(|_| buf.next_frame() == SILENCE));
        buf.push(&[], now);
        assert_eq!(buf.buffered_ms(), 0.0);
    }

    #[test]
    fn pushes_at_one_instant_without_blocks_stay_sane() {
        // The v0.1 tests drove the buffer like this; it must not panic or produce NaN.
        let mut buf = SpeakerBuffer::new(44_100, RATE, 0);
        let now = Instant::now();
        buf.push(&frames(44_100, 0.5), now);
        assert!((0..100).all(|_| buf.next_frame() == SILENCE));
        buf.start_block(now);
        let out: Vec<Frame> = (0..48_000).map(|_| buf.next_frame()).collect();
        assert!(
            out.iter()
                .flatten()
                .all(|v| v.is_finite() && v.abs() <= 0.6)
        );
    }

    #[test]
    fn timestamps_out_of_order_are_handled() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        let t0 = Instant::now() + Duration::from_secs(1);
        buf.start_block(t0);
        buf.push(&frames(480, 0.5), t0 - Duration::from_millis(3));
        buf.start_block(t0 - Duration::from_millis(1));
        assert!((0..480).all(|_| buf.next_frame()[0].is_finite()));
    }

    #[test]
    fn reports_buffered_audio_in_milliseconds() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        buf.push(&frames(ms(40.0), 0.5), Instant::now());
        assert!((buf.buffered_ms() - 40.0).abs() < 0.1);
    }

    #[test]
    fn reset_drops_buffered_audio() {
        let mut buf = SpeakerBuffer::new(RATE, RATE, 0);
        buf.push(&frames(ms(60.0), 0.5), Instant::now());
        buf.reset();
        assert_eq!(buf.buffered_ms(), 0.0);
        assert_eq!(buf.next_frame(), SILENCE);
    }

    #[test]
    fn delay_above_the_maximum_is_clamped() {
        let mut sc = sim::single(RATE, RATE, 0.0, 480, 480);
        sc.speakers[0].delay_ms = 5_000;
        sc.duration_s = 4.0;
        let trace = &sim::run(NEW, &sc)[0];
        // The simulator measures against base + 2000 ms.
        let (_, err) = trace.first_audible_after(0.0).expect("plays");
        assert!(err.abs() <= 2.0, "first audible error {err} ms");
    }

    // ---- (b) priming: silent until base + delay has passed, then on target ----

    #[test]
    fn silent_until_base_latency_plus_delay_then_on_target() {
        for seed in 0..4 {
            let mut sc = sim::single(RATE, RATE, 0.0, 480, 480);
            sc.seed = seed;
            sc.speakers[0].delay_ms = 100;
            sc.speakers[0].start_s = seed as f64 * 0.0071;
            sc.duration_s = 1.0;
            let trace = &sim::run(NEW, &sc)[0];
            let (time, err) = trace.first_audible_after(0.0).expect("plays");
            // The source starts at 0, so nothing may play before base + delay.
            assert!(
                time >= BASE_LATENCY_MS / 1000.0 + 0.1 - 0.002,
                "played at {time}"
            );
            assert!(
                err.abs() <= 2.0,
                "seed {seed}: first audible error {err} ms"
            );
        }
    }

    // ---- (a) phase wander: latency must not depend on callback phase ----

    #[test]
    fn settled_latency_does_not_depend_on_callback_phase() {
        let runs = sim::start_and_settle(NEW, 8, 0.0, 4.0);
        let settled: Vec<f64> = runs.iter().map(|r| r.1).collect();
        let (mean, spread) = sim::mean_p2p(&settled);
        assert!(
            mean.abs() <= 0.5 && spread <= 1.0,
            "mean {mean} ms, spread {spread} ms"
        );
        for (first, _) in runs {
            assert!(first.abs() <= 2.0, "first audible error {first} ms");
        }
    }

    // ---- steady state under drift and rate conversion ----

    fn assert_steady(s: &sim::Summary, max_p2p_ms: f64) {
        assert!(s.audible > 0, "nothing played");
        assert_eq!(s.silent + s.faded, 0, "dropouts: {s:?}");
        assert!(s.mean_ms.abs() <= 0.5, "mean error: {s:?}");
        assert!(s.p2p_ms() <= max_p2p_ms, "peak to peak: {s:?}");
        assert!(s.max_speed <= MAX_CORRECTION, "speed: {s:?}");
    }

    #[test]
    fn holds_latency_converting_44k1_to_48k_with_fast_drift() {
        let mut sc = sim::single(44_100, RATE, 500.0, 441, 1024);
        sc.duration_s = 9.0;
        assert_steady(&sim::steady(NEW, &sc), 1.0);
    }

    #[test]
    fn holds_latency_converting_48k_to_44k1_with_slow_drift() {
        let mut sc = sim::single(RATE, 44_100, -500.0, 960, 441);
        sc.duration_s = 9.0;
        assert_steady(&sim::steady(NEW, &sc), 1.0);
    }

    #[test]
    fn holds_latency_through_bursts_and_lateness_spikes() {
        let mut sc = sim::single(RATE, RATE, 100.0, 960, 1024);
        sim::roughen(&mut sc);
        sc.source.burst_prob = 0.05;
        sc.duration_s = 9.0;
        assert_steady(&sim::steady(NEW, &sc), 2.0);
    }

    #[test]
    fn extreme_drift_of_1000_ppm_plays_without_dropouts() {
        let mut sc = sim::single(RATE, RATE, 1_000.0, 480, 480);
        sc.duration_s = 9.0;
        let s = sim::steady(NEW, &sc);
        assert_eq!(s.silent + s.faded, 0, "{s:?}");
        assert!(s.mean_ms.abs() <= 0.5, "{s:?}");
    }

    // ---- (c), (d) delay changes land at once ----

    #[test]
    fn small_delay_changes_land_within_150_ms() {
        for (from, to) in [(100, 150), (150, 100), (100, 101), (101, 100)] {
            let (landing, after) = sim::delay_change(NEW, from, to, 3);
            let allowed = 0.150 + to.saturating_sub(from) as f64 / 1000.0;
            assert!(
                landing <= allowed,
                "{from}->{to} ms landed after {landing} s"
            );
            assert!(
                after.min_ms >= -2.0 && after.max_ms <= 2.0,
                "{from}->{to}: {after:?}"
            );
        }
    }

    #[test]
    fn large_delay_decrease_skips_ahead_without_overshoot() {
        let (landing, after) = sim::delay_change(NEW, 500, 0, 4);
        assert!(landing <= 0.150, "landed after {landing} s");
        assert!(after.min_ms >= -1.0 && after.max_ms <= 1.0, "{after:?}");
        // v0.1 dipped 1.39 ms below its own settled latency here.
        let dip = sim::dip_after_change(NEW, 500, 0, 4);
        assert!(dip <= 0.5, "dipped {dip} ms below settled");
    }

    #[test]
    fn late_joining_speaker_starts_on_target() {
        // The output stream opens 1.5 s after audio is already flowing.
        for (first, settled) in sim::start_and_settle(NEW, 8, 1.5, 6.0) {
            assert!(first.abs() <= 2.0, "first audible error {first} ms");
            assert!(settled.abs() <= 0.5, "settled at {settled} ms");
        }
    }

    #[test]
    fn increasing_delay_holds_silence_then_lands() {
        let (landing, after) = sim::delay_change(NEW, 0, 300, 5);
        assert!(landing <= 0.450, "landed after {landing} s");
        assert!(after.min_ms >= -1.0 && after.max_ms <= 1.0, "{after:?}");
    }

    #[test]
    fn delay_changes_do_not_click() {
        for (from, to) in [(100, 40), (40, 100)] {
            let (step, natural) = sim::click(NEW, from, to);
            assert!(
                step <= natural * 1.1,
                "{from}->{to}: step {step}, tone alone {natural}"
            );
        }
    }

    // ---- stalls and reset ----

    #[test]
    fn source_stall_resumes_on_target() {
        for burst in [0, 3] {
            let (first, after) = sim::stall(NEW, burst);
            assert!(first.abs() <= 2.0, "burst {burst}: first error {first} ms");
            assert_steady(&after, 1.0);
        }
    }

    #[test]
    fn reset_rebuffers_and_lands_on_target() {
        let (first, after) = sim::reset(NEW);
        assert!(first.abs() <= 2.0, "first error {first} ms");
        assert_steady(&after, 1.0);
    }

    #[test]
    fn very_late_playback_callbacks_cost_nothing() {
        // A late callback has no missing frames: it must not move the latency.
        let mut sc = sim::single(RATE, RATE, 20.0, 480, 480);
        sc.speakers[0].timing = Timing {
            late_max_s: 0.002,
            spike_prob: 0.005,
            spike_max_s: 0.060,
        };
        sc.duration_s = 12.0;
        assert_steady(&sim::steady(NEW, &sc), 1.0);
    }

    #[test]
    fn short_source_gap_below_the_gap_threshold_recovers() {
        // A 30 ms gap looks like lateness at first; the clock model notices
        // that the whole timeline moved once a full bucket stays late.
        let mut sc = sim::single(RATE, RATE, 20.0, 480, 480);
        sc.duration_s = 12.0;
        sc.stall = Some(Stall {
            start_s: 6.0,
            length_s: 0.030,
            burst_chunks: 0,
        });
        let trace = &sim::run(NEW, &sc)[0];
        let landing = trace.landing_time(6.0, 2.0);
        println!("30 ms gap: back within 2 ms after {landing:.2} s");
        assert!(landing <= 2.0, "landed after {landing} s");
        assert_steady(&trace.summary(6.0 + landing, sc.duration_s), 1.0);
    }

    // ---- callbacks that get earlier ----

    /// The latency must be back within 2 ms for good 3 s after the callbacks of `stream`
    /// stop running late, and steady once the speed correction has finished.
    fn assert_recovers(stream: Stream, until_s: f64, seed: u64) -> (f64, sim::Summary) {
        let (landing, after) = sim::late_callbacks(NEW, stream, until_s, seed);
        assert!(
            landing <= 3.0,
            "{stream:?} late until {until_s} s, seed {seed}: landed after {landing} s"
        );
        assert_steady(&after, 1.0);
        (landing, after)
    }

    #[test]
    fn latency_recovers_when_late_callbacks_settle() {
        // While a stream starts up (1.2 s), and later (6 s). To a clock model the second
        // is the same as a timeline that moves 4 ms earlier.
        for stream in [Stream::Playback, Stream::Capture] {
            for until_s in [1.2, 6.0] {
                assert_recovers(stream, until_s, 1);
            }
        }
    }

    // ---- two speakers on one capture stream ----

    #[test]
    fn two_speakers_stay_aligned() {
        let sc = sim::two_speakers(9.0);
        let traces = sim::run(NEW, &sc);
        let (mean, p2p) = sim::mean_p2p(&sim::offsets(&traces, sim::SETTLE_S, sc.duration_s));
        assert!(
            mean.abs() <= 0.5 && p2p <= 1.5,
            "offset mean {mean} ms, p2p {p2p} ms"
        );
    }

    // ---- (e) sound quality through the whole buffer ----

    #[test]
    fn same_rate_with_drift_is_flat_and_clean() {
        let tones = [20.0, 1_000.0, 16_000.0];
        for (freq, (gain, ser, _)) in tones
            .iter()
            .zip(sim::tones(NEW, RATE, RATE, 100.0, 480, &tones))
        {
            assert!(
                gain.abs() <= 0.1 && ser >= 70.0,
                "{freq} Hz: {gain} dB, SER {ser} dB"
            );
        }
    }

    #[test]
    fn rate_conversion_is_flat_and_clean() {
        let tones = [20.0, 1_000.0, 16_000.0];
        for (source, output) in [(44_100, RATE), (RATE, 44_100)] {
            let results = sim::tones(NEW, source, output, 100.0, 1024, &tones);
            for (freq, (gain, ser, _)) in tones.iter().zip(results) {
                assert!(
                    gain.abs() <= 0.5 && ser >= 60.0,
                    "{source}->{output} {freq} Hz: {gain} dB, SER {ser} dB"
                );
            }
        }
    }

    #[test]
    fn downsampling_removes_tones_above_the_output_nyquist() {
        let (_, _, power) = sim::tones(NEW, RATE, 44_100, 100.0, 441, &[23_000.0])[0];
        assert!(power <= -50.0, "23 kHz at {power} dB");
    }

    // ---- long sweeps: cargo test --release --example sync_core -- --ignored ----

    fn report_sweep(results: &[(String, sim::Summary)], max_p2p_ms: f64) {
        let worst =
            |f: fn(&sim::Summary) -> f64| results.iter().map(|r| f(&r.1)).fold(0.0, f64::max);
        println!(
            "{} runs: worst |mean| {:.3} ms, worst p2p {:.3} ms, worst speed {:.4}%, dropout frames {}",
            results.len(),
            worst(|s| s.mean_ms.abs()),
            worst(|s| s.p2p_ms()),
            worst(|s| s.max_speed) * 100.0,
            results.iter().map(|r| r.1.silent + r.1.faded).sum::<u64>(),
        );
        for (label, s) in results {
            let ok = s.silent + s.faded == 0 && s.mean_ms.abs() <= 0.5 && s.p2p_ms() <= max_p2p_ms;
            if !ok {
                println!("  FAIL {label}: {s:?}");
            }
        }
        for (_, s) in results {
            assert_steady(s, max_p2p_ms);
        }
    }

    #[test]
    #[ignore]
    fn sweep_steady_state() {
        report_sweep(&sim::sweep(NEW, false), 1.0);
    }

    #[test]
    #[ignore]
    fn sweep_with_bursts_and_lateness_spikes() {
        report_sweep(&sim::sweep(NEW, true), 2.0);
    }

    #[test]
    #[ignore]
    fn start_and_settled_spread_over_100_seeds() {
        let runs = sim::start_and_settle(NEW, 100, 0.0, 8.0);
        let firsts: Vec<f64> = runs.iter().map(|r| r.0).collect();
        let settled: Vec<f64> = runs.iter().map(|r| r.1).collect();
        let worst_first = firsts.iter().map(|f| f.abs()).fold(0.0, f64::max);
        let (mean, spread) = sim::mean_p2p(&settled);
        println!(
            "100 seeds: worst first-audible |error| {worst_first:.3} ms, settled mean {mean:.3} ms, spread {spread:.3} ms"
        );
        assert!(worst_first <= 2.0 && spread <= 1.0 && mean.abs() <= 0.5);
        let late = sim::start_and_settle(NEW, 100, 1.5, 9.5);
        let late_first = late.iter().map(|r| r.0.abs()).fold(0.0, f64::max);
        let late_settled = late.iter().map(|r| r.1.abs()).fold(0.0, f64::max);
        println!(
            "100 seeds joining 1.5 s late: worst first-audible |error| {late_first:.3} ms, worst settled |mean| {late_settled:.3} ms"
        );
        assert!(late_first <= 2.0 && late_settled <= 0.5);
    }

    #[test]
    #[ignore]
    fn no_wander_over_a_full_phase_cycle() {
        // 20 ppm: the capture/playback phase slides one 10 ms chunk in 500 s.
        let mut sc = sim::single(RATE, RATE, 20.0, 480, 480);
        sc.duration_s = 600.0;
        let trace = &sim::run(NEW, &sc)[0];
        let s = trace.summary(sim::SETTLE_S, sc.duration_s);
        let means: Vec<f64> = (1..60)
            .map(|i| {
                trace
                    .summary(i as f64 * 10.0, (i + 1) as f64 * 10.0)
                    .mean_ms
            })
            .collect();
        let (_, wander) = sim::mean_p2p(&means);
        println!(
            "600 s at 20 ppm: {s:?}, p2p {:.3} ms, 10 s means wander {wander:.3} ms",
            s.p2p_ms()
        );
        assert_steady(&s, 1.0);
    }

    #[test]
    #[ignore]
    fn late_callbacks_settle_at_any_moment() {
        // The clock model works in half-second buckets, so the moment matters.
        for stream in [Stream::Playback, Stream::Capture] {
            let (mut slowest, mut furthest) = (0.0f64, 0.0f64);
            for step in 0..10 {
                for seed in 1..=4 {
                    let until_s = 6.0 + step as f64 * 0.05;
                    let (landing, after) = assert_recovers(stream, until_s, seed);
                    slowest = slowest.max(landing);
                    furthest = furthest.max(after.min_ms.abs()).max(after.max_ms.abs());
                }
            }
            println!(
                "{stream:?} callbacks 4 ms late until 6.00..6.45 s, 4 seeds each: back within 2 ms after at most {slowest:.2} s, then at most {furthest:.3} ms off"
            );
        }
    }

    #[test]
    #[ignore]
    fn delay_changes_from_1_to_2000_ms_land_on_time() {
        let mut worst_slack: f64 = f64::MAX;
        for step in [1, 10, 50, 200, 1_000, 2_000] {
            for (from, to) in [(0, step), (step, 0)] {
                let (landing, after) = sim::delay_change(NEW, from, to, step as u64);
                let allowed = 0.150 + to.saturating_sub(from) as f64 / 1000.0;
                println!(
                    "{from:>4} -> {to:>4} ms: landed after {:.0} ms (allowed {:.0}), then {:.3}..{:.3} ms",
                    landing * 1000.0,
                    allowed * 1000.0,
                    after.min_ms,
                    after.max_ms
                );
                worst_slack = worst_slack.min(allowed - landing);
                assert!(landing <= allowed && after.min_ms >= -2.0 && after.max_ms <= 2.0);
            }
        }
        println!(
            "smallest margin to the landing limit: {:.0} ms",
            worst_slack * 1000.0
        );
    }

    #[test]
    #[ignore]
    fn two_speakers_stay_aligned_for_minutes_and_after_a_reset() {
        let mut sc = sim::two_speakers(240.0);
        sim::roughen(&mut sc);
        sc.actions = vec![(120.0, 1, Action::Reset)];
        let traces = sim::run(NEW, &sc);
        for (from, to) in [(sim::SETTLE_S, 120.0), (125.0, 240.0)] {
            let (mean, p2p) = sim::mean_p2p(&sim::offsets(&traces, from, to));
            println!("offset {from}..{to} s: mean {mean:.3} ms, p2p {p2p:.3} ms");
            assert!(mean.abs() <= 0.5 && p2p <= 1.5);
        }
        let first = traces[1].first_audible_after(120.0).expect("plays again").1;
        println!("speaker 1 first audible error after reset: {first:.3} ms");
        assert!(first.abs() <= 2.0);
    }

    #[test]
    #[ignore]
    fn sound_quality_across_the_band() {
        let tones = [20.0, 100.0, 1_000.0, 5_000.0, 10_000.0, 16_000.0];
        for (source, output) in sim::RATE_PAIRS {
            for drift in [0.0, 100.0, -500.0] {
                let results = sim::tones(NEW, source, output, drift, 1024, &tones);
                let worst_gain = results.iter().map(|r| r.0.abs()).fold(0.0, f64::max);
                let worst_ser = results.iter().map(|r| r.1).fold(f64::MAX, f64::min);
                println!(
                    "{source}->{output} drift {drift}: worst |gain| {worst_gain:.4} dB, worst SER {worst_ser:.1} dB"
                );
                let (max_gain, min_ser) = if source == output {
                    (0.1, 70.0)
                } else {
                    (0.5, 60.0)
                };
                assert!(worst_gain <= max_gain && worst_ser >= min_ser);
            }
        }
        let (_, _, power) = sim::tones(NEW, RATE, 44_100, 100.0, 441, &[23_000.0])[0];
        println!("48000->44100: 23 kHz at {power:.1} dB");
        assert!(power <= -50.0);
    }

    #[test]
    #[ignore]
    fn cpu_cost_per_second_of_audio() {
        // Real time is fine here: this measures the buffer, the simulator is not involved.
        const SECONDS: u64 = 60;
        for (source, output) in sim::RATE_PAIRS {
            let mut buf = SpeakerBuffer::new(source, output, 100);
            let chunk = sim::frames_in(source, 10);
            let block = sim::frames_in(output, 10);
            let input = frames(chunk, 0.25);
            let base = Instant::now();
            let mut sink = 0.0f32;
            let started = Instant::now();
            for step in 0..SECONDS * 100 {
                let now = base + Duration::from_millis(step * 10);
                buf.push(&input, now);
                buf.start_block(now + Duration::from_micros(3_000));
                for _ in 0..block {
                    sink += buf.next_frame()[0];
                }
            }
            let per_second = started.elapsed().as_secs_f64() * 1000.0 / SECONDS as f64;
            println!(
                "{source}->{output}: {per_second:.3} ms CPU per second of audio (checksum {sink})"
            );
            assert!(per_second <= 10.0);
        }
    }
}
