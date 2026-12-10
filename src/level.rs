//! Real-time-safe level metering and volume: lock-free peak meter, slider taper, gain ramp.

use std::sync::atomic::{AtomicU32, Ordering};

/// How long a volume change takes to reach its new gain. Long enough not to click,
/// short enough to feel instant.
const RAMP_MS: f32 = 10.0;

/// Highest absolute sample value seen since the last read, shared between an audio
/// callback (writer) and the status reader without locks.
#[derive(Default)]
pub struct PeakMeter {
    /// `f32` bits. For non-negative floats the bit patterns order like the values,
    /// so an integer `fetch_max` is a float max.
    bits: AtomicU32,
}

impl PeakMeter {
    /// Called once per audio block with that block's peak.
    pub fn record(&self, peak: f32) {
        // NaN has no order, and zero or less can never raise the stored peak.
        if peak.is_nan() || peak <= 0.0 {
            return;
        }
        self.bits.fetch_max(peak.to_bits(), Ordering::Relaxed);
    }

    /// Peak since the previous call, then starts a new measurement. Suits a meter
    /// redrawn at a fixed rate: short peaks between two redraws are never missed.
    pub fn take(&self) -> f32 {
        f32::from_bits(self.bits.swap(0, Ordering::Relaxed))
    }
}

/// Largest absolute sample value in `frames`.
pub fn peak_of(frames: &[[f32; 2]]) -> f32 {
    frames
        .iter()
        .flat_map(|frame| frame.iter())
        .fold(0.0, |peak, sample| peak.max(sample.abs()))
}

/// Slider position (0.0..=1.0) to linear gain, using a cubic taper.
///
/// Loudness is roughly logarithmic in gain, so a linear slider does almost all of its
/// work in the bottom fifth. The cube spreads it out (50% is about -18 dB, 10% about
/// -60 dB), reaches exactly 0 at the bottom and exactly unity at the top, and costs
/// two multiplications, so it can run inside the audio callback.
pub fn volume_to_gain(volume: f32) -> f32 {
    let position = clamp_volume(volume);
    position * position * position
}

/// Keeps a slider position in 0.0..=1.0. Not-a-number counts as silence, the safe choice.
pub fn clamp_volume(volume: f32) -> f32 {
    if volume.is_nan() {
        return 0.0;
    }
    volume.clamp(0.0, 1.0)
}

/// Moves the applied gain toward the wanted gain a little every frame, so a volume
/// change becomes a short fade instead of a step (which would click).
pub struct GainRamp {
    current: f32,
    step_per_frame: f32,
}

impl GainRamp {
    pub fn new(sample_rate: u32, initial_gain: f32) -> Self {
        let ramp_frames = (sample_rate as f32 * RAMP_MS / 1000.0).max(1.0);
        Self {
            current: initial_gain,
            step_per_frame: 1.0 / ramp_frames,
        }
    }

    /// Gain for the next frame.
    pub fn next(&mut self, target: f32) -> f32 {
        let difference = target - self.current;
        self.current += difference.clamp(-self.step_per_frame, self.step_per_frame);
        self.current
    }
}

/// Atomic `f32`, for control values written by the UI and read by audio callbacks.
pub struct AtomicF32(AtomicU32);

impl AtomicF32 {
    pub fn new(value: f32) -> Self {
        Self(AtomicU32::new(value.to_bits()))
    }

    pub fn load(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    pub fn store(&self, value: f32) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    #[test]
    fn meter_reads_zero_before_any_audio() {
        assert_eq!(PeakMeter::default().take(), 0.0);
    }

    #[test]
    fn meter_keeps_highest_peak_until_read_then_restarts() {
        let meter = PeakMeter::default();
        meter.record(0.2);
        meter.record(0.7);
        meter.record(0.4);
        assert_eq!(meter.take(), 0.7);
        assert_eq!(meter.take(), 0.0);
    }

    #[test]
    fn meter_ignores_nan() {
        let meter = PeakMeter::default();
        meter.record(f32::NAN);
        assert_eq!(meter.take(), 0.0);
    }

    #[test]
    fn peak_uses_absolute_value_of_both_channels() {
        assert_eq!(peak_of(&[]), 0.0);
        assert_eq!(peak_of(&[[0.1, -0.9], [0.5, 0.2]]), 0.9);
    }

    #[test]
    fn taper_ends_at_silence_and_unity() {
        assert_eq!(volume_to_gain(0.0), 0.0);
        assert_eq!(volume_to_gain(1.0), 1.0);
    }

    #[test]
    fn taper_never_exceeds_unity_or_goes_negative() {
        assert_eq!(volume_to_gain(1.5), 1.0);
        assert_eq!(volume_to_gain(-0.5), 0.0);
        assert_eq!(volume_to_gain(f32::NAN), 0.0);
    }

    #[test]
    fn taper_half_slider_is_about_minus_18_db() {
        let db = 20.0 * volume_to_gain(0.5).log10();
        assert!((db + 18.06).abs() < 0.1, "{db} dB");
    }

    #[test]
    fn taper_rises_steadily() {
        let gains: Vec<f32> = (0..=10).map(|i| volume_to_gain(i as f32 / 10.0)).collect();
        assert!(gains.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn ramp_reaches_new_gain_in_about_ten_ms_without_overshoot() {
        let mut ramp = GainRamp::new(RATE, 0.0);
        let ten_ms = (RATE / 100) as usize;
        let gains: Vec<f32> = (0..ten_ms + 10).map(|_| ramp.next(1.0)).collect();
        assert!(gains[ten_ms / 2] > 0.4 && gains[ten_ms / 2] < 0.6);
        assert!((gains[ten_ms - 1] - 1.0).abs() < 1e-3);
        assert!(gains.iter().all(|&g| g <= 1.0));
    }

    #[test]
    fn ramp_moves_down_as_smoothly_as_up() {
        let mut ramp = GainRamp::new(RATE, 1.0);
        let first = ramp.next(0.0);
        assert!(first > 0.99, "dropped to {first} in one frame");
    }

    #[test]
    fn ramp_holds_steady_gain() {
        let mut ramp = GainRamp::new(RATE, 0.25);
        assert_eq!(ramp.next(0.25), 0.25);
    }
}
