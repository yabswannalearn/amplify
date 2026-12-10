//! Band-limited resampling kernel: a Kaiser-windowed sinc stored as a table of
//! phases, so reading the source at any fractional position (and therefore at
//! any slowly varying rate ratio) costs one short dot product.

use std::f64::consts::PI;

pub type Sample = [f32; 2];

/// Stopband attenuation. 80 dB leaves room for the 70 dB signal-to-error target
/// once the error of blending neighbouring table phases is added.
const STOPBAND_DB: f64 = 80.0;
/// Flat band as a fraction of the lower of the two Nyquist frequencies:
/// 18 kHz at 48 kHz, 16.5 kHz at 44.1 kHz. Above it the kernel rolls off.
const PASSBAND_FRACTION: f64 = 0.75;
/// Table rows per source sample. A position between two rows blends them linearly.
const PHASES: usize = 256;

pub struct Kernel {
    taps: usize,
    /// `PHASES + 1` rows of `taps` coefficients. Row `p` interpolates at fractional
    /// position `p / PHASES`; each row sums to 1 so DC passes at unity gain.
    table: Vec<f32>,
}

impl Kernel {
    pub fn new(source_rate: u32, output_rate: u32) -> Self {
        let source = source_rate as f64;
        let output = output_rate as f64;
        let pass = PASSBAND_FRACTION * source.min(output) / 2.0;
        // Downsampling: nothing above the output Nyquist may pass, or it aliases.
        // Otherwise the first image of the source spectrum starts at source - pass.
        let stop = if output < source {
            output / 2.0
        } else {
            source - pass
        };
        let cutoff = (pass + stop) / 2.0 / source;
        let taps = kaiser_taps((stop - pass) / source);
        let beta = 0.1102 * (STOPBAND_DB - 8.7);
        let center = (taps / 2 - 1) as f64;

        let mut table = Vec::with_capacity((PHASES + 1) * taps);
        for phase in 0..=PHASES {
            let frac = phase as f64 / PHASES as f64;
            let row: Vec<f64> = (0..taps)
                .map(|tap| windowed_sinc(tap as f64 - center - frac, cutoff, taps, beta))
                .collect();
            let sum: f64 = row.iter().sum();
            table.extend(row.iter().map(|c| (c / sum) as f32));
        }
        Self { taps, table }
    }

    /// Number of source frames one output frame reads.
    pub fn taps(&self) -> usize {
        self.taps
    }

    /// Frames the kernel reaches past the read position (and, minus one, before it).
    pub fn half_width(&self) -> usize {
        self.taps / 2
    }

    /// Value at `frac` (0..1) past `window[half_width() - 1]`.
    /// `window` holds exactly `taps()` consecutive source frames.
    pub fn interpolate(&self, window: &[Sample], frac: f64) -> Sample {
        debug_assert_eq!(window.len(), self.taps);
        let position = frac * PHASES as f64;
        let phase = (position as usize).min(PHASES - 1);
        let blend = (position - phase as f64) as f32;
        let lower = &self.table[phase * self.taps..][..self.taps];
        let upper = &self.table[(phase + 1) * self.taps..][..self.taps];
        let mut acc = [0.0f32; 4];
        for ((frame, a), b) in window.iter().zip(lower).zip(upper) {
            acc[0] += frame[0] * a;
            acc[1] += frame[1] * a;
            acc[2] += frame[0] * b;
            acc[3] += frame[1] * b;
        }
        [
            acc[0] + blend * (acc[2] - acc[0]),
            acc[1] + blend * (acc[3] - acc[1]),
        ]
    }
}

/// Kaiser's estimate of the kernel length for a transition band `width`
/// (in cycles per source sample), rounded up to an even tap count.
fn kaiser_taps(width: f64) -> usize {
    let order = (STOPBAND_DB - 7.95) / (2.285 * 2.0 * PI * width);
    let taps = order.ceil() as usize + 1;
    taps + taps % 2
}

/// Low-pass impulse response at `t` source samples from its centre.
fn windowed_sinc(t: f64, cutoff: f64, taps: usize, beta: f64) -> f64 {
    let x = 2.0 * PI * cutoff * t;
    let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
    let r = t / (taps as f64 / 2.0);
    if r.abs() > 1.0 {
        return 0.0;
    }
    2.0 * cutoff * sinc * bessel_i0(beta * (1.0 - r * r).sqrt()) / bessel_i0(beta)
}

/// Modified Bessel function of the first kind, order 0 (power series).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x / 2.0;
    for k in 1..100 {
        term *= half / k as f64;
        sum += term * term;
        if term * term < sum * 1e-17 {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// Resamples a sine at a sweep of fractional positions (ratio slightly off
    /// `source / output`, like drift correction does) and returns the gain in dB
    /// the signal-to-error ratio in dB against the exact sine, and the output
    /// power relative to the input in dB.
    fn sine_response(source: u32, output: u32, freq: f64) -> (f64, f64, f64) {
        let kernel = Kernel::new(source, output);
        let ratio = source as f64 / output as f64 * (1.0 + 137e-6);
        let input: Vec<Sample> = (0..20_000)
            .map(|k| {
                let v = (TAU * freq * k as f64 / source as f64).sin() as f32;
                [v, v]
            })
            .collect();
        let half = kernel.half_width();
        let (mut signal, mut error, mut cross, mut power) = (0.0, 0.0, 0.0, 0.0);
        let mut position: f64 = 1_000.25;
        while position < 19_000.0 {
            let index = position.floor() as usize;
            let window = &input[index + 1 - half..index + 1 + half];
            let out = kernel.interpolate(window, position - index as f64)[0] as f64;
            let exact = (TAU * freq * position / source as f64).sin();
            signal += exact * exact;
            error += (out - exact) * (out - exact);
            cross += out * exact;
            power += out * out;
            position += ratio;
        }
        let gain_db = 20.0 * (cross / signal).abs().log10();
        let ser_db = 10.0 * (signal / error).log10();
        let power_db = 10.0 * (power / signal).log10();
        (gain_db, ser_db, power_db)
    }

    #[test]
    fn every_phase_has_unity_dc_gain() {
        for (source, output) in [(48_000, 48_000), (44_100, 48_000), (48_000, 44_100)] {
            let kernel = Kernel::new(source, output);
            for row in kernel.table.chunks(kernel.taps) {
                let sum: f32 = row.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "row sum {sum}");
            }
        }
    }

    #[test]
    fn same_rate_at_whole_positions_passes_samples_unchanged() {
        let kernel = Kernel::new(48_000, 48_000);
        let half = kernel.half_width();
        let window: Vec<Sample> = (0..kernel.taps())
            .map(|i| [i as f32 * 0.01, -(i as f32)])
            .collect();
        let out = kernel.interpolate(&window, 0.0);
        let expected = window[half - 1];
        assert!((out[0] - expected[0]).abs() < 1e-6 && (out[1] - expected[1]).abs() < 1e-4);
    }

    #[test]
    fn same_rate_is_flat_and_clean_to_16_khz() {
        for freq in [20.0, 1_000.0, 10_000.0, 16_000.0] {
            let (gain, ser, _) = sine_response(48_000, 48_000, freq);
            assert!(
                gain.abs() <= 0.1 && ser >= 70.0,
                "{freq} Hz: {gain} dB, SER {ser} dB"
            );
        }
    }

    #[test]
    fn rate_conversion_is_flat_and_clean_to_16_khz() {
        for (source, output) in [(44_100, 48_000), (48_000, 44_100)] {
            for freq in [20.0, 1_000.0, 10_000.0, 16_000.0] {
                let (gain, ser, _) = sine_response(source, output, freq);
                assert!(
                    gain.abs() <= 0.5 && ser >= 60.0,
                    "{source}->{output} {freq} Hz: {gain} dB, SER {ser} dB"
                );
            }
        }
    }

    #[test]
    fn downsampling_rejects_tones_above_the_output_nyquist() {
        let (_, _, power) = sine_response(48_000, 44_100, 23_000.0);
        assert!(power <= -50.0, "23 kHz passes at {power} dB");
    }
}
