//! Acoustic calibration core: the test sound, "when did it arrive in this recording",
//! the slot plan that places one test sound per speaker, and the delay calculation.
//!
//! Pure functions over sample slices (mono `f32`), std only. Shared by
//! `examples/latency_probe.rs` and the app's microphone auto-sync.

use std::f64::consts::PI;
use std::ops::Range;

/// Lowest sweep frequency. Small Bluetooth speakers give little below about 300 Hz.
pub const SWEEP_START_HZ: f64 = 500.0;
/// Highest sweep frequency. Cheap 16 kHz microphones give little above about 7 kHz.
pub const SWEEP_END_HZ: f64 = 6_000.0;
/// Length of the acoustic test sound: 200 ms gives a 30 dB correlation gain (bandwidth x
/// duration = 1100) while staying a short "blip".
pub const TEST_SOUND_SECONDS: f64 = 0.2;
/// Peak level of the acoustic test sound (-12 dBFS): clearly above room noise at normal
/// listening volume, well below clipping. The correlation gain does the rest.
pub const TEST_SOUND_PEAK: f32 = 0.25;
/// Raised-cosine fade at each end of a sweep, as a fraction of its length. Avoids clicks and
/// keeps the correlation sidelobes low.
const FADE_FRACTION: f64 = 0.1;

/// A speaker's test sound may arrive this long after its insertion (its own latency including
/// the delay in effect).
pub const MAX_LATENCY_SECONDS: f64 = 1.5;
/// Room echo dies down within this time after the test sound ends.
const ECHO_DECAY_SECONDS: f64 = 0.3;
/// How well the engine knows where the plan starts on the recording's timeline.
pub const PLACEMENT_UNCERTAINTY_SECONDS: f64 = 0.05;

/// A candidate arrival must be at least this many times the median correlation envelope.
/// Pure noise reaches about 4 to 5 (see the many-seed tests); 8 leaves a wide margin.
const MIN_PEAK_TO_FLOOR: f64 = 8.0;
/// Normalised correlation below this is not trusted even if it stands out from the floor.
const MIN_CORRELATION: f64 = 0.05;
/// The direct sound is the earliest peak of at least this fraction of the strongest one.
/// A room echo can be stronger than the direct sound; sweep sidelobes stay far below this.
const EARLY_PEAK_FRACTION: f64 = 0.3;
/// After the envelope first crosses the threshold, its peak lies within this time.
/// Shorter than any echo we must tell apart (5 ms), longer than the main lobe (0.2 ms).
const PEAK_CLIMB_SECONDS: f64 = 0.001;

/// The clock slot may correct the recording rate by at most this much. Real clocks differ by
/// well under 500 ppm; a larger apparent difference means speaker 1's latency changed between
/// its two sounds (or an echo was taken), and applying it would corrupt every speaker.
const MAX_CLOCK_CORRECTION_PPM: f64 = 1_000.0;

/// Delays the app can set, in milliseconds.
pub const MAX_DELAY_MS: f64 = 2_000.0;

// ---------------------------------------------------------------------------------------------
// Test sound

/// The acoustic test sound sampled at `sample_rate`, peak `TEST_SOUND_PEAK`.
pub fn test_sound(sample_rate: f64) -> Vec<f32> {
    sweep(sample_rate, TEST_SOUND_SECONDS, TEST_SOUND_PEAK)
}

/// A faded linear sweep from `SWEEP_START_HZ` to `SWEEP_END_HZ`. The same continuous signal
/// at any sample rate, so a reference can be generated at the recording's rate.
pub fn sweep(sample_rate: f64, seconds: f64, peak: f32) -> Vec<f32> {
    let len = (seconds * sample_rate).round() as usize;
    (0..len)
        .map(|n| (sweep_value(n as f64 / sample_rate, seconds) * peak as f64) as f32)
        .collect()
}

/// Value of the unit-peak sweep `seconds` long at time `t` (0 outside the sweep).
fn sweep_value(t: f64, seconds: f64) -> f64 {
    if !(0.0..seconds).contains(&t) {
        return 0.0;
    }
    let rate = (SWEEP_END_HZ - SWEEP_START_HZ) / seconds;
    let phase = 2.0 * PI * (SWEEP_START_HZ * t + 0.5 * rate * t * t);
    phase.sin() * fade(t, seconds)
}

fn fade(t: f64, seconds: f64) -> f64 {
    let fade_len = FADE_FRACTION * seconds;
    let edge = t.min(seconds - t);
    if edge >= fade_len {
        return 1.0;
    }
    0.5 - 0.5 * (PI * edge / fade_len).cos()
}

// ---------------------------------------------------------------------------------------------
// Arrival detection

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arrival {
    /// Recording sample index (fractional) where the reference's first sample lines up.
    pub position: f64,
    /// Peak of the correlation envelope over its median in the search range.
    pub peak_to_floor: f64,
    /// Normalised correlation at the peak, 0..1 (1 = the recording is the reference).
    pub correlation: f64,
    /// The recording carries the reference upside down (speaker wired in reverse polarity).
    pub inverted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NotHeard {
    /// The search range does not fit in the recording.
    OutOfRange,
    /// Nothing but digital silence.
    Silent,
    /// No peak stands out from noise (speaker off, too quiet, microphone deaf to it).
    NoClearPeak { peak_to_floor: f64 },
    /// Something stands out, but it does not look like the reference.
    Unlike { correlation: f64 },
    /// The peak sits on the edge of the search range, so the true peak may lie outside it.
    AtEdge,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Detection {
    Heard(Arrival),
    NotHeard(NotHeard),
}

/// Finds where `reference` first arrives in `recording` (both at `sample_rate`), considering
/// start positions in `search`. Returns the direct sound (earliest strong peak), not the
/// strongest echo.
pub fn find_arrival(
    recording: &[f32],
    reference: &[f32],
    sample_rate: f64,
    search: Range<usize>,
) -> Detection {
    let last_start = recording.len().saturating_sub(reference.len());
    let search = search.start..search.end.min(last_start + 1);
    if reference.is_empty() || recording.len() < reference.len() || search.is_empty() {
        return Detection::NotHeard(NotHeard::OutOfRange);
    }
    let segment = &recording[search.start..search.end - 1 + reference.len()];
    let analytic = analytic_correlation(segment, reference);
    let envelope: Vec<f64> = analytic.iter().map(|c| c.abs()).collect();

    let strongest = envelope.iter().copied().fold(0.0, f64::max);
    let reference_norm = energy(reference).sqrt();
    if strongest <= f64::EPSILON * reference_norm {
        return Detection::NotHeard(NotHeard::Silent);
    }
    let floor = median(&envelope).max(f64::MIN_POSITIVE);
    if strongest < MIN_PEAK_TO_FLOOR * floor {
        return Detection::NotHeard(NotHeard::NoClearPeak {
            peak_to_floor: strongest / floor,
        });
    }

    let threshold = (EARLY_PEAK_FRACTION * strongest).max(MIN_PEAK_TO_FLOOR * floor);
    let first = envelope
        .iter()
        .position(|&e| e >= threshold)
        .expect("the strongest value passes the threshold");
    let climb = ((PEAK_CLIMB_SECONDS * sample_rate).ceil() as usize).max(1);
    let peak = argmax(&envelope[first..(first + climb).min(envelope.len())]) + first;
    if peak + 1 == envelope.len() || (peak == 0 && search.start > 0) {
        return Detection::NotHeard(NotHeard::AtEdge);
    }

    let local_energy = energy(&segment[peak..peak + reference.len()]);
    let correlation =
        envelope[peak] / (reference_norm * local_energy.sqrt().max(f64::MIN_POSITIVE));
    if correlation < MIN_CORRELATION {
        return Detection::NotHeard(NotHeard::Unlike { correlation });
    }
    Detection::Heard(Arrival {
        position: (search.start + peak) as f64 + parabolic_offset(&envelope, peak),
        peak_to_floor: envelope[peak] / floor,
        correlation: correlation.min(1.0),
        inverted: analytic[peak].re < 0.0,
    })
}

fn energy(samples: &[f32]) -> f64 {
    samples.iter().map(|&s| s as f64 * s as f64).sum()
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    let middle = sorted.len() / 2;
    let (_, value, _) = sorted.select_nth_unstable_by(middle, f64::total_cmp);
    *value
}

fn argmax(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

/// Sub-sample position of a peak: vertex of the parabola through the peak and its neighbours.
fn parabolic_offset(values: &[f64], peak: usize) -> f64 {
    if peak == 0 || peak + 1 >= values.len() {
        return 0.0;
    }
    let (left, middle, right) = (values[peak - 1], values[peak], values[peak + 1]);
    let curvature = left - 2.0 * middle + right;
    if curvature >= 0.0 {
        return 0.0;
    }
    (0.5 * (left - right) / curvature).clamp(-0.5, 0.5)
}

/// Analytic cross-correlation: `result[k].re = sum_n x[k + n] * r[n]` for
/// `k in 0..=x.len() - r.len()`, and `result[k].im` its Hilbert pair, so `|result[k]|` is the
/// envelope (independent of polarity and of the carrier phase).
fn analytic_correlation(x: &[f32], r: &[f32]) -> Vec<Complex> {
    let n = (x.len() + r.len()).next_power_of_two();
    let mut spectrum = to_complex(x, n);
    let mut reference = to_complex(r, n);
    fft(&mut spectrum, Direction::Forward);
    fft(&mut reference, Direction::Forward);
    for (s, r) in spectrum.iter_mut().zip(&reference) {
        *s = s.mul(r.conj());
    }
    // Analytic signal: keep DC and Nyquist, double positive, drop negative frequencies.
    for s in &mut spectrum[1..n / 2] {
        *s = s.scale(2.0);
    }
    for s in &mut spectrum[n / 2 + 1..] {
        *s = Complex::ZERO;
    }
    fft(&mut spectrum, Direction::Inverse);
    spectrum.truncate(x.len() - r.len() + 1);
    spectrum
}

fn to_complex(samples: &[f32], len: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; len];
    for (c, &s) in out.iter_mut().zip(samples) {
        c.re = s as f64;
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    fn scale(self, k: f64) -> Self {
        Self {
            re: self.re * k,
            im: self.im * k,
        }
    }

    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Forward,
    Inverse,
}

/// In-place iterative radix-2 FFT. The inverse is scaled by 1/n.
fn fft(data: &mut [Complex], direction: Direction) {
    let n = data.len();
    assert!(n.is_power_of_two(), "FFT length {n} is not a power of two");
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let sign = match direction {
        Direction::Forward => -1.0,
        Direction::Inverse => 1.0,
    };
    // Exact twiddles from a table: a running product would drift over 2^17 steps.
    let twiddles: Vec<Complex> = (0..n / 2)
        .map(|k| {
            let angle = sign * 2.0 * PI * k as f64 / n as f64;
            Complex {
                re: angle.cos(),
                im: angle.sin(),
            }
        })
        .collect();
    let mut len = 2;
    while len <= n {
        let step = n / len;
        for chunk in data.chunks_mut(len) {
            let (low, high) = chunk.split_at_mut(len / 2);
            for (k, (a, b)) in low.iter_mut().zip(high.iter_mut()).enumerate() {
                let v = b.mul(twiddles[k * step]);
                *b = Complex {
                    re: a.re - v.re,
                    im: a.im - v.im,
                };
                *a = Complex {
                    re: a.re + v.re,
                    im: a.im + v.im,
                };
            }
        }
        len <<= 1;
    }
    if let Direction::Inverse = direction {
        let k = 1.0 / n as f64;
        for c in data.iter_mut() {
            *c = c.scale(k);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Slot plan

/// Where each speaker's test sound goes in the source stream, in source frames.
///
/// Layout: a lead-in of silence (so music already queued in slow speakers dies out), then one
/// slot per speaker, then a final "clock" slot that repeats speaker 1's sound. The time
/// between speaker 1's two sounds measures the microphone clock against the source clock,
/// which removes up to 1 ms of error per slot at 500 ppm.
pub struct SlotPlan {
    source_rate: u32,
    speaker_count: usize,
    sound: Vec<f32>,
    lead_in_frames: u64,
    slot_frames: u64,
}

/// One speaker's result from a calibration recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerResult {
    /// Arrival minus insertion, in ms, up to a common unknown offset shared by all speakers.
    /// `None` when the speaker was not heard.
    pub latency_ms: Option<f64>,
    pub detection: Detection,
}

/// Result of `SlotPlan::measure`.
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub speakers: Vec<SpeakerResult>,
    /// Recording rate the latencies were computed with.
    pub recording_rate: f64,
    /// True when `recording_rate` comes from the clock slot rather than the caller.
    pub clock_corrected: bool,
    /// How far the clock slot puts the recording's rate from the caller's, in parts per
    /// million. `None` unless speaker 1 was heard both times. Applied only when
    /// `clock_corrected`.
    pub clock_difference_ppm: Option<f64>,
}

impl SlotPlan {
    pub fn new(speaker_count: usize, source_rate: u32) -> Self {
        let rate = source_rate as f64;
        let lead_in = MAX_LATENCY_SECONDS + ECHO_DECAY_SECONDS + PLACEMENT_UNCERTAINTY_SECONDS;
        let slot = MAX_LATENCY_SECONDS
            + TEST_SOUND_SECONDS
            + ECHO_DECAY_SECONDS
            + 2.0 * PLACEMENT_UNCERTAINTY_SECONDS;
        Self {
            source_rate,
            speaker_count,
            sound: test_sound(rate),
            lead_in_frames: (lead_in * rate).round() as u64,
            slot_frames: (slot * rate).round() as u64,
        }
    }

    /// Total length of the plan in source frames.
    pub fn total_frames(&self) -> u64 {
        self.lead_in_frames + self.slot_count() as u64 * self.slot_frames
    }

    /// Source frame where speaker `speaker`'s (0-based) test sound starts.
    pub fn insertion_frame(&self, speaker: usize) -> u64 {
        self.slot_start(speaker)
    }

    /// Sample to send to `speaker` at plan frame `frame`: its test sound or silence.
    pub fn sample_at(&self, speaker: usize, frame: u64) -> f32 {
        if speaker >= self.speaker_count {
            return 0.0;
        }
        let own_slots = [Some(speaker), (speaker == 0).then_some(self.speaker_count)];
        own_slots
            .into_iter()
            .flatten()
            .find_map(|slot| {
                let offset = frame.checked_sub(self.slot_start(slot))?;
                self.sound.get(offset as usize).copied()
            })
            .unwrap_or(0.0)
    }

    /// Fills `out` with the samples for `speaker` at plan frames `start..start + out.len()`.
    /// Does not allocate, so it is safe to call from an audio callback.
    pub fn fill(&self, speaker: usize, start: u64, out: &mut [f32]) {
        for (i, sample) in out.iter_mut().enumerate() {
            *sample = self.sample_at(speaker, start + i as u64);
        }
    }

    /// Measures every speaker in a microphone `recording` made at `recording_rate` (pass the
    /// measured rate if known). `plan_start` is the recording sample where plan frame 0 lies,
    /// known within `PLACEMENT_UNCERTAINTY_SECONDS`.
    pub fn measure(&self, recording: &[f32], recording_rate: f64, plan_start: f64) -> Measurement {
        let reference = test_sound(recording_rate);
        let detections: Vec<Detection> = (0..self.slot_count())
            .map(|slot| self.detect_slot(slot, recording, &reference, recording_rate, plan_start))
            .collect();
        let clock_rate = self.clock_slot_rate(&detections);
        let clock_difference_ppm = clock_rate.map(|rate| (rate / recording_rate - 1.0) * 1e6);
        let plausible =
            clock_difference_ppm.is_some_and(|ppm| ppm.abs() <= MAX_CLOCK_CORRECTION_PPM);
        let corrected = clock_rate.filter(|_| plausible);
        let effective_rate = corrected.unwrap_or(recording_rate);
        let speakers = (0..self.speaker_count)
            .map(|speaker| {
                let detection = detections[speaker];
                let latency_ms = match detection {
                    Detection::Heard(arrival) => {
                        let arrival_s = (arrival.position - plan_start) / effective_rate;
                        let insertion_s = self.slot_start(speaker) as f64 / self.source_rate as f64;
                        Some((arrival_s - insertion_s) * 1000.0)
                    }
                    Detection::NotHeard(_) => None,
                };
                SpeakerResult {
                    latency_ms,
                    detection,
                }
            })
            .collect();
        Measurement {
            speakers,
            recording_rate: effective_rate,
            clock_corrected: corrected.is_some(),
            clock_difference_ppm,
        }
    }

    fn slot_count(&self) -> usize {
        self.speaker_count + 1
    }

    fn slot_start(&self, slot: usize) -> u64 {
        self.lead_in_frames + slot as u64 * self.slot_frames
    }

    fn detect_slot(
        &self,
        slot: usize,
        recording: &[f32],
        reference: &[f32],
        recording_rate: f64,
        plan_start: f64,
    ) -> Detection {
        let insertion =
            plan_start + self.slot_start(slot) as f64 / self.source_rate as f64 * recording_rate;
        let earliest = insertion - PLACEMENT_UNCERTAINTY_SECONDS * recording_rate;
        let latest =
            insertion + (MAX_LATENCY_SECONDS + PLACEMENT_UNCERTAINTY_SECONDS) * recording_rate;
        let search = earliest.max(0.0).floor() as usize..latest.max(0.0).ceil() as usize;
        find_arrival(recording, reference, recording_rate, search)
    }

    /// Recording rate as seen against the source clock, from speaker 1's first and clock-slot
    /// arrivals. `None` if either was not heard. The caller checks that it is plausible.
    fn clock_slot_rate(&self, detections: &[Detection]) -> Option<f64> {
        let (Detection::Heard(first), Detection::Heard(last)) =
            (detections[0], detections[self.speaker_count])
        else {
            return None;
        };
        let source_seconds = (self.slot_start(self.speaker_count) - self.slot_start(0)) as f64
            / self.source_rate as f64;
        Some((last.position - first.position) / source_seconds)
    }
}

// ---------------------------------------------------------------------------------------------
// Delay calculation

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DelayUpdate {
    /// New delay in ms, 0..=MAX_DELAY_MS.
    pub delay_ms: f64,
    /// False when the speaker was not heard (or too few speakers were heard): delay unchanged.
    pub measured: bool,
}

/// New delay per speaker from measured latencies (`None` = not heard) and the delays that
/// were in effect while measuring. The slowest heard speaker gets 0, the other heard ones are
/// delayed to match it. Unheard speakers keep their delay. With fewer than two heard speakers
/// there is nothing to align, so every delay stays as it was.
pub fn new_delays(latencies_ms: &[Option<f64>], delays_in_effect_ms: &[f64]) -> Vec<DelayUpdate> {
    assert_eq!(
        latencies_ms.len(),
        delays_in_effect_ms.len(),
        "one latency per speaker"
    );
    let own_latency: Vec<Option<f64>> = latencies_ms
        .iter()
        .zip(delays_in_effect_ms)
        .map(|(latency, delay)| latency.map(|l| l - delay))
        .collect();
    let heard = own_latency.iter().flatten().count();
    let slowest = own_latency
        .iter()
        .flatten()
        .copied()
        .fold(f64::MIN, f64::max);
    own_latency
        .iter()
        .zip(delays_in_effect_ms)
        .map(|(own, &delay)| match own {
            Some(own) if heard >= 2 => DelayUpdate {
                delay_ms: (slowest - own).clamp(0.0, MAX_DELAY_MS),
                measured: true,
            },
            _ => DelayUpdate {
                delay_ms: delay,
                measured: false,
            },
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 48_000.0;

    /// Small deterministic PRNG (xorshift64*), so tests need no `rand` crate.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
            (bits as f64 + 0.5) / (1u64 << 53) as f64
        }

        fn gaussian(&mut self) -> f64 {
            let (u1, u2) = (self.uniform(), self.uniform());
            (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
        }
    }

    /// A test sound arriving at `start_s` with `gain` (negative = inverted polarity).
    #[derive(Clone, Copy)]
    struct Path {
        start_s: f64,
        gain: f64,
    }

    /// Synthetic recording: the acoustic test sound along each path, evaluated exactly at the
    /// recording's true sample times, so delays need not be whole samples.
    fn record(true_rate: f64, seconds: f64, paths: &[Path]) -> Vec<f32> {
        let len = (seconds * true_rate) as usize;
        (0..len)
            .map(|n| {
                let t = n as f64 / true_rate;
                let sum: f64 = paths
                    .iter()
                    .map(|p| p.gain * sweep_value(t - p.start_s, TEST_SOUND_SECONDS))
                    .sum();
                (sum * TEST_SOUND_PEAK as f64) as f32
            })
            .collect()
    }

    fn add_noise(recording: &mut [f32], rms: f64, seed: u64) {
        let mut rng = Rng::new(seed);
        for s in recording {
            *s += (rng.gaussian() * rms) as f32;
        }
    }

    fn direct(start_s: f64) -> Path {
        Path { start_s, gain: 1.0 }
    }

    /// Arrival error in ms for a recording whose sound starts at `start_s` (true time).
    fn arrival_error_ms(
        recording: &[f32],
        analysis_rate: f64,
        true_rate: f64,
        start_s: f64,
    ) -> f64 {
        let reference = test_sound(analysis_rate);
        match find_arrival(recording, &reference, analysis_rate, 0..recording.len()) {
            Detection::Heard(a) => {
                let error_ms = (a.position / true_rate - start_s) * 1000.0;
                // Shown with --nocapture: the accuracy figures for the report.
                eprintln!(
                    "  arrival error {error_ms:+.4} ms, peak/floor {:.1}, correlation {:.3}",
                    a.peak_to_floor, a.correlation
                );
                error_ms
            }
            other => panic!("expected an arrival, got {other:?}"),
        }
    }

    // --- edge cases -----------------------------------------------------------------------

    #[test]
    fn empty_or_too_short_recording_is_out_of_range() {
        let reference = test_sound(RATE);
        assert_eq!(
            find_arrival(&[], &reference, RATE, 0..10),
            Detection::NotHeard(NotHeard::OutOfRange)
        );
        let short = vec![0.0; reference.len() - 1];
        assert_eq!(
            find_arrival(&short, &reference, RATE, 0..short.len()),
            Detection::NotHeard(NotHeard::OutOfRange)
        );
    }

    #[test]
    fn sound_cut_by_the_end_of_the_search_range_is_at_edge() {
        let start = 0.3;
        let recording = record(RATE, 1.0, &[direct(start)]);
        let reference = test_sound(RATE);
        let true_start = (start * RATE) as usize;
        let detection = find_arrival(&recording, &reference, RATE, 0..true_start - 2);
        assert_eq!(detection, Detection::NotHeard(NotHeard::AtEdge));
    }

    #[test]
    fn digital_silence_is_not_heard() {
        let reference = test_sound(RATE);
        let silence = vec![0.0; RATE as usize];
        assert_eq!(
            find_arrival(&silence, &reference, RATE, 0..silence.len()),
            Detection::NotHeard(NotHeard::Silent)
        );
    }

    #[test]
    fn noise_alone_is_never_heard_over_many_seeds() {
        let reference = test_sound(RATE);
        let mut worst: f64 = 0.0;
        for seed in 0..200 {
            let mut recording = vec![0.0; (0.8 * RATE) as usize];
            add_noise(&mut recording, 0.1, seed);
            match find_arrival(&recording, &reference, RATE, 0..recording.len()) {
                Detection::NotHeard(NotHeard::NoClearPeak { peak_to_floor }) => {
                    worst = worst.max(peak_to_floor);
                }
                other => panic!("seed {seed}: noise gave {other:?}"),
            }
        }
        eprintln!("noise only: worst peak/floor {worst:.2} (threshold {MIN_PEAK_TO_FLOOR})");
    }

    #[test]
    fn music_alone_is_never_heard() {
        let reference = test_sound(RATE);
        for seed in 0..30 {
            let recording = music(RATE, 1.5, 0.15, seed);
            let detection = find_arrival(&recording, &reference, RATE, 0..recording.len());
            assert!(
                matches!(detection, Detection::NotHeard(_)),
                "seed {seed}: music gave {detection:?}"
            );
        }
    }

    // --- accuracy ---------------------------------------------------------------------------

    #[test]
    fn clean_signal_sub_sample_precision() {
        for start_s in [0.3, 0.300_01, 0.300_037, 0.512_345] {
            let recording = record(RATE, 1.0, &[direct(start_s)]);
            let error = arrival_error_ms(&recording, RATE, RATE, start_s);
            assert!(error.abs() < 0.01, "start {start_s}: error {error:.4} ms");
        }
    }

    #[test]
    fn heavy_noise() {
        // Noise RMS 0.25 against a sound of peak 0.25: about -3 dB broadband SNR.
        for seed in 0..20 {
            let mut recording = record(RATE, 1.0, &[direct(0.4321)]);
            add_noise(&mut recording, 0.25, seed);
            let error = arrival_error_ms(&recording, RATE, RATE, 0.4321);
            assert!(error.abs() < 0.3, "seed {seed}: error {error:.3} ms");
        }
    }

    #[test]
    fn stronger_echo_after_direct_sound() {
        for echo_ms in [5.0, 12.0, 30.0] {
            let start = 0.3;
            let paths = [
                Path {
                    start_s: start,
                    gain: 0.5,
                },
                Path {
                    start_s: start + echo_ms / 1000.0,
                    gain: 1.0,
                },
                Path {
                    start_s: start + 0.047,
                    gain: 0.4,
                },
                Path {
                    start_s: start + 0.081,
                    gain: -0.3,
                },
            ];
            let mut recording = record(RATE, 1.0, &paths);
            add_noise(&mut recording, 0.01, 7);
            let error = arrival_error_ms(&recording, RATE, RATE, start);
            assert!(error.abs() < 0.3, "echo {echo_ms} ms: error {error:.3} ms");
        }
    }

    #[test]
    fn inverted_polarity() {
        let start = 0.25;
        let recording = record(
            RATE,
            1.0,
            &[Path {
                start_s: start,
                gain: -1.0,
            }],
        );
        let reference = test_sound(RATE);
        let Detection::Heard(arrival) =
            find_arrival(&recording, &reference, RATE, 0..recording.len())
        else {
            panic!("inverted sound not heard");
        };
        assert!(arrival.inverted);
        let error = (arrival.position / RATE - start) * 1000.0;
        assert!(error.abs() < 0.01, "error {error:.4} ms");
    }

    #[test]
    fn band_limited_speaker() {
        let start = 0.3;
        let mut recording = record(RATE, 1.0, &[direct(start)]);
        high_pass(&mut recording, RATE, 300.0);
        low_pass(&mut recording, RATE, 6_000.0);
        add_noise(&mut recording, 0.02, 3);
        let error = arrival_error_ms(&recording, RATE, RATE, start);
        assert!(error.abs() < 0.3, "error {error:.3} ms");
    }

    #[test]
    fn microphone_at_44_1_khz_and_16_khz() {
        for mic_rate in [44_100.0, 16_000.0] {
            let start = 0.333_33;
            let mut recording = record(mic_rate, 1.0, &[direct(start)]);
            add_noise(&mut recording, 0.05, 11);
            let error = arrival_error_ms(&recording, mic_rate, mic_rate, start);
            assert!(error.abs() < 0.3, "{mic_rate} Hz: error {error:.3} ms");
        }
    }

    #[test]
    fn clock_mismatch_500_ppm() {
        for ppm in [500.0, -500.0] {
            let true_rate = RATE * (1.0 + ppm * 1e-6);
            let start = 0.4;
            let mut recording = record(true_rate, 1.0, &[direct(start)]);
            add_noise(&mut recording, 0.05, 5);
            let error = arrival_error_ms(&recording, RATE, true_rate, start);
            assert!(error.abs() < 0.3, "{ppm} ppm: error {error:.3} ms");
        }
    }

    #[test]
    fn background_music() {
        for seed in 0..10 {
            let start = 0.61;
            let mut recording = record(RATE, 1.5, &[direct(start)]);
            for (s, m) in recording.iter_mut().zip(music(RATE, 1.5, 0.15, seed)) {
                *s += m;
            }
            let error = arrival_error_ms(&recording, RATE, RATE, start);
            assert!(error.abs() < 1.0, "seed {seed}: error {error:.3} ms");
        }
    }

    #[test]
    fn clipped_sound() {
        let start = 0.2;
        let mut recording = record(RATE, 1.0, &[direct(start)]);
        for s in &mut recording {
            *s = (*s * 4.0).clamp(-0.4, 0.4);
        }
        let error = arrival_error_ms(&recording, RATE, RATE, start);
        assert!(error.abs() < 0.3, "error {error:.3} ms");
    }

    #[test]
    fn hard_case_everything_at_once() {
        // 16 kHz mic, 500 ppm, band-limited, stronger echo, music, noise.
        let mic_rate = 16_000.0;
        let true_rate = mic_rate * (1.0 + 500e-6);
        let start = 0.5;
        let paths = [
            Path {
                start_s: start,
                gain: -0.5,
            },
            Path {
                start_s: start + 0.008,
                gain: -0.9,
            },
        ];
        let mut recording = record(true_rate, 1.5, &paths);
        high_pass(&mut recording, true_rate, 300.0);
        low_pass(&mut recording, true_rate, 6_000.0);
        for (s, m) in recording.iter_mut().zip(music(true_rate, 1.5, 0.1, 4)) {
            *s += m;
        }
        add_noise(&mut recording, 0.1, 9);
        let error = arrival_error_ms(&recording, mic_rate, true_rate, start);
        assert!(error.abs() < 1.0, "error {error:.3} ms");
    }

    #[test]
    fn stretched_short_marker_shifts_little() {
        // v0.1 changes playback speed by up to 0.5 %. The probe's 20 ms marker must not move
        // much when stretched that way.
        let seconds = 0.02;
        let reference = sweep(RATE, seconds, 1.0);
        let start = 0.1;
        let stretch = 1.005;
        let recording: Vec<f32> = (0..(0.3 * RATE) as usize)
            .map(|n| sweep_value((n as f64 / RATE - start) / stretch, seconds) as f32)
            .collect();
        let Detection::Heard(arrival) =
            find_arrival(&recording, &reference, RATE, 0..recording.len())
        else {
            panic!("stretched marker not heard");
        };
        // A perfectly stretched marker is centred at start + seconds * stretch / 2.
        let centre_error_ms = ((arrival.position / RATE + seconds / 2.0)
            - (start + seconds * stretch / 2.0))
            * 1000.0;
        eprintln!("0.5 % stretch moves the 20 ms marker by {centre_error_ms:.4} ms");
        assert!(centre_error_ms.abs() < 0.1, "shift {centre_error_ms:.4} ms");
    }

    /// Result in ms if heard, `None` if not; panics only on a wrong arrival.
    fn heard_error_ms(recording: &[f32], start_s: f64) -> Option<f64> {
        let reference = test_sound(RATE);
        match find_arrival(recording, &reference, RATE, 0..recording.len()) {
            Detection::Heard(a) => Some((a.position / RATE - start_s) * 1000.0),
            Detection::NotHeard(_) => None,
        }
    }

    #[test]
    fn noise_beyond_the_limit_gives_not_heard_never_a_wrong_number() {
        let start = 0.37;
        for rms in [0.5, 1.0, 2.0, 4.0] {
            let mut heard = 0;
            for seed in 0..10 {
                let mut recording = record(RATE, 1.0, &[direct(start)]);
                add_noise(&mut recording, rms, 100 + seed);
                if let Some(error) = heard_error_ms(&recording, start) {
                    assert!(
                        error.abs() < 1.0,
                        "noise {rms}, seed {seed}: error {error:.3} ms"
                    );
                    heard += 1;
                }
            }
            eprintln!("  noise rms {rms}: heard {heard} of 10, all within 1 ms");
        }
    }

    #[test]
    fn loud_music_gives_a_right_answer_or_not_heard() {
        let start = 0.61;
        for level in [0.5, 1.0, 2.0] {
            let mut heard = 0;
            for seed in 0..10 {
                let mut recording = record(RATE, 1.5, &[direct(start)]);
                for (s, m) in recording.iter_mut().zip(music(RATE, 1.5, level, seed)) {
                    *s += m;
                }
                if let Some(error) = heard_error_ms(&recording, start) {
                    assert!(
                        error.abs() < 1.0,
                        "music {level}, seed {seed}: error {error:.3} ms"
                    );
                    heard += 1;
                }
            }
            eprintln!("  music level {level}: heard {heard} of 10, all within 1 ms");
        }
    }

    #[test]
    fn reverberant_room() {
        // Direct sound plus 300 reflections from 3 ms on, decaying 60 dB in 0.5 s, with the
        // first reflections up to 1.5 times as strong as the direct sound.
        for seed in 0..10 {
            let mut rng = Rng::new(500 + seed);
            let start = 0.3;
            let mut paths = vec![Path {
                start_s: start,
                gain: 0.5,
            }];
            for _ in 0..300 {
                let delay = 0.003 + rng.uniform() * 0.5;
                let decay = 10f64.powf(-3.0 * delay / 0.5);
                let sign = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
                let gain = sign * 0.75 * decay * rng.uniform();
                paths.push(Path {
                    start_s: start + delay,
                    gain,
                });
            }
            let mut recording = record(RATE, 1.5, &paths);
            add_noise(&mut recording, 0.02, seed);
            let error = arrival_error_ms(&recording, RATE, RATE, start);
            assert!(error.abs() < 0.3, "seed {seed}: error {error:.3} ms");
        }
    }

    #[test]
    fn low_frequency_noise_and_hum_alone_are_never_heard() {
        let reference = test_sound(RATE);
        for seed in 0..50 {
            let mut recording = vec![0.0; RATE as usize];
            add_noise(&mut recording, 0.5, 300 + seed);
            low_pass(&mut recording, RATE, 1_000.0);
            for (n, s) in recording.iter_mut().enumerate() {
                *s += (0.2 * (2.0 * PI * 50.0 * n as f64 / RATE).sin()) as f32;
            }
            let detection = find_arrival(&recording, &reference, RATE, 0..recording.len());
            assert!(
                matches!(detection, Detection::NotHeard(_)),
                "seed {seed}: gave {detection:?}"
            );
        }
    }

    // --- slot plan ------------------------------------------------------------------------

    #[test]
    fn plan_places_each_sound_in_its_own_slot() {
        let plan = SlotPlan::new(2, 48_000);
        let sound = test_sound(RATE);
        let s1 = plan.insertion_frame(0);
        let s2 = plan.insertion_frame(1);
        assert!(s2 - s1 >= ((MAX_LATENCY_SECONDS + TEST_SOUND_SECONDS) * RATE) as u64);
        assert_eq!(plan.sample_at(0, s1 + 100), sound[100]);
        assert_eq!(plan.sample_at(1, s1 + 100), 0.0);
        assert_eq!(plan.sample_at(1, s2 + 100), sound[100]);
        assert_eq!(plan.sample_at(0, s2 + 100), 0.0);
        assert_eq!(plan.sample_at(0, 0), 0.0);
        assert_eq!(plan.sample_at(1, plan.total_frames() + 5), 0.0);
    }

    #[test]
    fn plan_fill_matches_sample_at_across_chunk_boundaries() {
        let plan = SlotPlan::new(3, 44_100);
        let mut chunk = [0.0f32; 441];
        let mut start = 0;
        while start < plan.total_frames() {
            for speaker in 0..3 {
                plan.fill(speaker, start, &mut chunk);
                for (i, &s) in chunk.iter().enumerate() {
                    assert_eq!(s, plan.sample_at(speaker, start + i as u64));
                }
            }
            start += chunk.len() as u64;
        }
    }

    #[test]
    fn plan_leaves_room_for_slow_speakers_and_echo() {
        let plan = SlotPlan::new(1, 48_000);
        let last_sound_end = plan.insertion_frame(0) as f64 / RATE + TEST_SOUND_SECONDS;
        // Speaker 1's sound (latency up to 1.5 s) plus echo must end before the clock slot.
        let clock_slot = plan.total_frames() as f64 / RATE - plan.slot_frames as f64 / RATE;
        assert!(last_sound_end + MAX_LATENCY_SECONDS + ECHO_DECAY_SECONDS <= clock_slot);
    }

    /// Renders what a microphone hears when each speaker plays the plan with `latencies_s`
    /// (`None` = speaker off), recorded at `true_rate` and starting `lead_s` before the plan.
    fn record_plan(
        plan: &SlotPlan,
        latencies_s: &[Option<f64>],
        true_rate: f64,
        lead_s: f64,
    ) -> Vec<f32> {
        let source_rate = plan.source_rate as f64;
        let mut paths = Vec::new();
        for slot in 0..plan.slot_count() {
            let speaker = if slot == plan.speaker_count { 0 } else { slot };
            if let Some(latency) = latencies_s[speaker] {
                let start_s = lead_s + plan.slot_start(slot) as f64 / source_rate + latency;
                paths.push(Path { start_s, gain: 0.6 });
                paths.push(Path {
                    start_s: start_s + 0.011,
                    gain: 0.3,
                });
            }
        }
        let seconds = lead_s + plan.total_frames() as f64 / source_rate + 0.5;
        record(true_rate, seconds, &paths)
    }

    #[test]
    fn measure_two_speakers_with_mic_clock_off_by_500_ppm() {
        let plan = SlotPlan::new(2, 48_000);
        let mic_rate = 16_000.0;
        let true_rate = mic_rate * (1.0 + 500e-6);
        let latencies = [Some(0.180), Some(1.234)];
        let lead_s = 0.3;
        let mut recording = record_plan(&plan, &latencies, true_rate, lead_s);
        add_noise(&mut recording, 0.05, 21);
        // The engine only knows roughly where the plan starts: 40 ms off.
        let plan_start = (lead_s + 0.04) * mic_rate;
        let measurement = plan.measure(&recording, mic_rate, plan_start);
        assert!(measurement.clock_corrected);
        let ppm = measurement
            .clock_difference_ppm
            .expect("speaker 1 heard twice");
        assert!((ppm - 500.0).abs() < 20.0, "clock difference {ppm:.1} ppm");
        let results = measurement.speakers;
        let l1 = results[0].latency_ms.expect("speaker 1 heard");
        let l2 = results[1].latency_ms.expect("speaker 2 heard");
        let difference_error = (l2 - l1) - (1234.0 - 180.0);
        assert!(
            difference_error.abs() < 0.3,
            "difference error {difference_error:.3} ms"
        );
    }

    #[test]
    fn implausible_clock_slot_is_ignored() {
        // Speaker 1 is 20 ms later in the clock slot than in its own slot (its latency changed):
        // taken as a clock difference that would be about 2400 ppm, so it must be ignored.
        let plan = SlotPlan::new(2, 48_000);
        let lead_s = 0.2;
        let mut recording = record_plan(&plan, &[Some(0.1), Some(0.3)], RATE, lead_s);
        let clock_slot_s = lead_s + plan.slot_start(2) as f64 / RATE + 0.1;
        let shifted = record(
            RATE,
            recording.len() as f64 / RATE,
            &[
                Path {
                    start_s: clock_slot_s,
                    gain: -0.6,
                },
                Path {
                    start_s: clock_slot_s + 0.011,
                    gain: -0.3,
                },
                Path {
                    start_s: clock_slot_s + 0.02,
                    gain: 0.6,
                },
                Path {
                    start_s: clock_slot_s + 0.031,
                    gain: 0.3,
                },
            ],
        );
        for (s, d) in recording.iter_mut().zip(shifted) {
            *s += d;
        }
        let measurement = plan.measure(&recording, RATE, lead_s * RATE);
        assert!(!measurement.clock_corrected);
        assert_eq!(measurement.recording_rate, RATE);
        // Still reported, so the engine can say why nothing was corrected.
        let ppm = measurement
            .clock_difference_ppm
            .expect("speaker 1 heard twice");
        assert!(
            ppm > MAX_CLOCK_CORRECTION_PPM,
            "clock difference {ppm:.1} ppm"
        );
        let l1 = measurement.speakers[0].latency_ms.unwrap();
        let l2 = measurement.speakers[1].latency_ms.unwrap();
        assert!(
            ((l2 - l1) - 200.0).abs() < 0.3,
            "difference {:.3} ms",
            l2 - l1
        );
    }

    #[test]
    fn sample_at_is_silent_for_a_speaker_outside_the_plan() {
        let plan = SlotPlan::new(2, 48_000);
        let clock_slot = plan.slot_start(2);
        assert_ne!(plan.sample_at(0, clock_slot + 100), 0.0);
        assert_eq!(plan.sample_at(2, clock_slot + 100), 0.0);
    }

    #[test]
    fn missing_speaker_gives_not_heard() {
        let plan = SlotPlan::new(2, 48_000);
        let latencies = [Some(0.25), None];
        let mut recording = record_plan(&plan, &latencies, RATE, 0.2);
        add_noise(&mut recording, 0.05, 2);
        let results = plan.measure(&recording, RATE, 0.2 * RATE).speakers;
        assert!(results[0].latency_ms.is_some());
        assert_eq!(results[1].latency_ms, None);
        assert!(matches!(results[1].detection, Detection::NotHeard(_)));
    }

    // --- delay calculation ------------------------------------------------------------------

    #[test]
    fn delays_with_fewer_than_two_heard_stay_unchanged() {
        let updates = new_delays(&[Some(100.0), None], &[20.0, 40.0]);
        assert_eq!(
            updates,
            [
                DelayUpdate {
                    delay_ms: 20.0,
                    measured: false
                },
                DelayUpdate {
                    delay_ms: 40.0,
                    measured: false
                },
            ]
        );
        assert!(new_delays(&[], &[]).is_empty());
    }

    #[test]
    fn slowest_speaker_gets_zero_after_removing_delays_in_effect() {
        // Speaker 1 measured 250 ms with 100 ms delay set: own latency 150 ms.
        // Speaker 2 measured 200 ms with no delay: own latency 200 ms, the slowest.
        let updates = new_delays(&[Some(250.0), Some(200.0)], &[100.0, 0.0]);
        assert_eq!(
            updates[0],
            DelayUpdate {
                delay_ms: 50.0,
                measured: true
            }
        );
        assert_eq!(
            updates[1],
            DelayUpdate {
                delay_ms: 0.0,
                measured: true
            }
        );
    }

    #[test]
    fn unheard_speaker_keeps_its_delay_while_others_align() {
        let updates = new_delays(&[Some(300.0), None, Some(100.0)], &[0.0, 70.0, 0.0]);
        assert_eq!(
            updates[0],
            DelayUpdate {
                delay_ms: 0.0,
                measured: true
            }
        );
        assert_eq!(
            updates[1],
            DelayUpdate {
                delay_ms: 70.0,
                measured: false
            }
        );
        assert_eq!(
            updates[2],
            DelayUpdate {
                delay_ms: 200.0,
                measured: true
            }
        );
    }

    #[test]
    fn delays_are_clamped_to_the_allowed_range() {
        let updates = new_delays(&[Some(3_000.0), Some(0.0)], &[0.0, 0.0]);
        assert_eq!(updates[1].delay_ms, MAX_DELAY_MS);
    }

    // --- signal helpers -----------------------------------------------------------------

    /// Music-like interference: changing chords with harmonics plus a drum hit every 0.5 s.
    fn music(rate: f64, seconds: f64, level: f64, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed + 1000);
        let len = (seconds * rate) as usize;
        let note_len = (0.25 * rate) as usize;
        let mut out = vec![0.0f32; len];
        for (note_index, chunk) in out.chunks_mut(note_len).enumerate() {
            let roots: Vec<f64> = (0..3)
                .map(|_| 220.0 * 2f64.powf((rng.uniform() * 24.0).floor() / 12.0))
                .collect();
            for (i, s) in chunk.iter_mut().enumerate() {
                let t = (note_index * note_len + i) as f64 / rate;
                let local = i as f64 / rate;
                let envelope = (-local * 4.0).exp();
                let tones: f64 = roots
                    .iter()
                    .flat_map(|&f| {
                        (1..=4).map(move |h| (2.0 * PI * f * h as f64 * t).sin() / h as f64)
                    })
                    .sum();
                *s = (tones * envelope * level / 3.0) as f32;
            }
        }
        let drum_every = (0.5 * rate) as usize;
        for start in (0..len).step_by(drum_every) {
            for i in 0..(0.05 * rate) as usize {
                if let Some(s) = out.get_mut(start + i) {
                    *s += (rng.gaussian() * level * (-(i as f64) / (0.01 * rate)).exp()) as f32;
                }
            }
        }
        out
    }

    fn high_pass(samples: &mut [f32], rate: f64, cutoff: f64) {
        biquad(samples, rate, cutoff, FilterKind::HighPass);
    }

    fn low_pass(samples: &mut [f32], rate: f64, cutoff: f64) {
        biquad(samples, rate, cutoff, FilterKind::LowPass);
    }

    enum FilterKind {
        HighPass,
        LowPass,
    }

    /// Second-order Butterworth (RBJ cookbook, Q = 0.707).
    fn biquad(samples: &mut [f32], rate: f64, cutoff: f64, kind: FilterKind) {
        let w0 = 2.0 * PI * cutoff / rate;
        let alpha = w0.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
        let cos = w0.cos();
        let (b0, b1, b2) = match kind {
            FilterKind::LowPass => ((1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0),
            FilterKind::HighPass => ((1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0),
        };
        let (a0, a1, a2) = (1.0 + alpha, -2.0 * cos, 1.0 - alpha);
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for s in samples {
            let x = *s as f64;
            let y = (b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
            (x2, x1, y2, y1) = (x1, x, y1, y);
            *s = y as f32;
        }
    }
}
