//! The one place where captured audio reaches the speakers.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::calibrate::SlotPlan;
use crate::level::{PeakMeter, peak_of};
use crate::speaker::SpeakerShared;
use crate::sync::Frame;

/// Room for one second of source audio per push while a plan is armed. Capture blocks are
/// 10 to 20 ms; a larger block is handed to the speakers in pieces.
const SCRATCH_SECONDS: u32 = 1;

/// Shared by the capture callback (which calls `push`) and the engine, which keeps it
/// for its whole lifetime, across source and speaker reconnects.
pub struct FanOut {
    speakers: Vec<Arc<SpeakerShared>>,
    /// Source frames pushed since the engine started: a sample-exact clock the engine
    /// can read to schedule something at a frame position.
    position: AtomicU64,
    /// Level of the captured audio.
    pub peak: PeakMeter,
    /// Calibration test sounds that replace the source audio while armed.
    plan: Mutex<Option<ArmedPlan>>,
}

impl FanOut {
    pub fn new(speakers: Vec<Arc<SpeakerShared>>) -> Self {
        Self {
            speakers,
            position: AtomicU64::new(0),
            peak: PeakMeter::default(),
            plan: Mutex::new(None),
        }
    }

    pub fn speakers(&self) -> &[Arc<SpeakerShared>] {
        &self.speakers
    }

    /// Source frames delivered so far. `push` covers frames `position()..position() + len`.
    #[cfg(test)]
    pub fn position(&self) -> u64 {
        self.position.load(Ordering::Relaxed)
    }

    /// From the next push on, every speaker gets the plan's silence and its own test sound
    /// instead of the source audio, until the whole plan has gone through. Then the source
    /// audio comes back by itself. Replaces a plan that was armed before.
    pub fn arm(&self, plan: ArmedPlan) {
        let old = self.lock_plan().replace(plan);
        drop(old); // freed here, on the engine thread, not in the audio callback
    }

    /// Removes the plan (finished or not), so the source audio plays again at once.
    pub fn disarm(&self) -> Option<ArmedPlan> {
        self.lock_plan().take()
    }

    /// How far the armed plan has got; `None` when no plan is armed.
    pub fn plan_progress(&self) -> Option<PlanProgress> {
        self.lock_plan().as_ref().map(ArmedPlan::progress)
    }

    /// Delivers one captured chunk to every speaker, exactly once, with the capture
    /// callback's time. Real-time safe: no allocation, only short locks (the plan, then
    /// the speakers' buffers).
    pub fn push(&self, frames: &[Frame], now: Instant) {
        self.peak.record(peak_of(frames));
        let position = self
            .position
            .fetch_add(frames.len() as u64, Ordering::Relaxed);
        {
            let mut plan = self.lock_plan();
            if let Some(armed) = plan.as_mut().filter(|p| !p.finished) {
                armed.push(&self.speakers, position, frames, now);
                return;
            }
        }
        for speaker in &self.speakers {
            speaker.push(frames, now);
        }
    }

    /// A panic while holding this lock cannot leave the plan half-updated in a way that
    /// matters more than stopping the audio would, so the data is used as it is.
    fn lock_plan(&self) -> MutexGuard<'_, Option<ArmedPlan>> {
        self.plan.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A calibration plan ready to replace the source audio. Built (and its scratch buffers
/// allocated) on the engine thread; the capture callback only fills them.
pub struct ArmedPlan {
    plan: SlotPlan,
    source_rate: u32,
    /// Linear scale on the test sound.
    level: f32,
    /// Fanout position of plan frame 0: the first frame of the first push after arming.
    start: Option<u64>,
    /// Plan frames delivered so far (may run past the plan's end in the last push).
    delivered: u64,
    finished: bool,
    timeline: Timeline,
    mono: Vec<f32>,
    frames: Vec<Frame>,
}

/// What the engine reads about an armed plan.
#[derive(Clone, Copy, Debug)]
pub struct PlanProgress {
    pub delivered: u64,
    pub total: u64,
    /// The whole plan has gone through; the speakers get the source audio again.
    pub finished: bool,
    /// Wall time of the source frames since plan frame 0.
    pub timeline: Timeline,
}

impl ArmedPlan {
    pub fn new(plan: SlotPlan, source_rate: u32, level: f32) -> Self {
        let scratch = (source_rate * SCRATCH_SECONDS) as usize;
        Self {
            plan,
            source_rate,
            level,
            start: None,
            delivered: 0,
            finished: false,
            timeline: Timeline::default(),
            mono: vec![0.0; scratch],
            frames: Vec::with_capacity(scratch),
        }
    }

    pub fn plan(&self) -> &SlotPlan {
        &self.plan
    }

    pub fn source_rate(&self) -> u32 {
        self.source_rate
    }

    pub fn progress(&self) -> PlanProgress {
        PlanProgress {
            delivered: self.delivered,
            total: self.plan.total_frames(),
            finished: self.finished,
            timeline: self.timeline,
        }
    }

    /// Runs in the capture callback: no allocation (the scratch never grows).
    fn push(
        &mut self,
        speakers: &[Arc<SpeakerShared>],
        position: u64,
        frames: &[Frame],
        now: Instant,
    ) {
        let start = *self.start.get_or_insert(position);
        let first = position - start;
        let total = self.plan.total_frames();
        let scratch = self.mono.len();
        for (index, speaker) in speakers.iter().enumerate() {
            let mut done = 0;
            for piece in frames.chunks(scratch) {
                self.frames.clear();
                self.frames.extend_from_slice(piece);
                let piece_start = first + done as u64;
                let in_plan = (total.saturating_sub(piece_start) as usize).min(piece.len());
                let mono = &mut self.mono[..in_plan];
                self.plan.fill(index, piece_start, mono);
                for (frame, &sample) in self.frames.iter_mut().zip(mono.iter()) {
                    let value = sample * self.level;
                    *frame = [value, value];
                }
                done += piece.len();
                // A piece that is not the last of the block is dated as if a callback had
                // delivered it, so the speaker's source clock sees consistent times.
                let after = (frames.len() - done) as f64 / self.source_rate as f64;
                let time = now
                    .checked_sub(Duration::from_secs_f64(after))
                    .unwrap_or(now);
                speaker.push(&self.frames, time);
            }
        }
        self.delivered = first + frames.len() as u64;
        self.timeline.observe(now, self.delivered, self.source_rate);
        self.finished = self.delivered >= total;
    }
}

/// Where a stream's frame 0 lies in wall time, from its callback times: every callback
/// gives `now - frames delivered so far / rate`. The earliest estimate is the one least
/// delayed by scheduling; a large spread means the stream skipped (a gap or a stall).
#[derive(Clone, Copy, Debug, Default)]
pub struct Timeline {
    earliest: Option<Instant>,
    latest: Option<Instant>,
}

impl Timeline {
    /// `frames` were delivered by the callback that started at `now`, counted from frame 0.
    pub fn observe(&mut self, now: Instant, frames: u64, rate: u32) {
        let elapsed = Duration::from_secs_f64(frames as f64 / rate as f64);
        let Some(start) = now.checked_sub(elapsed) else {
            return;
        };
        self.earliest = Some(self.earliest.map_or(start, |e| e.min(start)));
        self.latest = Some(self.latest.map_or(start, |l| l.max(start)));
    }

    /// Best estimate of when frame 0 happened.
    pub fn start(&self) -> Option<Instant> {
        self.earliest
    }

    /// How far the estimates disagree: scheduling jitter, plus any gap in the stream.
    pub fn spread(&self) -> Duration {
        match (self.earliest, self.latest) {
            (Some(earliest), Some(latest)) => latest - earliest,
            _ => Duration::ZERO,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibrate::TEST_SOUND_PEAK;
    use crate::level::GainRamp;

    const RATE: u32 = 48_000;
    const CHUNK: usize = 480;
    const MUSIC: Frame = [0.1, 0.1];

    fn speaker() -> Arc<SpeakerShared> {
        let speaker = Arc::new(SpeakerShared::new(0, 1.0));
        speaker.rebuild_buffer(RATE, RATE);
        speaker
    }

    #[test]
    fn every_speaker_gets_every_chunk_once() {
        let fanout = FanOut::new(vec![speaker(), speaker()]);
        fanout.push(&vec![[0.1, 0.1]; 480], Instant::now());
        for speaker in fanout.speakers() {
            assert!((speaker.buffered_ms() - 10.0).abs() < 0.1);
        }
    }

    #[test]
    fn position_counts_source_frames() {
        let fanout = FanOut::new(vec![speaker()]);
        assert_eq!(fanout.position(), 0);
        fanout.push(&vec![[0.0, 0.0]; 480], Instant::now());
        fanout.push(&vec![[0.0, 0.0]; 100], Instant::now());
        assert_eq!(fanout.position(), 580);
    }

    #[test]
    fn meters_captured_level() {
        let fanout = FanOut::new(vec![]);
        fanout.push(&[[0.3, -0.6]], Instant::now());
        assert_eq!(fanout.peak.take(), 0.6);
    }

    /// Pushes `blocks` blocks of `chunk` frames of MUSIC in simulated time and returns
    /// speaker `index`'s output (left channel), one sample per output frame.
    fn play(fanout: &FanOut, index: usize, start: Instant, chunk: usize, blocks: u32) -> Vec<f32> {
        let speaker = &fanout.speakers()[index];
        let mut ramp = GainRamp::new(RATE, 1.0);
        let block_time = Duration::from_secs_f64(chunk as f64 / RATE as f64);
        let mut out = Vec::new();
        let mut data = vec![0.0f32; chunk * 2];
        for block in 0..blocks {
            let now = start + block_time * block;
            fanout.push(&vec![MUSIC; chunk], now);
            speaker.render(&mut ramp, &mut data, 2, now);
            out.extend(data.iter().step_by(2));
        }
        out
    }

    fn armed(speakers: usize, level: f32) -> ArmedPlan {
        ArmedPlan::new(SlotPlan::new(speakers, RATE), RATE, level)
    }

    #[test]
    fn armed_plan_replaces_music_and_music_resumes_after_it() {
        let fanout = FanOut::new(vec![speaker(), speaker()]);
        let start = Instant::now();
        play(&fanout, 0, start, CHUNK, 50);
        fanout.arm(armed(2, 1.0));
        let total = SlotPlan::new(2, RATE).total_frames();
        let blocks = (total / CHUNK as u64) as u32 + 100;
        let out = play(
            &fanout,
            0,
            start + Duration::from_millis(500),
            CHUNK,
            blocks,
        );
        let progress = fanout.plan_progress().unwrap();
        assert!(progress.finished);
        assert_eq!(progress.timeline.spread(), Duration::ZERO);
        // Lead-in: silence instead of music once the 80 ms base latency has passed.
        assert!(out[CHUNK * 20..CHUNK * 150].iter().all(|s| s.abs() < 1e-4));
        // Somewhere the test sound plays at its full peak.
        let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!((peak - TEST_SOUND_PEAK).abs() < 0.01, "{peak}");
        // And the music is back at the end.
        assert!(
            out[out.len() - CHUNK..]
                .iter()
                .all(|s| (s - 0.1).abs() < 1e-4)
        );
    }

    #[test]
    fn level_scales_the_test_sound() {
        let fanout = FanOut::new(vec![speaker()]);
        fanout.arm(armed(1, 0.5));
        let total = SlotPlan::new(1, RATE).total_frames();
        let out = play(
            &fanout,
            0,
            Instant::now(),
            CHUNK,
            (total / CHUNK as u64) as u32,
        );
        let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!((peak - 0.5 * TEST_SOUND_PEAK).abs() < 0.01, "{peak}");
    }

    #[test]
    fn plan_starts_at_the_first_push_after_arming() {
        let fanout = FanOut::new(vec![speaker()]);
        fanout.push(&vec![MUSIC; 1000], Instant::now());
        fanout.arm(armed(1, 1.0));
        let progress = fanout.plan_progress().unwrap();
        assert_eq!((progress.delivered, progress.finished), (0, false));
        fanout.push(&vec![MUSIC; 300], Instant::now());
        assert_eq!(fanout.plan_progress().unwrap().delivered, 300);
    }

    #[test]
    fn block_larger_than_the_scratch_is_pushed_in_pieces() {
        let fanout = FanOut::new(vec![speaker()]);
        fanout.arm(armed(1, 1.0));
        let block = RATE as usize * 3 / 2;
        let now = Instant::now();
        fanout.push(&vec![MUSIC; block], now);
        // Every frame arrived once, all of it plan silence (still in the lead-in).
        assert!((fanout.speakers()[0].buffered_ms() - 1500.0).abs() < 0.1);
        assert_eq!(fanout.plan_progress().unwrap().delivered, block as u64);
    }

    #[test]
    fn disarm_brings_the_music_back_at_once() {
        let fanout = FanOut::new(vec![speaker()]);
        fanout.arm(armed(1, 1.0));
        assert!(fanout.disarm().is_some());
        assert!(fanout.plan_progress().is_none());
        let out = play(&fanout, 0, Instant::now(), CHUNK, 50);
        assert!(
            out[out.len() - CHUNK..]
                .iter()
                .all(|s| (s - 0.1).abs() < 1e-4)
        );
    }

    #[test]
    fn timeline_takes_the_earliest_estimate_and_shows_gaps() {
        let start = Instant::now();
        let mut timeline = Timeline::default();
        timeline.observe(start + Duration::from_millis(12), 480, RATE);
        timeline.observe(start + Duration::from_millis(20), 960, RATE);
        assert_eq!(timeline.start(), Some(start));
        assert_eq!(timeline.spread(), Duration::from_millis(2));
        // 100 ms with no frames: the stream skipped.
        timeline.observe(start + Duration::from_millis(130), 1440, RATE);
        assert_eq!(timeline.spread(), Duration::from_millis(100));
    }
}
