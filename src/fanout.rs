//! The one place where captured audio reaches the speakers.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::level::{PeakMeter, peak_of};
use crate::speaker::SpeakerShared;
use crate::sync::Frame;

/// Shared by the capture callback (which calls `push`) and the engine, which keeps it
/// for its whole lifetime, across source and speaker reconnects.
pub struct FanOut {
    speakers: Vec<Arc<SpeakerShared>>,
    /// Source frames pushed since the engine started: a sample-exact clock the engine
    /// can read to schedule something at a frame position.
    position: AtomicU64,
    /// Level of the captured audio.
    pub peak: PeakMeter,
}

impl FanOut {
    pub fn new(speakers: Vec<Arc<SpeakerShared>>) -> Self {
        Self {
            speakers,
            position: AtomicU64::new(0),
            peak: PeakMeter::default(),
        }
    }

    pub fn speakers(&self) -> &[Arc<SpeakerShared>] {
        &self.speakers
    }

    /// Source frames delivered so far. `push` covers frames `position()..position() + len`.
    #[cfg_attr(not(test), allow(dead_code))] // read by the auto-sync stage
    pub fn position(&self) -> u64 {
        self.position.load(Ordering::Relaxed)
    }

    /// Delivers one captured chunk to every speaker, exactly once, with the capture
    /// callback's time. Real-time safe: no allocation, only the speakers' buffer locks.
    pub fn push(&self, frames: &[Frame], now: Instant) {
        self.peak.record(peak_of(frames));
        for speaker in &self.speakers {
            speaker.push(frames, now);
        }
        self.position
            .fetch_add(frames.len() as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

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
}
