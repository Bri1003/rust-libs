//! How many bytes to keep on the disk: enough for it to go at full speed, few
//! enough for an urgent read not to wait long.
//!
//! It is what the disk reads in a fixed time, [`WAIT`], and one read more. An urgent
//! read waits for what is on the disk before it: so for about that time, for less where
//! the window is at its most, and for more on the slowest disks, that are to have some
//! reads all the same. And while reads take less than that from start to end, a window
//! comes back in less than it is for, and the next is larger: that a small one reads
//! little does not keep it small. The one read more is for that too: reads are whole,
//! and a window a little larger has room for no other.
//!
//! What was read says what the disk can do only if it had reads all along. If it is found
//! with none, while more wait for the window, either the thread went on late or what was
//! read came from memory. A window larger by twice costs an urgent read nothing then, for
//! nothing is there before it; a smaller one, which is what the time that went by asks
//! for, would leave the disk idle for longer.
//!
//! What a disk needs to go at full speed is not measured, for it depends on more than
//! one can see from here: how many reads it does at a time, how long they are, what
//! was written before. A read by itself says little of it. So a window is never less than
//! [some reads](LEAST): a disk with heads goes to the nearest of those it has, and with
//! two or three to choose from it spends its time on the way.

#![forbid(unsafe_code)]

/// Nanoseconds the disk takes to read a window: a quarter of a frame at 60 Hz. Of the
/// SSDs it was measured on, the one that needs most for its bandwidth gives 97% with
/// what it reads in 3.2 ms, and 88% with half of that.
pub(crate) const WAIT: u64 = 4_000_000;

/// The least window, in reads of the longest: 2 MiB. On a model of a disk of 7200 turns
/// a minute, 500 reads near each other took 1.2 s with it, 2.2 with a quarter of it, and
/// no less with twice as much.
/// A disk of 460 MB/s has as much with what it reads in [`WAIT`] and one read more: only
/// on slower ones does an urgent read wait longer for it.
const LEAST: u64 = 8;

#[derive(Debug)]
pub(crate) struct Gauge {
    /// The most bytes in a read.
    longest: u64,
    least: u64,
    most: u64,
    window: u64,
    /// Bytes per second in the last round that said it; 0 before the first.
    bandwidth: u64,
    /// A round is over when a window has been read, or the time for it is gone: when it
    /// began, what has been read, and whether the window keeps more from being read.
    from: u64,
    bytes: u64,
    full: bool,
}

impl Gauge {
    /// No read is longer than `longest` bytes. The window has room for [some](LEAST) of
    /// those, or for two if that is more than `most`, which it is no larger than but for
    /// that.
    pub(crate) fn new(longest: usize, most: usize) -> Self {
        let longest = longest as u64;
        let least = (LEAST * longest).min(most as u64).max(2 * longest);
        Self {
            longest,
            least,
            most: least.max(most as u64),
            window: least,
            bandwidth: 0,
            from: 0,
            bytes: 0,
            full: false,
        }
    }

    /// The fewest bytes it is ever for.
    pub(crate) fn least(&self) -> usize {
        self.least as usize
    }

    /// Bytes to have on the disk.
    pub(crate) fn window(&self) -> usize {
        self.window as usize
    }

    /// Bytes per second; 0 if not known yet.
    pub(crate) fn bandwidth(&self) -> u64 {
        self.bandwidth
    }

    /// Some bytes have been read: before [`turn`](Self::turn).
    pub(crate) fn ended(&mut self, bytes: u32) {
        self.bytes += u64::from(bytes);
    }

    /// Before the reads that start now; `idle` if there is none on the disk.
    pub(crate) fn turn(&mut self, now: u64, idle: bool) {
        let took = now.saturating_sub(self.from);
        if !self.full || took == 0 || self.bytes < self.window && took < WAIT {
            return;
        }
        let in_time = |nanos| {
            let bytes = u128::from(self.bytes) * nanos / u128::from(took);
            u64::try_from(bytes).unwrap_or(u64::MAX)
        };
        // What ended while the thread was late comes all at once: that is not how fast
        // the disk is, so a round does not say more than twice.
        let most = self.most.min(2 * self.window);
        let (bandwidth, right) = (in_time(1_000_000_000), in_time(WAIT.into()));
        if idle {
            // It has read all it had, and could have read more.
            self.bandwidth = self.bandwidth.max(bandwidth);
            self.window = most;
        } else {
            self.bandwidth = bandwidth;
            let right = right.saturating_add(self.longest);
            self.window = right.clamp(self.least, most);
        }
        (self.from, self.bytes) = (now, 0);
    }

    /// After the reads that start now: `held` if there would be more but for the
    /// window. Without enough to read the disk may do better than it does, so a round
    /// begins when there is, and is of no use if that ends before it.
    pub(crate) fn held(&mut self, now: u64, held: bool) {
        if !self.full {
            (self.from, self.bytes) = (now, 0);
        }
        self.full = held;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    const MIB: usize = 1 << 20;
    const LONGEST: usize = MIB / 4;
    const MOST: usize = 64 * MIB;
    const BYTES: u32 = 128 << 10;
    const MILLI: u64 = 1_000_000;

    /// A disk of today, one of tomorrow, one on SATA: bytes per second, and
    /// nanoseconds.
    const DISKS: [(u64, u64); 3] = [
        (1_530_000_000, 320_000),
        (12_000_000_000, 90_000),
        (520_000_000, 200_000),
    ];

    /// As many reads as there may be, one after the other, on a disk with this
    /// bandwidth, in bytes per second, and this latency, in nanoseconds.
    struct Line {
        gauge: Gauge,
        clock: u64,
        /// Of each read.
        len: u32,
        bandwidth: u64,
        latency: u64,
        /// Of each part of the disk, when it has read all it was asked for. A read is
        /// for one of them, by chance: with few of them some have nothing to do.
        parts: Vec<u64>,
        /// One read in so many is in a cache, and takes nothing of the disk; 0 for none.
        cached: u64,
        /// Nanoseconds of a turn of a disk with heads, which goes on with the read that
        /// comes under them first; 0 for one without.
        round: u64,
        flying: Vec<u64>,
        rng: Rng,
    }

    impl Line {
        fn new(bandwidth: u64, latency: u64) -> Self {
            Self {
                gauge: Gauge::new(LONGEST, MOST),
                clock: 0,
                len: BYTES,
                bandwidth,
                latency,
                parts: vec![0],
                cached: 0,
                round: 0,
                flying: Vec::new(),
                rng: Rng::new(1),
            }
        }

        /// Reads for so long: the part of what the disk can do that was read.
        fn run(&mut self, nanos: u64) -> f64 {
            let (start, mut read) = (self.clock, 0);
            while self.clock < start + nanos {
                self.gauge.turn(self.clock, self.flying.is_empty());
                while self.flying.is_empty()
                    || (self.flying.len() + 1) * self.len as usize <= self.gauge.window()
                {
                    let end = if self.cached > 0 && self.rng.one_in(self.cached) {
                        self.clock + 20_000
                    } else {
                        let part = self.rng.below(self.parts.len() as u64) as usize;
                        let each = self.bandwidth / self.parts.len() as u64;
                        // Of some places by chance on a turn, the first is so far.
                        let way = self.round / (self.flying.len() as u64 + 1);
                        let first = self.parts[part].max(self.clock + self.latency) + way;
                        self.parts[part] = first + u64::from(self.len) * 1_000_000_000 / each;
                        self.parts[part]
                    };
                    self.flying.push(end);
                }
                self.gauge.held(self.clock, true);
                read += self.end_one();
            }
            read as f64 / self.bandwidth as f64 / (self.clock - start) as f64 * 1e9
        }

        fn end_one(&mut self) -> u64 {
            let first = (0..self.flying.len()).min_by_key(|i| self.flying[*i]);
            self.clock = self.clock.max(self.flying.swap_remove(first.unwrap()));
            self.gauge.ended(self.len);
            self.len.into()
        }

        /// What the disk reads in the time an urgent read may wait, and one read.
        fn right(&self) -> u64 {
            let right = self.bandwidth / 1000 * (WAIT / 1000) / 1000 + LONGEST as u64;
            right.clamp(self.gauge.least, MOST as u64)
        }

        #[track_caller]
        fn is_right(&self) {
            let (window, right) = (self.gauge.window() as u64, self.right());
            assert!(window.abs_diff(right) <= right / 8, "{window} for {right}");
        }
    }

    /// Requirement: from nothing, the window is soon what the disk reads in the time an
    /// urgent read may wait, but for what there is to be at least and at most.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_window_is_what_is_read_in_a_while() {
        let slow = (100_000_000, 500_000);
        let fast = (64_000_000_000, 50_000);
        for (bandwidth, latency) in DISKS.into_iter().chain([slow, fast]) {
            let mut line = Line::new(bandwidth, latency);
            line.run(30 * MILLI);
            line.is_right();
            let known = line.gauge.bandwidth();
            assert!(known.abs_diff(bandwidth) <= bandwidth / 20, "{known}");
        }
    }

    /// Requirement: that a small window reads little does not keep it small, whatever
    /// the reads are long, on disks that need many at a time as on those that need a
    /// few, and up to where a read takes nearly all the time an urgent one may wait:
    /// they are soon at full speed, or near it if they are of some parts.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn a_small_window_does_not_stay_small() {
        for (bandwidth, latency) in DISKS {
            for len in [16 << 10, 140 << 10, LONGEST as u32] {
                let late = WAIT / 10 * 9 - u64::from(len) * 1_000_000_000 / bandwidth;
                for (latency, parts) in [(latency, 1), (latency, 3), (late, 1)] {
                    let mut line = Line::new(bandwidth, latency);
                    line.parts = vec![0; parts];
                    line.len = len;
                    assert_eq!(line.gauge.window(), line.gauge.least());
                    line.run(400 * MILLI);
                    let speed = line.run(200 * MILLI);
                    let least = if parts == 1 { 0.98 } else { 0.88 };
                    let case = format!("{bandwidth}, {latency}, {parts}, {len}");
                    assert!(speed >= least, "{case}: {speed}");
                }
            }
        }
    }

    /// Requirement: when the disk changes, by its own or for the work of others, the
    /// window is right again once what was there is read, down and up: so an urgent
    /// read waits longer only for what was on the disk already.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_window_follows_the_disk() {
        for (bandwidth, latency) in DISKS {
            for part in [2, 7, 20] {
                let mut line = Line::new(bandwidth, latency);
                line.run(100 * MILLI);
                for _ in 0..5 {
                    line.bandwidth = bandwidth / part;
                    line.run((part + 4) * WAIT);
                    line.is_right();
                    // What is there takes that long.
                    let slow = line.gauge.window() as u64 * 1000 / (line.bandwidth / MILLI);
                    line.bandwidth = bandwidth;
                    line.run(slow + 6 * WAIT);
                    line.is_right();
                }
                let speed = line.run(50 * MILLI);
                assert!(speed >= 0.99, "{bandwidth} / {part}: {speed}");
            }
        }
    }

    /// Requirement: a thread that has not gone on for a while finds all that has ended
    /// at once: the disk is not taken for a much slower one for that, nor for a much
    /// faster one, for longer than some rounds.
    #[test]
    fn a_thread_that_stops_for_a_while_soon_knows_again() {
        for (bandwidth, latency) in DISKS {
            let mut line = Line::new(bandwidth, latency);
            line.run(20 * MILLI);
            line.clock += 1000 * MILLI;
            for _ in 0..200 {
                line.run(MILLI / 10);
                assert!(line.gauge.window() as u64 <= 2 * line.right());
            }
            line.is_right();
        }
    }

    /// Requirement: a disk found with nothing left can do what it did, or more: it is
    /// told where nothing is known yet, and does not take from what is. And the window
    /// doubles, once for each time.
    #[test]
    fn an_idle_disk_is_as_fast_as_it_was_seen_to_be() {
        let mut gauge = Gauge::new(LONGEST, MOST);
        let mut clock = 7 * MILLI;
        // Nothing was read yet, for there was nothing to read.
        gauge.turn(clock, true);
        gauge.held(clock, true);
        let mut window = gauge.least();
        for (millis, known) in [(8, 125), (80, 125), (4, 250)] {
            assert_eq!(gauge.window(), window);
            gauge.ended(1_000_000);
            clock += millis * MILLI;
            gauge.turn(clock, true);
            gauge.held(clock, true);
            assert_eq!(gauge.bandwidth(), known * 1_000_000, "{millis} ms");
            window *= 2;
        }
    }

    /// Requirement: one round is enough to know that the disk gives much less, and it
    /// does not last longer than the window is for.
    #[test]
    fn a_window_too_large_does_not_last() {
        let mut line = Line::new(1_530_000_000, 320_000);
        line.run(30 * MILLI);
        line.gauge.held(line.clock, false);
        line.gauge.held(line.clock, true);
        line.gauge.ended(2_400_000);
        line.gauge.turn(line.clock + WAIT, false);
        assert_eq!(line.gauge.window(), 2_400_000 + LONGEST);
        assert_eq!(line.gauge.bandwidth(), 600_000_000);
    }

    /// Requirement: a disk with heads has enough reads to choose the nearest from: it
    /// gives three quarters of what it does with as many as it can take, 32.
    #[test]
    fn a_disk_with_heads_has_some_to_choose_from() {
        let mut line = Line::new(150_000_000, 0);
        (line.round, line.len) = (60_000_000_000 / 7200, 140 << 10);
        line.run(1000 * MILLI);
        let speed = line.run(1000 * MILLI);
        let read = u64::from(line.len) * 1_000_000_000 / line.bandwidth;
        let best = read as f64 / (read + line.round / 32) as f64;
        assert!(speed >= 0.75 * best, "{speed} of {best}");
    }

    /// Requirement: with little memory the least window is no more than there may be.
    #[test]
    fn the_least_window_fits_in_the_most() {
        for (most, least) in [(0, 2), (3, 3), (8, 8), (64, 8)] {
            let gauge = Gauge::new(LONGEST, most * LONGEST);
            assert_eq!(gauge.least(), least * LONGEST);
            assert_eq!(gauge.window(), gauge.least());
        }
    }

    /// Requirement: when a disk that took longer to answer than an urgent read may wait
    /// does not any more, the window is soon right.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn a_disk_that_answers_late_is_known_again() {
        for (bandwidth, latency) in DISKS {
            let mut line = Line::new(bandwidth, latency);
            line.latency = 3 * WAIT;
            line.run(100 * line.latency);
            line.latency = latency;
            line.run(100 * MILLI);
            line.is_right();
        }
    }

    /// Requirement: with some of the reads in a cache the disk is at full speed all
    /// the same.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn what_is_in_a_cache_does_not_close_the_window() {
        for (bandwidth, latency) in DISKS {
            for cached in [32, 8, 4, 2] {
                let mut line = Line::new(bandwidth, latency);
                line.cached = cached;
                line.run(100 * MILLI);
                let all = 1.0 - 1.0 / cached as f64;
                let speed = line.run(200 * MILLI) * all;
                assert!(speed >= 0.95, "{bandwidth}, {cached}: {speed}");
            }
        }
    }

    /// Requirement: with little to read what is measured is not the disk, and what is
    /// known of it stays: also if there is enough now and then, for less than a round.
    #[test]
    fn little_to_read_does_not_change_what_is_known() {
        for (enough, millis) in [(None, 1), (None, 10), (Some(2), 1), (Some(3), 1)] {
            let mut line = Line::new(1_530_000_000, 320_000);
            line.run(30 * MILLI);
            let known = (line.gauge.bandwidth(), line.gauge.window());
            for i in 0..if cfg!(miri) { 1000 } else { 10_000 } {
                line.gauge.turn(line.clock, false);
                let held = enough.is_some_and(|each| i % each == 0);
                line.gauge.held(line.clock, held);
                line.clock += millis * MILLI;
                line.gauge.ended(16 << 10);
            }
            let now = (line.gauge.bandwidth(), line.gauge.window());
            assert_eq!(now, known, "{enough:?}, {millis}");
        }
    }

    /// Requirement: the time in which there is nothing to read is not of the disk, and
    /// that in which the thread is late to start more is.
    #[test]
    fn only_the_time_for_want_of_reads_does_not_count() {
        for (more, times) in [(false, 1), (true, 2)] {
            let mut line = Line::new(1_530_000_000, 320_000);
            line.run(30 * MILLI);
            // So that a round has just begun.
            let window = line.gauge.window();
            line.gauge.held(line.clock, false);
            line.gauge.held(line.clock, more);
            line.gauge.ended(window as u32 / 2);
            line.clock += 100 * MILLI;
            line.gauge.held(line.clock, true);
            line.gauge.ended(window as u32);
            line.clock += 100 * MILLI;
            line.gauge.turn(line.clock, false);
            let read = (window as u64 / 2) * if more { 3 } else { 2 };
            let rate = read * 1000 / (100 * times);
            assert!(line.gauge.bandwidth().abs_diff(rate) <= rate / 100);
        }
    }
}
