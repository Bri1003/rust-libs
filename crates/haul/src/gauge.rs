//! How many bytes to keep on the disk: enough for it to go at full speed, few
//! enough for an urgent read not to wait long.
//!
//! That is a few times the bandwidth by the latency, both measured as it works.
//! The bandwidth is of the best of the last rounds, a round being the time to
//! read a window. The latency is of a read with the disk to itself: with others
//! it would say how long the queue is, and the window would feed on itself.
//! When there has been no such read for a while, the queue is let run dry to
//! have one.

#![forbid(unsafe_code)]

/// How many times the bandwidth by the latency. A disk that reads a while
/// after it is asked is idle for some of the time with just one; with two it
/// gives some nine tenths of what it can, with four 94%, and beyond that only
/// the queue is longer.
const DEPTH: u64 = 4;

/// Rounds the bandwidth is the best of, but for one: a round is short by
/// chance when reads that were late end together.
const RATES: usize = 8;

/// Reads the latency is the least of: one that was unlucky does not count.
const LATENCIES: usize = 4;

/// Rounds without a read by itself before one is made. It costs about two
/// times the latency, and a round lasts four.
const PROBE_AFTER: u32 = 128;

/// The same, while there has been none.
const FIRST_PROBE_AFTER: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Probe {
    No,
    /// The queue runs dry.
    Draining,
    /// A read has started with nothing before it.
    Alone,
}

#[derive(Debug)]
pub(crate) struct Gauge {
    least: u64,
    most: u64,
    window: u64,
    /// Bytes per second.
    rates: [u64; RATES],
    /// Nanoseconds.
    latencies: [u64; LATENCIES],
    /// Rounds and reads so far, for where the next goes.
    rate_at: usize,
    latency_at: usize,
    round: Round,
    /// Rounds since a read was by itself.
    since: u32,
    probe: Probe,
    /// The read that has the disk to itself so far, and when it started.
    alone: Option<(u32, u64)>,
}

#[derive(Debug, Clone, Copy)]
struct Round {
    from: u64,
    bytes: u64,
    /// The window was what kept more from being read, all along.
    full: bool,
}

impl Gauge {
    /// The window stays between `least` and `most` bytes.
    pub(crate) fn new(least: usize, most: usize) -> Self {
        let (least, most) = (least as u64, most.max(least) as u64);
        Self {
            least,
            most,
            window: (2 * least).min(most),
            rates: [0; RATES],
            latencies: [u64::MAX; LATENCIES],
            rate_at: 0,
            latency_at: 0,
            round: Round {
                from: 0,
                bytes: 0,
                full: false,
            },
            since: 0,
            probe: Probe::No,
            alone: None,
        }
    }

    /// Bytes to have on the disk now.
    pub(crate) fn window(&self) -> usize {
        match self.probe {
            Probe::No => self.window as usize,
            // One at a time.
            _ => 0,
        }
    }

    /// Bytes to have on the disk but for the probes.
    pub(crate) fn target(&self) -> usize {
        self.window as usize
    }

    /// Bytes per second; 0 if not known yet.
    pub(crate) fn bandwidth(&self) -> u64 {
        let mut rates = self.rates;
        rates.sort_unstable_by(|a, b| b.cmp(a));
        if rates[1] > 0 { rates[1] } else { rates[0] }
    }

    /// Nanoseconds of a read by itself, if known.
    pub(crate) fn latency(&self) -> Option<u64> {
        self.latencies
            .iter()
            .copied()
            .min()
            .filter(|l| *l < u64::MAX)
    }

    /// Once those that had ended by `now` are told: `count` reads start, the
    /// first with number `id`, when there are `before`; `held` if there would
    /// be more but for the window.
    pub(crate) fn started(&mut self, now: u64, id: u32, count: usize, before: usize, held: bool) {
        if self.round.bytes >= self.window && now > self.round.from {
            self.end_round(now);
        }
        self.round.full &= held;
        if count == 0 {
            return;
        }
        self.alone = (count == 1 && before == 0).then_some((id, now));
        if before == 0 {
            // The disk was idle: whatever went before is not of this round.
            self.restart(now, held);
            if self.probe == Probe::Draining {
                self.probe = Probe::Alone;
            }
        }
    }

    /// A read has ended.
    pub(crate) fn ended(&mut self, now: u64, id: u32, bytes: u32) {
        if let Some((_, start)) = self.alone.take_if(|(alone, _)| *alone == id) {
            self.latencies[self.latency_at % LATENCIES] = (now - start).max(1);
            self.latency_at += 1;
            self.since = 0;
            self.set();
        }
        if self.probe == Probe::Alone {
            // Something urgent may have come in: then it is tried again soon.
            self.since = self.since.min(PROBE_AFTER - FIRST_PROBE_AFTER);
            self.probe = Probe::No;
            // The round it was in says nothing of the disk at full speed.
            self.restart(now, true);
            return;
        }
        self.round.bytes += u64::from(bytes);
    }

    fn end_round(&mut self, now: u64) {
        let Round { from, bytes, full } = self.round;
        let rate = u128::from(bytes) * 1_000_000_000 / u128::from(now - from);
        let rate = u64::try_from(rate).unwrap_or(u64::MAX);
        // Without enough to read the disk may do better than this.
        if full || rate > self.bandwidth() {
            self.rates[self.rate_at % RATES] = rate;
            self.rate_at += 1;
            self.set();
        }
        self.since = self.since.saturating_add(1);
        let after = match self.latency() {
            Some(_) => PROBE_AFTER,
            None => FIRST_PROBE_AFTER,
        };
        if full && self.since >= after && self.probe == Probe::No {
            self.probe = Probe::Draining;
        }
        self.restart(now, true);
    }

    fn restart(&mut self, now: u64, full: bool) {
        self.round = Round {
            from: now,
            bytes: 0,
            full,
        };
    }

    fn set(&mut self) {
        if let Some(latency) = self.latency()
            && self.bandwidth() > 0
        {
            let product = u128::from(self.bandwidth()) * u128::from(latency) / 1_000_000_000;
            let window = u128::from(DEPTH) * product;
            self.window = u64::try_from(window)
                .unwrap_or(u64::MAX)
                .clamp(self.least, self.most);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    /// Reads one after the other with `window` on a disk with this bandwidth,
    /// in bytes per second, and this latency, in nanoseconds.
    struct Line {
        gauge: Gauge,
        clock: u64,
        /// When the last byte asked for is there.
        busy: u64,
        flying: std::collections::VecDeque<(u32, u64)>,
        next: u32,
        bandwidth: u64,
        latency: u64,
        probes: u32,
    }

    const BYTES: u32 = 128 << 10;

    impl Line {
        fn new(bandwidth: u64, latency: u64) -> Self {
            Self {
                gauge: Gauge::new(MIB / 2, 64 * MIB),
                clock: 0,
                busy: 0,
                flying: std::collections::VecDeque::new(),
                next: 0,
                bandwidth,
                latency,
                probes: 0,
            }
        }

        /// Reads as much as there may be, for so long.
        fn run(&mut self, nanos: u64) {
            let end = self.clock + nanos;
            while self.clock < end {
                let before = self.flying.len();
                let first = self.next;
                while self.flying.is_empty()
                    || (self.flying.len() + 1) * BYTES as usize <= self.gauge.window()
                {
                    let start = self.busy.max(self.clock + self.latency);
                    self.busy = start + u64::from(BYTES) * 1_000_000_000 / self.bandwidth;
                    self.flying.push_back((self.next, self.busy));
                    self.next += 1;
                }
                let count = (self.next - first) as usize;
                self.probes += u32::from(before == 0 && count == 1);
                self.gauge.started(self.clock, first, count, before, true);
                let (id, end) = self.flying.pop_front().unwrap();
                self.clock = self.clock.max(end);
                self.gauge.ended(self.clock, id, BYTES);
            }
        }

        /// Four times the bandwidth by the latency of one read.
        fn right(&self) -> u64 {
            let one = self.latency + u64::from(BYTES) * 1_000_000_000 / self.bandwidth;
            4 * (self.bandwidth / 1000 * one / 1_000_000)
        }

        #[track_caller]
        fn is_right(&self) {
            let (window, right) = (self.gauge.target() as u64, self.right());
            assert!(window.abs_diff(right) <= right / 8, "{window} for {right}");
        }
    }

    const MILLI: u64 = 1_000_000;

    /// Requirement: from nothing, the window is soon four times the bandwidth by
    /// the latency, whatever the disk.
    #[test]
    fn the_window_is_found() {
        for (bandwidth, latency) in [
            // A disk of today, one of tomorrow, one on SATA.
            (1_530_000_000, 320_000),
            (12_000_000_000, 90_000),
            (520_000_000, 200_000),
        ] {
            let mut line = Line::new(bandwidth, latency);
            line.run(30 * MILLI);
            line.is_right();
            assert!(line.gauge.bandwidth().abs_diff(bandwidth) <= bandwidth / 20);
        }
    }

    /// Requirement: when the disk changes, by its own or for the work of others,
    /// the window follows, up and down.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_window_follows_the_disk() {
        let mut line = Line::new(1_530_000_000, 320_000);
        line.run(500 * MILLI);
        for (bandwidth, latency) in [
            (500_000_000, 320_000),
            (3_000_000_000, 320_000),
            (3_000_000_000, 1_000_000),
            (1_000_000_000, 100_000),
        ] {
            (line.bandwidth, line.latency) = (bandwidth, latency);
            line.run(6_000 * MILLI);
            line.is_right();
        }
    }

    /// Requirement: the window does not feed on the queue it makes: after a long
    /// time at full speed it is the same, and what it costs to know is little.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_window_does_not_grow_by_itself() {
        let mut line = Line::new(1_530_000_000, 320_000);
        line.run(100 * MILLI);
        let (reads, probes) = (line.next, line.probes);
        line.run(5_000 * MILLI);
        line.is_right();
        let read = u64::from(line.next - reads) * u64::from(BYTES);
        assert!(read >= line.bandwidth * 5 / 100 * 98, "{read}");
        assert!(line.probes > probes);
    }

    /// Requirement: between its bounds, always.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_window_has_bounds() {
        let mut slow = Line::new(20_000_000, 100_000);
        slow.gauge = Gauge::new(MIB, 64 * MIB);
        slow.run(3_000 * MILLI);
        assert_eq!(slow.gauge.target(), MIB);
        let mut far = Line::new(12_000_000_000, 20 * MILLI);
        far.run(3_000 * MILLI);
        assert_eq!(far.gauge.target(), 64 * MIB);
    }

    /// Requirement: with little to read what is measured is not the disk, and
    /// what is known of it stays: with a read at a time, and with always one on
    /// the disk when the next starts.
    #[test]
    fn little_to_read_does_not_lower_the_bandwidth() {
        for before in [0, 1] {
            let mut line = Line::new(1_530_000_000, 320_000);
            line.run(100 * MILLI);
            let known = line.gauge.bandwidth();
            let mut clock = line.busy;
            for id in 1..10_000 {
                line.gauge.started(clock, id, 1, before, false);
                clock += line.latency;
                line.gauge.ended(clock, id - before as u32, 16 << 10);
                clock += MILLI;
            }
            assert_eq!(line.gauge.bandwidth(), known, "{before}");
        }
    }

    /// Requirement: the latency is of a read that has the disk to itself from
    /// its start to its end.
    #[test]
    fn a_read_with_others_does_not_tell_the_latency() {
        let mut gauge = Gauge::new(MIB / 2, 64 * MIB);
        // Two at once, and one with another there before.
        gauge.started(0, 0, 2, 0, true);
        gauge.ended(500, 0, BYTES);
        gauge.started(500, 2, 1, 1, true);
        gauge.ended(900, 2, BYTES);
        gauge.ended(1000, 1, BYTES);
        // One that another joins.
        gauge.started(1000, 3, 1, 0, true);
        gauge.started(1100, 4, 1, 1, true);
        gauge.ended(1500, 3, BYTES);
        gauge.ended(1600, 4, BYTES);
        assert_eq!(gauge.latency(), None);
        gauge.started(2000, 5, 1, 0, true);
        gauge.ended(2300, 5, BYTES);
        assert_eq!(gauge.latency(), Some(300));
    }
}
