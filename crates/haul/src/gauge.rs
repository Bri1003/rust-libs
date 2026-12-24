//! How many bytes to keep on the disk: enough for it to go at full speed, few
//! enough for an urgent read not to wait long.
//!
//! That is a few times the bandwidth by the latency, both measured as it works.
//! The bandwidth is of the best of the last rounds, a round being the time to
//! read a window. The latency is of *light* reads: those that never had with them
//! on the disk more than it reads in that time, which is as long as they would
//! take by themselves. With more it would say how long the queue is, and the
//! window would feed on itself.
//!
//! When there has been no such read for a while one is made: for a moment less is
//! started, and the disk is never empty for it. The urgent go on as always, but
//! when no latency is known. If they are too many, or a read that was there does
//! not end, the moment is soon over all the same, and what was known stays.
//!
//! A latency that has grown shows as less bandwidth: the window is not enough any
//! more. One made smaller for that would give less bandwidth still, and so on. So
//! when the bandwidth has fallen since the latency was measured, that latency is
//! forgotten, and the window stays as it is until there is another.

#![forbid(unsafe_code)]

use crate::plan::Share;

/// How many times the bandwidth by the latency. A disk that reads a while
/// after it is asked is idle for some of the time with just one; with two it
/// gives some nine tenths of what it can, with four 94%, and beyond that only
/// the queue is longer.
const DEPTH: u64 = 4;

/// The part of the window there may be during a probe: half of what the disk
/// reads in the latency known so far, so that a shorter one shows.
const PROBE: u64 = 2 * DEPTH;

/// Rounds the bandwidth is the best of, but for one: a round is short by
/// chance when reads that were late end together.
const RATES: usize = 8;

/// Light reads the latency is the least of, but for one: a cache may have
/// answered it.
const LATENCIES: usize = 4;

/// Rounds without a light read before one is made. It costs about half of the
/// latency, and a round lasts four.
const PROBE_AFTER: u32 = 128;

/// The same, while there has been none.
const FIRST_PROBE_AFTER: u32 = 4;

/// Of four parts of the bandwidth there was with a latency, those that have to be
/// left for the latency to be still good. A window that is too small does not stay
/// above that: the next is smaller by as much as it gives less.
const FALLEN: u64 = 3;

/// How long a probe may take, in rounds: up to one for what is there to end, one
/// for the light read, and as many for those that take longer than most.
const PATIENCE: u64 = 4;

#[derive(Debug)]
pub(crate) struct Gauge {
    least: u64,
    most: u64,
    window: u64,
    /// Bytes per second.
    rates: [u64; RATES],
    /// The most the bandwidth has been since the last light read.
    best: u64,
    /// Nanoseconds.
    latencies: [u64; LATENCIES],
    /// Rounds and light reads so far, for where the next goes.
    rate_at: usize,
    latency_at: usize,
    round: Round,
    /// Rounds since a read was light, or a probe ended without one.
    since: u32,
    /// When the probe is over, if there is one.
    probe: Option<u64>,
    /// A read that is light so far, and when it started.
    light: Option<(u32, u64)>,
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
            best: 0,
            latencies: [u64::MAX; LATENCIES],
            rate_at: 0,
            latency_at: 0,
            round: Round {
                from: 0,
                bytes: 0,
                full: false,
            },
            since: 0,
            probe: None,
            light: None,
        }
    }

    /// Bytes to have on the disk now.
    pub(crate) fn share(&self) -> Share {
        let low = (self.window / PROBE) as usize;
        match (self.probe, self.latency()) {
            (None, _) => Share::of(self.target()),
            // With nothing known they too may be too few, or too many.
            (Some(_), None) => Share::of(low),
            (Some(_), Some(_)) => Share {
                all: low,
                urgent: self.target(),
            },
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

    /// Nanoseconds of a light read, if known.
    pub(crate) fn latency(&self) -> Option<u64> {
        let mut latencies = self.latencies;
        latencies.sort_unstable();
        let known = |latency: &u64| *latency < u64::MAX;
        latencies[..2].iter().copied().rfind(known)
    }

    /// Nanoseconds from `now` after which to look again, though nothing has
    /// happened; [`u64::MAX`] for never.
    pub(crate) fn patience(&self, now: u64) -> u64 {
        self.probe
            .map_or(u64::MAX, |until| until.saturating_sub(now).max(1))
    }

    /// A read has ended: before [`turn`](Self::turn).
    pub(crate) fn ended(&mut self, now: u64, id: u32, bytes: u32) {
        let light = self.light.take_if(|(light, _)| *light == id);
        if bytes == 0 {
            // An error, or the end of the file: the disk may have done nothing.
            return;
        }
        self.round.bytes += u64::from(bytes);
        if let Some((_, start)) = light {
            self.latencies[self.latency_at % LATENCIES] = (now - start).max(1);
            self.latency_at += 1;
            self.best = self.bandwidth();
            self.set();
            self.since = 0;
            if self.probe.is_some() {
                self.end_probe(now);
            }
        }
    }

    /// Before the reads that start now.
    pub(crate) fn turn(&mut self, now: u64) {
        match self.probe {
            Some(until) if now >= until => self.end_probe(now),
            None if self.round.bytes >= self.window && now > self.round.from => {
                self.end_round(now);
            }
            _ => {}
        }
    }

    /// A read of `len` bytes starts: with it there are `flying` on the disk.
    pub(crate) fn started(&mut self, now: u64, id: u32, len: u32, flying: usize) {
        let (len, flying) = (u64::from(len), flying as u64);
        if flying == len && !self.round.full {
            // The disk was idle for want of reads: whatever went before is not of
            // this round. Idle for the window, with the thread late to start the
            // next, is what a larger window is for: it is of the round.
            self.restart(now);
        }
        let mut most = self.window / DEPTH;
        if self.probe.is_some() && self.latency().is_none() {
            // One that is urgent and one that is not.
            most *= 2;
        }
        if flying > most.max(len) {
            self.light = None;
        } else if self.light.is_none() {
            self.light = Some((id, now));
        }
    }

    /// After the reads that start now: `held` if there would be more but for the
    /// window.
    pub(crate) fn held(&mut self, held: bool) {
        self.round.full &= held;
    }

    fn end_round(&mut self, now: u64) {
        let Round { from, bytes, full } = self.round;
        let rate = u128::from(bytes) * 1_000_000_000 / u128::from(now - from);
        let rate = u64::try_from(rate).unwrap_or(u64::MAX);
        // Without enough to read the disk may do better than this.
        if full || rate > self.bandwidth() {
            self.rates[self.rate_at % RATES] = rate;
            self.rate_at += 1;
            self.best = self.best.max(self.bandwidth());
            if self.bandwidth() < self.best / 4 * FALLEN {
                self.latencies = [u64::MAX; LATENCIES];
            }
            self.set();
        }
        self.since = self.since.saturating_add(1);
        let after = match self.latency() {
            Some(_) => PROBE_AFTER,
            None => FIRST_PROBE_AFTER,
        };
        if full && self.since >= after {
            let round = u128::from(self.window) * 1_000_000_000 / u128::from(rate.max(1));
            let round = u64::try_from(round).unwrap_or(u64::MAX);
            self.probe = Some(now.saturating_add(round.saturating_mul(PATIENCE)));
        }
        self.restart(now);
    }

    fn end_probe(&mut self, now: u64) {
        self.probe = None;
        self.since = 0;
        // The round it was in says nothing of the disk at full speed.
        self.restart(now);
    }

    fn restart(&mut self, now: u64) {
        self.round = Round {
            from: now,
            bytes: 0,
            full: true,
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
        /// Probes, and reads of others that are always there.
        probes: u32,
        others: usize,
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
                others: 0,
            }
        }

        /// Reads as much as there may be, for so long.
        fn run(&mut self, nanos: u64) {
            let end = self.clock + nanos;
            while self.clock < end {
                let probing = self.gauge.probe.is_some();
                self.gauge.turn(self.clock);
                self.probes += u32::from(!probing && self.gauge.probe.is_some());
                while self.flying.len() <= self.others
                    || (self.flying.len() + 1) * BYTES as usize <= self.gauge.share().all
                {
                    let start = self.busy.max(self.clock + self.latency);
                    self.busy = start + u64::from(BYTES) * 1_000_000_000 / self.bandwidth;
                    self.flying.push_back((self.next, self.busy));
                    let flying = self.flying.len() * BYTES as usize;
                    self.gauge.started(self.clock, self.next, BYTES, flying);
                    self.next += 1;
                }
                self.gauge.held(true);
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
            // It is known, and not asked more often than it was.
            let (reads, probes) = (line.next, line.probes);
            line.run(1_000 * MILLI);
            let read = u64::from(line.next - reads) * u64::from(BYTES);
            let rounds = read / line.gauge.target() as u64;
            assert!(u64::from(line.probes - probes) <= rounds / 100 + 1);
        }
    }

    /// Requirement: when the latency grows so much that the window is far from
    /// enough, the disk is soon at full speed again.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn a_latency_that_grows_does_not_close_the_window() {
        for (bandwidth, before, latency) in [
            (5_500_000_000, 90_000, MILLI),
            // The least window is more than half of enough.
            (520_000_000, 150_000, 3 * MILLI / 2),
            (1_000_000_000, MILLI, 30 * MILLI),
        ] {
            let mut line = Line::new(bandwidth, before);
            line.run(1000 * MILLI);
            line.latency = latency;
            line.run(50 * latency);
            let (reads, clock) = (line.next, line.clock);
            line.run(50 * latency);
            let read = u64::from(line.next - reads) * u64::from(BYTES);
            let most = bandwidth / 1000 * (line.clock - clock) / MILLI;
            assert!(read >= most / 10 * 9, "{latency}: {read} of {most}");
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

    /// Requirement: a round that was short by chance is not what the disk can do,
    /// nor is a light read a cache answered; two of them are.
    #[test]
    fn once_is_not_enough() {
        let long = if cfg!(miri) { 100 } else { 1000 } * MILLI;
        let mut line = Line::new(1_530_000_000, 320_000);
        line.run(long);
        let (known, right) = (line.gauge.bandwidth(), line.gauge.target());
        let round = |gauge: &mut Gauge, clock: u64| {
            gauge.restart(clock);
            let window = gauge.target() as u32;
            gauge.ended(clock + 1000, u32::MAX, window);
            gauge.turn(clock + 1000);
        };
        round(&mut line.gauge, line.clock);
        assert!(line.gauge.bandwidth().abs_diff(known) <= known / 100);
        round(&mut line.gauge, line.clock + 1000);
        assert!(line.gauge.bandwidth() > 100 * known);

        let mut line = Line::new(1_530_000_000, 320_000);
        line.run(long);
        for quick in 1..=2 {
            line.gauge.started(line.clock, 0, BYTES, BYTES as usize);
            line.gauge.ended(line.clock + 1000, 0, BYTES);
            let same = line.gauge.target() >= right * 9 / 10;
            assert_eq!(same, quick == 1, "{}", line.gauge.target());
        }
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
            for id in 1..if cfg!(miri) { 1000 } else { 10_000 } {
                line.gauge.turn(clock);
                line.gauge
                    .started(clock, id, 16 << 10, (before + 1) * (16 << 10));
                line.gauge.held(false);
                clock += line.latency;
                line.gauge.ended(clock, id - before as u32, 16 << 10);
                clock += MILLI;
            }
            assert_eq!(line.gauge.bandwidth(), known, "{before}");
        }
    }

    /// Requirement: the latency is of a read with little on the disk from its
    /// start to its end, and that gave some bytes.
    #[test]
    fn a_read_with_others_does_not_tell_the_latency() {
        let mut gauge = Gauge::new(MIB / 2, 64 * MIB);
        const LONG: u32 = 2 * BYTES;
        let flying = |reads: u32| (reads * LONG) as usize;
        // One that another joins, and the other.
        gauge.started(0, 0, LONG, flying(1));
        gauge.started(100, 1, LONG, flying(2));
        gauge.ended(500, 0, LONG);
        gauge.ended(600, 1, LONG);
        // One without bytes: an error, or past the end of the file.
        gauge.started(1000, 2, LONG, flying(1));
        gauge.ended(1001, 2, 0);
        assert_eq!(gauge.latency(), None);
        gauge.started(2000, 3, LONG, flying(1));
        gauge.ended(2300, 3, LONG);
        assert_eq!(gauge.latency(), Some(300));
        // Two short ones are as little as a long one.
        gauge.started(3000, 4, BYTES, BYTES as usize);
        gauge.started(3000, 5, BYTES, flying(1));
        gauge.ended(3400, 4, BYTES);
        assert_eq!(gauge.latency(), Some(400));
    }

    /// Requirement: reads that are always there, less than what the disk reads in
    /// its latency, do not keep it from being known, and followed.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_window_is_right_with_others_there() {
        let mut line = Line::new(1_530_000_000, 320_000);
        line.others = 2;
        line.run(100 * MILLI);
        line.is_right();
        for latency in [1_000_000, 320_000] {
            line.latency = latency;
            line.run(6_000 * MILLI);
            line.is_right();
        }
    }

    /// Requirement: a probe that gets nowhere is over by itself, when it said.
    #[test]
    fn a_probe_does_not_last() {
        let mut line = Line::new(1_530_000_000, 320_000);
        let mut probed = 0;
        while line.probes < 3 {
            line.run(1);
            if line.gauge.probe.is_none() {
                assert_eq!(line.gauge.patience(line.clock), u64::MAX);
                continue;
            }
            // Nothing ends from here on.
            let window = line.gauge.target();
            // Less, but not nothing.
            assert_eq!(line.gauge.share().all, window / 8);
            let known = line.gauge.latency();
            let patience = line.gauge.patience(line.clock);
            let round = window as u64 * 1_000_000_000 / line.bandwidth;
            assert!(patience <= 5 * round, "{patience}");
            line.gauge.turn(line.clock + patience - 1);
            assert!(line.gauge.share().all < window);
            line.gauge.turn(line.clock + patience);
            assert_eq!(line.gauge.share().all, window);
            assert_eq!(line.gauge.latency(), known);
            line.clock += patience;
            probed += 1;
        }
        assert!(probed >= 2);
    }
}
