//! How many bytes to keep on the disk: enough for it to go at full speed, few
//! enough for an urgent read not to wait long.
//!
//! That is a few times what the disk reads in the time of a *light* read: one with
//! next to nothing before it on the disk. With more it would say how long the queue
//! is, and the window would feed on itself. So now and then one is made: for a
//! moment no other is started until what is there has ended. The urgent go on
//! meanwhile. But at the start, and after a time when they were too many for a read
//! to be light, they wait too, until what is found is near what the window is.
//!
//! The bandwidth is that of the window just before, and what the two make is kept in
//! bytes until the next time. A disk that others use gives now more and now less:
//! the time of a light read, most of which is that of its bytes, is right only with
//! the bandwidth of its moment, and with that of another the window would be many
//! times too large. The bytes are nearly the same at any bandwidth.
//!
//! One that measures while the disk changes takes the two from different moments all
//! the same, and one that comes from a cache tells nothing of the disk: so the window
//! is the middle one of the last three found. When what is found is far from it, or
//! the disk gives less than it did, it is measured again soon.

#![forbid(unsafe_code)]

use crate::plan::Share;

/// How many times what the disk reads in the time of a light read. A disk that
/// reads a while after it is asked is idle for some of the time with just one; with
/// two it gives some nine tenths of what it can, with four 94%, and beyond that only
/// the queue is longer.
const DEPTH: u64 = 4;

/// Rounds from a light read to the next, a round being the time to read a window.
/// The disk is idle for twice the latency, and a round lasts four or more.
const EVERY: u32 = 64;

/// The same, when what was found is far from what the window was: more than a quarter
/// more, or less than three quarters.
const SOON: u32 = 2;

/// How long a light read may take to come and to end, in rounds: up to one for what
/// is there to end, one for the read, and as many if they take longer than most.
const PATIENCE: u64 = 4;

#[derive(Debug)]
pub(crate) struct Gauge {
    least: u64,
    most: u64,
    window: u64,
    /// What was found with the last two light reads.
    last: [u64; 2],
    /// Bytes per second in the last round, and in the one before the last light read.
    bandwidth: u64,
    known: u64,
    /// Nanoseconds of the last light read; 0 before the first.
    latency: u64,
    round: Round,
    /// Rounds until the next light read is made.
    wait: u32,
    probe: Option<Probe>,
    /// The urgent wait too: so at the start and from one that ended without a light
    /// read, until one finds about what the window is.
    vain: bool,
}

#[derive(Debug, Clone, Copy)]
struct Round {
    from: u64,
    bytes: u64,
    /// The window was what kept more from being read, all along.
    full: bool,
    /// It began with nothing on the disk, which says less than it can do.
    first: bool,
}

/// A light read is being made.
#[derive(Debug, Clone, Copy)]
struct Probe {
    /// When it is over all the same.
    until: u64,
    /// A read that is light so far, and when it started.
    light: Option<(u32, u64)>,
}

impl Gauge {
    /// The window stays between `least` and `most` bytes. No read is longer than
    /// half of `least`.
    pub(crate) fn new(least: usize, most: usize) -> Self {
        let (least, most) = (least as u64, most.max(least) as u64);
        Self {
            least,
            most,
            window: (2 * least).min(most),
            last: [least, most],
            bandwidth: 0,
            known: 0,
            latency: 0,
            round: Round {
                from: 0,
                bytes: 0,
                full: false,
                first: false,
            },
            wait: 0,
            probe: None,
            vain: true,
        }
    }

    /// Bytes to have on the disk now.
    pub(crate) fn share(&self) -> Share {
        let window = self.target();
        // One read always goes.
        let held = |hold: bool| if hold { 0 } else { window };
        Share {
            all: held(self.probe.is_some()),
            urgent: held(self.probe.is_some() && self.vain),
            window,
        }
    }

    /// Bytes to have on the disk but while a light read is made.
    pub(crate) fn target(&self) -> usize {
        self.window as usize
    }

    /// Bytes per second; 0 if not known yet.
    pub(crate) fn bandwidth(&self) -> u64 {
        self.bandwidth
    }

    /// Nanoseconds of a light read; 0 if not known yet.
    pub(crate) fn latency(&self) -> u64 {
        self.latency
    }

    /// Nanoseconds from `now` after which to look again, though nothing has
    /// happened; [`u64::MAX`] for never.
    pub(crate) fn patience(&self, now: u64) -> u64 {
        self.probe
            .map_or(u64::MAX, |probe| probe.until.saturating_sub(now).max(1))
    }

    /// A read has ended: before [`turn`](Self::turn).
    pub(crate) fn ended(&mut self, now: u64, id: u32, bytes: u32) {
        let light = self.probe.as_mut().and_then(|probe| {
            let light = probe.light.take_if(|(light, _)| *light == id);
            light.map(|(_, start)| start)
        });
        if bytes == 0 {
            // An error, or the end of the file: the disk may have done nothing.
            return;
        }
        self.round.bytes += u64::from(bytes);
        if let Some(start) = light {
            self.latency = (now - start).max(1);
            let far = self.set();
            // The next is soon, and is to be light too.
            self.vain &= far;
            self.end_probe(now, if far { SOON } else { EVERY });
        }
    }

    /// Before the reads that start now.
    pub(crate) fn turn(&mut self, now: u64) {
        if let Some(probe) = self.probe {
            if now >= probe.until {
                self.vain = true;
                self.end_probe(now, EVERY);
            }
        } else if self.round.bytes >= self.window && now > self.round.from {
            self.end_round(now);
        }
    }

    /// A read of `len` bytes starts: with it there are `flying` on the disk.
    pub(crate) fn started(&mut self, now: u64, id: u32, len: u32, flying: usize) {
        if flying == len as usize && !self.round.full {
            // The disk was idle for want of reads: whatever went before is not of
            // this round. Idle for the window, with the thread late to start the
            // next, is what a larger window is for: it is of the round.
            self.restart(now, false);
        }
        if let Some(probe) = &mut self.probe {
            // One that is urgent and one that is not may always be there. It does not
            // depend on the window, or that would feed on itself.
            if flying as u64 > self.least {
                probe.light = None;
            } else if probe.light.is_none() {
                probe.light = Some((id, now));
            }
        }
    }

    /// After the reads that start now: `held` if there would be more but for the
    /// window.
    pub(crate) fn held(&mut self, held: bool) {
        self.round.full &= held;
    }

    fn end_round(&mut self, now: u64) {
        let Round {
            from,
            bytes,
            full,
            first,
        } = self.round;
        // Without enough to read the disk may do better than this.
        if full && !first {
            let took = now - from;
            let rate = u128::from(bytes) * 1_000_000_000 / u128::from(took);
            self.bandwidth = u64::try_from(rate).unwrap_or(u64::MAX);
            self.wait = self.wait.saturating_sub(1);
            if self.wait == 0 || self.bandwidth < self.known / 4 * 3 {
                self.probe = Some(Probe {
                    until: now.saturating_add(took.saturating_mul(PATIENCE)),
                    light: None,
                });
            }
        }
        self.restart(now, false);
    }

    fn end_probe(&mut self, now: u64, wait: u32) {
        self.probe = None;
        self.wait = wait;
        self.restart(now, true);
    }

    fn restart(&mut self, now: u64, first: bool) {
        self.round = Round {
            from: now,
            bytes: 0,
            full: true,
            first,
        };
    }

    /// The window after a light read, and whether that is far from what it was.
    fn set(&mut self) -> bool {
        self.known = self.bandwidth;
        let product = u128::from(self.bandwidth) * u128::from(self.latency) / 1_000_000_000;
        let right = u64::try_from(u128::from(DEPTH) * product)
            .unwrap_or(u64::MAX)
            .clamp(self.least, self.most);
        let mut three = [right, self.last[0], self.last[1]];
        three.sort_unstable();
        self.last = [right, self.last[0]];
        let was = std::mem::replace(&mut self.window, three[1]);
        right > was / 4 * 5 || right < was / 4 * 3
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    const MIB: usize = 1 << 20;

    /// Reads one after the other with `window` on a disk with this bandwidth,
    /// in bytes per second, and this latency, in nanoseconds.
    struct Line {
        gauge: Gauge,
        clock: u64,
        /// When the last byte asked for is there.
        busy: u64,
        flying: Vec<(u32, u64)>,
        next: u32,
        bandwidth: u64,
        latency: u64,
        /// Light reads asked for, and reads of others that are always there.
        probes: u32,
        others: usize,
        /// One read in so many is in a cache, and takes nothing of the disk; 0 for none.
        cached: u64,
        rng: Rng,
        /// The largest window there was.
        widest: u64,
    }

    const BYTES: u32 = 128 << 10;

    const MILLI: u64 = 1_000_000;

    /// A disk of today, one of tomorrow, one on SATA: bytes per second, and
    /// nanoseconds.
    const DISKS: [(u64, u64); 3] = [
        (1_530_000_000, 320_000),
        (12_000_000_000, 90_000),
        (520_000_000, 200_000),
    ];

    impl Line {
        fn new(bandwidth: u64, latency: u64) -> Self {
            Self {
                gauge: Gauge::new(MIB / 2, 64 * MIB),
                clock: 0,
                busy: 0,
                flying: Vec::new(),
                next: 0,
                bandwidth,
                latency,
                probes: 0,
                others: 0,
                cached: 0,
                rng: Rng::new(1),
                widest: 0,
            }
        }

        /// Reads as much as there may be, for so long: the part of what the disk can
        /// do that was read.
        fn run(&mut self, nanos: u64) -> f64 {
            let (start, reads) = (self.clock, self.next);
            while self.clock < start + nanos {
                let probing = self.gauge.probe.is_some();
                self.gauge.turn(self.clock);
                self.probes += u32::from(!probing && self.gauge.probe.is_some());
                while self.flying.len() <= self.others
                    || (self.flying.len() + 1) * BYTES as usize <= self.gauge.share().all
                {
                    let mut end = self.clock + 20_000;
                    if self.cached == 0 || !self.rng.one_in(self.cached) {
                        let start = self.busy.max(self.clock + self.latency);
                        self.busy = start + u64::from(BYTES) * 1_000_000_000 / self.bandwidth;
                        end = self.busy;
                    }
                    self.flying.push((self.next, end));
                    let flying = self.flying.len() * BYTES as usize;
                    self.gauge.started(self.clock, self.next, BYTES, flying);
                    self.next += 1;
                }
                self.gauge.held(true);
                let first = (0..self.flying.len()).min_by_key(|i| self.flying[*i].1);
                let (id, end) = self.flying.remove(first.unwrap());
                self.clock = self.clock.max(end);
                self.gauge.ended(self.clock, id, BYTES);
                self.widest = self.widest.max(self.gauge.window);
            }
            let read = u64::from(self.next - reads) * u64::from(BYTES);
            read as f64 / self.bandwidth as f64 / (self.clock - start) as f64 * 1e9
        }

        /// Four times what is read in the time of one read.
        fn right(&self) -> u64 {
            let one = self.latency + u64::from(BYTES) * 1_000_000_000 / self.bandwidth;
            4 * (self.bandwidth / 1000 * one / 1_000_000)
        }

        #[track_caller]
        fn is_right(&self) {
            let (window, right) = (self.gauge.target() as u64, self.right());
            assert!(window.abs_diff(right) <= right / 8, "{window} for {right}");
        }

        /// A light read that takes so long.
        fn light(&mut self, nanos: u64) {
            let round = Round {
                from: self.clock,
                bytes: self.gauge.window,
                full: true,
                first: false,
            };
            (self.gauge.wait, self.gauge.round) = (1, round);
            let took = self.gauge.window * 1000 / (self.bandwidth / 1_000_000);
            self.gauge.turn(self.clock + took);
            assert!(self.gauge.probe.is_some());
            self.gauge.started(self.clock, 0, BYTES, BYTES as usize);
            self.gauge.ended(self.clock + nanos, 0, BYTES);
            assert!(self.gauge.probe.is_none());
        }
    }

    /// Requirement: from nothing, the window is soon four times what the disk reads
    /// in the time of a read, whatever the disk.
    #[test]
    fn the_window_is_found() {
        for (bandwidth, latency) in DISKS {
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
            line.run(1_000 * MILLI);
            line.is_right();
            // It is known, and not asked more often than it was.
            let (reads, probes) = (line.next, line.probes);
            line.run(1_000 * MILLI);
            let read = u64::from(line.next - reads) * u64::from(BYTES);
            let rounds = read / line.gauge.target() as u64;
            assert!(u64::from(line.probes - probes) <= rounds / 64 + 1);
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
            let speed = line.run(50 * latency);
            assert!(speed >= 0.9, "{latency}: {speed}");
        }
    }

    /// Requirement: a disk that others use for a while, once or time and again, does
    /// not make the window larger than two and a half times what is right with it at
    /// its best or at its worst, for the urgent would wait for it; and it is soon at
    /// full speed when they are gone. It is twice where the disk changes within the time
    /// of a light read, for then its time and the bandwidth are never of one moment.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn a_disk_others_use_does_not_open_the_window() {
        for (bandwidth, latency) in DISKS {
            for part in [2, 7, 20] {
                for (every, times) in [(50, 1), (300, 1), (3, 200), (20, 50), (100, 10)] {
                    let mut line = Line::new(bandwidth, latency);
                    line.run(100 * MILLI);
                    let mut most = line.right();
                    for _ in 0..times {
                        line.bandwidth = bandwidth / part;
                        most = most.max(line.right());
                        line.run(every * MILLI);
                        line.bandwidth = bandwidth;
                        line.run(every * MILLI);
                    }
                    let case = format!("{bandwidth} / {part}, {every} ms {times} times");
                    assert!(
                        line.widest <= most * 5 / 2,
                        "{case}: {} of {most}",
                        line.widest
                    );
                    line.run(50 * MILLI);
                    let speed = line.run(50 * MILLI);
                    assert!(speed >= 0.9, "{case}: {speed}");
                }
            }
        }
    }

    /// Requirement: a read in a cache says nothing of the disk: with one in four there
    /// all but a twentieth of what the disk can do is read, and with half of them four
    /// fifths.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn what_is_in_a_cache_does_not_close_the_window() {
        for (cached, enough) in [(4, 0.95), (2, 0.8)] {
            for (bandwidth, latency) in DISKS {
                for seed in 0..40 {
                    let mut line = Line::new(bandwidth, latency);
                    (line.cached, line.rng) = (cached, Rng::new(seed));
                    line.run(200 * MILLI);
                    let all = line.run(1_000 * MILLI);
                    let speed = all * (cached - 1) as f64 / cached as f64;
                    let case = format!("{bandwidth}, one in {cached}, seed {seed}");
                    assert!(speed >= enough, "{case}: {speed}");
                }
            }
        }
    }

    /// Requirement: the window does not feed on the queue it makes: after a long
    /// time at full speed it is the same, and what it costs to know is little.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_window_does_not_grow_by_itself() {
        let mut line = Line::new(1_530_000_000, 320_000);
        line.run(100 * MILLI);
        let probes = line.probes;
        let speed = line.run(5_000 * MILLI);
        line.is_right();
        assert!(speed >= 0.985, "{speed}");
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

    /// Requirement: a light read that took long by chance does not make the window
    /// larger, and one a cache answered not smaller; two in a row do, and what a cache
    /// did is soon over.
    #[test]
    fn once_is_not_enough() {
        let mut line = Line::new(1_530_000_000, 320_000);
        line.run(30 * MILLI);
        let right = line.gauge.target();
        line.light(4 * MILLI);
        assert_eq!(line.gauge.target(), right);
        line.light(4 * MILLI);
        assert!(line.gauge.target() > 5 * right);

        // The first of all is believed at once.
        let mut line = Line::new(1_530_000_000, 320_000);
        line.light(320_000 + u64::from(BYTES) * 1000 / 1530);
        line.is_right();

        // From a cache.
        line.run(30 * MILLI);
        let right = line.gauge.target();
        line.light(1000);
        assert_eq!(line.gauge.target(), right);
        line.light(1000);
        assert_eq!(line.gauge.target(), MIB / 2);
        line.run(20 * MILLI);
        assert!(line.gauge.target() >= right / 4 * 3);
    }

    /// Requirement: with little to read what is measured is not the disk, and
    /// what is known of it stays: with a read at a time, and with always one on
    /// the disk when the next starts.
    #[test]
    fn little_to_read_does_not_change_what_is_known() {
        for before in [0, 1] {
            let mut line = Line::new(1_530_000_000, 320_000);
            line.run(100 * MILLI);
            let known = (line.gauge.bandwidth(), line.gauge.target());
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
            let now = (line.gauge.bandwidth(), line.gauge.target());
            assert_eq!(now, known, "{before}");
        }
    }

    /// Requirement: the latency is of a read with little on the disk from its
    /// start to its end, and that gave some bytes, when one is asked for.
    #[test]
    fn a_read_with_others_does_not_tell_the_latency() {
        let mut gauge = Gauge::new(MIB / 2, 64 * MIB);
        const LONG: u32 = 2 * BYTES;
        let flying = |reads: u32| (reads * LONG) as usize;
        gauge.started(0, 0, LONG, flying(1));
        gauge.ended(100, 0, LONG);
        assert_eq!(gauge.latency(), 0, "none is asked for");
        gauge.restart(0, false);
        gauge.ended(1000, 0, MIB as u32);
        gauge.turn(1000);
        assert_eq!(gauge.share().all, 0);
        // One before which there is more, one that another joins, and the other.
        gauge.started(1000, 0, LONG, flying(3));
        gauge.started(1000, 1, LONG, flying(2));
        gauge.started(1100, 2, LONG, flying(3));
        gauge.ended(1200, 0, LONG);
        gauge.ended(1500, 1, LONG);
        gauge.ended(1600, 2, LONG);
        // One without bytes: an error, or past the end of the file.
        gauge.started(2000, 3, LONG, flying(1));
        gauge.ended(2001, 3, 0);
        assert_eq!(gauge.latency(), 0);
        // The first of two that are little together.
        gauge.started(3000, 4, LONG, flying(1));
        gauge.started(3100, 5, LONG, flying(2));
        gauge.ended(3200, 5, LONG);
        assert_eq!(gauge.latency(), 0);
        gauge.ended(3300, 4, LONG);
        assert_eq!(gauge.latency(), 300);
        assert_ne!(gauge.share().all, 0);
    }

    /// Requirement: reads that are always there, a few, do not keep the window from
    /// being known, and followed.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_window_is_right_with_others_there() {
        for others in 1..=3 {
            let mut line = Line::new(1_530_000_000, 320_000);
            line.others = others;
            for latency in [320_000, 1_000_000, 320_000] {
                line.latency = latency;
                line.run(1_000 * MILLI);
                // They are before it on the disk.
                let (window, right) = (line.gauge.target() as u64, line.right());
                let more = 4 * others as u64 * u64::from(BYTES);
                assert!(window >= right / 8 * 7 && window <= (right + more) / 8 * 9);
            }
        }
    }

    /// Requirement: a light read that does not come is waited for as long as was said
    /// and no more, and the window stays; the next time the urgent wait too, until
    /// there has been one.
    #[test]
    fn a_probe_does_not_last() {
        let mut line = Line::new(1_530_000_000, 320_000);
        line.run(30 * MILLI);
        for urgent in [false, true] {
            while line.gauge.probe.is_none() {
                assert_eq!(line.gauge.patience(line.clock), u64::MAX);
                line.run(1);
            }
            // Nothing ends from here on.
            let window = line.gauge.target();
            let share = line.gauge.share();
            assert_eq!((share.all, share.window), (0, window));
            assert_eq!(share.urgent, if urgent { 0 } else { window });
            let patience = line.gauge.patience(line.clock);
            let round = window as u64 * 1_000_000_000 / line.bandwidth;
            assert!(patience <= 5 * round, "{patience}");
            line.gauge.turn(line.clock + patience - 1);
            assert_eq!(line.gauge.share().all, 0);
            line.gauge.turn(line.clock + patience);
            assert_eq!(line.gauge.share().all, window);
            line.clock += patience;
        }
        while line.gauge.probe.is_none() {
            line.run(1);
        }
        assert_eq!(line.gauge.share().urgent, 0);
        line.run(20 * MILLI);
        line.is_right();
        while line.gauge.probe.is_none() {
            line.run(1);
        }
        assert_ne!(line.gauge.share().urgent, 0);
    }
}
