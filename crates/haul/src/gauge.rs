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
