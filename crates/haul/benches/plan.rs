//! What it costs to decide which read is next, with many waiting: `cargo bench
//! -p haul --bench plan`. Nothing is read.

// The tests of the modules come along, and do not run here.
#![allow(dead_code, unused_imports)]

#[path = "../src/error.rs"]
mod error;
#[path = "../src/heap.rs"]
mod heap;
#[path = "../src/index.rs"]
mod index;
#[path = "../src/plan.rs"]
mod plan;
#[path = "../src/rng.rs"]
mod rng;

use std::hint::black_box;
use std::time::Instant;

use plan::{Ask, Limits, Plan, Rank, Room, Share, Ticket};
use rng::Rng;

const LIMITS: Limits = Limits {
    gap: 2,
    most: 64,
    depth: 256,
};

/// An arena that is never full.
struct Endless;

impl Room for Endless {
    fn take(&mut self, _: u32, _: bool, _: bool) -> Option<u32> {
        Some(0)
    }
}

const ROUNDS: usize = 9;
const REQUESTS: u64 = 400_000;

/// A request of 16 KiB somewhere in four files.
fn ask(random: &mut Rng, places: u64) -> Ask {
    let (place, order) = (random.next(), random.next());
    Ask {
        file: (place >> 62) as u32,
        at: place % places * (16 << 10),
        len: 16 << 10,
        rank: Rank {
            urgent: order % 64 == 0,
            order: order >> 32,
        },
        tag: place,
    }
}

fn filled(waiting: usize, places: u64, random: &mut Rng) -> (Plan, Vec<Ticket>) {
    let mut plan = Plan::new(waiting + 64, 1 << 20, LIMITS);
    for file in 0..4 {
        plan.open(file);
    }
    let tickets = (0..waiting).map(|_| plan.add(&ask(random, places), |_| ()));
    let tickets = tickets.collect();
    (plan, tickets)
}

/// Nanoseconds for each of `count`, the median of some rounds.
fn time(name: &str, waiting: usize, mut round: impl FnMut() -> u64) {
    let mut times: Vec<f64> = (0..ROUNDS)
        .map(|_| {
            let start = Instant::now();
            let count = round();
            start.elapsed().as_nanos() as f64 / count as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    println!("| {name} | {waiting} | {:.0} |", times[ROUNDS / 2]);
}

fn main() {
    println!("| Case | Waiting | ns/request |\n| --- | --- | --- |");
    for waiting in [100, 1_000, 10_000, 100_000] {
        // Far from each other, and many side by side.
        for (name, places) in [("apart", 1 << 34), ("side by side", waiting as u64)] {
            let mut random = Rng::new(1);
            let (mut plan, _) = filled(waiting, places, &mut random);
            // Asked for, sent and ended, the queue as long as before.
            time(name, waiting, || {
                let mut done = 0;
                while done < REQUESTS {
                    let piece = plan.next(Share::of(usize::MAX / 2), Endless).unwrap();
                    let mut ended = 0;
                    plan.end(black_box(piece).id, Ok(piece.len), |event| {
                        ended += u64::from(matches!(event, plan::Event::Done(..)));
                    });
                    for _ in 0..ended {
                        plan.add(&ask(&mut random, places), |_| ());
                    }
                    done += ended;
                }
                done
            });
        }
        let mut random = Rng::new(1);
        let (mut plan, tickets) = filled(waiting, 1 << 34, &mut random);
        time("another rank", waiting, || {
            for i in 0..REQUESTS {
                let rank = Rank {
                    urgent: false,
                    order: random.next() >> 32,
                };
                plan.rerank(tickets[i as usize % waiting], rank);
            }
            REQUESTS
        });
        time("asked and cancelled", waiting, || {
            for _ in 0..REQUESTS {
                let ticket = plan.add(&ask(&mut random, 1 << 34), |_| ());
                plan.cancel(ticket, |_| ());
            }
            REQUESTS
        });
    }
}
