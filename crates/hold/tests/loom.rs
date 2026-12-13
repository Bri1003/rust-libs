//! The two pieces hold's threads meet in, compiled against loom's atomics and
//! run in every order the memory model allows: the word a page is shared by
//! (`src/remote.rs`) and the lock of a thread's cache (`src/bias.rs`).

#![allow(dead_code, unreachable_pub)]

#[path = "../src/bias.rs"]
mod bias;
#[path = "../src/remote.rs"]
mod remote;

/// Loom's atomics behind the names the sources use. Those of `bias` are in
/// statics there, so their `new` has to be `const`, as loom's is not: they
/// are made at the first use, which a test sees to before its threads start.
mod sync {
    pub(crate) use loom::sync::atomic::{AtomicU64, Ordering, fence};
    use std::sync::OnceLock;

    macro_rules! made_at_first_use {
        ($name:ident, $value:ty) => {
            pub(crate) struct $name($value, OnceLock<loom::sync::atomic::$name>);

            impl $name {
                pub(crate) const fn new(value: $value) -> Self {
                    Self(value, OnceLock::new())
                }

                fn get(&self) -> &loom::sync::atomic::$name {
                    self.1
                        .get_or_init(|| loom::sync::atomic::$name::new(self.0))
                }

                pub(crate) fn load(&self, order: Ordering) -> $value {
                    self.get().load(order)
                }

                pub(crate) fn store(&self, value: $value, order: Ordering) {
                    self.get().store(value, order);
                }
            }
        };
    }
    made_at_first_use!(AtomicBool, bool);
    made_at_first_use!(AtomicU32, u32);
}

/// As under Miri: a full fence on each side.
mod barrier {
    pub(crate) fn light() {
        loom::sync::atomic::fence(loom::sync::atomic::Ordering::SeqCst);
    }

    pub(crate) fn heavy() {
        light();
    }

    pub(crate) fn available() -> bool {
        true
    }
}

/// The lock under the biased one, with no end to its waits.
mod lock {
    use std::sync::OnceLock;

    pub(crate) struct Mutex<T>(OnceLock<loom::sync::Mutex<T>>, std::cell::Cell<Option<T>>);

    // SAFETY: the cell is emptied at the first use, before any other thread.
    unsafe impl<T: Send> Sync for Mutex<T> {}

    impl<T> Mutex<T> {
        pub(crate) const fn new(value: T) -> Self {
            Self(OnceLock::new(), std::cell::Cell::new(Some(value)))
        }

        fn get(&self) -> &loom::sync::Mutex<T> {
            self.0
                .get_or_init(|| loom::sync::Mutex::new(self.1.take().unwrap()))
        }
    }

    pub(crate) fn lock<T>(m: &Mutex<T>) -> Option<loom::sync::MutexGuard<'_, T>> {
        m.get().lock().ok()
    }

    pub(crate) fn try_lock<T>(m: &Mutex<T>) -> Option<loom::sync::MutexGuard<'_, T>> {
        m.get().try_lock().ok()
    }

    pub(crate) struct Wait;

    impl Wait {
        pub(crate) const fn new() -> Self {
            Self
        }

        pub(crate) fn spun(&self) -> bool {
            false
        }

        pub(crate) fn pause(&mut self) -> bool {
            loom::thread::yield_now();
            true
        }
    }
}

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use loom::thread;

use bias::Biased;
use remote::{Given, Remote, mark, prune};

/// Every order with at most three switches from a thread that could go on:
/// with no bound the larger models take minutes.
fn check(model: impl Fn() + Sync + Send + 'static) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(model);
}

/// A page of three blocks, for the model: what each block's first word links
/// to, and who has the page.
struct Page {
    remote: Remote,
    /// The link of each block, by its number: the one who has the block, or
    /// the list it is in, reads and writes it, nobody else at that time.
    links: [UnsafeCell<u32>; 4],
    /// What the page's owner alone touches.
    owned: UnsafeCell<()>,
}

impl Page {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            remote: Remote::new(),
            links: [(); 4].map(|()| UnsafeCell::new(0)),
            owned: UnsafeCell::new(()),
        })
    }

    fn link(&self, block: u32, next: u32) {
        // SAFETY: loom fails the test if anybody else is at it.
        self.links[block as usize].with_mut(|at| unsafe { *at = next });
    }

    /// The blocks of the list that starts at `first`, whose owner calls.
    fn list(&self, mut first: u32) -> Vec<u32> {
        let mut out = Vec::new();
        while first != 0 {
            out.push(first);
            // SAFETY: as above.
            first = self.links[first as usize].with(|at| unsafe { *at });
        }
        out
    }

    /// The caller has the page.
    fn own(&self) {
        self.owned.with_mut(|_| ());
    }

    /// Gives `block` back; the list and the blocks out if the page is the
    /// caller's now.
    fn give(&self, block: u32, mine: bool, enough: u32) -> Option<(Vec<u32>, u32)> {
        let given = self
            .remote
            .give(block, || mine, || enough, |next| self.link(block, next));
        match given {
            Given::Left => None,
            Given::Taken { live, .. } => {
                self.own();
                Some((self.list(block), live))
            }
        }
    }

    /// The page in the caller's hand: lets it go, or has every block of it
    /// back and says so in `whole`.
    fn look_after(&self, mut live: u32, listed: bool, whole: &AtomicU32) {
        while live > 0 {
            // Before: from then on it is another's.
            self.own();
            if self.remote.let_go(live, listed) {
                return;
            }
            let (first, n) = self.remote.collect().expect("what kept it");
            assert_eq!(self.list(first).len(), n as usize);
            live -= n;
        }
        self.own();
        whole.fetch_add(1, Relaxed);
    }
}

/// Requirement: what comes back to an owned page waits for its owner, in a
/// list, last in first out.
#[test]
fn an_owned_page_gathers_what_comes_back() {
    loom::model(|| {
        let p = Page::new();
        assert_eq!(p.remote.collect(), None);
        assert_eq!(p.give(1, true, 99), None);
        assert_eq!(p.give(3, true, 99), None);
        // Not let go over them.
        assert!(!p.remote.let_go(1, false));
        assert_eq!(p.remote.collect(), Some((3, 2)));
        assert_eq!(p.list(3), [3, 1]);
        assert_eq!(p.remote.collect(), None);
    });
}

/// Requirement: a full page is taken on by its last owner at the first block,
/// by the others once enough are back, by anybody at the last.
#[test]
fn a_full_page_is_taken_on_when_it_is_worth_it() {
    loom::model(|| {
        let full = || {
            let p = Page::new();
            assert!(p.remote.let_go(3, false));
            p
        };
        let p = full();
        assert_eq!(p.give(1, false, 1), None);
        assert_eq!(p.remote.live(), Some(2));
        assert_eq!(p.give(2, false, 1), Some((vec![2, 1], 1)));
        assert_eq!(p.remote.live(), None);

        assert_eq!(full().give(1, true, 0), Some((vec![1], 2)));
        let p = full();
        assert_eq!((p.give(1, false, 0), p.give(2, false, 0)), (None, None));
        assert_eq!(p.give(3, false, 0), Some((vec![3, 2, 1], 0)));
    });
}

/// Requirement: a listed page is taken once, by who wants it, with the blocks
/// that came back to it; with the last one it is the giver's.
#[test]
fn a_listed_page_is_taken_once() {
    loom::model(|| {
        let p = Page::new();
        assert!(p.remote.let_go(3, true) && p.remote.is_listed());
        assert_eq!(p.give(2, true, 99), None);
        assert_eq!(p.remote.take(|| false), None);
        assert_eq!(p.remote.take(|| true), Some((2, 2)));
        assert_eq!(p.remote.take(|| true), None);

        assert!(p.remote.let_go(1, true));
        assert_eq!(p.give(1, false, 0), Some((vec![1], 0)));
    });
}

/// Requirement: whatever the order, the page has one owner at a time, no
/// block is lost or found twice, and the last one back leaves somebody with
/// the page and with every block. The owner lets a page with three blocks out
/// go while two other threads give them back.
#[test]
fn a_page_let_go_while_its_blocks_come_back_has_one_owner() {
    for listed in [false, true] {
        for enough in [0, 2] {
            check(move || {
                let p = Page::new();
                // Who found every block back.
                let whole = Arc::new(AtomicU32::new(0));
                let givers = [vec![1, 2], vec![3]].map(|blocks| {
                    let (p, whole) = (p.clone(), whole.clone());
                    thread::spawn(move || {
                        for block in blocks {
                            if let Some((_, live)) = p.give(block, false, enough) {
                                p.look_after(live, listed, &whole);
                            }
                        }
                    })
                });
                p.look_after(3, listed, &whole);
                givers.into_iter().for_each(|t| t.join().unwrap());
                assert_eq!(whole.load(Relaxed), 1);
            });
        }
    }
}

/// Requirement: a listed page two threads want, while its last blocks come
/// back, goes to one, with the blocks that were back.
#[test]
fn a_listed_page_goes_to_one_of_two() {
    loom::model(|| {
        let p = Page::new();
        p.own();
        assert!(p.remote.let_go(2, true));
        let giver = {
            let p = p.clone();
            thread::spawn(move || {
                let first = p.give(1, false, 0).is_some();
                first | p.give(2, false, 0).is_some()
            })
        };
        let taker = {
            let p = p.clone();
            move || {
                let (first, live) = p.remote.take(|| true)?;
                p.own();
                assert_eq!(p.list(first).len() as u32, 2 - live);
                Some(())
            }
        };
        let other = thread::spawn(taker.clone());
        let taken = [taker(), other.join().unwrap()].iter().flatten().count();
        let giver = giver.join().unwrap();
        assert_eq!(taken + usize::from(giver), 1);
    });
}

/// Requirement: a page seen listed for a class, and meanwhile taken, used for
/// another and listed as it was before, is not taken for the first.
#[test]
fn a_page_listed_again_for_another_class_is_not_taken_for_the_first() {
    check(|| {
        let p = Page::new();
        let class = Arc::new(AtomicU32::new(1));
        assert!(p.remote.let_go(2, true));
        let other = {
            let (p, class) = (p.clone(), class.clone());
            thread::spawn(move || {
                if p.remote.take(|| true).is_some() {
                    class.store(2, Relaxed);
                    assert!(p.remote.let_go(2, true));
                }
            })
        };
        if p.remote.take(|| class.load(Relaxed) == 1).is_some() {
            assert_eq!(class.load(Relaxed), 1);
        }
        other.join().unwrap();
    });
}

/// Requirement: a look that found nothing in a place, and says so, does not
/// hide what was put there in the meantime.
#[test]
fn what_is_put_while_a_mark_goes_stays_marked() {
    loom::model(|| {
        let place = Arc::new(AtomicU64::new(0));
        // Left by something taken since.
        let sum = Arc::new(AtomicU64::new(4));
        let putter = {
            let (place, sum) = (place.clone(), sum.clone());
            thread::spawn(move || {
                place.store(1, Relaxed);
                mark(&sum, 4);
            })
        };
        prune(&sum, 4, || place.load(Relaxed) != 0);
        putter.join().unwrap();
        assert_eq!(sum.load(Relaxed), 4, "something there, and no mark");
    });
}

/// Requirement: the owner of a biased lock and the others are never in
/// together, and each sees what the one before did, also as the owner starts
/// to go without the mutex again.
#[test]
fn a_biased_lock_lets_one_in_at_a_time() {
    fn add(v: &mut UnsafeCell<u32>) {
        // SAFETY: loom fails the test if anybody else is at it.
        v.with_mut(|at| unsafe { *at += 1 });
    }
    // Others' ways in, two at once.
    type Way = fn(&Biased<UnsafeCell<u32>>) -> Option<()>;
    let waits: Way = |b| b.remote(add);
    let tries: Way = |b| b.try_remote(add);
    for ways in [[waits, tries], [waits, waits]] {
        check(move || {
            let b = Arc::new(Biased::new(UnsafeCell::new(0)));
            assert!(b.adopt());
            // Every atomic is made by now.
            // SAFETY: the one owner, here and below.
            unsafe { b.own(add) }.unwrap();
            assert!(b.try_remote(add).is_some() && b.adopt());
            let others = ways.map(|way| {
                let b = b.clone();
                thread::spawn(move || u32::from(way(&b).is_some()))
            });
            for _ in 0..2 {
                // SAFETY: as above.
                unsafe { b.own(add) }.unwrap();
            }
            let theirs: u32 = others.into_iter().map(|t| t.join().unwrap()).sum();
            // SAFETY: as above.
            let all = unsafe { b.own(|v| v.with(|at| *at)) }.unwrap();
            assert_eq!(all, 4 + theirs);
        });
    }
}
