//! What nobody needs: of things that are taken and given back, the fewest
//! there were since somebody last looked stayed unused the whole time.

/// What makes the unused ones go, each kind with its mark: a step that came
/// just before another's does not make anything look unused.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Step {
    /// Once per decay period.
    Period,
    /// The limit is full.
    Room,
    /// Everything goes, used or not.
    All,
}

/// By [`Step`], but for the last: the fewest there were since the last step of
/// that kind.
pub(crate) struct Marks([usize; 2]);

impl Marks {
    pub(crate) const EMPTY: Self = Self([0; 2]);

    /// There are `now`.
    pub(crate) fn see(&mut self, now: usize) {
        self.0 = self.0.map(|fewest| fewest.min(now));
    }

    /// Those of `now` that nobody needed since the last step of this kind.
    pub(crate) fn unused(&self, step: Step, now: usize) -> usize {
        self.0.get(step as usize).copied().unwrap_or(now)
    }

    /// A step took `gone` of the unused ones out, and `left` stay; whether it
    /// took them all. Then the time starts again; else the rest is still unused.
    pub(crate) fn went(&mut self, step: Step, gone: usize, left: usize) -> bool {
        let whole = gone == self.unused(step, gone + left);
        // The other kind's mark counts those gone no more.
        self.0 = self.0.map(|fewest| fewest.saturating_sub(gone));
        if whole && let Some(fewest) = self.0.get_mut(step as usize) {
            *fewest = left;
        }
        whole
    }
}
