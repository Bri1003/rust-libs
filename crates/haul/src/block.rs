//! What the program has of the arena.

use std::fmt;
use std::ops::Deref;
use std::ptr::NonNull;

use crate::plan::View;
use crate::store::Store;
use crate::sync::Arc;

/// Bytes read, in the arena. Their pages are free again once it is dropped, and
/// the arena lives as long as they do.
pub struct Block {
    store: Arc<Store>,
    view: View,
}

impl Block {
    /// A block with these bytes, whose read has ended.
    pub(crate) fn new(store: &Arc<Store>, view: View) -> Self {
        store.pages().hold(view);
        Self {
            store: store.clone(),
            view,
        }
    }

    /// Where the bytes are from the start of the arena: for a copy from the
    /// buffer it was imported in.
    pub fn offset(&self) -> usize {
        self.view.at
    }
}

impl Deref for Block {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: the block holds its pages, whose read has ended.
        unsafe { self.store.bytes(self.view) }
    }
}

impl AsRef<[u8]> for Block {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl fmt::Debug for Block {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Block")
            .field("offset", &self.view.at)
            .field("len", &self.view.len)
            .finish()
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        self.store.let_go(self.view);
    }
}

/// The memory all the [`Block`]s are in: one range, aligned to 4 KiB, that
/// stays where it is as long as there is one of these, a block or the hauler.
///
/// A graphics API can take it as it is (`VK_EXT_external_memory_host`), so that
/// the copy to the GPU is the only one: whoever imports it keeps this until the
/// import is gone, and each block until the GPU has read it.
#[derive(Clone)]
pub struct Arena(pub(crate) Arc<Store>);

impl Arena {
    /// Its first byte. Reads and blocks have parts of it: only those of a block
    /// one has may be read, and none written.
    pub fn as_ptr(&self) -> NonNull<u8> {
        self.0.as_ptr()
    }

    /// Its bytes.
    #[expect(clippy::len_without_is_empty, reason = "it never is")]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("at", &self.as_ptr())
            .field("len", &self.len())
            .finish()
    }
}
