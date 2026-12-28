//! Bounded undo/redo history over whole-project snapshots.
//!
//! The song is small and `Clone`, so the simplest correct command pattern is a
//! snapshot ring: every mutating action hands the *pre-edit* state to
//! [`History::push`], and undo/redo swap the live song for a snapshot.

use std::collections::VecDeque;

use fs_model::Song;

/// Snapshot stack with a bounded depth.
pub struct History {
    undo: VecDeque<Song>,
    redo: Vec<Song>,
    capacity: usize,
}

impl History {
    /// Creates an empty history holding at most `capacity` undo steps.
    pub fn new(capacity: usize) -> Self {
        Self {
            undo: VecDeque::with_capacity(capacity.max(1)),
            redo: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    /// Records the state that existed *before* an edit, discarding any redo tail.
    pub fn push(&mut self, before: Song) {
        if self.undo.len() == self.capacity {
            self.undo.pop_front();
        }
        self.undo.push_back(before);
        self.redo.clear();
    }

    /// Swaps `current` for the newest undo snapshot. Returns `None` when empty.
    pub fn undo(&mut self, current: Song) -> Option<Song> {
        let previous = self.undo.pop_back()?;
        if self.redo.len() >= self.capacity {
            self.redo.remove(0);
        }
        self.redo.push(current);
        Some(previous)
    }

    /// Swaps `current` for the newest redo snapshot. Returns `None` when empty.
    pub fn redo(&mut self, current: Song) -> Option<Song> {
        let next = self.redo.pop()?;
        if self.undo.len() == self.capacity {
            self.undo.pop_front();
        }
        self.undo.push_back(current);
        Some(next)
    }

    /// Whether [`History::undo`] would succeed.
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Whether [`History::redo`] would succeed.
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Number of stored undo steps.
    pub fn undo_depth(&self) -> usize {
        self.undo.len()
    }

    /// Number of stored redo steps.
    pub fn redo_depth(&self) -> usize {
        self.redo.len()
    }

    /// Drops every snapshot (after loading a different project).
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }
}

impl Default for History {
    fn default() -> Self {
        Self::new(64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_redo_round_trips() {
        let mut h = History::new(4);
        let mut a = Song::new_empty();
        a.bpm = 100.0;
        h.push(a.clone());
        a.bpm = 120.0;
        let back = h.undo(a.clone()).expect("undo");
        assert_eq!(back.bpm, 100.0);
        let fwd = h.redo(back).expect("redo");
        assert_eq!(fwd.bpm, 120.0);
    }

    #[test]
    fn capacity_is_bounded() {
        let mut h = History::new(2);
        for _ in 0..5 {
            h.push(Song::new_empty());
        }
        assert_eq!(h.undo_depth(), 2);
    }
}
