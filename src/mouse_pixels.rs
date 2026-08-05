//! Hands the exact host mouse pixel position (delivered as a
//! `MousePixelPosition` annotation right before its SGR mouse report) from
//! input dispatch to the pane mouse encoder, so panes in SGR-pixels mode
//! (1016) receive true pixel coordinates instead of cell centers.
//!
//! Server input handling is single-threaded and the annotation always
//! immediately precedes the mouse report it describes, so simple
//! process-wide slots are sufficient: `set_host` stores the annotated host
//! pixel, `stage_for_pane` converts it to pane-relative pixels while
//! forwarding, and the encoder consumes it with `take_staged`.

use std::sync::atomic::{AtomicU64, Ordering};

/// Host pixel of the annotated mouse report (1-based, packed x<<32|y).
static HOST_PIXEL: AtomicU64 = AtomicU64::new(0);
/// Pane-relative pixel staged for the encoder (0-based, packed with a
/// presence bit so (0, 0) stays representable).
static STAGED_PIXEL: AtomicU64 = AtomicU64::new(0);

const STAGED_PRESENT: u64 = 1 << 63;

pub(crate) fn set_host(x: u32, y: u32) {
    HOST_PIXEL.store((u64::from(x) << 32) | u64::from(y), Ordering::Relaxed);
}

/// Converts the pending host pixel (if any) to coordinates relative to a
/// pane whose inner rect starts at the given host cell, and stages it for
/// the next `take_staged`. Clears the stage when no pixel is pending or the
/// host cell size is unknown.
pub(crate) fn stage_for_pane(origin_col: u16, origin_row: u16) {
    let packed = HOST_PIXEL.swap(0, Ordering::Relaxed);
    let cell = crate::kitty_graphics::HostCellSize::current();
    if packed == 0 || !cell.is_known() {
        STAGED_PIXEL.store(0, Ordering::Relaxed);
        return;
    }
    let host_x = (packed >> 32) as u32;
    let host_y = packed as u32;
    let rel_x = host_x
        .saturating_sub(1)
        .saturating_sub(u32::from(origin_col) * cell.width_px);
    let rel_y = host_y
        .saturating_sub(1)
        .saturating_sub(u32::from(origin_row) * cell.height_px);
    STAGED_PIXEL.store(
        STAGED_PRESENT | (u64::from(rel_x) << 32) | u64::from(rel_y),
        Ordering::Relaxed,
    );
}

/// Takes the staged pane-relative pixel, if one was set for this event.
pub(crate) fn take_staged() -> Option<(u32, u32)> {
    let packed = STAGED_PIXEL.swap(0, Ordering::Relaxed);
    if packed & STAGED_PRESENT == 0 {
        return None;
    }
    Some((((packed & !STAGED_PRESENT) >> 32) as u32, packed as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_pane_relative_pixels_and_consumes_once() {
        crate::kitty_graphics::HostCellSize {
            width_px: 10,
            height_px: 20,
        }
        .publish_current();
        // Host pixel (1-based) 101,203 in a pane starting at cell (5, 3):
        // relative = (100 - 50, 202 - 60).
        set_host(101, 203);
        stage_for_pane(5, 3);
        crate::kitty_graphics::HostCellSize::default().publish_current();
        assert_eq!(take_staged(), Some((50, 142)));
        assert_eq!(take_staged(), None);
    }

    #[test]
    fn stage_without_pending_pixel_clears_previous_stage() {
        crate::kitty_graphics::HostCellSize {
            width_px: 10,
            height_px: 20,
        }
        .publish_current();
        set_host(11, 21);
        stage_for_pane(0, 0);
        stage_for_pane(0, 0);
        crate::kitty_graphics::HostCellSize::default().publish_current();
        assert_eq!(take_staged(), None);
    }
}
