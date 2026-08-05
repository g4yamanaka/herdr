//! Passthrough forwarding for Kitty graphics.
//!
//! Instead of decoding image payloads into the VT store and re-encoding them
//! per client (`kitty_graphics`), this mode splits Kitty graphics APC
//! sequences out of the PTY stream, rewrites only their control keys (image
//! ids, quiet mode), and forwards the payload bytes verbatim to the outer
//! terminal. The host terminal does all pixel work; herdr never base64
//! decodes, hashes, or re-encodes a frame.
//!
//! Trade-offs versus the decoding path: scrollback does not reproduce images,
//! and placement clipping relies on the source program fitting its pane.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::layout::PaneId;

static PASSTHROUGH_ENABLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_enabled(enabled: bool) {
    PASSTHROUGH_ENABLED.store(enabled, Ordering::Release);
}

pub(crate) fn is_enabled() -> bool {
    PASSTHROUGH_ENABLED.load(Ordering::Acquire)
}

/// Host image id space reserved for passthrough images, disjoint from the
/// decoding path's `HOST_IMAGE_ID_BASE + n % 900_000` and pane-graphics ids.
const PASSTHROUGH_IMAGE_ID_BASE: u32 = 1_000_000;

pub(crate) fn host_image_id(pane_id: PaneId, source_image_id: u32) -> u32 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    pane_id.raw().hash(&mut hasher);
    source_image_id.hash(&mut hasher);
    PASSTHROUGH_IMAGE_ID_BASE + ((hasher.finish() as u32) % 900_000)
}

// ---------------------------------------------------------------------------
// APC stream splitting
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
enum SplitState {
    #[default]
    Normal,
    /// Saw ESC; the next byte decides whether an APC starts.
    Esc,
    /// Saw ESC `_`; the next byte decides whether it is a Kitty graphics APC.
    Apc,
    /// Inside `ESC _ G ...`, collecting until ST (`ESC \`).
    Graphics(Vec<u8>),
    /// Saw ESC inside a graphics APC (potential ST).
    GraphicsEsc(Vec<u8>),
    /// Inside a non-graphics APC, passing bytes through until ST.
    OtherApc,
    /// Saw ESC inside a non-graphics APC.
    OtherApcEsc,
}

/// Splits a PTY byte stream into VT-bound bytes and complete Kitty graphics
/// APC sequences. State survives across chunk boundaries.
#[derive(Debug, Default)]
pub(crate) struct GraphicsApcSplitter {
    state: SplitState,
}

#[derive(Debug)]
pub(crate) struct SplitOutcome {
    /// Bytes to feed to the VT, with graphics APCs removed.
    pub clean: Vec<u8>,
    /// Complete graphics APC bodies (`<control>;<payload>` without the
    /// `ESC _ G` prefix and `ESC \` terminator), in stream order. Each is
    /// paired with its offset into `clean`, i.e. how many clean bytes precede
    /// it, so the caller can interleave VT writes and cursor queries.
    pub sequences: Vec<(usize, Vec<u8>)>,
}

impl GraphicsApcSplitter {
    pub(crate) fn split(&mut self, bytes: &[u8]) -> SplitOutcome {
        let mut clean = Vec::with_capacity(bytes.len());
        let mut sequences = Vec::new();
        for &byte in bytes {
            match std::mem::take(&mut self.state) {
                SplitState::Normal => {
                    if byte == 0x1b {
                        self.state = SplitState::Esc;
                    } else {
                        clean.push(byte);
                    }
                }
                SplitState::Esc => {
                    if byte == b'_' {
                        self.state = SplitState::Apc;
                    } else {
                        clean.push(0x1b);
                        if byte == 0x1b {
                            self.state = SplitState::Esc;
                        } else {
                            clean.push(byte);
                        }
                    }
                }
                SplitState::Apc => {
                    if byte == b'G' {
                        self.state = SplitState::Graphics(Vec::new());
                    } else {
                        clean.extend_from_slice(&[0x1b, b'_']);
                        if byte == 0x1b {
                            self.state = SplitState::OtherApcEsc;
                        } else {
                            clean.push(byte);
                            self.state = SplitState::OtherApc;
                        }
                    }
                }
                SplitState::Graphics(mut buf) => {
                    if byte == 0x1b {
                        self.state = SplitState::GraphicsEsc(buf);
                    } else {
                        buf.push(byte);
                        self.state = SplitState::Graphics(buf);
                    }
                }
                SplitState::GraphicsEsc(mut buf) => {
                    if byte == b'\\' {
                        sequences.push((clean.len(), buf));
                        self.state = SplitState::Normal;
                    } else {
                        buf.push(0x1b);
                        if byte == 0x1b {
                            self.state = SplitState::GraphicsEsc(buf);
                        } else {
                            buf.push(byte);
                            self.state = SplitState::Graphics(buf);
                        }
                    }
                }
                SplitState::OtherApc => {
                    clean.push(byte);
                    self.state = if byte == 0x1b {
                        SplitState::OtherApcEsc
                    } else {
                        SplitState::OtherApc
                    };
                }
                SplitState::OtherApcEsc => {
                    clean.push(byte);
                    self.state = if byte == b'\\' {
                        SplitState::Normal
                    } else if byte == 0x1b {
                        SplitState::OtherApcEsc
                    } else {
                        SplitState::OtherApc
                    };
                }
            }
        }
        SplitOutcome { clean, sequences }
    }
}

// ---------------------------------------------------------------------------
// Control parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ControlData<'a> {
    action: u8,
    keys: Vec<(&'a str, &'a str)>,
    payload: &'a [u8],
}

fn parse_control(body: &[u8]) -> Option<ControlData<'_>> {
    let (control, payload) = match body.iter().position(|&b| b == b';') {
        Some(idx) => (&body[..idx], &body[idx + 1..]),
        None => (body, &body[body.len()..]),
    };
    let control = std::str::from_utf8(control).ok()?;
    let mut keys = Vec::new();
    let mut action = 0u8;
    for part in control.split(',').filter(|part| !part.is_empty()) {
        let (key, value) = part.split_once('=')?;
        if key == "a" {
            action = *value.as_bytes().first()?;
        }
        keys.push((key, value));
    }
    Some(ControlData {
        action,
        keys,
        payload,
    })
}

fn key_u32(keys: &[(&str, &str)], name: &str) -> Option<u32> {
    keys.iter()
        .find(|(key, _)| *key == name)
        .and_then(|(_, value)| value.parse().ok())
}

// ---------------------------------------------------------------------------
// Per-pane store
// ---------------------------------------------------------------------------

/// A retained image transmission: the complete rewritten APC byte chunks of
/// the most recent frame for one source image id. Chunks are shared with the
/// per-client emission path via `Arc` so a frame is never copied per client.
#[derive(Debug, Clone)]
pub(crate) struct StoredImage {
    pub host_id: u32,
    pub seq: u64,
    pub chunks: Vec<Arc<[u8]>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StoredPlacement {
    pub host_id: u32,
    pub host_placement_id: u32,
    pub seq: u64,
    /// Cursor cell within the pane where the placement was issued.
    pub row: u16,
    pub col: u16,
    /// Control keys to forward verbatim (everything except a/i/p/q).
    pub control_rest: String,
}

#[derive(Debug)]
struct InFlight {
    source_id: u32,
    host_id: u32,
    quiet: bool,
    /// Placement recorded when the transmission completes (a=T).
    placement: Option<(u32, u16, u16, String)>,
    chunks: Vec<Arc<[u8]>>,
}

#[derive(Debug, Default)]
pub(crate) struct PanePassthrough {
    splitter: GraphicsApcSplitter,
    images: HashMap<u32, StoredImage>,
    placements: HashMap<(u32, u32), StoredPlacement>,
    in_flight: Option<InFlight>,
    next_seq: u64,
}

pub(crate) struct SequenceOutcome {
    /// Response to write back to the program's PTY, if it asked for one.
    pub response: Option<Vec<u8>>,
}

impl PanePassthrough {
    pub(crate) fn split(&mut self, bytes: &[u8]) -> SplitOutcome {
        self.splitter.split(bytes)
    }

    pub(crate) fn is_mid_sequence(&self) -> bool {
        !matches!(self.splitter.state, SplitState::Normal) || self.in_flight.is_some()
    }

    fn next_seq(&mut self) -> u64 {
        self.next_seq += 1;
        self.next_seq
    }

    /// Ingest one complete graphics APC body observed at the given pane
    /// cursor cell.
    pub(crate) fn ingest(
        &mut self,
        pane_id: PaneId,
        cursor: (u16, u16),
        body: &[u8],
    ) -> SequenceOutcome {
        let Some(control) = parse_control(body) else {
            return SequenceOutcome { response: None };
        };

        // Continuation chunk of a chunked transmission: `m=` with no action
        // (or the transmission action repeated per spec tolerance).
        let is_continuation = self.in_flight.is_some()
            && control.action == 0
            && control.keys.iter().any(|(key, _)| *key == "m");
        if is_continuation {
            return self.ingest_continuation(&control);
        }

        match control.action {
            // Default action is `t` when only payload keys are given.
            0 | b't' | b'T' => self.ingest_transmission(pane_id, cursor, &control),
            b'p' => {
                self.ingest_placement(pane_id, cursor, &control);
                SequenceOutcome { response: None }
            }
            b'd' => {
                self.ingest_delete(&control);
                SequenceOutcome { response: None }
            }
            // Capability probe: passthrough forwards images verbatim, so
            // answer on behalf of the (capable) outer terminal.
            b'q' => {
                let source_id = key_u32(&control.keys, "i").unwrap_or(0);
                SequenceOutcome {
                    response: Some(format!("\x1b_Gi={source_id};OK\x1b\\").into_bytes()),
                }
            }
            // Animation and composition actions are not retained; forwarding
            // them without retention would desync late-attaching clients, so
            // they are dropped in passthrough mode for now.
            _ => SequenceOutcome { response: None },
        }
    }

    fn ingest_transmission(
        &mut self,
        pane_id: PaneId,
        cursor: (u16, u16),
        control: &ControlData<'_>,
    ) -> SequenceOutcome {
        let source_id = key_u32(&control.keys, "i").unwrap_or(0);
        let host_id = host_image_id(pane_id, source_id);
        let quiet = key_u32(&control.keys, "q").unwrap_or(0) >= 1;
        let more = key_u32(&control.keys, "m").unwrap_or(0) == 1;

        let mut rewritten = String::from("\x1b_G");
        let mut first = true;
        for (key, value) in &control.keys {
            if *key == "i" || *key == "q" {
                continue;
            }
            if !first {
                rewritten.push(',');
            }
            let _ = std::fmt::Write::write_fmt(
                &mut rewritten,
                format_args!("{key}={value}"),
            );
            first = false;
        }
        if !first {
            rewritten.push(',');
        }
        let _ = std::fmt::Write::write_fmt(
            &mut rewritten,
            format_args!("i={host_id},q=2"),
        );
        rewritten.push(';');
        let mut chunk = rewritten.into_bytes();
        chunk.extend_from_slice(control.payload);
        chunk.extend_from_slice(b"\x1b\\");

        let placement = (control.action == b'T').then(|| {
            let placement_id = key_u32(&control.keys, "p").unwrap_or(0);
            (placement_id, cursor.0, cursor.1, placement_rest(&control.keys))
        });

        let in_flight = InFlight {
            source_id,
            host_id,
            quiet,
            placement,
            chunks: vec![chunk.into()],
        };
        if more {
            self.in_flight = Some(in_flight);
            SequenceOutcome { response: None }
        } else {
            self.finish_transmission(in_flight)
        }
    }

    fn ingest_continuation(&mut self, control: &ControlData<'_>) -> SequenceOutcome {
        let Some(mut in_flight) = self.in_flight.take() else {
            return SequenceOutcome { response: None };
        };
        let more = key_u32(&control.keys, "m").unwrap_or(0) == 1;
        let mut chunk = format!("\x1b_Gm={}", if more { 1 } else { 0 }).into_bytes();
        chunk.push(b';');
        chunk.extend_from_slice(control.payload);
        chunk.extend_from_slice(b"\x1b\\");
        in_flight.chunks.push(chunk.into());
        if more {
            self.in_flight = Some(in_flight);
            SequenceOutcome { response: None }
        } else {
            self.finish_transmission(in_flight)
        }
    }

    fn finish_transmission(&mut self, in_flight: InFlight) -> SequenceOutcome {
        let host_id = in_flight.host_id;
        let seq = self.next_seq();
        self.images.insert(
            in_flight.source_id,
            StoredImage {
                host_id,
                seq,
                chunks: in_flight.chunks,
            },
        );
        if let Some((placement_id, row, col, control_rest)) = in_flight.placement {
            let seq = self.next_seq();
            self.placements.insert(
                (in_flight.source_id, placement_id),
                StoredPlacement {
                    host_id,
                    host_placement_id: host_placement_id(in_flight.source_id, placement_id),
                    seq,
                    row,
                    col,
                    control_rest,
                },
            );
        }
        let response = (!in_flight.quiet).then(|| {
            format!("\x1b_Gi={};OK\x1b\\", in_flight.source_id).into_bytes()
        });
        SequenceOutcome { response }
    }

    fn ingest_placement(
        &mut self,
        pane_id: PaneId,
        cursor: (u16, u16),
        control: &ControlData<'_>,
    ) {
        let source_id = key_u32(&control.keys, "i").unwrap_or(0);
        let placement_id = key_u32(&control.keys, "p").unwrap_or(0);
        let host_id = host_image_id(pane_id, source_id);
        let seq = self.next_seq();
        self.placements.insert(
            (source_id, placement_id),
            StoredPlacement {
                host_id,
                host_placement_id: host_placement_id(source_id, placement_id),
                seq,
                row: cursor.0,
                col: cursor.1,
                control_rest: placement_rest(&control.keys),
            },
        );
    }

    fn ingest_delete(&mut self, control: &ControlData<'_>) {
        let kind = control
            .keys
            .iter()
            .find(|(key, _)| *key == "d")
            .map(|(_, value)| value.as_bytes().first().copied().unwrap_or(b'a'))
            .unwrap_or(b'a');
        match kind {
            b'a' | b'A' => {
                self.images.clear();
                self.placements.clear();
            }
            b'i' | b'I' => {
                let source_id = key_u32(&control.keys, "i").unwrap_or(0);
                match key_u32(&control.keys, "p") {
                    Some(placement_id) => {
                        self.placements.remove(&(source_id, placement_id));
                    }
                    None => {
                        self.images.remove(&source_id);
                        self.placements
                            .retain(|(image, _), _| *image != source_id);
                    }
                }
            }
            // Positional and z-index delete variants are approximated by
            // clearing every placement: over-deleting self-heals on the next
            // frame, while under-deleting would leave stale pixels on screen.
            _ => {
                self.placements.clear();
            }
        }
    }

    pub(crate) fn snapshot(&self) -> PassthroughSnapshot {
        PassthroughSnapshot {
            images: self.images.values().cloned().collect(),
            placements: self.placements.values().cloned().collect(),
        }
    }
}

fn placement_rest(keys: &[(&str, &str)]) -> String {
    let mut rest = String::new();
    for (key, value) in keys {
        match *key {
            "a" | "i" | "p" | "q" | "m" | "t" | "f" | "s" | "v" | "o" | "S" | "O" => continue,
            _ => {
                let _ = std::fmt::Write::write_fmt(
                    &mut rest,
                    format_args!(",{key}={value}"),
                );
            }
        }
    }
    rest
}

fn host_placement_id(source_id: u32, placement_id: u32) -> u32 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source_id.hash(&mut hasher);
    placement_id.hash(&mut hasher);
    1 + ((hasher.finish() as u32) % 900_000)
}

/// Immutable view of a pane's passthrough state for the emission path.
#[derive(Debug, Default, Clone)]
pub(crate) struct PassthroughSnapshot {
    pub images: Vec<StoredImage>,
    pub placements: Vec<StoredPlacement>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pane() -> PaneId {
        PaneId::from_raw(7)
    }

    #[test]
    fn splitter_extracts_graphics_and_passes_text() {
        let mut splitter = GraphicsApcSplitter::default();
        let outcome = splitter.split(b"hello\x1b_Ga=t,i=3;QUJD\x1b\\world");
        assert_eq!(outcome.clean, b"helloworld".to_vec());
        assert_eq!(outcome.sequences.len(), 1);
        assert_eq!(outcome.sequences[0].0, 5);
        assert_eq!(outcome.sequences[0].1, b"a=t,i=3;QUJD".to_vec());
    }

    #[test]
    fn splitter_survives_chunk_boundaries() {
        let mut splitter = GraphicsApcSplitter::default();
        let first = splitter.split(b"a\x1b_Ga=t,i=1;QU");
        assert_eq!(first.clean, b"a");
        assert!(first.sequences.is_empty());
        let second = splitter.split(b"JD\x1b\\b");
        assert_eq!(second.clean, b"b");
        assert_eq!(second.sequences.len(), 1);
        assert_eq!(second.sequences[0].1, b"a=t,i=1;QUJD".to_vec());
    }

    #[test]
    fn splitter_passes_other_apcs_through() {
        let mut splitter = GraphicsApcSplitter::default();
        let outcome = splitter.split(b"\x1b_Xfoo\x1b\\rest");
        assert_eq!(outcome.clean, b"\x1b_Xfoo\x1b\\rest");
        assert!(outcome.sequences.is_empty());
    }

    #[test]
    fn transmission_rewrites_id_and_forces_quiet() {
        let mut pt = PanePassthrough::default();
        let outcome = pt.ingest(pane(), (0, 0), b"a=t,f=32,s=2,v=2,i=3,q=0;QUJD");
        let snapshot = pt.snapshot();
        assert_eq!(snapshot.images.len(), 1);
        let image = &snapshot.images[0];
        assert_eq!(image.host_id, host_image_id(pane(), 3));
        let raw = String::from_utf8_lossy(&image.chunks[0]);
        assert!(raw.contains(&format!("i={},q=2", image.host_id)));
        assert!(raw.ends_with(";QUJD\x1b\\"));
        assert!(!raw.contains("i=3,"));
        let response = outcome.response.expect("non-quiet asks for a response");
        assert_eq!(response, b"\x1b_Gi=3;OK\x1b\\".to_vec());
    }

    #[test]
    fn chunked_transmission_accumulates_and_replaces() {
        let mut pt = PanePassthrough::default();
        pt.ingest(pane(), (0, 0), b"a=t,i=5,q=2,m=1;QU");
        assert!(pt.snapshot().images.is_empty());
        pt.ingest(pane(), (0, 0), b"m=0;JD");
        let snapshot = pt.snapshot();
        assert_eq!(snapshot.images.len(), 1);
        assert_eq!(snapshot.images[0].chunks.len(), 2);
        let first_seq = snapshot.images[0].seq;

        // A new frame for the same source id replaces the previous one.
        pt.ingest(pane(), (0, 0), b"a=t,i=5,q=2;WFla");
        let snapshot = pt.snapshot();
        assert_eq!(snapshot.images.len(), 1);
        assert_eq!(snapshot.images[0].chunks.len(), 1);
        assert!(snapshot.images[0].seq > first_seq);
    }

    #[test]
    fn placement_records_cursor_and_rest_keys() {
        let mut pt = PanePassthrough::default();
        pt.ingest(pane(), (0, 0), b"a=t,i=3,q=2;QUJD");
        pt.ingest(pane(), (4, 9), b"a=p,i=3,p=2,z=-1,c=80,r=24,q=2;");
        let snapshot = pt.snapshot();
        assert_eq!(snapshot.placements.len(), 1);
        let placement = &snapshot.placements[0];
        assert_eq!((placement.row, placement.col), (4, 9));
        assert_eq!(placement.host_id, host_image_id(pane(), 3));
        assert_eq!(placement.control_rest, ",z=-1,c=80,r=24");
    }

    #[test]
    fn capability_probe_gets_ok_response() {
        let mut pt = PanePassthrough::default();
        let outcome = pt.ingest(pane(), (0, 0), b"a=q,i=31,s=1,v=1,t=d,f=24;AAAA");
        assert_eq!(
            outcome.response.expect("probe response"),
            b"\x1b_Gi=31;OK\x1b\\".to_vec()
        );
        assert!(pt.snapshot().images.is_empty(), "probes are not retained");
    }

    #[test]
    fn delete_by_id_removes_image_and_placements() {
        let mut pt = PanePassthrough::default();
        pt.ingest(pane(), (0, 0), b"a=t,i=3,q=2;QUJD");
        pt.ingest(pane(), (0, 0), b"a=p,i=3,q=2;");
        pt.ingest(pane(), (0, 0), b"a=d,d=I,i=3,q=2;");
        let snapshot = pt.snapshot();
        assert!(snapshot.images.is_empty());
        assert!(snapshot.placements.is_empty());
    }
}
