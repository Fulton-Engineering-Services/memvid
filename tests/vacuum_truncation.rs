//! Regression test: `Memvid::vacuum()` must shrink the file to the compacted
//! payload region.
//!
//! Measured defect (before the fix): vacuum rewrote every live payload
//! contiguously and rebuilt the indexes, but left `cached_payload_end` and
//! `header.footer_offset` at their pre-vacuum heights. `rebuild_indexes` clamps
//! both with `max()` — `data_end` to `payload_region_end()` and the footer to
//! `header.footer_offset.max(footer_offset)` — so the freshly rebuilt indexes and
//! the fresh TOC landed at the OLD offsets and `rewrite_toc_footer` faithfully
//! kept the file that long. On a 4,160,350,480-byte production store, vacuum
//! returned a file *larger* than it started (+11,970,000 bytes) and reclaimed
//! none of the ~3.8 GB gap below the stale footer.
//!
//! The same fix also has to RELOCATE `toc.sketch_track`, not merely clear it:
//! `rebuild_indexes` re-persists the time/lex/vec/CLIP/memories/logic-mesh
//! tracks but not the sketch track, whose bytes live above the footer. A lowered
//! footer plus a surviving stale sketch manifest made `open()` fail in
//! `load_sketch_track` with `UnexpectedEof` on the store vacuum had just
//! repaired; clearing the manifest alone would instead silently lose the
//! candidate-generation entries until `sketch build` ran again. Vacuum therefore
//! resets the cached high-water marks to a point floored above the only
//! non-re-derived region (the replay segment), then re-persists the sketch track
//! and its manifest below that point.
//!
//! Shape of the inflated store: tombstoned frames keep their TOC rows for
//! history, and the TOC carries each row's derived `search_text`, so a pure
//! payload region cannot be truncated away. Dead payloads are therefore opaque
//! (`application/octet-stream`, which keeps a large payload in ONE frame instead
//! of fanning out into one-kilobyte document chunks), while the only long-lived
//! text stays small enough that vacuum's structural floor — WAL region + live
//! payloads + every tombstoned row's TOC bytes — remains below half the inflated
//! file.
//!
//! What this test pins:
//! 1. the pre-condition (a multi-megabyte file whose live payload is a small
//!    fraction of it), so the shrink assertion cannot degenerate into a no-op;
//! 2. `len_after < len_before / 2` — a file that merely stops growing is not the
//!    fix, and this is the assertion the unfixed code fails;
//! 3. after REOPENING with a fresh handle: every surviving frame reads back
//!    byte-identical, every payload range lies inside the truncated file, the WAL
//!    region survived, and lexical search still answers;
//! 4. a commit made after the vacuum survives its own reopen, and the sketch
//!    manifest is restored by that commit rather than left dangling.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use memvid_core::constants::HEADER_SIZE;
use memvid_core::io::header::HeaderCodec;
use memvid_core::types::{DocMetadata, FrameStatus, Header, Toc, VerificationStatus};
use memvid_core::{AclEnforcementMode, Memvid, PutOptions, SearchRequest};
use tempfile::TempDir;

/// Long-lived text frame size. Under the 2,400-char chunking threshold, so the
/// frame keeps a single payload — that is what the byte-identity check reads.
const TEXT_BYTES: usize = 1_800;
/// Dead opaque payload size. Opaque content type keeps it to one frame, so the
/// dead bytes are payload-shaped and the TOC row for that frame stays tiny.
const DEAD_BLOB_BYTES: usize = 96 * 1024;
/// How many dead blobs each round appends and then tombstones.
const DEAD_PER_ROUND: usize = 16;
/// Rounds of "append dead blobs, commit, tombstone them, commit".
const ROUNDS: usize = 3;

/// The header as encoded on disk, not a caller's in-memory copy.
fn header_on_disk(path: &Path) -> Header {
    let mut bytes = [0u8; HEADER_SIZE];
    File::open(path)
        .expect("open store header")
        .read_exact(&mut bytes)
        .expect("read store header");
    HeaderCodec::decode(&bytes).expect("decode store header")
}

/// The TOC the on-disk footer points at.
fn toc_on_disk(path: &Path) -> Toc {
    let bytes = fs::read(path).expect("read store for TOC");
    let slice = memvid_core::find_last_valid_footer(&bytes).expect("valid footer on disk");
    Toc::decode(slice.toc_bytes).expect("decode on-disk TOC")
}

/// Every region the TOC registers as living somewhere in the file, as
/// `(name, bytes_offset, bytes_length)`. This is the set a truncation can
/// strand: shrinking the file below any `bytes_offset + bytes_length` leaves a
/// manifest pointing past EOF, which is a corrupt store even when the length
/// assertion is satisfied. Enumerated the way `compute_data_end` enumerates it,
/// segment catalogs and global manifests included.
fn registered_regions(toc: &Toc) -> Vec<(&'static str, u64, u64)> {
    let mut regions = Vec::new();
    for frame in &toc.frames {
        if frame.status == FrameStatus::Active && frame.payload_length > 0 {
            regions.push(("frame", frame.payload_offset, frame.payload_length));
        }
    }
    let catalog = &toc.segment_catalog;
    regions.extend(
        catalog
            .lex_segments
            .iter()
            .map(|s| ("catalog.lex", s.common.bytes_offset, s.common.bytes_length)),
    );
    regions.extend(
        catalog
            .vec_segments
            .iter()
            .map(|s| ("catalog.vec", s.common.bytes_offset, s.common.bytes_length)),
    );
    regions.extend(
        catalog
            .time_segments
            .iter()
            .map(|s| ("catalog.time", s.common.bytes_offset, s.common.bytes_length)),
    );
    #[cfg(feature = "temporal_track")]
    regions.extend(catalog.temporal_segments.iter().map(|s| {
        (
            "catalog.temporal",
            s.common.bytes_offset,
            s.common.bytes_length,
        )
    }));
    #[cfg(feature = "lex")]
    regions.extend(catalog.tantivy_segments.iter().map(|s| {
        (
            "catalog.tantivy",
            s.common.bytes_offset,
            s.common.bytes_length,
        )
    }));
    #[cfg(feature = "parallel_segments")]
    regions.extend(catalog.index_segments.iter().map(|s| {
        (
            "catalog.index",
            s.common.bytes_offset,
            s.common.bytes_length,
        )
    }));
    if let Some(m) = &toc.indexes.lex {
        regions.push(("indexes.lex", m.bytes_offset, m.bytes_length));
    }
    if let Some(m) = &toc.indexes.vec {
        regions.push(("indexes.vec", m.bytes_offset, m.bytes_length));
    }
    if let Some(m) = &toc.indexes.clip {
        regions.push(("indexes.clip", m.bytes_offset, m.bytes_length));
    }
    if let Some(m) = &toc.time_index {
        regions.push(("time_index", m.bytes_offset, m.bytes_length));
    }
    #[cfg(feature = "temporal_track")]
    if let Some(m) = &toc.temporal_track {
        regions.push(("temporal_track", m.bytes_offset, m.bytes_length));
    }
    if let Some(m) = &toc.memories_track {
        regions.push(("memories_track", m.bytes_offset, m.bytes_length));
    }
    if let Some(m) = &toc.logic_mesh {
        regions.push(("logic_mesh", m.bytes_offset, m.bytes_length));
    }
    if let Some(m) = &toc.sketch_track {
        regions.push(("sketch_track", m.bytes_offset, m.bytes_length));
    }
    if let Some(m) = &toc.replay_manifest {
        regions.push(("replay_manifest", m.segment_offset, m.segment_size));
    }
    regions
}

/// Prove nothing the TOC still registers was cut off, and that the store's own
/// verifier agrees the reopened file is structurally healthy.
///
/// `WalPendingRecords` is the one check exempted, and only while
/// `wal_pending_allowed` is set: `vacuum()` begins with a commit and records no
/// WAL checkpoint for its own teardown, so one pending record survives it. That
/// is pre-existing at base `d544dc2` (measured directly on the unfixed source)
/// and transient — the next commit clears it. Every other check must pass.
fn assert_no_manifest_is_stranded(path: &Path, len: u64, what: &str, wal_pending_allowed: bool) {
    let toc = toc_on_disk(path);
    for (name, offset, length) in registered_regions(&toc) {
        let end = offset
            .checked_add(length)
            .unwrap_or_else(|| panic!("{what}: {name} range overflow at {offset}+{length}"));
        assert!(
            end <= len,
            "{what}: {name} still points at {offset}..{end} but the file is \
             {len} bytes — truncation stranded a registered manifest past EOF"
        );
    }
    Memvid::open_read_only(path)
        .unwrap_or_else(|err| panic!("{what}: store's own open failed after truncation: {err:?}"));
    // `verify` returns `Ok(report)` even when a check failed, so the status has
    // to be read explicitly — unwrapping the Result alone would assert nothing.
    let report = Memvid::verify(path, true)
        .unwrap_or_else(|err| panic!("{what}: store's own verify() errored: {err:?}"));
    let failed: Vec<_> = report
        .checks
        .iter()
        .filter(|check| check.status == VerificationStatus::Failed)
        .map(|check| (check.name.as_str(), check.details.as_deref()))
        .collect();
    let unexpected: Vec<_> = failed
        .iter()
        .filter(|(name, _)| !(wal_pending_allowed && *name == "WalPendingRecords"))
        .copied()
        .collect();
    assert!(
        unexpected.is_empty(),
        "{what}: store's own verify() reported failing checks {unexpected:?} \
         (all failures: {failed:?})"
    );
}

/// Deterministic, incompressible bytes: an xorshift stream, so `zstd` cannot
/// compress the dead payload away and the shrink assertion cannot be satisfied
/// by compression instead of truncation.
fn blob(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.extend_from_slice(&state.to_le_bytes());
    }
    out.truncate(len);
    out
}

/// `(id, payload_offset, payload_length)` for every Active frame. Frame ids are
/// TOC indices in this format, so walking `0..frame_count` reaches every entry,
/// tombstones included.
fn active_ranges(mem: &Memvid, frame_count: u64) -> Vec<(u64, u64, u64)> {
    let mut ranges = Vec::new();
    for id in 0..frame_count {
        let frame = mem.frame_by_id(id).expect("frame in TOC range");
        if frame.status == FrameStatus::Active {
            ranges.push((id, frame.payload_offset, frame.payload_length));
        }
    }
    ranges
}

#[test]
#[cfg(feature = "lex")]
fn vacuum_truncates_the_file_to_the_compacted_payload_region() {
    let dir = TempDir::new().expect("temp dir");
    let path = dir.path().join("vacuum-truncation.mv2");

    // Surviving text frames: each carries a distinctive token so lexical search
    // after the vacuum has an unambiguous expected hit.
    let keepers: [(&str, &str); 3] = [
        ("mv2://keep/zebra", "zebrafish quokka"),
        ("mv2://keep/axolotl", "axolotl narwhal"),
        ("mv2://keep/pangolin", "pangolin okapi"),
    ];

    // 1. Build the store and inflate it the way production did: repeated
    //    appends committed and then tombstoned, plus a supersede, leaving dead
    //    payload and stale index/TOC bytes stranded above the live region.
    {
        let mut mem = Memvid::create(&path).expect("create store");
        mem.enable_lex().expect("enable lexical index");

        for (uri, marker) in keepers {
            let payload = marker.repeat(TEXT_BYTES / marker.len() + 1);
            mem.put_bytes_with_options(
                &payload.as_bytes()[..TEXT_BYTES],
                PutOptions {
                    uri: Some(uri.to_string()),
                    title: Some((*uri).to_string()),
                    search_text: Some((*marker).to_string()),
                    ..Default::default()
                },
            )
            .expect("put keeper frame");
        }
        mem.commit().expect("commit keepers");

        for round in 0..ROUNDS {
            let mut dead_uris = Vec::with_capacity(DEAD_PER_ROUND);
            for j in 0..DEAD_PER_ROUND {
                let uri = format!("mv2://dead/{round}/{j}");
                mem.put_bytes_with_options(
                    &blob((round as u64) * 1_000 + j as u64, DEAD_BLOB_BYTES),
                    PutOptions {
                        uri: Some(uri.clone()),
                        // Opaque: one frame, tiny TOC row, never text-indexed.
                        metadata: Some(DocMetadata {
                            mime: Some("application/octet-stream".to_string()),
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                )
                .expect("put dead blob");
                dead_uris.push(uri);
            }
            // Supersede one keeper: the old payload becomes dead while the frame
            // stays live under the same URI.
            if round == 0 {
                let current = mem
                    .frame_by_uri(keepers[0].0)
                    .expect("keeper by uri before supersede")
                    .id;
                let marker = "zebrafish quokka";
                let payload = marker.repeat(TEXT_BYTES / marker.len() + 2);
                mem.update_frame(
                    current,
                    Some(payload.as_bytes()[..TEXT_BYTES].to_vec()),
                    PutOptions {
                        search_text: Some(marker.to_string()),
                        ..Default::default()
                    },
                    None,
                )
                .expect("supersede keeper");
            }
            mem.commit().expect("commit round");
            // `put_bytes_with_options` reports a WAL sequence number, not a frame
            // id; the URI is the stable handle.
            for uri in dead_uris {
                let id = mem.frame_by_uri(&uri).expect("dead blob by uri").id;
                mem.delete_frame(id).expect("tombstone dead blob");
            }
            mem.commit().expect("commit tombstone");
        }
    }

    let len_before = fs::metadata(&path).expect("stat before").len();

    // 2. Capture the expected post-vacuum state and assert the pre-condition:
    //    a multi-megabyte file whose live payload is a small fraction of it.
    let mut expected: Vec<(u64, Vec<u8>)> = Vec::new();
    {
        let mut mem = Memvid::open(&path).expect("open before vacuum");
        let stats = mem.stats().expect("stats before vacuum");
        assert!(
            len_before >= 2 * 1024 * 1024,
            "pre-condition: the inflated store must span at least 2 MiB to make \
             shrinkage unambiguous, got {len_before} bytes"
        );
        assert!(
            stats.payload_bytes > 0 && stats.payload_bytes * 8 <= len_before,
            "pre-condition: live payload must be a small fraction of the file, \
             live={} file={len_before}",
            stats.payload_bytes
        );
        for (id, _, _) in active_ranges(&mem, stats.frame_count) {
            expected.push((id, mem.frame_canonical_payload(id).expect("payload before")));
        }
        expected.sort_unstable_by_key(|(id, _)| *id);
        assert!(
            expected.len() >= keepers.len(),
            "pre-condition: the surviving frames must remain readable before the vacuum"
        );
    }

    // 3. Vacuum, then measure. This is the load-bearing assertion: a truncate
    //    that merely avoids growth is not the fix; the file must halve.
    {
        let mut mem = Memvid::open(&path).expect("open for vacuum");
        mem.vacuum().expect("vacuum");
    }
    let len_after = fs::metadata(&path).expect("stat after").len();
    eprintln!(
        "vacuum truncation: before={len_before} after={len_after} released={} ({}%)",
        len_before.saturating_sub(len_after),
        len_before.saturating_sub(len_after) * 100 / len_before.max(1)
    );
    assert!(
        len_after < len_before / 2,
        "vacuum must shrink the file to the compacted payload region, not grow or \
         hold it: before={len_before} bytes, after={len_after} bytes"
    );

    // 4. Reopen with a fresh handle and prove nothing referenced was cut off.
    let header_after = header_on_disk(&path);
    let wal_region_end = header_after
        .wal_offset
        .saturating_add(header_after.wal_size);
    assert!(
        wal_region_end <= len_after,
        "the WAL region must survive the truncation: region ends at \
         {wal_region_end}, file is {len_after} bytes"
    );
    assert!(
        header_after.footer_offset < len_after,
        "the footer must sit inside the truncated file: footer_offset={} len={len_after}",
        header_after.footer_offset
    );
    // The general form of the hazard, checked before the field-specific one: no
    // region the TOC still registers may point past the truncated end, and the
    // store's own verifier must agree the file is healthy.
    assert_no_manifest_is_stranded(&path, len_after, "immediately after vacuum", true);
    // The sketch track must be RELOCATED, not discarded: its entries are the
    // source of truth for candidate generation and `rebuild_indexes` does not
    // re-persist them. After vacuum the manifest must still be registered and,
    // per the walk above, address bytes the truncated file actually contains.
    let sketch_manifest = toc_on_disk(&path)
        .sketch_track
        .expect("a vacuum must relocate the sketch track, not discard it");
    assert!(
        sketch_manifest.bytes_length > 0,
        "the relocated sketch track must be non-empty, got offset={} length={}",
        sketch_manifest.bytes_offset,
        sketch_manifest.bytes_length
    );

    let mut mem = Memvid::open_read_only(&path).expect("reopen after vacuum");
    let stats_after = mem.stats().expect("stats after vacuum");
    assert_eq!(
        stats_after.active_frame_count,
        expected.len() as u64,
        "the vacuum must preserve every active frame"
    );

    let mut seen = Vec::new();
    for (id, offset, length) in active_ranges(&mem, stats_after.frame_count) {
        let end = offset
            .checked_add(length)
            .expect("frame payload range overflow");
        assert!(
            end <= len_after,
            "frame {id} payload range {offset}..{end} is outside the truncated \
             file of {len_after} bytes — truncation cut a still-referenced range"
        );
        let payload = mem
            .frame_canonical_payload(id)
            .expect("read payload after vacuum");
        let before = expected
            .iter()
            .find(|(expected_id, _)| *expected_id == id)
            .map(|(_, payload)| payload)
            .expect("active frame was readable before the vacuum");
        assert_eq!(
            &payload, before,
            "frame {id} payload changed across the vacuum/truncate round trip"
        );
        seen.push(id);
    }
    assert_eq!(
        seen.len(),
        expected.len(),
        "every active frame readable before the vacuum must be readable after it"
    );

    // A lexical index rebuilt into the truncated file must still answer.
    let results = mem
        .search(SearchRequest {
            query: "axolotl".to_string(),
            top_k: 10,
            snippet_chars: 200,
            uri: None,
            scope: None,
            cursor: None,
            #[cfg(feature = "temporal_track")]
            temporal: None,
            as_of_frame: None,
            as_of_ts: None,
            no_sketch: false,
            acl_context: None,
            acl_enforcement_mode: AclEnforcementMode::Audit,
        })
        .expect("lexical search after vacuum");
    assert!(
        results
            .hits
            .iter()
            .any(|hit| hit.uri == "mv2://keep/axolotl"),
        "lexical search must still find the surviving frame after truncation, \
         got {:?}",
        results.hits.iter().map(|hit| &hit.uri).collect::<Vec<_>>()
    );
    drop(mem);

    // 5. A commit after the vacuum must land inside the truncated file and
    //    survive its own reopen — a vacuum that leaves the file unable to accept
    //    the next write is not a fix.
    let appended_uri = "mv2://post-vacuum";
    {
        let mut mem = Memvid::open(&path).expect("reopen writable after vacuum");
        // `put_bytes` reports a WAL sequence number, not a frame id; the URI is
        // the stable handle for the frame the commit assigns.
        mem.put_bytes_with_options(
            b"post-vacuum payload written into the truncated file",
            PutOptions {
                uri: Some(appended_uri.to_string()),
                ..Default::default()
            },
        )
        .expect("put after vacuum");
        mem.commit().expect("commit after vacuum");
    }
    assert!(
        toc_on_disk(&path).sketch_track.is_some(),
        "the commit after a vacuum must keep the sketch track registered"
    );
    assert_no_manifest_is_stranded(
        &path,
        fs::metadata(&path)
            .expect("stat after post-vacuum commit")
            .len(),
        "after post-vacuum commit",
        false,
    );
    let mut mem = Memvid::open_read_only(&path).expect("reopen after post-vacuum commit");
    assert_eq!(
        mem.stats()
            .expect("stats after post-vacuum commit")
            .active_frame_count,
        expected.len() as u64 + 1,
        "the frame committed after the vacuum must survive a reopen"
    );
    let appended_id = mem
        .frame_by_uri(appended_uri)
        .expect("post-vacuum frame by uri")
        .id;
    assert_eq!(
        mem.frame_canonical_payload(appended_id)
            .expect("read post-vacuum payload"),
        b"post-vacuum payload written into the truncated file",
        "the frame committed after the vacuum must read back byte-identical"
    );
}
