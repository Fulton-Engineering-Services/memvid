//! Reproduction harness for the lexical-index write-path wedge
//! (FES/memvid-kb-rs issue #135).
//!
//! The service writes records that commit and embed fine but are lexically
//! invisible: a deterministic wedge in which committed records never become
//! findable through the embedded Tantivy index. These tests reproduce every
//! write shape the service exercises against the fork's own code, at the
//! option fidelity of memvid-kb-rs `1f72a5e`'s `record_options()`
//! (`src/api/records/frame.rs`): track/uri/`search_text = content`/optional
//! title/tags/`kb.*` extra_metadata, derived copies off, and `instant_index`
//! left at its default (`true`) — so every write takes the instant-index
//! path and every commit a full index rebuild.
//!
//! Phases (each an independent fixture, one tempdir each):
//!
//! - **P1** service shape: put + commit per record; the record's token must be
//!   findable after every commit, with the sketch pre-filter on (the service's
//!   `no_sketch: false`) and off (the issue's control shape).
//! - **P2** vacuum: the documented recovery must preserve every token.
//! - **P3** reopen: the service's long-lived-store shape must preserve every
//!   token across `drop` + `open`.
//! - **P4** supersede shape: successor put + `kb.superseded_by` metadata
//!   rewrite through the update path; the prior's token must stay findable and
//!   the rewritten frame must keep its `search_text`.
//! - **P5** batch shape: `instant_index: false` writes; the index must hold
//!   exactly one document per frame.
//! - **P6** batch-API shape: `commit_skip_indexes` batches + `finalize_indexes`;
//!   one document per frame after finalize.
//! - **P7** scale: P1-P3 at N=2000 (ignored by default; minutes of runtime).
//! - **P8** dead-state injection: the production dead state (persisted TOC
//!   with no lexical trace) constructed deliberately; `open` and `vacuum`
//!   must repair it.
//!
//! Every assertion failure prints the store's lexical state dump, so a red
//! run localizes the phase and the state transition that produced it.
//! Fixture scale is controlled by `LEX_WEDGE_N` (default 20); the harness
//! runs as N independent fixtures by repeating the test binary. The default
//! stays below the scale at which a **pre-existing, lex-unrelated** vacuum
//! layout bug fires: from ~48 service-shaped commits on, `vacuum` refuses
//! with `InvalidFrame { reason: "payload overlaps wal region" }` (deterministic
//! at frame 47, present at the base revision `b1c1af25`, index healthy at the
//! failure — `engine.num_docs == frames.active`). That bug is tracked as a
//! residual of FES/memvid-kb-rs#135, not fixed here; raising `LEX_WEDGE_N`
//! past it makes the P2/P7 vacuum steps fail for that reason, not for the
//! wedge.

use crate::search::TantivyEngine;
use crate::types::{AclEnforcementMode, FrameId, FrameStatus, SearchRequest};
use crate::{Memvid, PutOptions};
use std::collections::BTreeMap;
use tempfile::TempDir;

/// Track every fixture record lives under, mirroring the service's
/// `mv2://{track}/records/{id}` URI convention.
const TRACK: &str = "wedge";

/// Fixture scale. The issue's control ran 20 fixtures at service scale; the
/// env override lets one run trade scale for iterations. Stay below ~48: the
/// pre-existing vacuum layout bug (module docs) fires from there.
fn record_count() -> usize {
    std::env::var("LEX_WEDGE_N")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(20)
}

/// A token unique to record `index`, distinctive enough that a hit can only
/// have come from the frame this fixture wrote.
fn token(index: usize) -> String {
    format!("wedgetoken{index:06}")
}

/// A fresh store with the lexical index enabled, the shape every service
/// fixture starts from (`MemvidKb::enable_lex` before any write).
fn fixture(tag: &str) -> (TempDir, std::path::PathBuf, Memvid) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join(format!("{tag}.mv2"));
    let mut mem = Memvid::create(&path).unwrap();
    mem.enable_lex().unwrap();
    (dir, path, mem)
}

/// Write one record at the exact option fidelity of memvid-kb-rs
/// `record_options()`: `search_text` carries the content, derived copies are
/// off, `kb.*` provenance rides in `extra_metadata`, and `instant_index`
/// takes the given value (the service always leaves it at the default `true`;
/// `false` is the batch shape of P5/P6).
fn write_service_record(
    mem: &mut Memvid,
    id: &str,
    token: &str,
    derived_from: Option<&str>,
    instant_index: bool,
) -> String {
    let uri = format!("mv2://{TRACK}/records/{id}");
    let content = format!("{token} record body for {id}");
    let mut metadata = BTreeMap::new();
    metadata.insert("kb.kind".to_owned(), "record".to_owned());
    metadata.insert("kb.origin_actor".to_owned(), "lex-wedge-harness".to_owned());
    metadata.insert(
        "kb.captured_at".to_owned(),
        "2026-12-08T00:00:00Z".to_owned(),
    );
    if let Some(prior) = derived_from {
        metadata.insert("kb.derived_from".to_owned(), prior.to_owned());
    }
    let options = PutOptions {
        track: Some(TRACK.to_owned()),
        uri: Some(uri.clone()),
        title: Some(format!("record {id}")),
        search_text: Some(content.clone()),
        tags: vec!["probe".to_owned()],
        extra_metadata: metadata,
        auto_tag: false,
        extract_dates: false,
        extract_triplets: false,
        enable_embedding: false,
        instant_index,
        ..PutOptions::default()
    };
    mem.put_bytes_with_options(content.as_bytes(), options)
        .unwrap_or_else(|err| panic!("put {id}: {err}"));
    uri
}

/// Lexical rows for `token`: `(frame_id, uri)` per hit. `LexNotEnabled` is
/// the same shape as no hits (the store's lexical leg is off), any other
/// error is a real failure and panics — the integrity tests' `hits()` shape.
fn search_rows(
    mem: &mut Memvid,
    token: &str,
    no_sketch: bool,
    phase: &str,
) -> Vec<(FrameId, String)> {
    let response = match mem.search(SearchRequest {
        query: token.to_owned(),
        top_k: 50,
        snippet_chars: 200,
        uri: None,
        scope: None,
        cursor: None,
        #[cfg(feature = "temporal_track")]
        temporal: None,
        as_of_frame: None,
        as_of_ts: None,
        no_sketch,
        acl_context: None,
        acl_enforcement_mode: AclEnforcementMode::Audit,
    }) {
        Ok(response) => response,
        Err(crate::MemvidError::LexNotEnabled) => return Vec::new(),
        Err(err) => panic!(
            "search({token:?}) errored at {phase} (lex_enabled={}, tantivy={}): {err}",
            mem.lex_enabled,
            mem.tantivy.is_some(),
        ),
    };
    response
        .hits
        .into_iter()
        .map(|hit| (hit.frame_id, hit.uri))
        .collect()
}

/// Rows whose URI is exactly `uri`, de-duplicated by nothing: one per hit,
/// because upstream emits one hit per snippet slice.
fn rows_for_uri(rows: &[(FrameId, String)], uri: &str) -> Vec<FrameId> {
    rows.iter()
        .filter(|(_, row_uri)| row_uri == uri)
        .map(|(frame_id, _)| *frame_id)
        .collect()
}

/// Assert `token` resolves to exactly one row at `uri`, printing the state
/// dump on failure.
fn assert_findable(mem: &mut Memvid, token: &str, uri: &str, no_sketch: bool, phase: &str) {
    let rows = search_rows(mem, token, no_sketch, phase);
    let matched = rows_for_uri(&rows, uri);
    assert!(
        !matched.is_empty(),
        "{phase}: {token:?} did not resolve to {uri} (rows: {rows:?}, no_sketch={no_sketch})\n{}",
        state_dump(mem),
    );
    assert_eq!(
        matched.len(),
        1,
        "{phase}: {token:?} resolved to {} rows at {uri}, expected exactly 1 (rows: {rows:?})\n{}",
        matched.len(),
        state_dump(mem),
    );
}

/// The store's full lexical state, printed with every failure.
fn state_dump(mem: &Memvid) -> String {
    let active = mem
        .toc
        .frames
        .iter()
        .filter(|frame| frame.status == FrameStatus::Active)
        .count();
    let explicit_text = mem
        .toc
        .frames
        .iter()
        .filter(|frame| {
            frame.status == FrameStatus::Active
                && crate::memvid::lifecycle::search_text_is_present(frame.search_text.as_deref())
        })
        .count();
    let engine_docs = mem.tantivy.as_ref().map_or(0, TantivyEngine::num_docs);
    let storage_docs = mem
        .lex_storage
        .read()
        .map(|storage| storage.doc_count())
        .unwrap_or(0);
    format!(
        "state: lex_enabled={} catalog.lex_enabled={} tantivy_segments={} indexes.lex.is_some={} \
         indexes.lex_segments={} storage.doc_count={} engine.num_docs={} frames.total={} \
         frames.active={} frames.active_with_search_text={} ids_corrupt={} pending={}",
        mem.lex_enabled,
        mem.toc.segment_catalog.lex_enabled,
        mem.toc.segment_catalog.tantivy_segments.len(),
        mem.toc.indexes.lex.is_some(),
        mem.toc.indexes.lex_segments.len(),
        storage_docs,
        engine_docs,
        mem.toc.frames.len(),
        active,
        explicit_text,
        mem.tantivy_ids_corrupt,
        mem.tantivy_pending,
    )
}

/// Write `n` service-shaped records with a commit after each put (the
/// service's per-request commit shape), returning each record's `(token, uri)`.
fn write_service_shape_store(mem: &mut Memvid, n: usize, tag: &str) -> Vec<(String, String)> {
    let mut written = Vec::with_capacity(n);
    for index in 0..n {
        let token = token(index);
        let uri = write_service_record(mem, &format!("{tag}-{index}"), &token, None, true);
        mem.commit()
            .unwrap_or_else(|err| panic!("{tag}: commit {index}: {err}\n{}", state_dump(mem)));
        written.push((token, uri));
    }
    written
}

/// P1 — service shape: after every commit, the record just written is
/// findable exactly once, with the sketch pre-filter both on (the service's
/// `no_sketch: false`) and off (the issue's control shape).
#[test]
fn service_shape_records_are_findable_after_every_commit() {
    let n = record_count();
    let (_dir, _path, mut mem) = fixture("p1");
    let written = write_service_shape_store(&mut mem, n, "p1");
    for (index, (written_token, uri)) in written.into_iter().enumerate() {
        // Sanity: the stored token is the one searched for.
        debug_assert_eq!(written_token, token(index));
        for no_sketch in [false, true] {
            assert_findable(&mut mem, &written_token, &uri, no_sketch, "p1");
        }
    }
}

/// P2 — vacuum, the documented recovery, must preserve every written record.
///
/// Scale note: `vacuum` itself refuses from ~48 service-shaped commits on
/// with a pre-existing, lex-unrelated layout fault (`payload overlaps wal
/// region`, deterministic at frame 47, present at the base revision). Run
/// this phase below that scale; the wedge witness it carries is the
/// findability of every record across the documented recovery.
#[test]
fn vacuum_preserves_findability_of_every_service_record() {
    let n = record_count();
    let (_dir, _path, mut mem) = fixture("p2");
    let written = write_service_shape_store(&mut mem, n, "p2");
    mem.vacuum()
        .unwrap_or_else(|err| panic!("p2: vacuum: {err}\n{}", state_dump(&mem)));
    mem.commit()
        .unwrap_or_else(|err| panic!("p2: post-vacuum commit: {err}\n{}", state_dump(&mem)));
    for (written_token, uri) in &written {
        assert_findable(&mut mem, written_token, uri, false, "p2-after-vacuum");
    }
}

/// P3 — the service's long-lived-store shape: every written record survives
/// `drop` + `open`.
#[test]
fn reopen_preserves_findability_of_every_service_record() {
    let n = record_count();
    let (_dir, path, mut mem) = fixture("p3");
    let written = write_service_shape_store(&mut mem, n, "p3");
    drop(mem);
    let mut reopened = Memvid::open(&path).unwrap_or_else(|err| panic!("p3: open: {err}"));
    for (written_token, uri) in &written {
        assert_findable(&mut reopened, written_token, uri, false, "p3-after-reopen");
    }
    reopened
        .commit()
        .unwrap_or_else(|err| panic!("p3: post-reopen commit: {err}"));
}

/// P4 — the supersede shape: a successor at a new URI carrying
/// `kb.derived_from`, then the prior's metadata rewritten with
/// `kb.superseded_by` through the update path (the exact option merge of
/// memvid-kb-rs `set_frame_metadata_all`). The prior's token must stay
/// findable at the prior URI, and the rewritten frame must keep its
/// `search_text` — a wiped `search_text` here is mechanism W3.
#[test]
fn supersede_metadata_rewrite_keeps_the_priors_token_findable() {
    let (_dir, _path, mut mem) = fixture("p4");
    let prior_token = token(900_001);
    let prior_uri = write_service_record(&mut mem, "rec-prior", &prior_token, None, true);
    mem.commit().unwrap();
    assert_findable(&mut mem, &prior_token, &prior_uri, false, "p4-fixture");

    let successor_token = token(900_002);
    let successor_uri = write_service_record(
        &mut mem,
        "rec-succ",
        &successor_token,
        Some(&prior_uri),
        true,
    );
    mem.commit().unwrap();
    assert_findable(
        &mut mem,
        &successor_token,
        &successor_uri,
        false,
        "p4-successor",
    );

    // Mirror MemvidKb::set_frame_metadata_all: clone the existing tags and
    // extra_metadata, merge the new key, disable derived copies, update.
    let prior = mem.frame_by_uri(&prior_uri).unwrap();
    let mut options = PutOptions::default();
    options.tags.clone_from(&prior.tags);
    options.extra_metadata.clone_from(&prior.extra_metadata);
    options.extra_metadata.insert(
        "kb.superseded_by".to_owned(),
        "mv2://wedge/records/rec-succ".to_owned(),
    );
    options.auto_tag = false;
    options.extract_dates = false;
    options.extract_triplets = false;
    options.enable_embedding = false;
    mem.update_frame(prior.id, None, options, None)
        .unwrap_or_else(|err| panic!("p4: update_frame: {err}"));
    mem.commit()
        .unwrap_or_else(|err| panic!("p4: rewrite commit: {err}\n{}", state_dump(&mem)));

    // The prior's token must still resolve — at the prior URI, now carried by
    // the metadata-rewrite frame (the original prior is Superseded).
    assert_findable(
        &mut mem,
        &prior_token,
        &prior_uri,
        false,
        "p4-prior-after-rewrite",
    );
    // The rewritten frame must have kept its search_text; a None/blank here
    // is the W3 mechanism.
    let rewritten = mem.frame_by_uri(&prior_uri).unwrap();
    assert!(
        rewritten.status == FrameStatus::Active,
        "p4: frame at {prior_uri} is {:?}, expected Active\n{}",
        rewritten.status,
        state_dump(&mem),
    );
    assert!(
        crate::memvid::lifecycle::search_text_is_present(rewritten.search_text.as_deref()),
        "p4: the metadata rewrite dropped the prior's search_text (W3): {:?}\n{}",
        rewritten.search_text,
        state_dump(&mem),
    );
    // The successor stays findable through the rewrite.
    assert_findable(
        &mut mem,
        &successor_token,
        &successor_uri,
        false,
        "p4-successor-final",
    );
}

/// P5 — batch shape: `instant_index: false` writes committed once. The index
/// must hold exactly one document per frame; at the double-add site the delta
/// path and the incremental rebuild branch each add the inserted frames, and
/// `num_docs` witnesses 2× (mechanism W2).
#[test]
fn batch_shape_indexes_each_inserted_frame_exactly_once() {
    let n = record_count();
    let (_dir, _path, mut mem) = fixture("p5");
    let mut written = Vec::with_capacity(n);
    for index in 0..n {
        let written_token = token(index);
        let uri = write_service_record(
            &mut mem,
            &format!("p5-{index}"),
            &written_token,
            None,
            false,
        );
        written.push((written_token, uri));
    }
    mem.commit()
        .unwrap_or_else(|err| panic!("p5: commit: {err}\n{}", state_dump(&mem)));
    let docs = mem
        .tantivy
        .as_ref()
        .map(TantivyEngine::num_docs)
        .unwrap_or(0);
    assert_eq!(
        docs,
        u64::try_from(n).unwrap(),
        "p5: the batch shape indexed {} documents for {n} frames (double-add)\n{}",
        docs,
        state_dump(&mem),
    );
    for (written_token, uri) in &written {
        assert_findable(&mut mem, written_token, uri, false, "p5-after-commit");
    }
}

/// P6 — batch-API shape: `commit_skip_indexes` batches followed by
/// `finalize_indexes`. The service's own backfill is embedding-only, but this
/// is the fork's bulk-ingestion API and its index population must agree with
/// the frame table: one document per frame after finalize.
#[test]
fn batch_api_shape_finalizes_to_one_document_per_frame() {
    let n = record_count();
    let (_dir, _path, mut mem) = fixture("p6");
    let mut written = Vec::with_capacity(n);
    for chunk_start in (0..n).step_by(64) {
        for index in chunk_start..(chunk_start + 64).min(n) {
            let written_token = token(index);
            let uri = write_service_record(
                &mut mem,
                &format!("p6-{index}"),
                &written_token,
                None,
                false,
            );
            written.push((written_token, uri));
        }
        mem.commit_skip_indexes()
            .unwrap_or_else(|err| panic!("p6: commit_skip_indexes: {err}"));
    }
    mem.finalize_indexes()
        .unwrap_or_else(|err| panic!("p6: finalize_indexes: {err}\n{}", state_dump(&mem)));
    let docs = mem
        .tantivy
        .as_ref()
        .map(TantivyEngine::num_docs)
        .unwrap_or(0);
    assert_eq!(
        docs,
        u64::try_from(n).unwrap(),
        "p6: finalize produced {} documents for {n} frames\n{}",
        docs,
        state_dump(&mem),
    );
    for (written_token, uri) in &written {
        assert_findable(&mut mem, written_token, uri, false, "p6-after-finalize");
    }
}

/// P7 — scale: P1-P3 at N=2000, exercising WAL growth, checkpoints and
/// segment accumulation across thousands of full rebuilds. Ignored by
/// default (minutes of runtime); run explicitly with the suite.
///
/// The vacuum step is expected to fail on the pre-existing layout fault
/// (module docs) at this scale; the P1/P3 findability assertions are the
/// wedge-relevant ones.
#[test]
#[ignore = "scale probe: minutes of runtime (O(N^2) doc adds at N=2000)"]
fn scale_service_shape_at_two_thousand_records() {
    let n = std::env::var("LEX_WEDGE_SCALE_N")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2000);
    let (_dir, path, mut mem) = fixture("p7");
    let written = write_service_shape_store(&mut mem, n, "p7");
    for (written_token, uri) in &written {
        assert_findable(&mut mem, written_token, uri, false, "p7-service-shape");
    }
    mem.vacuum()
        .unwrap_or_else(|err| panic!("p7: vacuum: {err}\n{}", state_dump(&mem)));
    for (written_token, uri) in &written {
        assert_findable(&mut mem, written_token, uri, false, "p7-after-vacuum");
    }
    drop(mem);
    let mut reopened = Memvid::open(&path).unwrap();
    for (written_token, uri) in &written {
        assert_findable(&mut reopened, written_token, uri, false, "p7-after-reopen");
    }
}

/// P8 — the production dead state, constructed deliberately: a healthy
/// store whose persisted lexical advertising is cleared (catalog segments,
/// lex manifest, lex segments, catalog flag), committed, reopened. The
/// reopened store must answer searches — `open` repairs it from the frames —
/// and `vacuum`, the documented recovery, must repair it too. At the wedge
/// site both repairs are skipped: the lex block of every rebuild is gated on
/// `lex_enabled`, which the dead TOC re-derives as false forever.
#[test]
fn dead_lex_state_is_repaired_by_open_and_vacuum() {
    let n = 10;
    let (_dir, path, mut mem) = fixture("p8");
    let written = write_service_shape_store(&mut mem, n, "p8");
    assert_findable(&mut mem, &written[0].0, &written[0].1, false, "p8-fixture");

    // Inject the dead state: no lexical trace anywhere, in-process or
    // persisted. `dirty` forces the commit to rewrite the TOC with it.
    mem.toc.segment_catalog.tantivy_segments.clear();
    mem.toc.indexes.lex = None;
    mem.toc.indexes.lex_segments.clear();
    mem.toc.segment_catalog.lex_enabled = false;
    mem.lex_enabled = false;
    mem.tantivy = None;
    mem.tantivy_ids_corrupt = false;
    mem.tantivy_pending = false;
    mem.dirty = true;
    mem.commit()
        .unwrap_or_else(|err| panic!("p8: dead-state commit: {err}\n{}", state_dump(&mem)));

    // The persisted dead state, reopened: the service's shape after a
    // restart. Searches must work — the store has frames with text to index.
    drop(mem);
    let mut reopened = Memvid::open(&path).unwrap();
    for (written_token, uri) in &written {
        assert_findable(&mut reopened, written_token, uri, false, "p8-after-open");
    }
    // A commit on the repaired store must succeed and stay repaired.
    reopened
        .commit()
        .unwrap_or_else(|err| panic!("p8: post-open commit: {err}\n{}", state_dump(&reopened)));
    for (written_token, uri) in &written {
        assert_findable(&mut reopened, written_token, uri, false, "p8-after-commit");
    }

    // The in-process variant: dead state without a restart. `vacuum` is the
    // documented recovery (its own doc comments promise the rebuild); the
    // lex block gated on `lex_enabled` is what breaks that promise today.
    let (_dir2, path2, mut fresh) = fixture("p8-vacuum");
    let written2 = write_service_shape_store(&mut fresh, n, "p8v");
    fresh.toc.segment_catalog.tantivy_segments.clear();
    fresh.toc.indexes.lex = None;
    fresh.toc.indexes.lex_segments.clear();
    fresh.toc.segment_catalog.lex_enabled = false;
    fresh.lex_enabled = false;
    fresh.tantivy = None;
    fresh.tantivy_ids_corrupt = false;
    fresh.tantivy_pending = false;
    fresh.dirty = true;
    fresh
        .commit()
        .unwrap_or_else(|err| panic!("p8v: dead-state commit: {err}\n{}", state_dump(&fresh)));
    fresh
        .vacuum()
        .unwrap_or_else(|err| panic!("p8v: vacuum: {err}\n{}", state_dump(&fresh)));
    for (written_token, uri) in &written2 {
        assert_findable(&mut fresh, written_token, uri, false, "p8v-after-vacuum");
    }
    // The repair must survive a reopen too.
    drop(fresh);
    let mut reopened2 = Memvid::open(&path2).unwrap();
    for (written_token, uri) in &written2 {
        assert_findable(
            &mut reopened2,
            written_token,
            uri,
            false,
            "p8v-after-reopen",
        );
    }
}
