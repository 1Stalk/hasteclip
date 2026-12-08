//! Fast, codec-agnostic box-level MP4/MOV concatenator for rolling Long Clip
//! segments.
//!
//! Instead of spawning `ffmpeg -f concat` (which demuxes and re-interleaves
//! tens of millions of `AVPacket`s into RAM), this module:
//! 1. Scans only each segment's top-level headers (`ftyp`, `mdat` spans, `moov`)
//!    without touching media payloads.
//! 2. Bulk-copies raw `mdat` byte spans sequentially into one contiguous output
//!    `mdat` box using a reusable 8 MB buffer and OS sequential-read hints,
//!    updating progress and checking cancellation after every chunk.
//! 3. Remaps chunk offsets (`co64`/`stco`), merges RLE sample timing tables
//!    (`stts`/`ctts`), shifts sync samples (`stss`), and writes one clean
//!    combined `moov` box at EOF—preserving `ftyp` and each track's `stsd`
//!    verbatim so H.264, AV1, MP4, MOV, Windows, macOS, and Linux all work
//!    identically.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use anyhow::{Context, Result, bail, ensure};

/// Movie timescale for combined `mvhd` / `tkhd` / `elst` (milliseconds).
const MOVIE_TS: u32 = 1000;
/// Reusable sequential copy buffer size (8 MB).
const COPY_BUF_BYTES: usize = 8 * 1024 * 1024;

pub const PHASE_PREPARING: u8 = 0;
pub const PHASE_COPYING: u8 = 1;
pub const PHASE_FINALIZING: u8 = 2;

/// Error returned when a long-clip save is cancelled by the user.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("save cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Shared atomic progress and cancellation state for an in-flight stitch.
pub struct StitchProgress {
    pub bytes_done: AtomicU64,
    pub bytes_total: AtomicU64,
    pub phase: AtomicU8,
    pub cancelled: AtomicBool,
}

impl Default for StitchProgress {
    fn default() -> Self {
        Self {
            bytes_done: AtomicU64::new(0),
            bytes_total: AtomicU64::new(0),
            phase: AtomicU8::new(PHASE_PREPARING),
            cancelled: AtomicBool::new(false),
        }
    }
}

impl StitchProgress {
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

/// One finalized segment file to include in the stitched clip.
///
/// `keep_alive` keeps the underlying `SegmentFile` alive on disk until this
/// segment's `mdat` bytes have been copied, after which dropping `InputSegment`
/// immediately frees disk space if the rolling buffer has already pruned it.
pub struct InputSegment {
    pub path: PathBuf,
    #[allow(dead_code)]
    pub keep_alive: Option<Arc<dyn Send + Sync>>,
}

/// Concatenate `segments` into a single standard MP4/MOV at `out`.
pub fn stitch(
    out: &Path,
    segments: Vec<InputSegment>,
    audio_titles: &[String],
    comment: &str,
    progress: &StitchProgress,
) -> Result<()> {
    ensure!(!segments.is_empty(), "no segments to stitch");
    progress.phase.store(PHASE_PREPARING, Ordering::Relaxed);

    // Phase 1: parse only ftyp, mdat spans, and moov from every segment.
    let mut parsed = Vec::with_capacity(segments.len());
    let mut total_mdat_bytes: u64 = 0;
    for seg in segments {
        if progress.is_cancelled() {
            return Err(Cancelled.into());
        }
        let info = parse_segment(seg.path.as_path()).with_context(|| format!("couldn't read segment {}", seg.path.display()))?;
        if info.tracks.is_empty() || info.tracks.iter().all(|t| t.sizes.is_empty()) {
            continue;
        }
        total_mdat_bytes += info.mdat_spans.iter().map(|s| s.len).sum::<u64>();
        parsed.push((seg, info));
    }
    ensure!(!parsed.is_empty(), "no media samples found in segments");

    // Validate track layout matches segment 0 across all segments.
    let first_ftyp = parsed[0].1.ftyp.clone();
    let mut out_tracks: Vec<OutTrack> = Vec::with_capacity(parsed[0].1.tracks.len());
    for (idx, t) in parsed[0].1.tracks.iter().enumerate() {
        out_tracks.push(OutTrack {
            id: idx as u32 + 1,
            handler: t.handler,
            timescale: t.timescale,
            width_fixed: t.width_fixed,
            height_fixed: t.height_fixed,
            stsd: t.stsd.clone(),
            empty_edit_ms: t.empty_edit_ms,
            media_start: t.media_start,
            sizes: Vec::new(),
            stts: Vec::new(),
            ctts: Vec::new(),
            ctts_version: t.ctts_version,
            has_ctts: t.ctts.is_some(),
            syncs: Vec::new(),
            chunks: Vec::new(),
            media_duration: 0,
        });
    }
    for (seg, info) in &parsed[1..] {
        ensure!(
            info.tracks.len() == out_tracks.len()
                && info.tracks.iter().zip(&out_tracks).all(|(a, b)| a.handler == b.handler && a.timescale == b.timescale),
            "segment {} has an incompatible track layout",
            seg.path.display()
        );
    }

    progress.bytes_total.store(total_mdat_bytes, Ordering::Relaxed);
    progress.bytes_done.store(0, Ordering::Relaxed);
    progress.phase.store(PHASE_COPYING, Ordering::Relaxed);

    // Ensure partial output is cleaned up on error or cancellation.
    struct Cleanup<'a> {
        path: &'a Path,
        armed: bool,
    }
    impl Drop for Cleanup<'_> {
        fn drop(&mut self) {
            if self.armed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }
    let mut cleanup = Cleanup { path: out, armed: true };

    let mut out_file = File::create(out).with_context(|| format!("can't create {}", out.display()))?;
    out_file.write_all(&first_ftyp)?;
    let mdat_box_start = first_ftyp.len() as u64;
    // 16-byte extended-size mdat header (supports > 4 GB seamlessly).
    out_file.write_all(&1u32.to_be_bytes())?;
    out_file.write_all(b"mdat")?;
    out_file.write_all(&0u64.to_be_bytes())?;
    let mut out_pos = mdat_box_start + 16;

    // Phase 2: bulk-copy raw mdat spans sequentially in 8 MB chunks.
    let mut copy_buf = vec![0u8; COPY_BUF_BYTES];
    let mut span_map: Vec<(u64, u64, u64)> = Vec::new(); // (src_start, src_end, dst_start)

    for (seg, info) in parsed {
        if progress.is_cancelled() {
            drop(out_file);
            return Err(Cancelled.into());
        }
        let mut src_file = open_sequential(&seg.path).with_context(|| format!("couldn't open {}", seg.path.display()))?;
        span_map.clear();

        for span in &info.mdat_spans {
            if span.len == 0 {
                continue;
            }
            src_file.seek(SeekFrom::Start(span.start))?;
            let dst_start = out_pos;
            let mut remaining = span.len;
            while remaining > 0 {
                if progress.is_cancelled() {
                    drop(src_file);
                    drop(out_file);
                    return Err(Cancelled.into());
                }
                let want = (remaining as usize).min(copy_buf.len());
                let n = src_file.read(&mut copy_buf[..want])?;
                if n == 0 {
                    bail!("unexpected EOF while copying {}", seg.path.display());
                }
                out_file.write_all(&copy_buf[..n])?;
                out_pos += n as u64;
                remaining -= n as u64;
                progress.bytes_done.fetch_add(n as u64, Ordering::Relaxed);
            }
            span_map.push((span.start, span.start + span.len, dst_start));
        }

        advise_dontneed(&src_file);
        drop(src_file);

        // Merge sample tables from this segment into combined tracks.
        for (out_t, seg_t) in out_tracks.iter_mut().zip(info.tracks) {
            let base_samples = out_t.sizes.len() as u32;
            let seg_samples = seg_t.sizes.len() as u32;
            if seg_samples == 0 {
                continue;
            }

            // Remap chunk offsets from segment mdat spans to output mdat offset.
            out_t.chunks.reserve(seg_t.chunks.len());
            for (old_off, count) in seg_t.chunks {
                let Some(new_off) = span_map
                    .iter()
                    .find(|&&(s, e, _)| old_off >= s && old_off < e)
                    .map(|&(s, _, d)| old_off - s + d)
                else {
                    bail!("chunk offset {old_off} outside mdat in {}", seg.path.display());
                };
                out_t.chunks.push((new_off, count));
            }

            out_t.sizes.extend_from_slice(&seg_t.sizes);

            for (n, delta) in seg_t.stts {
                push_rle(&mut out_t.stts, n, delta);
                out_t.media_duration += u64::from(n) * u64::from(delta);
            }

            match (out_t.has_ctts, seg_t.ctts) {
                (true, Some(runs)) => {
                    for (n, off) in runs {
                        push_rle(&mut out_t.ctts, n, off);
                    }
                }
                (true, None) => {
                    push_rle(&mut out_t.ctts, seg_samples, 0);
                }
                (false, Some(runs)) => {
                    out_t.has_ctts = true;
                    out_t.ctts_version = seg_t.ctts_version;
                    if base_samples > 0 {
                        push_rle(&mut out_t.ctts, base_samples, 0);
                    }
                    for (n, off) in runs {
                        push_rle(&mut out_t.ctts, n, off);
                    }
                }
                (false, None) => {}
            }

            if out_t.handler == *b"vide" {
                match seg_t.syncs {
                    Some(syncs) => {
                        out_t.syncs.reserve(syncs.len());
                        for s in syncs {
                            out_t.syncs.push(base_samples + s);
                        }
                    }
                    None => {
                        out_t.syncs.reserve(seg_samples as usize);
                        for i in 1..=seg_samples {
                            out_t.syncs.push(base_samples + i);
                        }
                    }
                }
            }
        }

        // Release this segment's keep-alive handle immediately so pruned files
        // can be reclaimed by the OS while remaining segments finish copying.
        drop(seg);
    }

    if progress.is_cancelled() {
        drop(out_file);
        return Err(Cancelled.into());
    }

    // Phase 3: patch mdat extended size and write one combined moov box at EOF.
    progress.phase.store(PHASE_FINALIZING, Ordering::Relaxed);
    let mdat_box_size = out_pos - mdat_box_start;
    out_file.seek(SeekFrom::Start(mdat_box_start + 8))?;
    out_file.write_all(&mdat_box_size.to_be_bytes())?;
    out_file.seek(SeekFrom::Start(out_pos))?;

    let moov = build_moov(&out_tracks, audio_titles, comment);
    {
        let mut w = BufWriter::with_capacity(2 << 20, &mut out_file);
        w.write_all(&moov)?;
        w.flush()?;
    }
    out_file.sync_data()?;

    cleanup.armed = false;
    Ok(())
}

/// Copy a single file with 8 MB buffering, progress updates, and cancellation.
pub fn copy_with_progress(src: &Path, dst: &Path, progress: &StitchProgress) -> Result<()> {
    progress.phase.store(PHASE_COPYING, Ordering::Relaxed);
    let len = std::fs::metadata(src)?.len();
    progress.bytes_total.store(len, Ordering::Relaxed);
    progress.bytes_done.store(0, Ordering::Relaxed);

    let mut src_file = open_sequential(src)?;
    let mut dst_file = File::create(dst)?;
    let mut buf = vec![0u8; COPY_BUF_BYTES];
    loop {
        if progress.is_cancelled() {
            drop(dst_file);
            let _ = std::fs::remove_file(dst);
            return Err(Cancelled.into());
        }
        let n = src_file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        dst_file.write_all(&buf[..n])?;
        progress.bytes_done.fetch_add(n as u64, Ordering::Relaxed);
    }
    progress.phase.store(PHASE_FINALIZING, Ordering::Relaxed);
    dst_file.sync_data()?;
    advise_dontneed(&src_file);
    Ok(())
}

// ---------------------------------------------------------------------------
// OS sequential I/O helpers
// ---------------------------------------------------------------------------

fn open_sequential(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
        opts.custom_flags(FILE_FLAG_SEQUENTIAL_SCAN);
    }
    let file = opts.open(path)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid file descriptor owned by `file`.
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid file descriptor owned by `file`; F_RDAHEAD enables sequential read-ahead.
        unsafe {
            libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 1);
        }
    }
    Ok(file)
}

#[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
fn advise_dontneed(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid file descriptor owned by `file`; hints kernel to drop copied pages from cache.
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
}

// ---------------------------------------------------------------------------
// Segment parsing (headers only)
// ---------------------------------------------------------------------------

struct MdatSpan {
    start: u64,
    len: u64,
}

struct ParsedSegment {
    ftyp: Vec<u8>,
    mdat_spans: Vec<MdatSpan>,
    tracks: Vec<ParsedTrack>,
}

struct ParsedTrack {
    handler: [u8; 4],
    timescale: u32,
    width_fixed: u32,
    height_fixed: u32,
    stsd: Vec<u8>,
    empty_edit_ms: u64,
    media_start: u64,
    sizes: Vec<u32>,
    stts: Vec<(u32, u32)>,
    ctts: Option<Vec<(u32, u32)>>,
    ctts_version: u8,
    syncs: Option<Vec<u32>>,
    chunks: Vec<(u64, u32)>,
}

fn parse_segment(path: &Path) -> Result<ParsedSegment> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    let mut ftyp = None;
    let mut mdat_spans = Vec::new();
    let mut moov = None;

    let mut at = 0u64;
    while at + 8 <= file_len {
        f.seek(SeekFrom::Start(at))?;
        let mut h = [0u8; 16];
        f.read_exact(&mut h[..8])?;
        let mut size = be32(&h[..4]) as u64;
        let mut header = 8u64;
        if size == 1 {
            f.read_exact(&mut h[8..16])?;
            size = be64(&h[8..16]);
            header = 16;
        } else if size == 0 {
            size = file_len - at;
        }
        ensure!(size >= header && at + size <= file_len, "corrupt top-level box at {at}");
        let kind: [u8; 4] = h[4..8].try_into().unwrap();
        match &kind {
            b"ftyp" => {
                let mut raw = vec![0u8; size as usize];
                f.seek(SeekFrom::Start(at))?;
                f.read_exact(&mut raw)?;
                ftyp = Some(raw);
            }
            b"mdat" => {
                mdat_spans.push(MdatSpan { start: at + header, len: size - header });
            }
            b"moov" => {
                let mut body = vec![0u8; (size - header) as usize];
                f.read_exact(&mut body)?;
                moov = Some(body);
            }
            _ => {}
        }
        at += size;
    }

    let ftyp = ftyp.context("missing ftyp box")?;
    let moov = moov.context("missing moov box")?;
    let mvhd_ts = child(&moov, b"mvhd")
        .and_then(|m| {
            let ver = *m.first()?;
            if ver == 1 { m.get(20..24).map(be32) } else { m.get(12..16).map(be32) }
        })
        .filter(|&ts| ts > 0)
        .unwrap_or(MOVIE_TS);

    let mut tracks = Vec::new();
    for trak in children(&moov, b"trak") {
        if let Some(t) = parse_trak(trak, mvhd_ts)? {
            tracks.push(t);
        }
    }

    Ok(ParsedSegment { ftyp, mdat_spans, tracks })
}

fn parse_trak(trak: &[u8], mvhd_ts: u32) -> Result<Option<ParsedTrack>> {
    let mdia = child(trak, b"mdia").context("missing mdia")?;
    let hdlr = child(mdia, b"hdlr").context("missing hdlr")?;
    ensure!(hdlr.len() >= 12, "short hdlr");
    let handler: [u8; 4] = hdlr[8..12].try_into().unwrap();
    if handler != *b"vide" && handler != *b"soun" {
        return Ok(None);
    }

    let tkhd = child(trak, b"tkhd").context("missing tkhd")?;
    let (width_fixed, height_fixed) = if !tkhd.is_empty() && tkhd[0] == 1 {
        ensure!(tkhd.len() >= 96, "short tkhd v1");
        (be32(&tkhd[88..92]), be32(&tkhd[92..96]))
    } else {
        ensure!(tkhd.len() >= 84, "short tkhd v0");
        (be32(&tkhd[76..80]), be32(&tkhd[80..84]))
    };

    let (empty_edit_ms, media_start) = parse_elst(trak, mvhd_ts);

    let mdhd = child(mdia, b"mdhd").context("missing mdhd")?;
    let timescale = if !mdhd.is_empty() && mdhd[0] == 1 {
        ensure!(mdhd.len() >= 24, "short mdhd v1");
        be32(&mdhd[20..24])
    } else {
        ensure!(mdhd.len() >= 16, "short mdhd v0");
        be32(&mdhd[12..16])
    };
    ensure!(timescale > 0, "zero track timescale");

    let stbl = child(mdia, b"minf").and_then(|m| child(m, b"stbl")).context("missing stbl")?;
    let stsd = child_full(stbl, b"stsd").context("missing stsd")?.to_vec();

    let stsz = child(stbl, b"stsz").context("missing stsz")?;
    ensure!(stsz.len() >= 12, "short stsz");
    let fixed_size = be32(&stsz[4..8]);
    let sample_count = be32(&stsz[8..12]) as usize;
    let sizes = if fixed_size != 0 {
        vec![fixed_size; sample_count]
    } else {
        ensure!(stsz.len() >= 12 + sample_count * 4, "truncated stsz");
        (0..sample_count).map(|i| be32(&stsz[12 + i * 4..16 + i * 4])).collect()
    };

    let stts_box = child(stbl, b"stts").context("missing stts")?;
    ensure!(stts_box.len() >= 8, "short stts");
    let stts_entries = be32(&stts_box[4..8]) as usize;
    ensure!(stts_box.len() >= 8 + stts_entries * 8, "truncated stts");
    let mut stts = Vec::with_capacity(stts_entries);
    for i in 0..stts_entries {
        let count = be32(&stts_box[8 + i * 8..12 + i * 8]);
        let delta = be32(&stts_box[12 + i * 8..16 + i * 8]);
        if count > 0 {
            push_rle(&mut stts, count, delta);
        }
    }

    let (ctts, ctts_version) = if let Some(ctts_box) = child(stbl, b"ctts") {
        ensure!(ctts_box.len() >= 8, "short ctts");
        let ver = ctts_box[0];
        let entries = be32(&ctts_box[4..8]) as usize;
        ensure!(ctts_box.len() >= 8 + entries * 8, "truncated ctts");
        let mut runs = Vec::with_capacity(entries);
        for i in 0..entries {
            let count = be32(&ctts_box[8 + i * 8..12 + i * 8]);
            let off = be32(&ctts_box[12 + i * 8..16 + i * 8]);
            if count > 0 {
                push_rle(&mut runs, count, off);
            }
        }
        (Some(runs), ver)
    } else {
        (None, 0)
    };

    let syncs = if let Some(stss_box) = child(stbl, b"stss") {
        ensure!(stss_box.len() >= 8, "short stss");
        let count = be32(&stss_box[4..8]) as usize;
        ensure!(stss_box.len() >= 8 + count * 4, "truncated stss");
        Some((0..count).map(|i| be32(&stss_box[8 + i * 4..12 + i * 4])).collect())
    } else {
        None
    };

    // Expand stsc + stco/co64 in O(chunks + runs) linear time.
    let offsets: Vec<u64> = if let Some(stco) = child(stbl, b"stco") {
        ensure!(stco.len() >= 8, "short stco");
        let count = be32(&stco[4..8]) as usize;
        ensure!(stco.len() >= 8 + count * 4, "truncated stco");
        (0..count).map(|i| be32(&stco[8 + i * 4..12 + i * 4]) as u64).collect()
    } else {
        let co64 = child(stbl, b"co64").context("missing stco/co64")?;
        ensure!(co64.len() >= 8, "short co64");
        let count = be32(&co64[4..8]) as usize;
        ensure!(co64.len() >= 8 + count * 8, "truncated co64");
        (0..count).map(|i| be64(&co64[8 + i * 8..16 + i * 8])).collect()
    };

    let stsc = child(stbl, b"stsc").context("missing stsc")?;
    ensure!(stsc.len() >= 8, "short stsc");
    let run_count = be32(&stsc[4..8]) as usize;
    ensure!(stsc.len() >= 8 + run_count * 12, "truncated stsc");
    let runs: Vec<(u32, u32)> = (0..run_count)
        .map(|i| (be32(&stsc[8 + i * 12..12 + i * 12]), be32(&stsc[12 + i * 12..16 + i * 12])))
        .collect();

    let mut chunks = Vec::with_capacity(offsets.len());
    let mut run_idx = 0usize;
    let mut remaining = sample_count as u32;
    for (ci, &off) in offsets.iter().enumerate() {
        if remaining == 0 {
            break;
        }
        let chunk_num = ci as u32 + 1;
        while run_idx + 1 < runs.len() && runs[run_idx + 1].0 <= chunk_num {
            run_idx += 1;
        }
        let n = runs.get(run_idx).filter(|r| r.0 <= chunk_num).map_or(0, |r| r.1).min(remaining);
        if n > 0 {
            chunks.push((off, n));
            remaining -= n;
        }
    }
    ensure!(remaining == 0, "stsc/stco covers {} samples, expected {}", sample_count as u32 - remaining, sample_count);

    Ok(Some(ParsedTrack {
        handler,
        timescale,
        width_fixed,
        height_fixed,
        stsd,
        empty_edit_ms,
        media_start,
        sizes,
        stts,
        ctts,
        ctts_version,
        syncs,
        chunks,
    }))
}

fn parse_elst(trak: &[u8], mvhd_ts: u32) -> (u64, u64) {
    let Some(elst) = child(trak, b"edts").and_then(|e| child(e, b"elst")) else {
        return (0, 0);
    };
    if elst.len() < 8 {
        return (0, 0);
    }
    let ver = elst[0];
    let count = be32(&elst[4..8]) as usize;
    let mut empty_edit_ms = 0u64;
    let mut media_start = 0u64;
    for i in 0..count {
        let (dur, media_time) = if ver == 1 {
            let at = 8 + i * 20;
            if at + 20 > elst.len() {
                break;
            }
            (be64(&elst[at..at + 8]), be64(&elst[at + 8..at + 16]) as i64)
        } else {
            let at = 8 + i * 12;
            if at + 12 > elst.len() {
                break;
            }
            (be32(&elst[at..at + 4]) as u64, be32(&elst[at + 4..at + 8]) as i32 as i64)
        };
        if media_time < 0 {
            empty_edit_ms += dur * u64::from(MOVIE_TS) / u64::from(mvhd_ts.max(1));
        } else {
            media_start = media_time as u64;
            break;
        }
    }
    (empty_edit_ms, media_start)
}

// ---------------------------------------------------------------------------
// Combined moov construction (single-allocation in-place box writer)
// ---------------------------------------------------------------------------

struct OutTrack {
    id: u32,
    handler: [u8; 4],
    timescale: u32,
    width_fixed: u32,
    height_fixed: u32,
    stsd: Vec<u8>,
    empty_edit_ms: u64,
    media_start: u64,
    sizes: Vec<u32>,
    stts: Vec<(u32, u32)>,
    ctts: Vec<(u32, u32)>,
    ctts_version: u8,
    has_ctts: bool,
    syncs: Vec<u32>,
    chunks: Vec<(u64, u32)>,
    media_duration: u64,
}

impl OutTrack {
    fn movie_duration(&self) -> u64 {
        let media_ms = self.media_duration * u64::from(MOVIE_TS) / u64::from(self.timescale.max(1));
        self.empty_edit_ms + media_ms
    }
}

fn build_moov(tracks: &[OutTrack], audio_titles: &[String], comment: &str) -> Vec<u8> {
    let est_size: usize = tracks
        .iter()
        .map(|t| t.sizes.len() * 4 + t.chunks.len() * 8 + t.stts.len() * 8 + t.ctts.len() * 8 + t.syncs.len() * 4 + 1024)
        .sum::<usize>()
        + 4096;
    let mut out = Vec::with_capacity(est_size);
    let movie_dur = tracks.iter().map(OutTrack::movie_duration).max().unwrap_or(0);
    let next_track = tracks.len() as u32 + 1;

    put_box(&mut out, b"moov", |b| {
        write_mvhd(b, movie_dur, next_track);
        let mut audio_idx = 0usize;
        for t in tracks {
            let name = if t.handler == *b"vide" {
                "Video"
            } else {
                let title = audio_titles.get(audio_idx).map(String::as_str).unwrap_or("Audio");
                audio_idx += 1;
                title
            };
            let first_audio = t.handler == *b"soun" && audio_idx == 1;
            write_trak(b, t, name, first_audio);
        }
        if !comment.is_empty() {
            write_udta_comment(b, comment);
        }
    });
    out
}

fn write_mvhd(out: &mut Vec<u8>, duration: u64, next_track: u32) {
    let long = duration > u32::MAX as u64;
    put_full_box(out, b"mvhd", long as u8, 0, |b| {
        if long {
            put_u64(b, 0);
            put_u64(b, 0);
            put_u32(b, MOVIE_TS);
            put_u64(b, duration);
        } else {
            put_u32(b, 0);
            put_u32(b, 0);
            put_u32(b, MOVIE_TS);
            put_u32(b, duration as u32);
        }
        put_u32(b, 0x0001_0000); // rate 1.0
        put_u16(b, 0x0100); // volume 1.0
        b.extend_from_slice(&[0; 10]);
        put_matrix(b);
        b.extend_from_slice(&[0; 24]);
        put_u32(b, next_track);
    });
}

fn write_trak(out: &mut Vec<u8>, t: &OutTrack, name: &str, first_audio: bool) {
    let video = t.handler == *b"vide";
    let movie_dur = t.movie_duration();
    let long_movie = movie_dur > u32::MAX as u64;
    let flags = if video || first_audio { 3 } else { 2 };

    put_box(out, b"trak", |b| {
        put_full_box(b, b"tkhd", long_movie as u8, flags, |tkhd| {
            if long_movie {
                put_u64(tkhd, 0);
                put_u64(tkhd, 0);
                put_u32(tkhd, t.id);
                put_u32(tkhd, 0);
                put_u64(tkhd, movie_dur);
            } else {
                put_u32(tkhd, 0);
                put_u32(tkhd, 0);
                put_u32(tkhd, t.id);
                put_u32(tkhd, 0);
                put_u32(tkhd, movie_dur as u32);
            }
            put_u64(tkhd, 0);
            put_u16(tkhd, 0); // layer
            put_u16(tkhd, if video { 0 } else { 1 }); // alternate group: audio tracks mutually exclusive
            put_u16(tkhd, if video { 0 } else { 0x0100 });
            put_u16(tkhd, 0);
            put_matrix(tkhd);
            put_u32(tkhd, if video { t.width_fixed } else { 0 });
            put_u32(tkhd, if video { t.height_fixed } else { 0 });
        });

        // Preserve initial edit list (audio start offset or video B-frame reorder shift).
        if t.empty_edit_ms > 0 || t.media_start > 0 {
            let play_dur = movie_dur.saturating_sub(t.empty_edit_ms);
            let long_elst = t.empty_edit_ms > u32::MAX as u64 || play_dur > u32::MAX as u64 || t.media_start > i32::MAX as u64;
            put_box(b, b"edts", |edts| {
                put_full_box(edts, b"elst", long_elst as u8, 0, |elst| {
                    let count = if t.empty_edit_ms > 0 { 2u32 } else { 1u32 };
                    put_u32(elst, count);
                    if t.empty_edit_ms > 0 {
                        if long_elst {
                            put_u64(elst, t.empty_edit_ms);
                            put_u64(elst, u64::MAX);
                        } else {
                            put_u32(elst, t.empty_edit_ms as u32);
                            put_u32(elst, u32::MAX);
                        }
                        put_u32(elst, 0x0001_0000);
                    }
                    if long_elst {
                        put_u64(elst, play_dur);
                        put_u64(elst, t.media_start);
                    } else {
                        put_u32(elst, play_dur as u32);
                        put_u32(elst, t.media_start as u32);
                    }
                    put_u32(elst, 0x0001_0000);
                });
            });
        }

        put_box(b, b"mdia", |mdia| {
            let long_media = t.media_duration > u32::MAX as u64;
            put_full_box(mdia, b"mdhd", long_media as u8, 0, |mdhd| {
                if long_media {
                    put_u64(mdhd, 0);
                    put_u64(mdhd, 0);
                    put_u32(mdhd, t.timescale);
                    put_u64(mdhd, t.media_duration);
                } else {
                    put_u32(mdhd, 0);
                    put_u32(mdhd, 0);
                    put_u32(mdhd, t.timescale);
                    put_u32(mdhd, t.media_duration as u32);
                }
                put_u16(mdhd, 0x55C4); // "und"
                put_u16(mdhd, 0);
            });

            put_full_box(mdia, b"hdlr", 0, 0, |hdlr| {
                put_u32(hdlr, 0);
                hdlr.extend_from_slice(&t.handler);
                hdlr.extend_from_slice(&[0; 12]);
                hdlr.extend_from_slice(name.as_bytes());
                hdlr.push(0);
            });

            put_box(mdia, b"minf", |minf| {
                if video {
                    put_full_box(minf, b"vmhd", 0, 1, |vmhd| vmhd.extend_from_slice(&[0; 8]));
                } else {
                    put_full_box(minf, b"smhd", 0, 0, |smhd| smhd.extend_from_slice(&[0; 4]));
                }
                put_box(minf, b"dinf", |dinf| {
                    put_full_box(dinf, b"dref", 0, 0, |dref| {
                        put_u32(dref, 1);
                        put_full_box(dref, b"url ", 0, 1, |_| {});
                    });
                });
                write_stbl(minf, t, video);
            });
        });
    });
}

fn write_stbl(out: &mut Vec<u8>, t: &OutTrack, video: bool) {
    put_box(out, b"stbl", |stbl| {
        // Verbatim stsd from segment 0 preserves exact codec config across platforms.
        stbl.extend_from_slice(&t.stsd);

        put_full_box(stbl, b"stts", 0, 0, |stts| {
            put_u32(stts, t.stts.len() as u32);
            for &(n, delta) in &t.stts {
                put_u32(stts, n);
                put_u32(stts, delta);
            }
        });

        if t.has_ctts && !t.ctts.is_empty() {
            put_full_box(stbl, b"ctts", t.ctts_version, 0, |ctts| {
                put_u32(ctts, t.ctts.len() as u32);
                for &(n, off) in &t.ctts {
                    put_u32(ctts, n);
                    put_u32(ctts, off);
                }
            });
        }

        if video {
            put_full_box(stbl, b"stss", 0, 0, |stss| {
                put_u32(stss, t.syncs.len() as u32);
                for &s in &t.syncs {
                    put_u32(stss, s);
                }
            });
        }

        put_full_box(stbl, b"stsc", 0, 0, |stsc| {
            let count_pos = stsc.len();
            put_u32(stsc, 0);
            let mut entries = 0u32;
            let mut last_n: Option<u32> = None;
            for (i, &(_, n)) in t.chunks.iter().enumerate() {
                if last_n != Some(n) {
                    put_u32(stsc, i as u32 + 1);
                    put_u32(stsc, n);
                    put_u32(stsc, 1);
                    last_n = Some(n);
                    entries += 1;
                }
            }
            stsc[count_pos..count_pos + 4].copy_from_slice(&entries.to_be_bytes());
        });

        put_full_box(stbl, b"stsz", 0, 0, |stsz| {
            put_u32(stsz, 0);
            put_u32(stsz, t.sizes.len() as u32);
            for &s in &t.sizes {
                put_u32(stsz, s);
            }
        });

        let wide = t.chunks.iter().any(|&(o, _)| o > u32::MAX as u64);
        put_full_box(stbl, if wide { b"co64" } else { b"stco" }, 0, 0, |co| {
            put_u32(co, t.chunks.len() as u32);
            for &(o, _) in &t.chunks {
                if wide {
                    put_u64(co, o);
                } else {
                    put_u32(co, o as u32);
                }
            }
        });
    });
}

fn write_udta_comment(out: &mut Vec<u8>, text: &str) {
    put_box(out, b"udta", |udta| {
        put_full_box(udta, b"meta", 0, 0, |meta| {
            put_full_box(meta, b"hdlr", 0, 0, |hdlr| {
                put_u32(hdlr, 0);
                hdlr.extend_from_slice(b"mdir");
                hdlr.extend_from_slice(b"appl");
                hdlr.extend_from_slice(&[0; 8]);
                hdlr.push(0);
            });
            put_box(meta, b"ilst", |ilst| {
                put_box(ilst, &[0xA9, b'c', b'm', b't'], |cmt| {
                    put_box(cmt, b"data", |data| {
                        put_u32(data, 1); // UTF-8
                        put_u32(data, 0);
                        data.extend_from_slice(text.as_bytes());
                    });
                });
            });
        });
    });
}

// ---------------------------------------------------------------------------
// Byte & box helpers
// ---------------------------------------------------------------------------

fn push_rle(runs: &mut Vec<(u32, u32)>, count: u32, val: u32) {
    if count == 0 {
        return;
    }
    match runs.last_mut() {
        Some((n, v)) if *v == val => {
            if let Some(sum) = n.checked_add(count) {
                *n = sum;
            } else {
                runs.push((count, val));
            }
        }
        _ => runs.push((count, val)),
    }
}

fn put_box(out: &mut Vec<u8>, kind: &[u8; 4], write_body: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(kind);
    write_body(out);
    let len = (out.len() - start) as u32;
    out[start..start + 4].copy_from_slice(&len.to_be_bytes());
}

fn put_full_box(out: &mut Vec<u8>, kind: &[u8; 4], version: u8, flags: u32, write_body: impl FnOnce(&mut Vec<u8>)) {
    put_box(out, kind, |b| {
        put_u32(b, ((version as u32) << 24) | (flags & 0xFF_FFFF));
        write_body(b);
    });
}

fn put_matrix(b: &mut Vec<u8>) {
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        put_u32(b, v);
    }
}

fn put_u16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_be_bytes());
}

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_be_bytes());
}

fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_be_bytes());
}

fn boxes(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8], &[u8])> {
    let mut at = 0usize;
    std::iter::from_fn(move || {
        let h = data.get(at..at + 8)?;
        let mut size = be32(h) as usize;
        let mut header = 8usize;
        if size == 1 {
            size = be64(data.get(at + 8..at + 16)?) as usize;
            header = 16;
        } else if size == 0 {
            size = data.len() - at;
        }
        if size < header || at + size > data.len() {
            return None;
        }
        let full = &data[at..at + size];
        let body = &data[at + header..at + size];
        let kind: [u8; 4] = h[4..8].try_into().ok()?;
        at += size;
        Some((kind, body, full))
    })
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data).find(|(k, _, _)| k == kind).map(|(_, body, _)| body)
}

fn child_full<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data).find(|(k, _, _)| k == kind).map(|(_, _, full)| full)
}

fn children<'a>(data: &'a [u8], kind: &'a [u8; 4]) -> impl Iterator<Item = &'a [u8]> {
    boxes(data).filter(move |(k, _, _)| k == kind).map(|(_, body, _)| body)
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn be64(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[cfg(all(test, any(target_os = "windows", target_os = "linux")))]
mod tests {
    use super::*;
    use crate::mp4mux::{AvcConfig, Muxer, Spec, VideoConfig};

    fn avc_cfg() -> VideoConfig {
        VideoConfig::Avc(AvcConfig {
            sps: vec![
                0x67, 0x64, 0x00, 0x2a, 0xac, 0xd9, 0x40, 0x78, 0x02, 0x27, 0xe5, 0xc0, 0x44, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x01, 0xe0, 0x3c, 0x60, 0xc6, 0x58,
            ],
            pps: vec![0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0],
        })
    }

    fn write_streaming_segment(path: &Path, spec: &Spec, frames: usize, fps: u32, start_audio_frame: i64) -> i64 {
        let mut m = Muxer::create_streaming(path, spec, avc_cfg()).unwrap();
        let mut next_audio = start_audio_frame;
        let seg_dur = frames as f64 / fps as f64;
        for n in 0..frames {
            let t = n as f64 / fps as f64;
            let key = n % fps as usize == 0;
            // Distinct payload pattern per frame so integrity is verifiable.
            let payload = vec![0u8, 0, 0, 5, if key { 0x65 } else { 0x41 }, (n & 0xFF) as u8, 0x11, 0x22, 0x33];
            m.video(Arc::from(payload), t, key).unwrap();
            while (next_audio as f64) / 48_000.0 < t {
                for track in 0..spec.audio_titles.len() {
                    m.audio(track, Arc::from(crate::writer::SILENT_AAC.as_slice()), next_audio).unwrap();
                }
                next_audio += 1024;
            }
        }
        m.finish_at(Some(seg_dur)).unwrap();
        next_audio - (seg_dur * 48_000.0).round() as i64
    }

    #[test]
    fn stitches_multiple_streaming_mp4_segments_accurately() {
        let dir = std::env::temp_dir().join(format!("hc-mp4concat-multi-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let spec = Spec {
            width: 1920,
            height: 1080,
            fps: 60,
            audio_titles: vec!["Mix".into(), "Game".into()],
            audio_bitrate: 192_000,
            comment: "hasteclip:mix=1".into(),
            mov: false,
            reorder: 0,
        };
        let mut inputs = Vec::new();
        let mut audio_carry = 0i64;
        for i in 0..3 {
            let seg_path = dir.join(format!("seg_{i}.mp4"));
            audio_carry = write_streaming_segment(&seg_path, &spec, 120, 60, audio_carry);
            inputs.push(InputSegment { path: seg_path, keep_alive: None });
        }

        let out = dir.join("stitched.mp4");
        let progress = StitchProgress::default();
        stitch(&out, inputs, &spec.audio_titles, &spec.comment, &progress).unwrap();

        assert_eq!(progress.bytes_done.load(Ordering::Relaxed), progress.bytes_total.load(Ordering::Relaxed));
        assert!(progress.bytes_total.load(Ordering::Relaxed) > 0);
        assert_eq!(progress.phase.load(Ordering::Relaxed), PHASE_FINALIZING);

        let idx = crate::mp4read::Index::read(&out).unwrap();
        assert_eq!(idx.samples.len(), 360, "3 segments x 120 frames");
        assert_eq!(idx.keyframes(), vec![0, 60, 120, 180, 240, 300]);
        assert_eq!(crate::mp4meta::read_comment(&out).as_deref(), Some("hasteclip:mix=1"));

        // Verify byte-for-byte video sample payload integrity across all 3 segments.
        let raw = std::fs::read(&out).unwrap();
        for (i, sample) in idx.samples.iter().enumerate() {
            let start = sample.offset as usize;
            let bytes = &raw[start..start + sample.size as usize];
            let local_n = (i % 120) as u8;
            let expected_nal = if i % 60 == 0 { 0x65 } else { 0x41 };
            assert_eq!(bytes, &[0u8, 0, 0, 5, expected_nal, local_n, 0x11, 0x22, 0x33], "video sample {i} intact");
        }

        if let Ok(probe) = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1"])
            .arg(&out)
            .output()
            && probe.status.success()
        {
            let dur: f64 = String::from_utf8_lossy(&probe.stdout).trim().parse().unwrap();
            assert!((dur - 6.0).abs() < 0.05, "expected ~6.0s duration, got {dur}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stitches_bframes_and_mov_without_duplicating_elst() {
        let dir = std::env::temp_dir().join(format!("hc-mp4concat-bframe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let spec = Spec {
            width: 1280,
            height: 720,
            fps: 60,
            audio_titles: vec!["Mix".into()],
            audio_bitrate: 192_000,
            comment: String::new(),
            mov: true,
            reorder: 2,
        };
        let order = [0, 3, 1, 2, 6, 4, 5, 9, 7, 8];
        let mut inputs = Vec::new();
        for s in 0..2 {
            let p = dir.join(format!("seg_{s}.mov"));
            let mut m = Muxer::create_streaming(&p, &spec, avc_cfg()).unwrap();
            for &n in &order {
                m.video(Arc::from(vec![0u8, 0, 0, 2, if n == 0 { 0x65 } else { 0x41 }, n as u8]), n as f64 / 60.0, n == 0).unwrap();
            }
            m.finish().unwrap();
            inputs.push(InputSegment { path: p, keep_alive: None });
        }

        let out = dir.join("out.mov");
        let progress = StitchProgress::default();
        stitch(&out, inputs, &spec.audio_titles, "", &progress).unwrap();

        let bytes = std::fs::read(&out).unwrap();
        assert!(String::from_utf8_lossy(&bytes[..24]).contains("qt  "), "QuickTime brand preserved");
        let idx = crate::mp4read::Index::read(&out).unwrap();
        assert_eq!(idx.samples.len(), 20);
        assert_eq!(idx.keyframes(), vec![0, 10]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancellation_aborts_and_removes_partial_output() {
        let dir = std::env::temp_dir().join(format!("hc-mp4concat-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let spec = Spec {
            width: 640,
            height: 360,
            fps: 60,
            audio_titles: vec!["Mix".into()],
            audio_bitrate: 192_000,
            comment: String::new(),
            mov: false,
            reorder: 0,
        };
        let p = dir.join("seg_0.mp4");
        write_streaming_segment(&p, &spec, 60, 60, 0);

        let out = dir.join("cancelled.mp4");
        let progress = StitchProgress::default();
        progress.cancel();
        let err = stitch(&out, vec![InputSegment { path: p, keep_alive: None }], &spec.audio_titles, "", &progress).unwrap_err();
        assert!(err.is::<Cancelled>(), "expected Cancelled error, got {err:#}");
        assert!(!out.exists(), "partial output must be deleted on cancel");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn builds_64bit_mdhd_and_co64_for_huge_durations_and_offsets() {
        let track = OutTrack {
            id: 1,
            handler: *b"vide",
            timescale: 90_000,
            width_fixed: 1920 << 16,
            height_fixed: 1080 << 16,
            stsd: vec![0, 0, 0, 12, b's', b't', b's', b'd', 0, 0, 0, 0],
            empty_edit_ms: 0,
            media_start: 0,
            sizes: vec![100, 100],
            stts: vec![(2, 1500)],
            ctts: Vec::new(),
            ctts_version: 0,
            has_ctts: false,
            syncs: vec![1],
            chunks: vec![(5_000_000_000u64, 2)],
            media_duration: 13_000_000_000u64, // ~40 hours at 90 kHz (> u32::MAX)
        };
        let moov = build_moov(&[track], &[], "hasteclip:mix=1");
        let moov_body = &moov[8..];
        let trak = child(moov_body, b"trak").unwrap();
        let mdia = child(trak, b"mdia").unwrap();
        let mdhd = child(mdia, b"mdhd").unwrap();
        assert_eq!(mdhd[0], 1, "mdhd must use version 1 (64-bit) for >13h video");
        assert_eq!(be64(&mdhd[24..32]), 13_000_000_000u64);
        let stbl = child(child(mdia, b"minf").unwrap(), b"stbl").unwrap();
        let co64 = child(stbl, b"co64").expect("co64 must be emitted for >4 GB offsets");
        assert_eq!(be64(&co64[8..16]), 5_000_000_000u64);
    }
}
