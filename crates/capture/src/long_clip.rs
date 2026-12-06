//! Experimental disk-backed rolling buffer (**Long clip**) for multi-hour /
//! multi-day surveillance-style capture without holding footage in RAM.
//!
//! Kept in its own module so upstream changes to `writer.rs` / `outputs.rs`
//! merge cleanly with minimal hooks.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Prefix for temporary rolling buffer directories inside `.writing/`.
pub const BUFFER_PREFIX: &str = "long_";

/// Runtime configuration passed from the app when `Mode::ReplayBuffer` starts
/// in Long clip mode. `None` keeps standard in-memory Clipping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub window_secs: u32,
    pub buffer_dir: Option<PathBuf>,
}

static CONFIG: Mutex<Option<Config>> = Mutex::new(None);

/// Set or clear Long clip configuration for the next `ReplayBuffer` start.
pub fn configure(cfg: Option<Config>) {
    *CONFIG.lock().unwrap() = cfg;
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
pub(crate) fn current_config() -> Option<Config> {
    CONFIG.lock().unwrap().clone()
}

/// Removes leftover `long_*` rolling buffer directories inside `dir/.writing/`
/// (used at startup for a custom buffer folder outside the clips library).
pub fn cleanup_buffers(dir: &Path) {
    let writing = dir.join(crate::output::WRITING);
    let Ok(entries) = std::fs::read_dir(&writing) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(BUFFER_PREFIX) && entry.file_type().is_ok_and(|t| t.is_dir()) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
    let _ = std::fs::remove_dir(&writing);
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
mod ring {
    use std::collections::VecDeque;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc::{self, Sender};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result, anyhow, bail};

    use crate::mixer::RATE;
    use crate::writer::{Command, Layout, Media, Recording, Role, SOUND_WAIT, file_layout, recording_tracks};

    /// Length of each rolling segment on disk (seconds).
    pub(crate) const DEFAULT_SEGMENT_SECS: f64 = 60.0;
    /// Maximum time a manual long-clip save waits for a natural keyframe boundary
    /// before rotating the active segment at the newest video frame.
    const SAVE_KEYFRAME_WAIT: Duration = Duration::from_millis(1500);

    #[derive(Clone)]
    pub(crate) struct StartConfig {
        pub buffer_base: PathBuf,
        pub ext: String,
        pub window_secs: f64,
    }

    pub(crate) fn new_clip_path(dir: &Path, ext: &str) -> PathBuf {
        crate::output::new_stamped_path(dir, "longclip", ext)
    }

    pub(crate) fn new_buffer_dir(base: &Path) -> std::io::Result<PathBuf> {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let writing = base.join(crate::output::WRITING);
        std::fs::create_dir_all(&writing)?;
        crate::output::mark_hidden(&writing);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let ts = chrono::Local::now().format("%Y-%m-%d_%H-%M-%S");
        let dir = writing.join(format!("{}{}_{seq}", super::BUFFER_PREFIX, ts));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Ask the writer behind `tx` to stitch and save the rolling long-clip buffer
    /// into `dir`. No fixed timeout on `recv`: stitching tens of gigabytes on a
    /// slow drive can take longer than 5 minutes.
    pub(crate) fn request_save(tx: &Sender<Command>, dir: &Path, ext: &str, seconds: Option<u32>) -> Result<crate::PendingClip> {
        let out = new_clip_path(dir, ext);
        let partial = crate::output::in_progress(&out);
        let (done_tx, done_rx) = mpsc::channel();
        let seconds = seconds.filter(|s| *s > 0).map(f64::from);
        tx.send(Command::SaveLongClip { out: partial.clone(), seconds, done: done_tx })
            .map_err(|_| anyhow!("the capture stopped unexpectedly"))?;
        Ok(crate::PendingClip::new(move || {
            let result = done_rx.recv().map_err(|_| anyhow!("the capture stopped before saving finished"))?;
            if let Err(e) = result {
                let _ = std::fs::remove_file(&partial);
                return Err(e);
            }
            crate::output::finish_rename(&partial, &out).context("couldn't finish saving the long clip")?;
            Ok(out)
        }))
    }

    struct TempDir {
        path: PathBuf,
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct SegmentFile {
        path: PathBuf,
        dir: Arc<TempDir>,
    }

    impl Drop for SegmentFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    struct SegmentReady {
        state: Mutex<Option<std::result::Result<(), String>>>,
        cv: Condvar,
    }

    impl SegmentReady {
        fn new() -> Arc<Self> {
            Arc::new(Self { state: Mutex::new(None), cv: Condvar::new() })
        }

        fn complete(&self, res: Result<()>) {
            let mut guard = self.state.lock().unwrap();
            if guard.is_none() {
                *guard = Some(res.map_err(|e| format!("{e:#}")));
                self.cv.notify_all();
            }
        }

        fn wait(&self) -> Result<()> {
            let mut guard = self.state.lock().unwrap();
            while guard.is_none() {
                guard = self.cv.wait(guard).unwrap();
            }
            match guard.as_ref().unwrap() {
                Ok(()) => Ok(()),
                Err(msg) => bail!("{msg}"),
            }
        }
    }

    #[derive(Clone)]
    struct Segment {
        file: Arc<SegmentFile>,
        #[allow(dead_code)]
        start: f64,
        end: f64,
        ready: Arc<SegmentReady>,
    }

    struct ActiveSegment {
        file: Arc<SegmentFile>,
        rec: Recording,
        start: Option<f64>,
    }

    struct ClosingSegment {
        rec: Recording,
        ready: Arc<SegmentReady>,
        cut_pts: f64,
        cut_frame: i64,
        until: Instant,
    }

    struct PendingLongSave {
        out: PathBuf,
        seconds: Option<f64>,
        done: Sender<Result<PathBuf>>,
        until: Instant,
    }

    pub(crate) struct DiskRing {
        temp_dir: Arc<TempDir>,
        ext: String,
        window_secs: f64,
        segment_secs: f64,
        seg_layout: Layout,
        seg_place: Vec<Option<usize>>,
        next_id: u64,
        active: Option<ActiveSegment>,
        closing: Vec<ClosingSegment>,
        completed: VecDeque<Segment>,
        pending_saves: Vec<PendingLongSave>,
        finisher_tx: Option<Sender<(Recording, Arc<SegmentReady>)>>,
        finisher_thread: Option<JoinHandle<()>>,
    }

    impl DiskRing {
        pub(crate) fn new(cfg: StartConfig, layout: &Layout, roles: &[Role], segment_secs: f64) -> Result<Self> {
            let dir = new_buffer_dir(&cfg.buffer_base).context("couldn't create long clip buffer folder")?;
            let temp_dir = Arc::new(TempDir { path: dir });
            let (seg_layout, seg_place) = file_layout(layout, roles, &recording_tracks(roles));
            let (finisher_tx, finisher_rx) = mpsc::channel::<(Recording, Arc<SegmentReady>)>();
            let finisher_thread = thread::Builder::new()
                .name("long-clip-finisher".into())
                .spawn(move || {
                    while let Ok((rec, ready)) = finisher_rx.recv() {
                        ready.complete(rec.finish());
                    }
                })
                .context("couldn't start long clip finisher thread")?;
            let mut ring = Self {
                temp_dir,
                ext: if cfg.ext == "mov" { "mov".into() } else { "mp4".into() },
                window_secs: cfg.window_secs.max(1.0),
                segment_secs: segment_secs.max(0.5),
                seg_layout,
                seg_place,
                next_id: 0,
                active: None,
                closing: Vec::new(),
                completed: VecDeque::new(),
                pending_saves: Vec::new(),
                finisher_tx: Some(finisher_tx),
                finisher_thread: Some(finisher_thread),
            };
            ring.open_active();
            Ok(ring)
        }

        fn open_active(&mut self) {
            self.next_id += 1;
            let path = self.temp_dir.path.join(format!("seg_{:06}.{}", self.next_id, self.ext));
            let file = Arc::new(SegmentFile { path: path.clone(), dir: self.temp_dir.clone() });
            let rec = Recording::with_layout(path, self.seg_layout.clone(), self.seg_place.clone());
            self.active = Some(ActiveSegment { file, rec, start: None });
        }

        pub(crate) fn set_window(&mut self, window_secs: f64) {
            self.window_secs = window_secs.max(1.0);
            if let Some(latest) = self.latest_pts() {
                self.prune(latest);
            }
        }

        fn latest_pts(&self) -> Option<f64> {
            self.active.as_ref().and_then(|a| a.rec.newest_video()).or_else(|| self.completed.back().map(|s| s.end))
        }

        pub(crate) fn until(&self) -> Option<Instant> {
            let closing = self.closing.iter().map(|c| c.until).min();
            let saving = self.pending_saves.iter().map(|s| s.until).min();
            [closing, saving].into_iter().flatten().min()
        }

        pub(crate) fn push(&mut self, media: &Media, fps: u32, now: Instant, saves: &mut Vec<JoinHandle<()>>) {
            match media {
                Media::Audio { packet, .. } => {
                    for c in &mut self.closing {
                        if packet.frame < c.cut_frame {
                            c.rec.push(media, fps);
                        }
                    }
                    if let Some(a) = &mut self.active
                        && a.start.is_some()
                    {
                        a.rec.push(media, fps);
                    }
                }
                Media::Video { pts, key, .. } => {
                    if *key {
                        let should_rotate = self.active.as_ref().is_some_and(|a| {
                            a.start.is_some_and(|s| *pts - s >= self.segment_secs || !self.pending_saves.is_empty())
                        });
                        if should_rotate {
                            self.rotate(*pts, now, saves);
                        }
                        if self.active.is_none() {
                            self.open_active();
                        }
                        if let Some(a) = &mut self.active {
                            a.start.get_or_insert(*pts);
                        }
                    }
                    if let Some(a) = &mut self.active {
                        a.rec.push(media, fps);
                    }
                }
                Media::Stream(_) => {}
            }
            self.flush_closing(now);
        }

        fn rotate(&mut self, cut_pts: f64, now: Instant, saves: &mut Vec<JoinHandle<()>>) {
            let Some(a) = self.active.take() else { return };
            let Some(start) = a.start else {
                self.active = Some(a);
                return;
            };
            if a.rec.newest_video().is_some() {
                let ready = SegmentReady::new();
                let cut_frame = (cut_pts * RATE as f64).round() as i64;
                self.closing.push(ClosingSegment { rec: a.rec, ready: ready.clone(), cut_pts, cut_frame, until: now + SOUND_WAIT });
                self.completed.push_back(Segment { file: a.file, start, end: cut_pts, ready });
            }
            self.dispatch_saves(cut_pts, saves);
            self.prune(cut_pts);
            self.open_active();
        }

        fn force_rotate(&mut self, now: Instant, saves: &mut Vec<JoinHandle<()>>) {
            let Some(end) = self.active.as_ref().and_then(|a| a.rec.newest_video()) else {
                let now_pts = self.completed.back().map_or(0.0, |s| s.end);
                self.dispatch_saves(now_pts, saves);
                return;
            };
            self.rotate(end, now, saves);
        }

        pub(crate) fn request_save(&mut self, out: PathBuf, seconds: Option<f64>, done: Sender<Result<PathBuf>>, now: Instant, saves: &mut Vec<JoinHandle<()>>) {
            let has_active_video = self.active.as_ref().is_some_and(|a| a.rec.newest_video().is_some());
            if !has_active_video && self.completed.is_empty() {
                let _ = done.send(Err(anyhow!("no buffered footage yet — give it a second")));
                return;
            }
            self.pending_saves.push(PendingLongSave { out, seconds, done, until: now + SAVE_KEYFRAME_WAIT });
            if !has_active_video && let Some(now_pts) = self.completed.back().map(|s| s.end) {
                self.dispatch_saves(now_pts, saves);
            }
        }

        pub(crate) fn tick(&mut self, now: Instant, saves: &mut Vec<JoinHandle<()>>) {
            if self.pending_saves.iter().any(|s| now >= s.until) {
                self.force_rotate(now, saves);
            }
            self.flush_closing(now);
        }

        fn dispatch_saves(&mut self, now_pts: f64, saves: &mut Vec<JoinHandle<()>>) {
            if self.pending_saves.is_empty() {
                return;
            }
            for ask in self.pending_saves.drain(..) {
                let want = ask.seconds.map_or(self.window_secs, |s| s.min(self.window_secs));
                let cutoff = now_pts - want;
                let mut chosen: Vec<Segment> = self.completed.iter().filter(|seg| seg.end > cutoff + 1e-6).cloned().collect();
                if chosen.is_empty()
                    && let Some(last) = self.completed.back()
                {
                    chosen.push(last.clone());
                }
                if chosen.is_empty() {
                    let _ = ask.done.send(Err(anyhow!("no buffered footage yet — give it a second")));
                    continue;
                }
                let layout = self.seg_layout.clone();
                let ext = self.ext.clone();
                saves.push(thread::spawn(move || {
                    let _ = ask.done.send(stitch_long_clip(&ask.out, &chosen, &layout, &ext));
                }));
            }
            saves.retain(|h| !h.is_finished());
        }

        fn prune(&mut self, now_pts: f64) {
            let cutoff = now_pts - self.window_secs;
            while self.completed.len() > 1 && self.completed.front().is_some_and(|seg| seg.end <= cutoff + 1e-6) {
                self.completed.pop_front();
            }
        }

        fn flush_closing(&mut self, now: Instant) {
            if self.closing.is_empty() {
                return;
            }
            let mut stay = Vec::new();
            for c in self.closing.drain(..) {
                let sound_done = !c.rec.has_writer() || c.rec.sound_reached(c.cut_pts);
                if now >= c.until || sound_done {
                    if let Some(tx) = &self.finisher_tx {
                        let _ = tx.send((c.rec, c.ready));
                    }
                } else {
                    stay.push(c);
                }
            }
            self.closing = stay;
        }

        pub(crate) fn stop_and_drain(mut self, saves: &mut Vec<JoinHandle<()>>) {
            if !self.pending_saves.is_empty() {
                self.force_rotate(Instant::now(), saves);
            }
            for c in self.closing.drain(..) {
                if let Some(tx) = &self.finisher_tx {
                    let _ = tx.send((c.rec, c.ready));
                }
            }
            drop(self.active.take());
            drop(self.finisher_tx.take());
            if let Some(t) = self.finisher_thread.take() {
                let _ = t.join();
            }
        }
    }

    fn stitch_long_clip(out: &Path, segments: &[Segment], layout: &Layout, ext: &str) -> Result<PathBuf> {
        let mut ready_segments = Vec::new();
        for seg in segments {
            seg.ready.wait()?;
            if std::fs::metadata(&seg.file.path).is_ok_and(|m| m.len() > 0) {
                ready_segments.push(seg);
            }
        }
        if ready_segments.is_empty() {
            bail!("no buffered footage yet — give it a second");
        }
        if ready_segments.len() == 1 {
            std::fs::copy(&ready_segments[0].file.path, out).context("couldn't copy long clip")?;
            return Ok(out.to_path_buf());
        }

        let temp_dir = &ready_segments[0].file.dir.path;
        static LIST_SEQ: AtomicU64 = AtomicU64::new(1);
        let list_name = format!("concat_{}.txt", LIST_SEQ.fetch_add(1, Ordering::Relaxed));
        let list_path = temp_dir.join(&list_name);
        struct RemoveOnDrop(PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _guard = RemoveOnDrop(list_path.clone());

        let mut list_body = String::new();
        let mut total_bytes: u64 = 0;
        for seg in &ready_segments {
            total_bytes += std::fs::metadata(&seg.file.path).map_or(0, |m| m.len());
            let name = seg.file.path.file_name().context("missing segment name")?.to_string_lossy();
            let escaped = name.replace('\'', "'\\''");
            list_body.push_str(&format!("file '{escaped}'\n"));
        }
        std::fs::write(&list_path, list_body).context("couldn't write concat list")?;

        let mut cmd = ffmpeg_concat_cmd();
        cmd.current_dir(temp_dir)
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", &list_name, "-map", "0", "-c", "copy"]);
        let comment = layout.comment();
        if !comment.is_empty() {
            cmd.args(["-metadata", &format!("comment={comment}")]);
        }
        cmd.args(["-metadata:s:v:0", "handler_name=Video"]);
        for (i, title) in layout.audio_titles().iter().enumerate() {
            cmd.args([format!("-metadata:s:a:{i}"), format!("handler_name={title}")]);
        }
        if total_bytes <= 256 * 1024 * 1024 {
            cmd.args(["-movflags", "+faststart"]);
        }
        let fmt = if ext == "mov" { "mov" } else { "mp4" };
        cmd.args(["-f", fmt]).arg(out);

        let output = cmd.output().context("couldn't run ffmpeg to save long clip")?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let msg = stderr.trim();
            if msg.is_empty() {
                bail!("ffmpeg couldn't stitch long clip (exit {})", output.status);
            }
            bail!("ffmpeg couldn't stitch long clip: {msg}");
        }
        Ok(out.to_path_buf())
    }

    fn ffmpeg_concat_cmd() -> std::process::Command {
        let bundled = std::env::current_exe()
            .ok()
            .and_then(|exe| Some(exe.parent()?.join("ffmpeg").with_extension(std::env::consts::EXE_EXTENSION)))
            .filter(|p| p.is_file());
        #[allow(unused_mut)]
        let mut cmd = std::process::Command::new(bundled.as_deref().unwrap_or(Path::new("ffmpeg")));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
            cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
        }
        cmd
    }

    #[cfg(all(test, any(target_os = "windows", target_os = "linux")))]
    mod tests {
        use super::*;
        use crate::writer::{AacPacket, PACKET_SECS, SILENT_AAC};

        fn capture_writer_layout() -> Layout {
            let spec = crate::mp4mux::Spec { width: 1920, height: 1080, fps: 60, audio_titles: vec!["Mix".into()], audio_bitrate: 192_000, comment: String::new(), mov: false, reorder: 0 };
            Layout { spec }
        }

        fn feed_disk_ring(lr: &mut DiskRing, frames: std::ops::RangeInclusive<i64>, tracks: usize, saves: &mut Vec<JoinHandle<()>>) {
            let sps = vec![0x67, 0x64, 0x00, 0x2a, 0xac, 0xd9, 0x40, 0x78, 0x02, 0x27, 0xe5, 0xc0, 0x44, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x01, 0xe0, 0x3c, 0x60, 0xc6, 0x58];
            let config = crate::mp4mux::VideoConfig::Avc(crate::mp4mux::AvcConfig { sps, pps: vec![0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0] });
            for n in frames {
                let key = n % 60 == 0;
                let frame = crate::mp4file::VideoFrame(Arc::new(crate::mp4file::EncodedFrame {
                    data: Arc::from(vec![0u8, 0, 0, 1, if key { 0x65 } else { 0x41 }]),
                    config: key.then(|| config.clone()),
                }));
                let t = n as f64 / 60.0;
                let now = Instant::now();
                lr.push(&Media::Video { frame, pts: t, key }, 60, now, saves);
                let (from, to) = ((((n - 1) as f64 / 60.0 - 0.4) / PACKET_SECS).floor() as i64, ((t - 0.4) / PACKET_SECS).floor() as i64);
                for p in (from + 1).max(0)..=to {
                    for track in 0..tracks {
                        lr.push(&Media::Audio { track, packet: AacPacket { data: SILENT_AAC.to_vec(), frame: p * 1024 }, silent: false }, 60, now, saves);
                    }
                }
            }
        }

        fn audio_tracks(path: &Path) -> Vec<(String, u32)> {
            fn boxes(b: &[u8]) -> Vec<([u8; 4], &[u8])> {
                let mut out = Vec::new();
                let mut off = 0;
                while off + 8 <= b.len() {
                    let size = u32::from_be_bytes(b[off..off + 4].try_into().unwrap()) as usize;
                    out.push((b[off + 4..off + 8].try_into().unwrap(), &b[off + 8..off + size]));
                    off += size;
                }
                out
            }
            fn child<'a>(b: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
                boxes(b).into_iter().find(|(k, _)| k == kind).map(|(_, c)| c).unwrap()
            }
            let file = std::fs::read(path).unwrap();
            let moov = child(&file, b"moov");
            boxes(moov)
                .into_iter()
                .filter(|(k, _)| k == b"trak")
                .filter_map(|(_, trak)| {
                    let mdia = child(trak, b"mdia");
                    let hdlr = child(mdia, b"hdlr");
                    if &hdlr[8..12] != b"soun" {
                        return None;
                    }
                    let name = String::from_utf8_lossy(&hdlr[24..]).trim_end_matches('\0').to_string();
                    let stsz = child(child(child(mdia, b"minf"), b"stbl"), b"stsz");
                    Some((name, u32::from_be_bytes(stsz[8..12].try_into().unwrap())))
                })
                .collect()
        }

        #[test]
        fn long_clip_paths_and_cleanup() {
            let dir = std::env::temp_dir().join(format!("hasteclip-long-out-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let p1 = new_clip_path(&dir, "mp4");
            assert!(p1.file_name().unwrap().to_string_lossy().starts_with("longclip_"));
            std::fs::write(&p1, b"1").unwrap();
            let p2 = new_clip_path(&dir, "mp4");
            assert_ne!(p1, p2);

            let buf = new_buffer_dir(&dir).unwrap();
            assert!(buf.exists());
            assert!(buf.parent().unwrap().ends_with(crate::output::WRITING));
            std::fs::write(buf.join("seg_000001.mp4"), b"seg").unwrap();
            let unrelated = dir.join(crate::output::WRITING).join("keep_me.txt");
            std::fs::write(&unrelated, b"keep").unwrap();

            super::super::cleanup_buffers(&dir);
            assert!(!buf.exists(), "long_* buffer directory should be removed");
            assert!(unrelated.exists(), "unrelated files in .writing must stay untouched");

            let _ = std::fs::remove_file(&unrelated);
            super::super::cleanup_buffers(&dir);
            assert!(!dir.join(crate::output::WRITING).exists(), "empty .writing should be removed");
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn disk_ring_rolls_prunes_and_stitches_multi_segment_mp4() {
            let dir = std::env::temp_dir().join(format!("hc-diskring-multi-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let spec = crate::mp4mux::Spec {
                width: 1920,
                height: 1080,
                fps: 60,
                audio_titles: vec!["Mix".into(), "Game".into()],
                audio_bitrate: 192_000,
                comment: "hasteclip:mix=1".into(),
                mov: false,
                reorder: 0,
            };
            let layout = Layout { spec };
            let roles = vec![Role::Mix, Role::Own { in_mix: true, late: false }];
            let cfg = StartConfig { buffer_base: dir.clone(), ext: "mp4".into(), window_secs: 6.0 };
            let mut lr = DiskRing::new(cfg, &layout, &roles, 2.0).unwrap();
            let temp_path = lr.temp_dir.path.clone();
            let mut saves = Vec::new();

            feed_disk_ring(&mut lr, 0..=600, 2, &mut saves);
            assert_eq!(lr.completed.len(), 3, "expected 3 retained segments for 6s window");
            assert!(!temp_path.join("seg_000001.mp4").exists(), "seg_000001 should be pruned from disk");
            assert!(!temp_path.join("seg_000002.mp4").exists(), "seg_000002 should be pruned from disk");
            assert!(temp_path.join("seg_000003.mp4").exists());

            let out = dir.join("longclip_out.mp4");
            let (done_tx, done_rx) = mpsc::channel();
            lr.request_save(out.clone(), None, done_tx, Instant::now(), &mut saves);
            feed_disk_ring(&mut lr, 601..=760, 2, &mut saves);
            std::thread::sleep(Duration::from_millis(50));
            lr.tick(Instant::now() + Duration::from_secs(2), &mut saves);

            let saved = done_rx.recv_timeout(Duration::from_secs(15)).expect("save timed out").expect("stitch failed");
            assert_eq!(saved, out);
            assert!(out.exists());

            let index = crate::mp4read::Index::read(&out).expect("output should be a valid non-fragmented MP4");
            assert_eq!(index.samples.len(), 420, "expected 7 seconds (420 frames) covering the 6s window");
            let tracks = audio_tracks(&out);
            assert_eq!(tracks.iter().map(|t| t.0.as_str()).collect::<Vec<_>>(), ["Mix", "Game"]);
            assert_eq!(crate::mp4meta::read_comment(&out).as_deref(), Some("hasteclip:mix=1"));

            if let Ok(probe) = std::process::Command::new("ffprobe")
                .args(["-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1"])
                .arg(&out)
                .output()
                && probe.status.success()
            {
                let dur: f64 = String::from_utf8_lossy(&probe.stdout).trim().parse().unwrap();
                assert!((dur - 7.0).abs() < 0.25, "ffprobe duration {dur} should be ~7.0s");
            }

            lr.stop_and_drain(&mut saves);
            for h in saves {
                let _ = h.join();
            }
            assert!(!temp_path.exists(), "temp buffer dir should be deleted after stop_and_drain");
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn disk_ring_single_segment_save_and_stop_cleanup() {
            let dir = std::env::temp_dir().join(format!("hc-diskring-single-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let cfg = StartConfig { buffer_base: dir.clone(), ext: "mp4".into(), window_secs: 60.0 };
            let mut lr = DiskRing::new(cfg, &capture_writer_layout(), &[Role::Mix], 10.0).unwrap();
            let temp_path = lr.temp_dir.path.clone();
            let mut saves = Vec::new();

            feed_disk_ring(&mut lr, 0..=90, 1, &mut saves);
            let out = dir.join("single_longclip.mp4");
            let (done_tx, done_rx) = mpsc::channel();
            lr.request_save(out.clone(), None, done_tx, Instant::now(), &mut saves);
            feed_disk_ring(&mut lr, 91..=150, 1, &mut saves);
            lr.tick(Instant::now() + Duration::from_secs(2), &mut saves);

            done_rx.recv_timeout(Duration::from_secs(10)).expect("save timed out").expect("single segment save failed");
            let index = crate::mp4read::Index::read(&out).unwrap();
            assert_eq!(index.samples.len(), 120);

            lr.stop_and_drain(&mut saves);
            for h in saves {
                let _ = h.join();
            }
            assert!(!temp_path.exists());
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn disk_ring_stop_without_save_and_save_before_stop() {
            let dir = std::env::temp_dir().join(format!("hc-diskring-stop-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let cfg = StartConfig { buffer_base: dir.clone(), ext: "mp4".into(), window_secs: 60.0 };
            let mut lr = DiskRing::new(cfg.clone(), &capture_writer_layout(), &[Role::Mix], 2.0).unwrap();
            let temp1 = lr.temp_dir.path.clone();
            let mut saves = Vec::new();
            feed_disk_ring(&mut lr, 0..=150, 1, &mut saves);
            assert!(temp1.exists());
            lr.stop_and_drain(&mut saves);
            assert!(!temp1.exists(), "stopping without saving must delete temp dir");

            let mut lr2 = DiskRing::new(cfg, &capture_writer_layout(), &[Role::Mix], 2.0).unwrap();
            let temp2 = lr2.temp_dir.path.clone();
            feed_disk_ring(&mut lr2, 0..=150, 1, &mut saves);
            let out = dir.join("immediate_stop_save.mp4");
            let (done_tx, done_rx) = mpsc::channel();
            lr2.request_save(out.clone(), None, done_tx, Instant::now(), &mut saves);
            lr2.stop_and_drain(&mut saves);
            for h in saves {
                let _ = h.join();
            }
            done_rx.recv_timeout(Duration::from_secs(10)).expect("save timed out").expect("save on stop failed");
            assert!(crate::mp4read::Index::read(&out).unwrap().samples.len() >= 120);
            assert!(!temp2.exists(), "temp dir must be cleaned up after in-flight save finishes");

            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
pub(crate) use ring::*;
