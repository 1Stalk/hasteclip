//! Experimental Long clip UI, settings model, and status helpers.
//!
//! Kept isolated in its own module so the fork stays easy to merge with
//! upstream HasteClip commits.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::Color32;
use serde::{Deserialize, Serialize};

use crate::App;
use crate::settings_ui::{Filter, length_words};
use crate::theme::{self, W, icon};
use crate::ui_kit::{self, Btn, Item, Preset, Row, ValueField};

/// Group title inside Settings → Clipping (kept at the bottom).
pub(crate) const GROUP: &str = "Long clip (Experimental)";

/// Search terms for Settings search.
pub(crate) const SEARCH_WORDS: &[&str] = &[
    "long clip",
    "experimental",
    "surveillance",
    "disk buffer",
    "buffer folder",
    "48",
    "hours",
    "days",
    "start long clip",
];

/// Presets offered in Settings → Clipping → Long clip (Experimental) (1h to 7d).
pub(crate) const CHOICES: [u32; 8] = [
    3600,
    2 * 3600,
    6 * 3600,
    12 * 3600,
    24 * 3600,
    48 * 3600,
    72 * 3600,
    168 * 3600,
];

/// Persisted Long clip settings (stored inside `RecordSettings::long_clip`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LongClipCfg {
    /// Replaces standard Clipping (`Mode::ReplayBuffer`) with the disk-backed rolling buffer.
    pub enabled: bool,
    /// Rolling window duration on disk, in seconds (default 48 hours).
    pub seconds: u32,
    /// Optional custom folder for temporary 1-minute segments (defaults to Clips folder).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buffer_dir: Option<PathBuf>,
    /// Start Long clip automatically when HasteClip opens.
    pub auto_start: bool,
}

impl Default for LongClipCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            seconds: 48 * 3600,
            buffer_dir: None,
            auto_start: false,
        }
    }
}

impl LongClipCfg {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Convert UI settings into `capture::long_clip::Config` (`None` when disabled).
pub(crate) fn to_capture_config(cfg: &LongClipCfg) -> Option<capture::long_clip::Config> {
    cfg.enabled.then(|| capture::long_clip::Config {
        window_secs: cfg.seconds,
        buffer_dir: cfg.buffer_dir.clone(),
    })
}

/// Status dot colour while Long clip is running.
pub(crate) fn dot_color(dark: bool) -> Color32 {
    if dark {
        Color32::from_rgb(0x4E, 0xA1, 0xFF)
    } else {
        Color32::from_rgb(0x1D, 0x74, 0xD8)
    }
}

/// Short duration text for the recorder status pill ("48 hr", "30 min").
pub(crate) fn short_window(secs: u32) -> String {
    let parts: Vec<String> = [(secs / 3600, "hr"), (secs / 60 % 60, "min"), (secs % 60, "sec")]
        .into_iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, u)| format!("{n} {u}"))
        .collect();
    if parts.is_empty() { "0 sec".into() } else { parts.join(" ") }
}

/// Subtitle beside "Long clip" in the recorder bar.
pub(crate) fn status_sub(started: Option<Instant>, secs: u32) -> String {
    let elapsed = started.map_or(Duration::ZERO, |t| t.elapsed());
    let win = short_window(secs);
    if elapsed.as_secs() < u64::from(secs) {
        format!("{} / {win}", crate::thumbs::format_duration(elapsed))
    } else {
        format!("last {win}")
    }
}

fn format_bytes(b: f64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = MB * 1024.0;
    const TB: f64 = GB * 1024.0;
    if b >= TB {
        format!("{:.2} TB", b / TB)
    } else if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= 10.0 * MB {
        format!("{:.0} MB", b / MB)
    } else {
        format!("{:.1} MB", b / MB)
    }
}

/// Render **Long clip (Experimental)** at the bottom of Settings → Clipping.
pub(crate) fn draw_group(app: &mut App, ui: &mut egui::Ui, f: &Filter) {
    let p = theme::pal(ui);
    let running_lock = app.rec_state.clipping.then(|| {
        if app.settings.long_clip.enabled {
            "Stop long clip to change this".to_owned()
        } else {
            "Stop clipping to switch to Long clip".to_owned()
        }
    });
    let bytes = app.estimated_bytes(f64::from(app.settings.long_clip.seconds));
    let len_note = format!(
        "Keeps the last {} on disk in rolling 1-minute segments (up to {} of disk space). Nothing is saved to your library until you save manually; stopping discards the buffer.",
        length_words(app.settings.long_clip.seconds),
        format_bytes(bytes),
    );

    ui_kit::list(ui, "long_clip", |l| {
        if f.shows(SEARCH_WORDS) {
            l.row(
                Row::new("Enable Long clip (Experimental)")
                    .tip(
                        "Long clip (Experimental)",
                        "Experimental mode that replaces standard RAM Clipping with a disk-backed rolling buffer (up to 7 days), suitable for long monitoring sessions. Standard Clipping settings become inactive while this is enabled.",
                    )
                    .note("Experimental: replaces standard Clipping with a rolling disk buffer. Saved only manually; stopping discards the buffer.")
                    .locked(running_lock.clone()),
                |ui| ui_kit::switch(ui, &mut app.settings.long_clip.enabled),
            );
        }

        let on = app.settings.long_clip.enabled;
        l.well("long_clip_well", on, |l| {
            if f.shows(SEARCH_WORDS) {
                l.row(
                    Row::new("Long clip length")
                        .kid()
                        .tip(
                            "Long clip length",
                            "How far back Save long clip reaches. Segments stay on disk instead of RAM, so multi-day windows (48h+) are safe.",
                        )
                        .note(len_note),
                    |ui| length_field(app, ui),
                );

                l.row(
                    Row::new("Buffer folder")
                        .kid()
                        .tip(
                            "Buffer folder",
                            "Where temporary rolling 1-minute segments are written while Long clip runs. Defaults to your Clips folder.",
                        )
                        .note("Where temporary rolling segments live while Long clip runs")
                        .locked(app.rec_state.clipping.then(|| "Stop long clip to change its buffer folder".to_owned())),
                    |ui| {
                        if let Some(dir) = app.settings.long_clip.buffer_dir.clone() {
                            if Btn::normal("Reset").small().show(ui).clicked() {
                                app.settings.long_clip.buffer_dir = None;
                            }
                            if Btn::normal("Change").small().show(ui).clicked()
                                && let Some(picked) = rfd::FileDialog::new().set_directory(&dir).pick_folder()
                            {
                                app.settings.long_clip.buffer_dir = Some(picked);
                            }
                            let path = dir.display().to_string();
                            let home = dirs::home_dir().map(|h| h.display().to_string()).unwrap_or_default();
                            let short = if !home.is_empty() && path.starts_with(&home) {
                                format!("~{}", &path[home.len()..])
                            } else {
                                path.clone()
                            };
                            let room = (ui.available_width() - 8.0).clamp(60.0, 200.0);
                            let shown = ui.painter().layout_job(ui_kit::single_line_job(&short, theme::font(13.0, W::Regular), p.text2, room));
                            ui.label(shown).on_hover_text(&path);
                        } else {
                            if Btn::normal("Change").small().show(ui).clicked()
                                && let Some(picked) = rfd::FileDialog::new().set_directory(&app.settings.output_dir).pick_folder()
                            {
                                app.settings.long_clip.buffer_dir = Some(picked);
                            }
                            ui.label(theme::text("Same as clips folder", 13.0, W::Regular).color(p.text3));
                        }
                    },
                );

                l.row(
                    Row::new("Start long clip when HasteClip opens").kid(),
                    |ui| ui_kit::switch(ui, &mut app.settings.long_clip.auto_start),
                );
            }
        });
    });
}

fn length_field(app: &mut App, ui: &mut egui::Ui) {
    let field = ValueField {
        id: egui::Id::new("vf_long_clip_length"),
        value: f64::from(app.settings.long_clip.seconds),
        decimals: 0,
        range: 300.0..=604_800.0,
        unit: "",
        width: 128.0,
        hint: &format!("Type digits or units like 48h or 2d. {} {} change the part chosen", icon::ARROW_UP, icon::ARROW_DOWN),
        presets: CHOICES.iter().map(|&s| Preset::new(length_words(s), f64::from(s))).collect(),
    };
    if let Some(v) = field.show_time(ui) {
        app.settings.long_clip.seconds = v.round() as u32;
    }
}

/// Replaces the recorder dropdown's "Clip length" submenu when Long clip is enabled.
pub(crate) fn length_submenu(app: &mut App, ui: &mut egui::Ui) {
    let words = length_words(app.settings.long_clip.seconds);
    let mut picked = None;
    ui_kit::submenu(ui, Item::new("Long clip length").icon(icon::TIMER).value(words), |ui| {
        for secs in CHOICES {
            if Item::new(length_words(secs)).check(app.settings.long_clip.seconds == secs).show(ui).clicked() {
                picked = Some(secs);
            }
        }
        ui_kit::menu_sep(ui);
        if Item::new("Any length in Settings…").icon(icon::TEXT_T).show(ui).clicked() {
            app.open_settings(crate::settings_ui::Pane::Clipping);
            ui.close();
        }
    });
    if let Some(secs) = picked {
        app.settings.long_clip.seconds = secs;
        ui.close();
    }
}
