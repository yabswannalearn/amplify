//! The window: draws what the controller reports and passes on what the user does.
//! No rules, no file access and no device calls here.

use std::time::Instant;

use eframe::egui;

use crate::MAX_VOLUME_PERCENT;
use crate::controller::{self, Controller, Playback, SpeakerRow};
use crate::speaker::MAX_DELAY_MS;

const TITLE: &str = "amplify";
/// Wide enough for a speaker's two sliders and its level meter on one line.
const WINDOW_SIZE: [f32; 2] = [680.0, 560.0];
/// The log shows about this many points of lines and scrolls for the rest.
const LOG_HEIGHT: f32 = 140.0;
/// Width of a level meter, so it does not take the rest of its line.
const METER_WIDTH: f32 = 120.0;
/// Names of the sliders and meters; UI Automation finds them by these.
const DELAY_LABEL: &str = "Delay (ms)";
const VOLUME_LABEL: &str = "Volume (%)";
const LEVEL_LABEL: &str = "Level";
const SYNC_LEVEL_LABEL: &str = "Test sound level (dB)";
const SYNC_PROGRESS_LABEL: &str = "Sync progress";
const SYNC_BUTTON: &str = "Sync with microphone";

/// Opens the window and returns when it is closed.
pub fn run(controller: Controller) -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size(WINDOW_SIZE),
        ..Default::default()
    };
    eframe::run_native(
        TITLE,
        options,
        Box::new(|_cc| Ok(Box::new(Window { controller }))),
    )
    .map_err(|e| format!("could not open the window: {e}"))
}

struct Window {
    controller: Controller,
}

impl eframe::App for Window {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let wait = self.controller.tick(Instant::now());
        ctx.request_repaint_after(wait);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| {
                    self.source_picker(ui);
                    if let Some(warning) = self.controller.source_warning() {
                        ui.label(warning);
                    }
                    ui.separator();
                    self.playback(ui);
                    ui.separator();
                    self.speaker_rows(ui);
                    ui.separator();
                    self.sync_panel(ui);
                    self.log(ui);
                });
        });
    }
}

impl Window {
    /// Radio buttons, not a drop-down: UI Automation cannot open egui's drop-down, and UI
    /// Automation is how the window is tested.
    fn source_picker(&mut self, ui: &mut egui::Ui) {
        let picker = self.controller.source_picker();
        ui.horizontal(|ui| {
            ui.label("Source:");
            if ui.button("Refresh").clicked() {
                self.controller.refresh();
                // Look for the answer soon instead of at the next automatic refresh.
                ui.ctx().request_repaint();
            }
        });
        // A sync sets the delays itself and a restart would end it, so no changes then.
        ui.add_enabled_ui(!self.controller.syncing(), |ui| {
            for (index, choice) in picker.choices.iter().enumerate() {
                let selected = index == picker.selected;
                if ui.radio(selected, choice.label.as_str()).clicked() && !selected {
                    self.controller.choose_source(choice.source.clone());
                }
            }
        });
    }

    /// Start, or Stop while playing, and the source's state.
    fn playback(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| match self.controller.playback() {
            Playback::Stopped => {
                let problem = self.controller.start_problem();
                if ui
                    .add_enabled(problem.is_none(), egui::Button::new("Start"))
                    .clicked()
                {
                    self.controller.start();
                    // Read the new engine's status soon instead of at the next refresh.
                    ui.ctx().request_repaint();
                }
                if let Some(problem) = problem {
                    ui.label(problem);
                }
            }
            Playback::Playing => self.stop_button(ui),
            Playback::Restarting => {
                self.stop_button(ui);
                ui.label("Restarting...");
            }
            Playback::Stopping => {
                ui.add_enabled(false, egui::Button::new("Start"));
                ui.label("Stopping...");
            }
        });
        if let Some(source) = self.controller.source_status() {
            ui.horizontal(|ui| {
                ui.label(format!("Source: {source}"));
                if let Some(level) = self.controller.source_level() {
                    level_meter(ui, level);
                }
            });
        }
        if let Some(hint) = self.controller.silent_source_hint() {
            ui.label(hint);
        }
    }

    fn stop_button(&mut self, ui: &mut egui::Ui) {
        if ui.button("Stop").clicked() {
            self.controller.stop();
        }
    }

    fn speaker_rows(&mut self, ui: &mut egui::Ui) {
        let Some(rows) = self.controller.speaker_rows() else {
            ui.label("Reading the audio devices...");
            return;
        };
        if rows.is_empty() {
            ui.label("No other outputs to use as speakers.");
        } else {
            ui.label("Speakers:");
        }
        ui.add_enabled_ui(!self.controller.syncing(), |ui| {
            for row in &rows {
                self.speaker_row(ui, row);
            }
        });
        if let Some(note) = self.controller.source_not_listed_note() {
            ui.label(note);
        }
    }

    /// The tick box and state; when ticked, also the sliders and, while playing, the meter.
    fn speaker_row(&mut self, ui: &mut egui::Ui, row: &SpeakerRow) {
        let label = if row.connected {
            row.name.clone()
        } else {
            controller::not_connected_label(&row.name)
        };
        let mut enabled = row.enabled;
        ui.horizontal(|ui| {
            if ui.checkbox(&mut enabled, label).changed() {
                self.controller.set_speaker_enabled(&row.name, enabled);
            }
            if let Some(status) = &row.status {
                ui.label(status.as_str());
            }
        });
        if !row.enabled {
            return;
        }
        ui.horizontal(|ui| {
            let mut delay_ms = row.delay_ms;
            let delay =
                ui.add(egui::Slider::new(&mut delay_ms, 0..=MAX_DELAY_MS).text(DELAY_LABEL));
            if delay.changed() {
                self.controller.set_delay_ms(&row.name, delay_ms);
            }
            let mut percent = row.volume_percent;
            let volume =
                ui.add(egui::Slider::new(&mut percent, 0..=MAX_VOLUME_PERCENT).text(VOLUME_LABEL));
            if volume.changed() {
                self.controller.set_volume_percent(&row.name, percent);
            }
            if edit_finished(&delay) || edit_finished(&volume) {
                self.controller.save();
            }
            if let Some(level) = row.level {
                level_meter(ui, level);
            }
        });
    }

    /// The microphone, the test sound level, the Sync button (progress and Cancel while it
    /// runs) and what the last sync found.
    fn sync_panel(&mut self, ui: &mut egui::Ui) {
        let progress = self.controller.sync_progress();
        ui.label("Sync with microphone: place the microphone where you listen.");
        ui.add_enabled_ui(progress.is_none(), |ui| {
            self.microphone_picker(ui);
            let mut level_db = self.controller.sync_level_db();
            let range = controller::MIN_SYNC_LEVEL_DB..=controller::MAX_SYNC_LEVEL_DB;
            if ui
                .add(egui::Slider::new(&mut level_db, range).text(SYNC_LEVEL_LABEL))
                .changed()
            {
                self.controller.set_sync_level_db(level_db);
            }
        });
        ui.horizontal(|ui| match progress {
            Some(progress) => {
                ui.add(
                    egui::ProgressBar::new(progress)
                        .desired_width(METER_WIDTH)
                        .text(SYNC_PROGRESS_LABEL),
                );
                if ui.button("Cancel").clicked() {
                    self.controller.cancel_sync();
                }
            }
            None => {
                let problem = self.controller.sync_problem();
                if ui
                    .add_enabled(problem.is_none(), egui::Button::new(SYNC_BUTTON))
                    .clicked()
                {
                    self.controller.start_sync();
                    ui.ctx().request_repaint();
                }
                if let Some(problem) = problem {
                    ui.label(problem);
                }
            }
        });
        for line in self.controller.sync_outcome() {
            ui.label(line.as_str());
        }
    }

    fn microphone_picker(&mut self, ui: &mut egui::Ui) {
        let picker = self.controller.microphone_picker();
        ui.label("Microphone:");
        for (index, choice) in picker.choices.iter().enumerate() {
            let selected = picker.selected == Some(index);
            if ui.radio(selected, choice.label.as_str()).clicked() && !selected {
                self.controller.choose_microphone(choice.name.clone());
            }
        }
    }

    /// Oldest line first; stays at the newest line.
    fn log(&self, ui: &mut egui::Ui) {
        ui.separator();
        ui.label("Log:");
        egui::ScrollArea::vertical()
            .id_salt("log")
            .max_height(LOG_HEIGHT)
            .auto_shrink([false, true])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in self.controller.messages() {
                    ui.label(line.as_str());
                }
            });
    }
}

/// A slider edit is finished when a drag ends, or when the value changed without a drag
/// (keyboard, a typed number, UI Automation). The settings are saved then, not on every
/// step of a drag.
fn edit_finished(slider: &egui::Response) -> bool {
    slider.drag_stopped() || (slider.changed() && !slider.dragged())
}

fn level_meter(ui: &mut egui::Ui, level: f32) {
    ui.add(
        egui::ProgressBar::new(level)
            .desired_width(METER_WIDTH)
            .text(LEVEL_LABEL),
    );
}
