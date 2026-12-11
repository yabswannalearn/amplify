//! The window: draws what the controller reports and passes on what the user does.
//! No rules, no file access and no device calls here.

use std::time::Instant;

use eframe::egui;

use crate::controller::{self, Controller, Playback};

const TITLE: &str = "amplify";
const WINDOW_SIZE: [f32; 2] = [560.0, 560.0];
/// The log shows about this many points of lines and scrolls for the rest.
const LOG_HEIGHT: f32 = 140.0;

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
        for (index, choice) in picker.choices.iter().enumerate() {
            let selected = index == picker.selected;
            if ui.radio(selected, choice.label.as_str()).clicked() && !selected {
                self.controller.choose_source(choice.source.clone());
            }
        }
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
            ui.label(format!("Source: {source}"));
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
            return;
        }
        ui.label("Speakers:");
        for row in rows {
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
