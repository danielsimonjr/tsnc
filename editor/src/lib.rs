//! Cross-platform TSNC texture set editor.
#![forbid(unsafe_code)]
mod controls;
mod document;
mod inspector;
mod session;
mod viewport;

use document::{Image, Import};
use egui::{Color32, RichText, Ui};
use session::{Command, Event, Session};
use tsnc::bundle::Bundle;

const ACCENT: Color32 = Color32::from_rgb(79, 211, 186);
const BG: Color32 = Color32::from_rgb(15, 19, 25);
const PANEL: Color32 = Color32::from_rgb(24, 29, 36);

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub async fn start(canvas: web_sys::HtmlCanvasElement) -> Result<(), wasm_bindgen::JsValue> {
    eframe::WebRunner::new()
        .start(
            canvas,
            eframe::WebOptions::default(),
            Box::new(|cc| Ok(Box::new(Editor::new(cc)))),
        )
        .await
}

#[cfg(target_arch = "wasm32")]
fn spawn(future: impl Future<Output = ()> + 'static) {
    wasm_bindgen_futures::spawn_local(future);
}
#[cfg(not(target_arch = "wasm32"))]
fn spawn(future: impl Future<Output = ()> + Send + 'static) {
    std::thread::spawn(move || pollster::block_on(future));
}

type FileResult = Result<Option<Import>, String>;

#[derive(Default)]
pub struct Editor {
    images: Vec<Image>,
    bundle: Option<Bundle>,
    title: String,
    controls: controls::Controls,
    viewport: viewport::Viewport,
    inspector: inspector::Inspector,
    session: Option<Session>,
    paused: bool,
    iteration: u32,
    loss: Option<f32>,
    files: Option<async_channel::Receiver<FileResult>>,
    error: Option<String>,
    show_inputs: bool,
    show_model: bool,
}

impl Editor {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = PANEL;
        visuals.window_fill = PANEL;
        visuals.extreme_bg_color = BG;
        visuals.faint_bg_color = Color32::from_rgb(30, 37, 46);
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(43, 51, 61);
        visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(43, 51, 61);
        visuals.widgets.noninteractive.fg_stroke.color = Color32::from_rgb(210, 218, 226);
        visuals.selection.bg_fill = Color32::from_rgb(30, 82, 78);
        visuals.selection.stroke.color = ACCENT;
        visuals.hyperlink_color = ACCENT;
        cc.egui_ctx.set_visuals(visuals);
        cc.egui_ctx.style_mut(|style| {
            style.spacing.item_spacing = egui::vec2(8., 7.);
            style.spacing.button_padding = egui::vec2(9., 5.);
            style.spacing.interact_size.y = 24.;
            style
                .text_styles
                .insert(egui::TextStyle::Heading, egui::FontId::proportional(17.));
        });
        Self {
            show_inputs: true,
            show_model: true,
            ..Self::default()
        }
    }

    fn reset_output(&mut self) {
        self.bundle = None;
        self.title.clear();
        self.iteration = 0;
        self.loss = None;
        self.error = None;
        self.viewport.clear();
        self.inspector.clear();
    }

    fn clear(&mut self) {
        self.reset_output();
        self.images.clear();
        self.controls.reset_order();
    }

    fn apply(&mut self, result: FileResult) {
        match result {
            Ok(Some(Import::Images(images))) => match document::append(&mut self.images, images) {
                Ok(()) => self.reset_output(),
                Err(e) => self.error = Some(e),
            },
            Ok(Some(Import::Set(name, bundle))) => {
                self.clear();
                self.bundle = Some(bundle);
                self.title = name;
            }
            Ok(None) => {}
            Err(e) => self.error = Some(e),
        }
    }

    fn file_task(
        &mut self,
        ctx: &egui::Context,
        #[cfg(not(target_arch = "wasm32"))] future: impl Future<Output = FileResult> + Send + 'static,
        #[cfg(target_arch = "wasm32")] future: impl Future<Output = FileResult> + 'static,
    ) {
        let (tx, rx) = async_channel::bounded(1);
        self.files = Some(rx);
        let ctx = ctx.clone();
        spawn(async move {
            let _ = tx.send(future.await).await;
            ctx.request_repaint();
        });
    }

    fn train(&mut self, ctx: &egui::Context) {
        self.reset_output();
        self.paused = false;
        let c = &self.controls;
        self.session = Some(Session::start(
            ctx,
            &self.images,
            session::Settings {
                options: c.options,
                steps: c.steps,
                cadence: c.cadence,
                preview: c.auto_preview,
                mlp: c.mlp_history,
                latents: c.latent_history,
            },
        ));
    }

    fn receive(&mut self) {
        if let Some(rx) = &self.files {
            match rx.try_recv() {
                Ok(result) => {
                    self.files = None;
                    self.apply(result);
                }
                Err(async_channel::TryRecvError::Closed) => {
                    self.files = None;
                    self.error = Some("File operation interrupted".into());
                }
                Err(_) => {}
            }
        }
        // Cap event handling per frame to let paint and input catch up.
        for _ in 0..2 {
            let Some(session) = &self.session else { break };
            match session.events.try_recv() {
                Ok(Event::Progress(i)) => self.iteration = i,
                Ok(Event::Paused(value)) => self.paused = value,
                Ok(Event::Snapshot(cp, preview)) => {
                    self.iteration = cp.iteration;
                    self.loss = Some(cp.loss);
                    self.inspector.record(
                        &cp,
                        self.controls.mlp_history,
                        self.controls.latent_history,
                    );
                    if preview {
                        self.bundle = Some(cp.bundle);
                        self.viewport.checkpoint();
                    }
                }
                Ok(Event::Finished(result)) => {
                    self.session = None;
                    self.paused = false;
                    self.error = result.err();
                }
                Err(async_channel::TryRecvError::Empty) => break,
                Err(_) => {
                    self.session = None;
                    self.error = Some("Training interrupted".into());
                }
            }
        }
    }
}

fn primary(title: &str) -> egui::Button<'_> {
    egui::Button::new(RichText::new(title).strong().color(BG))
        .fill(ACCENT)
        .min_size(egui::vec2(100., 29.))
}

fn mark(ui: &mut Ui, size: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::Vec2::splat(size), egui::Sense::hover());
    let o = rect.center();
    for (dy, color) in [
        (0.21, Color32::from_rgb(48, 105, 113)),
        (0., Color32::from_rgb(50, 160, 151)),
        (-0.21, ACCENT),
    ] {
        let center = o + egui::vec2(0., dy * size);
        let x = egui::vec2(0.48 * size, 0.);
        let y = egui::vec2(0., 0.24 * size);
        ui.painter().add(egui::Shape::convex_polygon(
            vec![center - x, center - y, center + x, center + y],
            color,
            egui::Stroke::new(size * 0.04, BG),
        ));
    }
}

impl Editor {
    fn toolbar(&mut self, ui: &mut Ui, compact: bool) {
        let idle = self.files.is_none() && self.session.is_none();
        ui.horizontal_wrapped(|ui| {
            mark(ui, 26.);
            ui.label(RichText::new("TSNC").size(18.).strong());
            if !compact {
                ui.weak("Texture editor");
            }
            ui.add_space(5.);
            ui.separator();
            if ui.add_enabled(idle, egui::Button::new("New")).clicked() {
                self.clear();
            }
            if ui
                .add_enabled(idle, egui::Button::new("Open…"))
                .on_hover_text("Open a bundle or add images")
                .clicked()
            {
                self.file_task(ui.ctx(), document::load(vec![]));
            }
            if ui
                .add_enabled(
                    self.files.is_none() && self.bundle.is_some(),
                    egui::Button::new("Save .tsnc"),
                )
                .clicked()
                && let Some(bundle) = &self.bundle
            {
                match bundle.to_bytes() {
                    Ok(bytes) => self.file_task(ui.ctx(), async {
                        document::save(bytes).await.map(|()| None)
                    }),
                    Err(e) => self.error = Some(e),
                }
            }
            if self.files.is_some() {
                ui.spinner();
            }
            if !compact {
                ui.add_space(6.);
                ui.separator();
            }
            if ui.toggle_value(&mut self.show_inputs, "Inputs").clicked() && compact {
                self.show_model = false;
            }
            if ui.toggle_value(&mut self.show_model, "Inspector").clicked() && compact {
                self.show_inputs = false;
            }
            if !compact && !self.title.is_empty() {
                ui.add(egui::Label::new(&self.title).truncate());
            }
        });
    }

    fn transport(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            if let Some(session) = &self.session {
                if ui
                    .add(primary(if self.paused { "Resume" } else { "Pause" }))
                    .clicked()
                {
                    session.send(if self.paused {
                        Command::Resume
                    } else {
                        Command::Pause
                    });
                }
                if ui
                    .add_enabled(self.paused, egui::Button::new("Step"))
                    .clicked()
                {
                    session.send(Command::Step);
                }
                if ui.button("Checkpoint").clicked() {
                    session.send(Command::Checkpoint);
                }
                if ui.button("Cancel").clicked() {
                    session.send(Command::Cancel);
                }
                ui.add(
                    egui::ProgressBar::new(
                        self.iteration as f32 / self.controls.steps.max(1) as f32,
                    )
                    .desired_width(130.)
                    .fill(ACCENT),
                );
            } else {
                let ready = self.images.len() >= 2 && self.files.is_none();
                if ui.add_enabled(ready, primary("Train on GPU")).clicked() {
                    self.train(ui.ctx());
                }
                if !ready && self.images.len() < 2 {
                    ui.weak(if self.images.is_empty() && self.bundle.is_some() {
                        "Viewing a saved bundle"
                    } else {
                        "Training requires 2–4 matching textures"
                    });
                }
            }
            if self.session.is_some() || self.iteration > 0 {
                let label = if self.paused {
                    "Paused"
                } else if self.session.is_some() && self.iteration == 0 {
                    "Initializing GPU"
                } else {
                    "Iteration"
                };
                ui.monospace(format!(
                    "{label}  {} / {}",
                    self.iteration, self.controls.steps
                ));
            }
            if let Some(loss) = self.loss {
                ui.monospace(format!("Checkpoint MAE  {loss:.5}"));
            }
        });
    }

    fn empty(&mut self, ui: &mut Ui) {
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.42 - 96.).max(8.));
            mark(ui, 58.);
            ui.add_space(10.);
            ui.label(RichText::new("Create a texture set").size(24.).strong());
            ui.weak("Drop matching images or a .tsnc bundle here.");
            ui.add_space(10.);
            ui.add_enabled_ui(self.files.is_none(), |ui| {
                ui.vertical_centered(|ui| {
                    if ui
                        .add_sized([148., 34.], primary("Choose files…"))
                        .clicked()
                    {
                        self.file_task(ui.ctx(), document::load(vec![]));
                    }
                    if ui
                        .add_sized([148., 32.], egui::Button::new("Try sample material"))
                        .clicked()
                    {
                        self.apply(Ok(Some(Import::Images(document::sample()))));
                    }
                });
            });
        });
    }
}

impl eframe::App for Editor {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.receive();
        let compact = ctx.content_rect().width() < 1000.;
        if compact && self.show_inputs && self.show_model {
            self.show_model = false;
        }
        if self.session.is_some() || self.files.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        } else {
            let files = ctx.input(|i| i.raw.dropped_files.clone());
            if !files.is_empty() {
                self.file_task(ctx, document::load(files));
            }
        }
        let bar = egui::Frame::new()
            .inner_margin(egui::Margin::symmetric(12, 9))
            .fill(PANEL);
        egui::TopBottomPanel::top("toolbar")
            .frame(bar)
            .show(ctx, |ui| self.toolbar(ui, compact));
        egui::TopBottomPanel::bottom("transport")
            .frame(bar)
            .show(ctx, |ui| {
                if let Some(message) = &self.error {
                    let close = ui
                        .horizontal(|ui| {
                            let close = ui.small_button("Dismiss").clicked();
                            ui.colored_label(Color32::from_rgb(248, 167, 134), message);
                            close
                        })
                        .inner;
                    if close {
                        self.error = None;
                    }
                }
                self.transport(ui);
            });
        let panel = egui::Frame::new().inner_margin(13).fill(PANEL);
        if self.show_inputs {
            egui::SidePanel::left("inputs")
                .frame(panel)
                .default_width(315.)
                .width_range(298. ..=480.)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let mut index = self.viewport.image_index();
                            if self.controls.show(
                                ui,
                                &mut self.images,
                                self.bundle.as_ref(),
                                &mut index,
                                self.session.is_some() || self.files.is_some(),
                            ) {
                                self.reset_output();
                            }
                            self.viewport.set_image(index);
                        });
                });
        }
        if self.show_model {
            egui::SidePanel::right("inspector")
                .frame(panel)
                .default_width(320.)
                .width_range(302. ..=600.)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            self.inspector.show(ui, self.bundle.as_ref());
                        });
                });
        }
        egui::CentralPanel::default()
            .frame(panel.fill(BG))
            .show(ctx, |ui| {
                if self.images.is_empty() && self.bundle.is_none() {
                    self.empty(ui);
                } else {
                    self.viewport.show(ui, &self.images, self.bundle.as_ref());
                }
            });
    }
}
