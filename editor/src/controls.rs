//! Texture selection, compression settings and storage estimates for the editor.

use crate::Image;
use egui::{Align, Button, Color32, ComboBox, DragValue, Grid, Layout, RichText, Ui};
use tsnc::{blocks::block_count, bundle::Bundle, gpu::Options};

const ACCENT: Color32 = Color32::from_rgb(79, 211, 186);
const SURFACES: [Color32; 5] = [
    ACCENT,
    Color32::from_rgb(129, 175, 244),
    Color32::from_rgb(218, 161, 102),
    Color32::from_rgb(214, 138, 193),
    Color32::from_rgb(188, 175, 255),
];
const STORAGE: [&str; 8] = [
    "Raw RGBA8",
    "BC1",
    "BC2",
    "BC3",
    "BC4",
    "BC5",
    "BC6H",
    "BC7",
];
const DEFAULT_FORMATS: [usize; 4] = [7, 5, 1, 7];
const PRESETS: [&str; 4] = ["Preview", "Low", "Medium", "High"];

pub struct Controls {
    pub options: Options,
    pub steps: u32,
    pub cadence: u32,
    pub auto_preview: bool,
    pub mlp_history: bool,
    pub latent_history: bool,
    formats: [usize; 4],
}

impl Default for Controls {
    fn default() -> Self {
        let (options, steps) = preset(0);
        Self {
            options,
            steps,
            cadence: 25,
            auto_preview: true,
            mlp_history: true,
            latent_history: true,
            formats: DEFAULT_FORMATS,
        }
    }
}

// Match the editor's preset shapes, activations and durations. Use the
// portable optimizer's learning rates for its normalized gradients.
fn preset(index: usize) -> (Options, u32) {
    let options = Options {
        batch_size: 512,
        latents: 4,
        hidden: if index < 2 { 16 } else { 32 },
        activation: u8::from(index >= 2),
        downscale: match index {
            0 | 1 => [1, 2, 4, 8],
            2 => [1, 1, 2, 4],
            _ => [1, 1, 2, 2],
        },
        ..Options::default()
    };
    (options, if index == 0 { 100 } else { 10_000 })
}

fn bytes(n: u64) -> String {
    for (unit, size) in [("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)] {
        if n >= size {
            return format!("{:.2} {unit}", n as f64 / size as f64);
        }
    }
    format!("{n} B")
}

fn mip_count(w: u32, h: u32) -> u32 {
    w.max(h).max(1).ilog2() + 1
}

fn storage(w: u32, h: u32, format: usize) -> u64 {
    let mips = mip_count(w, h);
    match format {
        0 => (0..mips)
            .map(|m| u64::from((w >> m).max(1)) * u64::from((h >> m).max(1)) * 4)
            .sum(),
        1 | 4 => block_count(w, h, mips) * 8,
        _ => block_count(w, h, mips) * 16,
    }
}

struct Estimate {
    dims: Vec<(u32, u32)>,
    payload: Vec<u64>,
    history: u64,
}

impl Controls {
    fn estimate(&self, w: u32, h: u32, textures: usize) -> Estimate {
        let d = u64::from(self.options.hidden);
        let weights = 13 * d + (d + 1) * (d + textures as u64 * 3);
        let mut tracked = if self.mlp_history { weights } else { 0 };
        let mut dims = Vec::new();
        let mut payload = Vec::new();
        for &factor in self
            .options
            .downscale
            .iter()
            .take(self.options.latents as usize)
        {
            let (x, y) = ((w / factor).max(1), (h / factor).max(1));
            dims.push((x, y));
            payload.push(storage(x, y, 1));
            if self.latent_history {
                tracked += block_count(x, y, 1) * 22;
            }
        }
        payload.push(weights * 2);
        let history = tracked * 20 * u64::from(self.steps.div_ceil(self.cadence));
        Estimate {
            dims,
            payload,
            history,
        }
    }

    pub fn reset_order(&mut self) {
        self.formats = DEFAULT_FORMATS;
    }

    /// Keep the selected texture and its comparison format together on edits.
    fn edit<T>(
        &mut self,
        items: &mut Vec<T>,
        selected: &mut usize,
        from: usize,
        to: Option<usize>,
    ) {
        if let Some(to) = to {
            items.swap(from, to);
            self.formats.swap(from, to);
            if *selected == from {
                *selected = to;
            } else if *selected == to {
                *selected = from;
            }
        } else {
            items.remove(from);
            self.formats[from..].rotate_left(1);
            self.formats[items.len()] = DEFAULT_FORMATS[items.len()];
            if *selected > from || *selected >= items.len() {
                *selected = selected.saturating_sub(1);
            }
        }
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        images: &mut Vec<Image>,
        bundle: Option<&Bundle>,
        selected: &mut usize,
        training: bool,
    ) -> bool {
        ui.heading("Texture set");
        ui.add_space(4.);
        if images.is_empty() {
            if let Some(bundle) = bundle {
                if let (Some(layer), Some(base)) = (bundle.layers.last(), bundle.latents.first()) {
                    for i in 0..(layer.outputs / 3) as usize {
                        ui.selectable_value(selected, i, format!("Output {}", i + 1));
                    }
                    let bits = if bundle.format == 1 { 16 } else { 32 };
                    ui.label(format!(
                        "{} × {}   ·   RGB   ·   {} mips   ·   FP{bits}",
                        base.width, base.height, base.mip_count
                    ));
                }
                serialized_size(ui, bundle);
                return false;
            }
            ui.weak("Drop images here to build a texture set, or open a .tsnc file.");
        }
        let mut edit = None;
        for (i, image) in images.iter().enumerate() {
            ui.push_id(i, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.;
                    ui.spacing_mut().button_padding.x = 2.;
                    let name = Button::selectable(*selected == i, &image.name).truncate();
                    if ui
                        .add_sized([(ui.available_width() - 90.).max(60.), 24.], name)
                        .on_hover_text(&image.name)
                        .clicked()
                    {
                        *selected = i;
                    }
                    for (label, help, target, enabled) in [
                        ("", "Move up", Some(i.saturating_sub(1)), i > 0),
                        ("", "Move down", Some(i + 1), i + 1 < images.len()),
                        ("×", "Remove texture", None, true),
                    ] {
                        let button = ui
                            .add_enabled(
                                enabled && !training,
                                Button::new(label).min_size(egui::vec2(24., 24.)),
                            )
                            .on_hover_text(help);
                        if let Some(destination) = target {
                            // Draw chevrons so movement controls work with every font.
                            let c = button.rect.center();
                            let dy = if destination <= i { -2. } else { 2. };
                            let color = if button.enabled() {
                                ui.visuals().text_color()
                            } else {
                                ui.visuals().weak_text_color()
                            };
                            ui.painter().line(
                                vec![
                                    c + egui::vec2(-4., -dy),
                                    c + egui::vec2(0., dy),
                                    c + egui::vec2(4., -dy),
                                ],
                                egui::Stroke::new(1.5_f32, color),
                            );
                        }
                        if button.clicked() {
                            edit = Some((i, target));
                        }
                    }
                });
                ui.small(format!(
                    "{} × {}   ·   {} ch   ·   {} mips   ·   RGB8",
                    image.width,
                    image.height,
                    image.channels,
                    mip_count(image.width, image.height)
                ));
            });
        }
        if let Some((from, to)) = edit {
            self.edit(images, selected, from, to);
            return true;
        }

        ui.add_space(6.);
        ui.separator();
        ui.heading("Compression");
        ui.add_enabled_ui(!training, |ui| self.settings(ui));

        if let Some(base) = images.first() {
            let estimate = self.estimate(base.width, base.height, images.len());
            if estimate.history != 0 {
                ui.small(format!("Raw history   {}   ·   64 MiB cache", bytes(estimate.history)))
                    .on_hover_text("All scheduled checkpoint samples before eviction. The inspector keeps up to 64 checkpoints per category (16 MiB MLP, 48 MiB latent). Latent snapshots over 24 MiB retain just the selected block.");
            }
            if images.len() >= 2 {
                self.footprint(ui, images, &estimate);
            }
        }
        if let Some(bundle) = bundle {
            serialized_size(ui, bundle);
        }
        false
    }

    fn settings(&mut self, ui: &mut Ui) {
        let o = &mut self.options;
        let active = (0..PRESETS.len()).find(|&i| {
            let (preset, steps) = preset(i);
            steps == self.steps
                && preset.activation == o.activation
                && preset.hidden == o.hidden
                && preset.batch_size == o.batch_size
                && preset.latents == o.latents
                && preset.downscale == o.downscale
                && preset.mlp_rate == o.mlp_rate
                && preset.latent_rate == o.latent_rate
        });
        Grid::new("compression")
            .num_columns(2)
            .spacing([14., 6.])
            .show(ui, |ui| {
                ui.label("Quality");
                ComboBox::from_id_salt("quality")
                    .selected_text(active.map_or("Custom", |i| PRESETS[i]))
                    .show_ui(ui, |ui| {
                        for (i, name) in PRESETS.iter().enumerate() {
                            if ui.selectable_label(active == Some(i), *name).clicked() {
                                (*o, self.steps) = preset(i);
                            }
                        }
                    });
                ui.end_row();
                ui.label("Iterations");
                ui.add(DragValue::new(&mut self.steps).range(1..=100_000).speed(5));
                ui.end_row();
                ui.label("Batch size")
                    .on_hover_text("Training samples per step");
                ui.add(DragValue::new(&mut o.batch_size).range(1..=4096));
                ui.end_row();
                ui.label("Hidden width");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut o.hidden, 16, "16");
                    ui.selectable_value(&mut o.hidden, 32, "32");
                });
                ui.end_row();
                ui.label("Activation");
                let functions = ["ReLU", "SiLU", "GELU"];
                ComboBox::from_id_salt("activation")
                    .selected_text(functions[o.activation as usize])
                    .show_ui(ui, |ui| {
                        for (i, function) in functions.iter().enumerate() {
                            ui.selectable_value(&mut o.activation, i as u8, *function);
                        }
                    });
                ui.end_row();
                for (label, rate) in [
                    ("MLP learning rate", &mut o.mlp_rate),
                    ("Latent learning rate", &mut o.latent_rate),
                ] {
                    ui.label(label);
                    ui.add(
                        DragValue::new(rate)
                            .speed(0.0001)
                            .range(0.0..=1.0)
                            .fixed_decimals(6),
                    );
                    ui.end_row();
                }
                ui.label("Latent surfaces");
                ui.horizontal(|ui| {
                    for n in 2..=4 {
                        ui.selectable_value(&mut o.latents, n, n.to_string());
                    }
                });
                ui.end_row();
                for (i, &color) in SURFACES.iter().take(o.latents as usize).enumerate() {
                    ui.colored_label(color, format!("L{} downscale", i + 1));
                    ui.add_enabled_ui(i != 0, |ui| {
                        let factor = &mut o.downscale[i];
                        ComboBox::from_id_salt(("scale", i))
                            .selected_text(format!("1 / {factor}"))
                            .show_ui(ui, |ui| {
                                for n in [1, 2, 4, 8, 16] {
                                    ui.selectable_value(factor, n, format!("1 / {n}"));
                                }
                            });
                    })
                    .response
                    .on_hover_text("The first surface defines full output resolution.");
                    ui.end_row();
                }
                ui.label("Checkpoint every");
                ui.add(
                    DragValue::new(&mut self.cadence)
                        .range(1..=100_000)
                        .suffix(" steps"),
                );
                ui.end_row();
            });
        ui.checkbox(&mut self.auto_preview, "Preview at checkpoints");
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.mlp_history, "MLP history");
            ui.checkbox(&mut self.latent_history, "Latent history");
        });
    }

    fn footprint(&mut self, ui: &mut Ui, images: &[Image], estimate: &Estimate) {
        ui.add_space(6.);
        ui.separator();
        ui.heading("Footprint");
        ui.small("Comparison formats include the full mip chain.");
        let mut sizes = Vec::new();
        for (i, (image, format)) in images.iter().zip(&mut self.formats).enumerate() {
            ui.horizontal(|ui| {
                ui.colored_label(SURFACES[i], format!("T{}", i + 1))
                    .on_hover_text(&image.name);
                ComboBox::from_id_salt(("storage", i))
                    .selected_text(STORAGE[*format])
                    .show_index(ui, format, STORAGE.len(), |i| STORAGE[i]);
                let size = storage(image.width, image.height, *format);
                sizes.push(size);
                trailing(ui, bytes(size));
            });
        }
        let source = sizes.iter().sum::<u64>();
        let compressed = estimate.payload.iter().sum::<u64>();
        let max = source.max(compressed);
        bar(ui, "Source", &sizes, max);
        bar(ui, "TSNC payload", &estimate.payload, max);
        for (i, (w, h)) in estimate.dims.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.colored_label(SURFACES[i], format!("L{}    {w} × {h}", i + 1));
                trailing(ui, bytes(estimate.payload[i]));
            });
        }
        ui.horizontal(|ui| {
            ui.colored_label(SURFACES[estimate.dims.len()], "FP16 network");
            trailing(ui, bytes(estimate.payload[estimate.dims.len()]));
        });
        ui.horizontal(|ui| {
            ui.strong("Payload ratio");
            trailing(ui, format!("{:.2}×", source as f64 / compressed as f64));
        });
    }
}

fn serialized_size(ui: &mut Ui, bundle: &Bundle) {
    if let Ok(n) = bundle.serialized_size() {
        ui.horizontal(|ui| {
            ui.label("Serialized TSNC");
            trailing(ui, bytes(n));
        });
    }
}

fn trailing(ui: &mut Ui, text: String) {
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        ui.label(RichText::new(text).monospace());
    });
}

fn bar(ui: &mut Ui, title: &str, segments: &[u64], scale: u64) {
    ui.horizontal(|ui| {
        ui.strong(title);
        trailing(ui, bytes(segments.iter().sum()));
    });
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 10.), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 2., ui.visuals().extreme_bg_color);
    let mut segment = rect;
    for (&n, color) in segments.iter().zip(SURFACES) {
        segment.max.x = segment.min.x + rect.width() * (n as f32 / scale as f32);
        painter.rect_filled(segment, 1., color);
        segment.min.x = segment.max.x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorder_and_remove_keep_selection_and_formats() {
        let mut controls = Controls::default();
        let mut items = vec!["diff", "norm", "arm"];
        let mut selected = 1;
        controls.edit(&mut items, &mut selected, 1, Some(2));
        assert_eq!((items[selected], controls.formats[selected]), ("norm", 5));
        controls.edit(&mut items, &mut selected, 0, None);
        assert_eq!((items[selected], controls.formats[selected]), ("norm", 5));
        controls.edit(&mut items, &mut selected, 1, None);
        assert_eq!((items[selected], controls.formats[selected]), ("arm", 1));
        controls.edit(&mut items, &mut selected, 0, None);
        assert_eq!(selected, 0);
    }

    #[test]
    fn storage_counts_partial_blocks_and_mip_tail() {
        assert_eq!(storage(5, 3, 0), (15 + 2 + 1) * 4);
        for format in 1..=7 {
            assert_eq!(
                storage(5, 3, format),
                if matches!(format, 1 | 4) { 32 } else { 64 }
            );
        }
    }

    #[test]
    fn estimate_splits_training_history_from_payload() {
        let mut controls = Controls::default();
        let estimate = controls.estimate(4, 4, 3);
        let params = 13 * 16 + 17 * (16 + 9);
        assert_eq!(estimate.payload, [24, 16, 8, 8, params * 2]);
        assert_eq!(estimate.history, (params + 4 * 22) * 20 * 4);
        controls.mlp_history = false;
        controls.latent_history = false;
        let no_history = controls.estimate(4, 4, 3);
        assert_eq!(no_history.payload, estimate.payload);
        assert_eq!(no_history.history, 0);
    }
}
