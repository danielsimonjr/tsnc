//! Training diagnostics are transient and never written into a TSNC bundle.
//! Each category keeps its own rolling buffer, so large images cannot evict
//! the network history. A large latent set is sampled at the selected block.
use egui::{Color32, Rect, Sense, Stroke, Ui, pos2, vec2};
use std::collections::VecDeque;
use tsnc::{
    blocks::decode_bc1_block,
    bundle::Bundle,
    gpu::{Checkpoint, Sample},
};

const TEAL: Color32 = Color32::from_rgb(79, 211, 186);
const STABLE: Color32 = Color32::from_rgb(155, 235, 110);
const GOLD: Color32 = Color32::from_rgb(255, 193, 94);
const MUTED: Color32 = Color32::from_rgb(83, 107, 122);
const CANVAS: Color32 = Color32::from_rgb(14, 20, 27);
const MAX_CHECKPOINTS: usize = 64;
const MIB: usize = 1024 * 1024;
const BLOCK_PARAMS: usize = 22;

struct Record {
    step: u32,
    start: usize,
    samples: Box<[Sample]>,
}

impl Record {
    fn get(&self, index: usize) -> Option<Sample> {
        self.samples.get(index.checked_sub(self.start)?).copied()
    }
}

#[derive(Default)]
struct History(VecDeque<Record>);

impl History {
    // Drop older frames *before* cloning, to stay within budget during capture.
    fn push(&mut self, step: u32, start: usize, samples: &[Sample], budget: usize) {
        if samples.is_empty() || std::mem::size_of_val(samples) > budget {
            return;
        }
        if let Some(prev) = self.0.back() {
            if step < prev.step || prev.start != start || prev.samples.len() != samples.len() {
                self.0.clear();
            } else if step == prev.step {
                self.0.pop_back();
            }
        }
        let count = (budget / std::mem::size_of_val(samples)).min(MAX_CHECKPOINTS);
        while self.0.len() >= count {
            self.0.pop_front();
        }
        self.0.push_back(Record {
            step,
            start,
            samples: samples.into(),
        });
    }

    fn stable(&self, index: usize, duration: usize) -> bool {
        if duration < 2 || self.0.len() < duration {
            return false;
        }
        stable(
            self.0
                .iter()
                .rev()
                .take(duration)
                .map(|frame| frame.get(index).map_or(f32::NAN, |s| s.value)),
        )
    }
}

fn stable(values: impl Iterator<Item = f32>) -> bool {
    let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
    for value in values {
        if !value.is_finite() {
            return false;
        }
        min = min.min(value);
        max = max.max(value);
    }
    // Match editorDocumentReadStabilityRange in the Windows editor.
    min.is_finite() && max - min <= 1e-5 + 1e-3 * min.abs().max(max.abs())
}

fn layer_offset(bundle: &Bundle, layer: usize) -> usize {
    // Telemetry is tightly packed, unlike the serialized v2 parameters.
    bundle.layers[..layer]
        .iter()
        .map(|l| (l.inputs as usize + 1) * l.outputs as usize)
        .sum()
}

fn latent_offset(bundle: &Bundle, surface: usize) -> usize {
    bundle.latents[..surface]
        .iter()
        .map(|l| l.width.div_ceil(4) as usize * l.height.div_ceil(4) as usize * BLOCK_PARAMS)
        .sum()
}

fn block_index(width: usize, x: usize, y: usize) -> usize {
    y / 4 * width.div_ceil(4) + x / 4
}

// The first six values describe the two endpoints. The remaining sixteen
// are interpolation values, including padding in partial edge blocks.
fn parameter(width: usize, x: usize, y: usize, component: usize) -> usize {
    let slot = if component == 0 {
        6 + (y % 4) * 4 + x % 4
    } else {
        component - 1
    };
    block_index(width, x, y) * BLOCK_PARAMS + slot
}

#[derive(Default, PartialEq, Clone, Copy)]
enum Mode {
    #[default]
    Exact,
    Mean,
    All,
}

#[derive(Default)]
struct Network {
    layer: usize,
    neuron: usize,
    edge: usize,
    mode: Mode,
}

#[derive(Default)]
struct Surface {
    index: usize,
    level: u32,
    x: usize,
    y: usize,
    component: usize,
    // Rebuilt on checkpoint, selection or stability-window changes.
    image: Option<([usize; 4], egui::TextureHandle)>,
}

#[derive(Default)]
pub struct Inspector {
    network: Network,
    surface: Surface,
    latents_tab: bool,
    stability: bool,
    window: usize,
    mlp: History,
    latents: History,
    block_only: bool,
}

impl Inspector {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn clear_history(&mut self) {
        self.latents.0.clear();
        self.mlp.0.clear();
        self.surface.image = None;
        self.block_only = false;
    }

    pub fn record(&mut self, checkpoint: &Checkpoint, mlp: bool, latents: bool) {
        self.surface.image = None;
        let step = checkpoint.iteration;
        if mlp {
            self.mlp.push(step, 0, &checkpoint.mlp, 16 * MIB);
        }
        if latents && !checkpoint.latents.is_empty() {
            const BUDGET: usize = 48 * MIB;
            self.block_only = std::mem::size_of_val(checkpoint.latents.as_slice()) > BUDGET / 2;
            if self.block_only {
                let bundle = &checkpoint.bundle;
                let Some(latent) = bundle.latents.get(self.surface.index) else {
                    return;
                };
                let x = self.surface.x.min(latent.width as usize - 1);
                let y = self.surface.y.min(latent.height as usize - 1);
                let offset = latent_offset(bundle, self.surface.index)
                    + block_index(latent.width as usize, x, y) * BLOCK_PARAMS;
                if let Some(block) = checkpoint.latents.get(offset..offset + BLOCK_PARAMS) {
                    self.latents.push(step, offset, block, BUDGET);
                }
            } else {
                self.latents.push(step, 0, &checkpoint.latents, BUDGET);
            }
        }
    }

    pub fn show(&mut self, ui: &mut Ui, bundle: Option<&Bundle>) {
        ui.heading("Model inspector");
        let Some(bundle) = bundle else {
            ui.weak(
                "Open a texture set or run training to inspect the network and latent surfaces.",
            );
            return;
        };
        let activation = ["ReLU", "SiLU", "GELU"]
            .get(bundle.activation as usize)
            .unwrap_or(&"Unknown");
        let format = if bundle.format == 1 { "FP16" } else { "FP32" };
        ui.weak(format!(
            "{format}   ·   {activation}   ·   {} layers",
            bundle.layers.len()
        ));
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.latents_tab, false, "Network");
            ui.selectable_value(&mut self.latents_tab, true, "Latents");
        });
        let history = if self.latents_tab {
            &self.latents
        } else {
            &self.mlp
        };
        let count = history.0.len();
        let trainable = !self.latents_tab || self.surface.level == 0;
        if count >= 2 && trainable {
            self.window = self.window.clamp(2, count);
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.stability, "Stability");
                ui.spacing_mut().slider_width = 80.;
                ui.add(egui::Slider::new(&mut self.window, 2..=count).suffix(" pts"))
                    .on_hover_text("Number of recent checkpoints in the stability window");
            });
            if self.stability {
                ui.colored_label(STABLE, "Green marks stable parameters");
            }
        }
        let duration = if self.stability && trainable && count >= 2 {
            self.window
        } else {
            0
        };
        let (indices, mode) = if self.latents_tab {
            let Some(index) = self.surface.show(ui, bundle, history, duration) else {
                return;
            };
            (vec![index], Mode::Exact)
        } else {
            let indices = self.network.show(ui, bundle, history, duration);
            (indices, self.network.mode)
        };
        ui.add_space(8.);
        ui.separator();
        ui.heading("Training diagnostics");
        if self.latents_tab && self.surface.level != 0 {
            ui.weak("Only mip 0 is optimized. Other mips are generated from it.");
        } else if count == 0 {
            ui.weak("No recorded checkpoints for this view. TSNC files omit optimizer history.");
        } else {
            ui.weak(if count == 1 {
                "1 retained checkpoint".into()
            } else {
                format!("{count} retained checkpoints")
            });
            if self.latents_tab && self.block_only {
                ui.weak("Large surface set. History tracks the selected 4 × 4 block starting with the next checkpoint.");
            }
            let series = series(history, &indices, mode, self.window.max(2));
            if series.is_empty() {
                ui.weak("No samples for this selection yet.");
            } else {
                for (i, name) in [
                    "Value",
                    "Gradient",
                    "Adam first moment",
                    "Adam second moment",
                    "Applied delta",
                ]
                .iter()
                .enumerate()
                {
                    plot(ui, name, &series, i);
                }
            }
        }
        if (!self.latents.0.is_empty() || !self.mlp.0.is_empty())
            && ui.button("Clear history").clicked()
        {
            self.clear_history();
        }
    }
}

impl Network {
    fn show(
        &mut self,
        ui: &mut Ui,
        bundle: &Bundle,
        history: &History,
        duration: usize,
    ) -> Vec<usize> {
        // Archive inspection may precede the decoder's shape checks.
        if bundle.layers.is_empty()
            || bundle
                .layers
                .iter()
                .any(|l| !(1..=64).contains(&l.inputs) || !(1..=64).contains(&l.outputs))
        {
            ui.weak("Unsupported network dimensions.");
            return vec![];
        }
        self.layer = self.layer.min(bundle.layers.len() - 1);
        let counts: Vec<_> = std::iter::once(bundle.layers[0].inputs as usize)
            .chain(bundle.layers.iter().map(|l| l.outputs as usize))
            .collect();
        let height = (*counts.iter().max().unwrap() as f32 * 9. + 32.).clamp(190., 360.);
        let (response, painter) =
            ui.allocate_painter(vec2(ui.available_width(), height), Sense::click());
        let rect = response.rect;
        painter.rect_filled(rect, 5., CANVAS);
        let pos = |col: usize, n: usize| {
            pos2(
                rect.left() + (col as f32 + 0.5) * rect.width() / counts.len() as f32,
                rect.top() + 18. + (n as f32 + 0.5) * (height - 24.) / counts[col] as f32,
            )
        };
        if let Some(mouse) = response.interact_pointer_pos() {
            let col = ((mouse.x - rect.left()) / rect.width() * counts.len() as f32) as usize;
            if col > 0 && col < counts.len() {
                self.layer = col - 1;
                self.neuron =
                    ((mouse.y - rect.top() - 18.) * counts[col] as f32 / (height - 24.)) as usize;
            }
        }
        let layer = &bundle.layers[self.layer];
        let inputs = layer.inputs as usize;
        let outputs = layer.outputs as usize;
        self.neuron = self.neuron.min(outputs - 1);
        self.edge = self.edge.min(inputs);
        let offset = layer_offset(bundle, self.layer);
        for i in 0..inputs {
            let index = offset + i * outputs + self.neuron;
            let stroke = if history.stable(index, duration) {
                Stroke::new(1.6_f32, STABLE)
            } else if i == self.edge {
                Stroke::new(1.5_f32, GOLD)
            } else {
                Stroke::new(1.0_f32, MUTED)
            };
            painter.line_segment(
                [pos(self.layer, i), pos(self.layer + 1, self.neuron)],
                stroke,
            );
        }
        for (col, &count) in counts.iter().enumerate() {
            let label = if col == 0 {
                "Input".to_owned()
            } else {
                format!("L{col} · {count}")
            };
            painter.text(
                pos2(pos(col, 0).x, rect.top() + 9.),
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::monospace(10.),
                Color32::LIGHT_GRAY,
            );
            let start = layer_offset(bundle, col.saturating_sub(1));
            let radius = (0.34 * (height - 24.) / count as f32).min(3.4);
            for n in 0..count {
                let selected = col == self.layer + 1 && n == self.neuron;
                let color = if selected {
                    GOLD
                } else if duration == 0 {
                    TEAL
                } else if col > 0
                    && (0..=counts[col - 1])
                        .all(|i| history.stable(start + i * count + n, duration))
                {
                    STABLE
                } else {
                    MUTED
                };
                painter.circle_filled(
                    pos(col, n),
                    radius + (if selected { 1. } else { 0. }),
                    color,
                );
            }
        }

        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("inspector-layer")
                .width(65.)
                .selected_text(format!("Layer {}", self.layer + 1))
                .show_ui(ui, |ui| {
                    for i in 0..bundle.layers.len() {
                        ui.selectable_value(&mut self.layer, i, format!("Layer {}", i + 1));
                    }
                });
            ui.label("Neuron");
            ui.add(egui::DragValue::new(&mut self.neuron).range(0..=outputs - 1));
            let label = |i| {
                if i == inputs {
                    "Bias".to_owned()
                } else {
                    format!("Edge {i}")
                }
            };
            egui::ComboBox::from_id_salt("edge")
                .width(76.)
                .selected_text(label(self.edge))
                .show_ui(ui, |ui| {
                    for i in 0..=inputs {
                        ui.selectable_value(&mut self.edge, i, label(i));
                    }
                });
        });
        ui.monospace(format!("Bias    {:+.6}", layer.biases[self.neuron]));
        if self.edge < inputs {
            let index = self.edge * layer.biases.len() + self.neuron;
            ui.monospace(format!("Weight  {:+.6}", layer.weights[index]));
        }
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.mode, Mode::Exact, "Exact");
            ui.selectable_value(&mut self.mode, Mode::Mean, "Mean");
            ui.selectable_value(&mut self.mode, Mode::All, "All incoming");
        });
        let index = |i| offset + i * outputs + self.neuron;
        if self.mode == Mode::Exact {
            vec![index(self.edge)]
        } else {
            (0..=inputs).map(index).collect()
        }
    }
}

impl Surface {
    fn show(
        &mut self,
        ui: &mut Ui,
        bundle: &Bundle,
        history: &History,
        duration: usize,
    ) -> Option<usize> {
        self.index = self.index.min(bundle.latents.len().checked_sub(1)?);
        ui.horizontal(|ui| {
            ui.label("Surface");
            for i in 0..bundle.latents.len() {
                ui.selectable_value(&mut self.index, i, (i + 1).to_string());
            }
        });
        let surface = &bundle.latents[self.index];
        self.level = self.level.min(surface.mip_count - 1);
        ui.add(egui::Slider::new(&mut self.level, 0..=surface.mip_count - 1).text("Mip"));
        let width = (surface.width >> self.level).max(1) as usize;
        let height = (surface.height >> self.level).max(1) as usize;
        let origin = latent_offset(bundle, self.index);
        let key = [
            self.index,
            self.level as usize,
            if duration == 0 { 0 } else { self.component },
            duration,
        ];
        if self.image.as_ref().map(|(key, _)| *key) != Some(key) {
            let data = surface.mip(self.level).ok()?;
            // Sample at most 512 pixels along each axis. No full-size RGBA
            // allocation or oversized WebGL texture is required for 16K files.
            let size = [width.min(512), height.min(512)];
            let mut pixels = Vec::with_capacity(size[0] * size[1]);
            let mut cached = usize::MAX;
            let mut block = [[0; 4]; 16];
            for row in 0..size[1] {
                let y = row * height / size[1];
                for col in 0..size[0] {
                    let x = col * width / size[0];
                    let idx = origin + parameter(width, x, y, self.component);
                    let offset = block_index(width, x, y) * 8;
                    if cached != offset {
                        block = decode_bc1_block(u64::from_le_bytes(
                            data[offset..offset + 8].try_into().ok()?,
                        ));
                        cached = offset;
                    }
                    let [r, g, b, _] = block[(y % 4) * 4 + x % 4];
                    let color = Color32::from_rgb(r, g, b);
                    pixels.push(if self.level == 0 && history.stable(idx, duration) {
                        STABLE
                    } else if duration > 0 {
                        color.gamma_multiply(0.45)
                    } else {
                        color
                    });
                }
            }
            self.image = Some((
                key,
                ui.ctx().load_texture(
                    "latent",
                    egui::ColorImage::new(size, pixels),
                    egui::TextureOptions::NEAREST,
                ),
            ));
        }
        let texture = &self.image.as_ref()?.1;
        let dims = vec2(width as f32, height as f32);
        let size = dims * (ui.available_width() / dims.x).min(228. / dims.y);
        let response =
            ui.add(egui::Image::new((texture.id(), size)).sense(Sense::click_and_drag()));
        let rect = response.rect;
        let cell = rect.size() / dims;
        if let Some(pos) = response.interact_pointer_pos() {
            let texel = (pos - rect.min) / cell;
            self.x = texel.x as usize;
            self.y = texel.y as usize;
        }
        self.x = self.x.min(width - 1);
        self.y = self.y.min(height - 1);
        let center = rect.min + vec2(self.x as f32 + 0.5, self.y as f32 + 0.5) * cell;
        ui.painter().rect_stroke(
            Rect::from_center_size(center, cell.max(vec2(6., 6.))),
            0.,
            (1.5, GOLD),
            egui::StrokeKind::Inside,
        );
        ui.horizontal(|ui| {
            ui.label(format!("{width} × {height}"));
            ui.label("X");
            ui.add(egui::DragValue::new(&mut self.x).range(0..=width - 1));
            ui.label("Y");
            ui.add(egui::DragValue::new(&mut self.y).range(0..=height - 1));
        });
        let choices = [
            "Interpolation",
            "Endpoint 0 R",
            "Endpoint 0 G",
            "Endpoint 0 B",
            "Endpoint 1 R",
            "Endpoint 1 G",
            "Endpoint 1 B",
        ];
        egui::ComboBox::from_label("Component")
            .selected_text(choices[self.component])
            .show_ui(ui, |ui| {
                for (i, label) in choices.iter().enumerate() {
                    ui.selectable_value(&mut self.component, i, *label);
                }
            });
        let offset = block_index(width, self.x, self.y) * 8;
        let block = u64::from_le_bytes(
            surface.mip(self.level).ok()?[offset..offset + 8]
                .try_into()
                .ok()?,
        );
        let local = (self.y % 4) * 4 + self.x % 4;
        let [r, g, b, _] = decode_bc1_block(block)[local];
        let code = (block >> (32 + local * 2)) & 3;
        ui.monospace(format!("RGB #{r:02X}{g:02X}{b:02X}  ·  BC1 index {code}"));
        Some(origin + parameter(width, self.x, self.y, self.component))
    }
}

struct Point {
    step: u32,
    values: [f32; 5],
    stable: bool,
}

fn series(history: &History, indices: &[usize], mode: Mode, window: usize) -> Vec<Vec<Point>> {
    let mut result = Vec::new();
    if indices.is_empty() {
        return result;
    }
    let width = if mode == Mode::Mean { indices.len() } else { 1 };
    for group in indices.chunks(width) {
        let mut points: Vec<Point> = Vec::new();
        for record in &history.0 {
            let mut values = [0.; 5];
            for &index in group {
                let Some(sample) = record.get(index) else {
                    return Vec::new();
                };
                let row = [
                    sample.value,
                    sample.gradient,
                    sample.first,
                    sample.second,
                    sample.delta,
                ];
                for (sum, value) in values.iter_mut().zip(row) {
                    *sum += value / group.len() as f32;
                }
            }
            let is_stable = points.len() + 1 >= window
                && stable(
                    std::iter::once(values[0]).chain(
                        points
                            .iter()
                            .rev()
                            .take(window - 1)
                            .map(|point| point.values[0]),
                    ),
                );
            points.push(Point {
                step: record.step,
                values,
                stable: is_stable,
            });
        }
        result.push(points);
    }
    result
}

fn plot(ui: &mut Ui, label: &str, series: &[Vec<Point>], metric: usize) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for point in series.iter().flatten() {
        let value = point.values[metric];
        if !value.is_finite() {
            ui.weak(format!("{label} unavailable"));
            return;
        }
        min = min.min(value);
        max = max.max(value);
    }
    let first = series[0].first().unwrap().step;
    let last = series[0].last().unwrap().step;
    ui.add_space(4.);
    ui.strong(label);
    ui.small(format!("{min:.3e} to {max:.3e}"));
    let (response, painter) = ui.allocate_painter(vec2(ui.available_width(), 72.), Sense::hover());
    painter.rect_filled(response.rect, 4., CANVAS);
    let rect = response.rect.shrink(5.);
    let mut nearest = f32::INFINITY;
    let mut tooltip = None;
    for (i, line) in series.iter().enumerate() {
        let mut previous = None;
        let color = if series.len() == 1 {
            TEAL
        } else {
            Color32::from(egui::ecolor::Hsva::new(
                i as f32 / series.len() as f32,
                0.65,
                0.95,
                1.,
            ))
        };
        for point in line {
            let x = if last == first {
                0.5
            } else {
                (point.step - first) as f32 / (last - first) as f32
            };
            let y = if max == min {
                0.5
            } else {
                (point.values[metric] - min) / (max - min)
            };
            let pos = pos2(
                rect.left() + x * rect.width(),
                rect.bottom() - y * rect.height(),
            );
            if let Some(prev) = previous {
                let stroke = if point.stable {
                    Stroke::new(2.0_f32, STABLE)
                } else {
                    Stroke::new(1.3_f32, color)
                };
                painter.line_segment([prev, pos], stroke);
            } else {
                painter.circle_filled(pos, 2., color);
            }
            previous = Some(pos);
            if let Some(mouse) = response.hover_pos() {
                let dist = pos.distance_sq(mouse);
                if dist < nearest {
                    nearest = dist;
                    tooltip = Some((i, pos, point));
                }
            }
        }
    }
    if let Some((i, pos, point)) = tooltip {
        painter.circle_filled(pos, 3., GOLD);
        let name = if series.len() == 1 {
            String::new()
        } else if i + 1 == series.len() {
            "Bias · ".into()
        } else {
            format!("Edge {i} · ")
        };
        response.on_hover_text(format!(
            "{name}Step {}\n{:.6e}",
            point.step, point.values[metric]
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_budget_and_stability() {
        let mut h = History::default();
        let budget = 6 * size_of::<Sample>();
        for step in [1, 2, 3, 4, 4] {
            let a = Sample {
                value: 0.5,
                ..Default::default()
            };
            let b = Sample {
                value: step as f32,
                ..Default::default()
            };
            h.push(step, 22, &[a, b], budget);
        }
        assert_eq!(h.0.len(), 3);
        assert_eq!(h.0.front().unwrap().step, 2);
        assert!(h.stable(22, 3));
        assert!(!h.stable(23, 3));
        assert!(!h.stable(0, 3));
        let mean = series(&h, &[22, 23], Mode::Mean, 2);
        assert_eq!(mean.len(), 1);
        assert_eq!(mean[0][0].values[0], 1.25);
        assert_eq!(series(&h, &[22, 23], Mode::All, 2).len(), 2);
        h.push(5, 44, &[Sample::default(); 2], budget);
        assert_eq!(h.0.len(), 1);
    }

    #[test]
    fn draw_both_views_with_and_without_history() {
        use tsnc::bundle::{Latent, Layer};
        let mut checkpoint = Checkpoint {
            iteration: 0,
            loss: 0.,
            mlp: vec![Sample::default(); 8],
            latents: vec![Sample::default(); 22],
            bundle: Bundle {
                hash: 0,
                activation: 0,
                format: 1,
                latents: vec![Latent {
                    width: 4,
                    height: 4,
                    mip_count: 1,
                    shift_x: 0,
                    shift_y: 0,
                    format: 0,
                    data: vec![0; 8],
                }],
                layers: vec![Layer {
                    inputs: 3,
                    outputs: 2,
                    weights: vec![0.; 12],
                    biases: vec![0.; 4],
                }],
            },
        };
        let mut view = Inspector::default();
        let ctx = egui::Context::default();
        for iteration in 0..4 {
            if iteration == 3 {
                view.clear_history();
            } else {
                checkpoint.iteration = iteration;
                view.record(&checkpoint, true, true);
            }
            for latents in [false, true] {
                view.latents_tab = latents;
                view.stability = true;
                let _ = ctx.run(Default::default(), |ctx| {
                    egui::SidePanel::right("inspector")
                        .default_width(300.)
                        .show(ctx, |ui| view.show(ui, Some(&checkpoint.bundle)));
                });
            }
        }
        assert!(view.mlp.0.is_empty() && view.latents.0.is_empty());
    }

    #[test]
    fn partial_block_addresses() {
        assert_eq!(parameter(5, 4, 4, 0), 3 * 22 + 6);
        assert_eq!(parameter(5, 4, 4, 6), 3 * 22 + 5);
        assert_eq!(parameter(5, 3, 3, 0), 21);
    }
}
