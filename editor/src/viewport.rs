//! Texture comparison. Decode in small batches so that the same code can run
//! on the browser's UI thread and in the desktop editor.
use crate::Image;
use egui::{
    Align2, Color32, ColorImage, ComboBox, CursorIcon, FontId, PointerButton, Rect, Sense, Stroke,
    TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};
use tsnc::{bundle::Bundle, decode::Decoder};
use web_time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Input,
    Output,
    Error,
}

impl Source {
    const ALL: [Self; 3] = [Self::Input, Self::Output, Self::Error];

    fn label(self) -> &'static str {
        match self {
            Self::Input => "Input",
            Self::Output => "Output",
            Self::Error => "Error",
        }
    }

    fn picker(ui: &mut Ui, id: &str, selected: &mut Self) {
        ComboBox::from_id_salt(id)
            .width(84.)
            .selected_text(selected.label())
            .show_ui(ui, |ui| {
                for source in Self::ALL {
                    ui.selectable_value(selected, source, source.label());
                }
            });
    }
}

fn upload(ui: &Ui, name: &str, size: [usize; 2], pixels: Vec<Color32>) -> TextureHandle {
    ui.ctx()
        .load_texture(name, ColorImage::new(size, pixels), TextureOptions::NEAREST)
}

// Ignore input alpha just like TSNC compression. The SDK error heat map is
// driven by the worst channel, whereas PSNR averages all three RGB channels.
fn difference(a: &[u8], b: &[u8]) -> (Color32, u64) {
    let [r, g, b]: [u8; 3] = std::array::from_fn(|i| a[i].abs_diff(b[i]));
    let d = r.max(g).max(b);
    let color = Color32::from_rgb(d.saturating_mul(4), d.saturating_mul(2), d / 2);
    (color, [r, g, b].map(|v| u64::from(v).pow(2)).iter().sum())
}

struct Pass {
    stride: u32,
    size: [usize; 2],
    output: Vec<Color32>,
    error: Vec<Color32>,
    sum: u64,
}

impl Pass {
    fn new(width: u32, height: u32, stride: u32) -> Self {
        let size = [width, height].map(|n| n.div_ceil(stride) as usize);
        Self {
            stride,
            size,
            output: Vec::with_capacity(size[0] * size[1]),
            error: Vec::new(),
            sum: 0,
        }
    }

    // Limit the longest uninterruptible region even for wide textures.
    fn advance(
        &mut self,
        decoder: &Decoder<'_>,
        image: usize,
        level: u32,
        dimensions: [u32; 2],
        input: Option<&Image>,
    ) -> Result<bool, String> {
        let [width, height] = dimensions;
        let [w, h] = self.size;
        const BATCH: usize = 256;
        let start = Instant::now();
        loop {
            let x = self.output.len() % w;
            let y = self.output.len() / w;
            let end_x = (x + BATCH).min(w);
            let end_y = (y + (BATCH / w).max(1)).min(h);
            let stride = self.stride;
            let pixels = decoder.mip_region(
                image as u32,
                level,
                x as u32 * stride..width.min(end_x as u32 * stride),
                y as u32 * stride..height.min(end_y as u32 * stride),
                stride,
            )?;
            for p in pixels.as_chunks::<4>().0 {
                if let Some(input) = input {
                    let i = self.output.len();
                    let offset = ((i / w) * width as usize + i % w) * stride as usize * 4;
                    let (color, squared) = difference(&input.rgba[offset..], p);
                    self.error.push(color);
                    self.sum += squared;
                }
                self.output.push(Color32::from_rgb(p[0], p[1], p[2]));
            }
            if self.output.len() == w * h {
                return Ok(true);
            }
            if start.elapsed() >= Duration::from_millis(5) {
                return Ok(false);
            }
        }
    }

    fn finish(self, ui: &Ui) -> Preview {
        let psnr = (!self.error.is_empty()).then(|| {
            let mse = self.sum as f64 / (self.error.len() * 3) as f64;
            if mse == 0. {
                100.
            } else {
                10. * (255.0 * 255.0 / mse).log10()
            }
        });
        Preview {
            output: upload(ui, "output", self.size, self.output),
            error: psnr.map(|_| upload(ui, "error", self.size, self.error)),
            psnr,
            sampled: self.stride > 1,
        }
    }
}

struct Preview {
    output: TextureHandle,
    error: Option<TextureHandle>,
    psnr: Option<f64>,
    sampled: bool,
}

pub struct Viewport {
    image: usize,
    level: u32,
    left: Source,
    right: Source,
    compare: bool,
    split: f32,
    zoom: f32,
    pan: Vec2,
    dragging_split: bool,
    input: Option<TextureHandle>,
    preview: Option<Preview>,
    pass: Option<Pass>,
    refresh: bool,
    failure: Option<String>,
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            image: 0,
            level: 0,
            left: Source::Input,
            right: Source::Output,
            compare: true,
            split: 0.5,
            zoom: 1.,
            pan: Vec2::ZERO,
            dragging_split: false,
            input: None,
            preview: None,
            pass: None,
            refresh: true,
            failure: None,
        }
    }
}

impl Viewport {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn image_index(&self) -> usize {
        self.image
    }

    pub fn set_image(&mut self, index: usize) {
        if index != self.image {
            self.image = index;
            self.reset_cache();
        }
    }

    pub fn checkpoint(&mut self) {
        self.refresh = true;
        self.pass = None;
        self.failure = None;
    }

    fn fit(&mut self) {
        self.zoom = 1.;
        self.pan = Vec2::ZERO;
    }

    fn reset_cache(&mut self) {
        self.checkpoint();
        self.preview = None;
        self.input = None;
        self.fit();
    }

    fn selectors(&mut self, ui: &mut Ui, images: &[Image], count: usize, mips: u32) {
        let label = |i| {
            images.get(i).map_or_else(
                || format!("Texture {}", i + 1),
                |image: &Image| format!("{}   {}", i + 1, image.name),
            )
        };
        ui.horizontal_wrapped(|ui| {
            ui.strong("Preview");
            ComboBox::from_id_salt("texture")
                .width((ui.available_width() - 200.).clamp(100., 240.))
                .truncate()
                .selected_text(label(self.image))
                .show_ui(ui, |ui| {
                    for i in 0..count {
                        if ui.selectable_label(i == self.image, label(i)).clicked() {
                            self.set_image(i);
                        }
                    }
                });
            ui.add_enabled_ui(mips > 1, |ui| {
                ComboBox::from_id_salt("preview mip")
                    .width(76.)
                    .selected_text(format!("Mip {}", self.level))
                    .show_ui(ui, |ui| {
                        for level in 0..mips {
                            if ui
                                .selectable_value(&mut self.level, level, format!("Mip {level}"))
                                .changed()
                            {
                                self.reset_cache();
                            }
                        }
                    });
            });
            if ui
                .button("Fit")
                .on_hover_text("Fit image and reset pan")
                .clicked()
            {
                self.fit();
            }
        });
    }

    fn update(
        &mut self,
        ui: &Ui,
        bundle: Option<&Bundle>,
        original: Option<&Image>,
        dimensions: [u32; 2],
    ) -> Result<(), String> {
        let [width, height] = dimensions;
        let limit = ui.input(|i| i.max_texture_side).clamp(1, 4096);
        let longest = width.max(height);
        let stride = longest.div_ceil(limit as u32);
        if let Some(input) = original
            && self.input.is_none()
        {
            let step = input.width.max(input.height).div_ceil(limit as u32);
            let size = [input.width, input.height].map(|n| n.div_ceil(step) as usize);
            let pixels = input
                .rgba
                .chunks_exact(input.width as usize * 4)
                .step_by(step as usize)
                .flat_map(|row| row.as_chunks::<4>().0.iter().step_by(step as usize))
                .map(|p| Color32::from_rgb(p[0], p[1], p[2]))
                .collect();
            self.input = Some(upload(ui, "input", size, pixels));
        }
        let Some(bundle) = bundle else {
            self.preview = None;
            self.pass = None;
            self.refresh = true;
            return Ok(());
        };
        if self.refresh {
            self.refresh = false;
            // First provide a low-cost overview, then refine in the background.
            let overview = longest.div_ceil(64).max(stride);
            self.pass = Some(Pass::new(width, height, overview));
        }
        if let Some(mut pass) = self.pass.take() {
            let decoder = Decoder::new(bundle)?;
            let input = original.filter(|i| [i.width, i.height] == dimensions);
            if pass.advance(&decoder, self.image, self.level, dimensions, input)? {
                let intermediate = longest.div_ceil(384).max(stride);
                let next = if pass.stride > intermediate {
                    intermediate
                } else {
                    stride
                };
                let refine = pass.stride > next;
                self.preview = Some(pass.finish(ui));
                if refine {
                    self.pass = Some(Pass::new(width, height, next));
                }
            } else {
                self.pass = Some(pass);
            }
            ui.ctx().request_repaint();
        }
        Ok(())
    }

    fn texture(&self, source: Source) -> Option<&TextureHandle> {
        match source {
            Source::Input => self.input.as_ref(),
            Source::Output => self.preview.as_ref().map(|p| &p.output),
            Source::Error => self.preview.as_ref()?.error.as_ref(),
        }
    }

    fn sources(&mut self, ui: &mut Ui) -> (Source, Option<Source>) {
        let can_compare = self.texture(Source::Error).is_some();
        let fallback = if self.input.is_some() {
            Source::Input
        } else {
            Source::Output
        };
        let split = can_compare && self.compare;
        ui.horizontal_wrapped(|ui| {
            if split {
                Source::picker(ui, "Left", &mut self.left);
                ui.weak("vs");
                Source::picker(ui, "Right", &mut self.right);
            } else {
                for source in Source::ALL {
                    let available = self.texture(source).is_some();
                    let active = if can_compare { self.left } else { fallback };
                    if ui
                        .add_enabled(
                            available,
                            egui::Button::selectable(active == source, source.label()),
                        )
                        .clicked()
                    {
                        self.left = source;
                    }
                }
            }
            let mut enabled = split;
            if ui
                .add_enabled(can_compare, egui::Checkbox::new(&mut enabled, "Split"))
                .changed()
            {
                self.compare = enabled;
            }
            if let Some(preview) = self.preview.as_ref()
                && let Some(psnr) = preview.psnr
            {
                let qualifier = if preview.sampled { "sampled " } else { "" };
                ui.monospace(format!("{qualifier}PSNR {psnr:.2} dB"));
            }
        });
        (
            if can_compare { self.left } else { fallback },
            (self.compare && can_compare).then_some(self.right),
        )
    }

    pub fn show(&mut self, ui: &mut Ui, images: &[Image], bundle: Option<&Bundle>) {
        let count = bundle
            .and_then(|b| b.layers.last())
            .map_or(0, |l| (l.outputs / 3) as usize)
            .max(images.len());
        if count == 0 {
            return;
        }
        self.set_image(self.image.min(count - 1));
        let surface = bundle.and_then(|b| b.latents.first());
        let mips = surface.map_or(1, |s| s.mip_count);
        if self.level >= mips {
            self.level = 0;
            self.reset_cache();
        }
        self.selectors(ui, images, count, mips);
        let original = images.get(self.image).filter(|_| self.level == 0);
        let dimensions = if let Some(base) = surface {
            [
                (base.width >> self.level).max(1),
                (base.height >> self.level).max(1),
            ]
        } else if let Some(image) = original {
            [image.width, image.height]
        } else {
            return;
        };
        if let Err(error) = self.update(ui, bundle, original, dimensions) {
            self.failure = Some(error);
            self.preview = None;
        }
        let (left, right) = self.sources(ui);
        if let Some(message) = &self.failure {
            ui.colored_label(ui.visuals().error_fg_color, message);
        }
        let size = ui.available_size();
        let (rect, response) =
            ui.allocate_exact_size(vec2(size.x, (size.y - 28.).max(1.)), Sense::drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4., Color32::from_rgb(13, 17, 21));
        let [width, height] = dimensions;
        let native = vec2(width as f32, height as f32);
        let scale = ((rect.size() - Vec2::splat(18.)).max(Vec2::splat(1.)) / native).min_elem();
        let pointer = response.interact_pointer_pos().or(response.hover_pos());
        let bounds =
            |pan, zoom: f32| Rect::from_center_size(rect.center() + pan, native * scale * zoom);
        if let Some(point) = pointer {
            if response.hovered() {
                let factor = ui.input(|i| (i.smooth_scroll_delta.y * 0.005).exp() * i.zoom_delta());
                let zoom = (self.zoom * factor).clamp(0.1, 64.);
                let offset = point - rect.center();
                self.pan = offset - (offset - self.pan) * (zoom / self.zoom);
                self.zoom = zoom;
            }
            let visible = rect.intersect(bounds(self.pan, self.zoom));
            let split_x = visible.left() + visible.width() * self.split;
            let near_split = |p: egui::Pos2| {
                right.is_some() && (p.x - split_x).abs() < 12. && visible.expand(12.).contains(p)
            };
            if response.drag_started_by(PointerButton::Primary) {
                let start = ui.input(|i| i.pointer.press_origin()).unwrap_or(point);
                self.dragging_split = near_split(start);
            }
            if response.dragged_by(PointerButton::Primary) && self.dragging_split && right.is_some()
            {
                self.split =
                    ((point.x - visible.left()) / visible.width().max(1.)).clamp(0.03, 0.97);
            } else if response.dragged_by(PointerButton::Middle)
                || response.dragged_by(PointerButton::Primary)
            {
                // A press and a pointer move can arrive in the same frame.
                // Exclude travel before the press to avoid a jump on grab.
                self.pan += if response.drag_started() {
                    response.total_drag_delta().unwrap_or_default()
                } else {
                    response.drag_delta()
                };
            }
            if near_split(point)
                || (self.dragging_split && response.dragged_by(PointerButton::Primary))
            {
                ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
            } else if response.dragged() {
                ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
            }
        }
        let image_size = native * scale * self.zoom;
        let limit = (image_size + rect.size()) * 0.45;
        self.pan = self.pan.clamp(-limit, limit);
        let bounds = bounds(self.pan, self.zoom);
        let visible = rect.intersect(bounds);
        let draw = |source, clip| {
            if let Some(texture) = self.texture(source) {
                painter.with_clip_rect(clip).image(
                    texture.id(),
                    bounds,
                    Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
                    Color32::WHITE,
                );
            }
        };
        if let Some(right) = right {
            let split_x = visible.left() + visible.width() * self.split;
            let mut first = rect;
            first.max.x = split_x;
            let mut second = rect;
            second.min.x = split_x;
            draw(left, first);
            draw(right, second);
            let line = Stroke::new(1.5_f32, Color32::WHITE);
            painter.vline(split_x, visible.y_range(), line);
            let center = pos2(split_x, visible.center().y);
            painter.circle_filled(center, 11., Color32::from_rgb(25, 32, 38));
            painter.circle_stroke(center, 11., line);
            for sign in [-1., 1.] {
                let tip = center + vec2(sign * 6., 0.);
                for dy in [-3., 3.] {
                    painter.line_segment([tip, tip + vec2(-sign * 3., dy)], line);
                }
            }
        } else {
            draw(left, rect);
        }
        if self.preview.is_none() && self.input.is_none() && self.pass.is_some() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Decoding preview…",
                FontId::proportional(15.),
                Color32::LIGHT_GRAY,
            );
        }
        ui.horizontal_wrapped(|ui| {
            ui.monospace(format!("{width} × {height}"));
            ui.separator();
            ui.monospace(format!("{:.0}%", self.zoom * scale * 100.));
            if let Some(pass) = &self.pass {
                let progress = pass.output.len() * 100 / (pass.size[0] * pass.size[1]);
                ui.spinner();
                let phase = if pass.stride > 1 {
                    "Preview"
                } else {
                    "Decoding"
                };
                ui.weak(format!("{phase} {progress}%"));
            } else {
                ui.weak("Scroll to zoom · Drag to pan");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heatmap_uses_peak_channel_and_ignores_alpha() {
        let (color, sum) = difference(&[1, 2, 3, 0], &[1, 3, 103, 255]);
        assert_eq!(color, Color32::from_rgb(255, 200, 50));
        assert_eq!(sum, 10001);
    }

    #[test]
    fn progressive_passes_match_reference_samples() {
        let source = Image {
            width: 515,
            height: 3,
            name: "RGB".into(),
            channels: 3,
            rgba: (0..515 * 3 * 4).map(|i| i as u8).collect(),
        };
        let bundle = tsnc::encode::encode(&source.rgba.repeat(2), 515, 3, 2, 2, 0).unwrap();
        let decoder = Decoder::new(&bundle).unwrap();
        let full = decoder.mip(1, 0).unwrap();
        for stride in [1, 2, 5] {
            let mut pass = Pass::new(515, 3, stride);
            while !pass
                .advance(&decoder, 1, 0, [515, 3], Some(&source))
                .unwrap()
            {}
            let mut sum = 0;
            for (i, pixel) in pass.output.iter().enumerate() {
                let [w, _] = pass.size;
                let offset = stride as usize * 4 * (515 * (i / w) + i % w);
                let p = &full[offset..];
                assert_eq!(*pixel, Color32::from_rgb(p[0], p[1], p[2]));
                let (heat, squared) = difference(&source.rgba[offset..], p);
                assert_eq!(pass.error[i], heat);
                sum += squared;
            }
            assert_eq!(pass.sum, sum);
            assert_eq!(pass.output.len(), pass.size[0] * pass.size[1]);
        }
    }

    #[test]
    fn standalone_bundle_and_mips_do_not_show_comparison_sources() {
        let image = Image {
            width: 4,
            height: 4,
            name: "Input".into(),
            channels: 3,
            rgba: [0, 125, 80, 255].repeat(16),
        };
        let bundle = tsnc::encode::encode(&image.rgba.repeat(2), 4, 4, 2, 2, 0).unwrap();
        let ctx = egui::Context::default();
        let mut view = Viewport::default();
        let draw = |view: &mut Viewport, inputs: &[Image]| {
            let _ = ctx.run(Default::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| view.show(ui, inputs, Some(&bundle)));
            });
        };
        draw(&mut view, &[]);
        assert!(view.texture(Source::Output).is_some());
        assert!(view.texture(Source::Input).is_none());
        assert!(view.texture(Source::Error).is_none());

        view.clear();
        draw(&mut view, std::slice::from_ref(&image));
        assert!(view.texture(Source::Error).is_some());
        view.level = 1;
        view.reset_cache();
        draw(&mut view, &[image]);
        assert!(view.texture(Source::Input).is_none());
        assert!(view.texture(Source::Error).is_none());
        assert_eq!(view.texture(Source::Output).unwrap().size(), [2, 2]);
    }

    #[test]
    fn dragging_divider_and_middle_button_act_independently() {
        use egui::{Event, RawInput};
        let image = Image {
            width: 4,
            height: 4,
            name: "RGB".into(),
            channels: 3,
            rgba: [0, 125, 80, 255].repeat(16),
        };
        let bundle = tsnc::encode::encode(&image.rgba.repeat(2), 4, 4, 2, 2, 0).unwrap();
        let ctx = egui::Context::default();
        let mut view = Viewport::default();
        let frame = |v: &mut Viewport, events| {
            let raw = RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(720., 540.))),
                events,
                ..Default::default()
            };
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    v.show(ui, std::slice::from_ref(&image), Some(&bundle))
                });
            });
        };
        frame(&mut view, vec![]);
        let drag = |v: &mut Viewport, button| {
            let start = pos2(360., 270.);
            let end = pos2(420., 270.);
            let click = |pos, pressed| Event::PointerButton {
                pos,
                button,
                pressed,
                modifiers: Default::default(),
            };
            frame(v, vec![Event::PointerMoved(start), click(start, true)]);
            frame(v, vec![Event::PointerMoved(end)]);
            frame(v, vec![click(end, false)]);
        };
        drag(&mut view, PointerButton::Primary);
        assert!(view.split > 0.55);
        assert_eq!(view.pan, Vec2::ZERO);
        let x = view.split;
        drag(&mut view, PointerButton::Middle);
        assert!(view.pan.x > 0.);
        assert_eq!(view.split, x);
    }
}
