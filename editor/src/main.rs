#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400., 880.])
            .with_min_inner_size([660., 480.]),
        ..Default::default()
    };
    eframe::run_native(
        "TSNC Texture Editor",
        options,
        Box::new(|cc| Ok(Box::new(tsnc_editor::Editor::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {}
