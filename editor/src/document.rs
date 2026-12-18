//! File import is transactional. Validate the entire selection before replacing
//! any images or discarding a trained model.
use image::{ImageFormat, ImageReader};
use std::io::Cursor;
use tsnc::bundle::Bundle;

pub struct Image {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub channels: u8,
}

pub enum Import {
    Set(String, Bundle),
    Images(Vec<Image>),
}

const FORMATS: &[&str] = &[
    "tsnc", "png", "jpg", "jpeg", "bmp", "tga", "hdr", "gif", "pnm", "ppm", "pgm", "webp", "tif",
    "tiff",
];

fn read_image(name: String, data: &[u8]) -> Result<Image, String> {
    let mut reader = ImageReader::new(Cursor::new(data));
    reader = reader.with_guessed_format().map_err(|e| e.to_string())?;
    if reader.format().is_none()
        && let Some(format) = ImageFormat::from_path(&name).ok()
    {
        reader.set_format(format);
    }
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(256 << 20);
    reader.limits(limits);
    let img = reader.decode().map_err(|e| format!("{name} — {e}"))?;
    let (width, height) = (img.width(), img.height());
    let channels = img.color().channel_count();
    let mut rgba = img.into_rgba8().into_raw();
    // Alpha is excluded from TSNC training. Compare against opaque RGB only.
    for a in rgba.iter_mut().skip(3).step_by(4) {
        *a = 255;
    }
    Ok(Image {
        name,
        width,
        height,
        channels,
        rgba,
    })
}

fn parse(files: Vec<(String, Vec<u8>)>) -> Result<Import, String> {
    if let [(name, bytes)] = files.as_slice()
        && (name.to_lowercase().ends_with(".tsnc") || bytes.starts_with(b"TSNC"))
    {
        let bundle = Bundle::from_bytes(bytes)?;
        tsnc::decode::Decoder::new(&bundle)?;
        return Ok(Import::Set(name.clone(), bundle));
    }
    if !(1..=4).contains(&files.len()) {
        return Err("Choose one TSNC file or up to four images".into());
    }
    files
        .into_iter()
        .map(|(name, bytes)| read_image(name, &bytes))
        .collect::<Result<Vec<_>, _>>()
        .map(Import::Images)
}

pub fn append(images: &mut Vec<Image>, mut incoming: Vec<Image>) -> Result<(), String> {
    if images.len() + incoming.len() > 4 {
        return Err(
            "A set can contain at most four textures. Start a new set to replace these inputs."
                .into(),
        );
    }
    if let Some(first) = images.first().or(incoming.first())
        && incoming
            .iter()
            .any(|i| (i.width, i.height) != (first.width, first.height))
    {
        return Err(format!(
            "All inputs must be {} × {} pixels",
            first.width, first.height
        ));
    }
    images.append(&mut incoming);
    Ok(())
}

pub async fn load(drops: Vec<egui::DroppedFile>) -> Result<Option<Import>, String> {
    let mut files = Vec::new();
    if drops.is_empty() {
        let dialog = rfd::AsyncFileDialog::new()
            .set_title("Open a TSNC bundle or add textures")
            .add_filter("Textures", FORMATS);
        let Some(handles) = dialog.pick_files().await else {
            return Ok(None);
        };
        if handles.len() > 4 {
            return Err("Choose up to four images".into());
        }
        for file in handles {
            #[cfg(target_arch = "wasm32")]
            let bytes = file.read().await;
            #[cfg(not(target_arch = "wasm32"))]
            let bytes = std::fs::read(file.path()).map_err(|e| e.to_string())?;
            files.push((file.file_name(), bytes));
        }
    } else {
        if drops.len() > 4 {
            return Err("Choose up to four images".into());
        }
        for file in drops {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(path) = file.path {
                let name = path
                    .file_name()
                    .ok_or("Invalid path")?
                    .to_string_lossy()
                    .to_string();
                files.push((name, std::fs::read(&path).map_err(|e| e.to_string())?));
                continue;
            }
            files.push((
                file.name,
                file.bytes.ok_or("Cannot read dropped file")?.to_vec(),
            ));
        }
    }
    parse(files).map(Some)
}

pub async fn save(bytes: Vec<u8>) -> Result<(), String> {
    let Some(file) = rfd::AsyncFileDialog::new()
        .set_title("Save texture set")
        .set_file_name("material.tsnc")
        .add_filter("TSNC", &["tsnc"])
        .save_file()
        .await
    else {
        return Ok(());
    };
    #[cfg(target_arch = "wasm32")]
    file.write(&bytes).await.map_err(|e| e.to_string())?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::io::Write;
        let mut temp =
            tempfile::NamedTempFile::new_in(file.path().parent().ok_or("Invalid save path")?)
                .map_err(|e| e.to_string())?;
        temp.write_all(&bytes)
            .and_then(|_| temp.as_file().sync_all())
            .map_err(|e| e.to_string())?;
        temp.persist(file.path()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Small, deterministic tile material so that the complete training workflow
/// can be tried without an asset download.
pub fn sample() -> Vec<Image> {
    let size = 128;
    let mut maps: Vec<_> = ["Glaze · Base color", "Glaze · Normal", "Glaze · Roughness"]
        .into_iter()
        .map(|name| Image {
            width: size,
            height: size,
            name: name.into(),
            channels: 3,
            rgba: Vec::new(),
        })
        .collect();
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 % 32. - 15.5;
            let v = y as f32 % 32. - 15.5;
            let edge = u.abs().max(v.abs());
            let grout = edge > 15.;
            let phase = ((x / 32) * 13 + (y / 32) * 7) as f32;
            let wave = ((x + y) as f32 * 0.2 + phase).sin() * 0.06;
            let light = 0.75 + wave + 0.19 * phase.cos() - (edge - 13.).max(0.) * 0.12;
            let base = if grout {
                [198, 195, 174]
            } else {
                [49., 167., 163.].map(|v| (v * light) as u8)
            };
            let normal = |p: f32| (128. + p.signum() * (p.abs() - 13.).max(0.) * 38.) as u8;
            let rough = if grout {
                230
            } else {
                (100. + wave * 450. + phase.sin() * 32.) as u8
            };
            for (map, rgb) in maps
                .iter_mut()
                .zip([base, [normal(u), normal(v), 248], [rough; 3]])
            {
                map.rgba.extend_from_slice(&rgb);
                map.rgba.push(255);
            }
        }
    }
    maps
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_import_preserves_document() {
        let mut images = sample();
        let mut extra = sample().remove(0);
        extra.width /= 2;
        assert!(append(&mut images, vec![extra]).is_err());
        assert!(append(&mut images, sample()).is_err());
        assert_eq!(images.len(), 3);
        assert!(parse(vec![("broken.tsnc".into(), vec![0; 16])]).is_err());
    }
    #[test]
    fn image_and_bundle_import() {
        let data = b"P6\n2 1\n255\nabcdef";
        let Import::Images(img) = parse(vec![("a.ppm".into(), data.to_vec())]).unwrap() else {
            panic!()
        };
        assert_eq!(img[0].rgba, b"abc\xffdef\xff");
        let bundle = tsnc::encode::encode(&img[0].rgba.repeat(2), 2, 1, 2, 2, 0).unwrap();
        let Import::Set(_, loaded) =
            parse(vec![("a.tsnc".into(), bundle.to_bytes().unwrap())]).unwrap()
        else {
            panic!()
        };
        assert_eq!(loaded, bundle);
    }
}
