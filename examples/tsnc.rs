//! Native PNG frontend for the portable Rust codec.
use std::fs::{self, File};
use std::io::{BufReader, Write};
use std::process::ExitCode;
use tsnc::{bundle::Bundle, decode::decode_mip, encode::encode, metadata};

const USAGE: &str = "Usage:
  tsnc encode OUTPUT.tsnc [--steps N] [--latents N] INPUT.png INPUT.png ...
  tsnc inspect INPUT.tsnc
  tsnc decode INPUT.tsnc OUTPUT.png [IMAGE] [MIP]

Encode accepts two to four equally sized PNGs. Grayscale expands to RGB and
alpha is ignored. Defaults are 128 steps and one latent per input texture.
Image and mip indices start at zero and default to zero. Outputs must be new.";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn read_png(path: &str, rgba: &mut Vec<u8>) -> Result<(u32, u32)> {
    let mut decoder = png::Decoder::new(BufReader::new(File::open(path)?));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info()?;
    if reader.info().animation_control.is_some() {
        return Err("animated PNGs are unsupported".into());
    }
    if reader.info().width > 16384 || reader.info().height > 16384 {
        return Err("TSNC images must not exceed 16384 pixels on either axis".into());
    }
    let size = reader.output_buffer_size().ok_or("PNG is too large")?;
    let mut buf = vec![0; size];
    let frame = reader.next_frame(&mut buf)?;
    reader.finish()?;
    for pixel in buf.chunks_exact(frame.color_type.samples()) {
        let rgb = match pixel {
            [gray] | [gray, _] => [*gray; 3],
            [r, g, b, ..] => [*r, *g, *b],
            _ => return Err("unsupported PNG color type".into()),
        };
        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
    }
    Ok((frame.width, frame.height))
}

fn encode_pngs(output: &str, mut args: &[String]) -> Result<()> {
    let mut steps = 128;
    let mut latents = None;
    while let [flag, value, rest @ ..] = args {
        match flag.as_str() {
            "--steps" => steps = value.parse()?,
            "--latents" => latents = Some(value.parse()?),
            _ if flag.starts_with("--") => return Err(USAGE.into()),
            _ => break,
        }
        args = rest;
    }
    if !(2..=4).contains(&args.len()) {
        return Err(USAGE.into());
    }
    if std::path::Path::new(output).try_exists()? {
        return Err(format!("{output} already exists").into());
    }
    let mut rgba = Vec::new();
    let (width, height) =
        read_png(&args[0], &mut rgba).map_err(|e| format!("{} ({e})", args[0]))?;
    for path in &args[1..] {
        let size = read_png(path, &mut rgba).map_err(|e| format!("{path} ({e})"))?;
        if size != (width, height) {
            return Err(format!("mismatched dimensions for {path}").into());
        }
    }
    let count = args.len() as u32;
    let bundle = encode(&rgba, width, height, count, latents.unwrap_or(count), steps)?;
    let bytes = bundle.to_bytes()?;
    File::create_new(output)?.write_all(&bytes)?;
    Ok(())
}

fn load(path: &str) -> Result<Bundle> {
    Ok(Bundle::from_bytes(&fs::read(path)?)?)
}

fn run(args: &[String]) -> Result<()> {
    match args {
        [cmd] if matches!(cmd.as_str(), "-h" | "--help") => println!("{USAGE}"),
        [cmd, output, rest @ ..] if cmd == "encode" => encode_pngs(output, rest)?,
        [cmd, path] if cmd == "inspect" => println!("{:#}", metadata(&load(path)?)),
        [cmd, path, output, indices @ ..] if cmd == "decode" && indices.len() <= 2 => {
            let image = indices.first().map(|s| s.parse()).transpose()?.unwrap_or(0);
            let level = indices.get(1).map(|s| s.parse()).transpose()?.unwrap_or(0);
            let bundle = load(path)?;
            let rgba = decode_mip(&bundle, image, level)?;
            let base = &bundle.latents[0];
            let width = (base.width >> level).max(1);
            let height = (base.height >> level).max(1);
            let mut encoder = png::Encoder::new(File::create_new(output)?, width, height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header()?;
            writer.write_image_data(&rgba)?;
            writer.finish()?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("tsnc: {err}");
            ExitCode::FAILURE
        }
    }
}
