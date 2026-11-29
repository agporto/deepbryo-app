//! Batch command-line tool, a drop-in replacement for `app/app-cli.py` of
//! the original DeepBryo: every image in a folder is segmented and one CSV
//! per image is written.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Parser;
use deepbryo_core::engine::{self, Device, Engine};
use deepbryo_core::pipeline::{summarize, to_csv, Analysis, FilterSettings};
use deepbryo_core::{imgproc, render, AutoFilter};

#[derive(Parser, Debug)]
#[command(
    name = "deepbryo-cli",
    version,
    about = "AI-assisted segmentation of cheilostome bryozoans: high-throughput inference",
    after_help = "The options mirror app-cli.py of the original DeepBryo (including -sc for --scale)."
)]
struct Args {
    /// Folder containing images to be predicted
    #[arg(short = 'i', long = "input-dir", alias = "input_dir", value_name = "INPUT_DIR")]
    input_dir: PathBuf,

    /// Output folder (one CSV per image)
    #[arg(short = 'o', long = "out-dir", alias = "out_dir", value_name = "OUT_DIR")]
    out_dir: PathBuf,

    /// Object class of interest: "all" or one of the model's classes
    /// (autozooid, orifice, avicularium, spiramen, ovicell, ascopore, opesia)
    #[arg(short = 'c', long = "class", default_value = "all")]
    class: String,

    /// Remove objects closer than this to the image border, in pixels:
    /// left top right bottom
    #[arg(short = 'p', long, num_args = 4, value_names = ["LEFT", "TOP", "RIGHT", "BOTTOM"], default_values_t = [0.0, 0.0, 0.0, 0.0])]
    padding: Vec<f32>,

    /// Model's confidence threshold
    #[arg(short = 't', long, default_value_t = 0.5)]
    confidence: f32,

    /// Enable the automated filter of model predictions
    #[arg(short = 'a', long)]
    autofilter: bool,

    /// Strictness of the automated filtering algorithm (0-1)
    #[arg(short = 's', long, default_value_t = 0.5)]
    strictness: f32,

    /// Pixel-to-micrometre scale (pixels per µm); results are then in mm.
    /// Also accepted as -sc
    #[arg(long, value_name = "SCALE")]
    scale: Option<f64>,

    /// Folder with the exported model (default: the one shipped with the app)
    #[arg(long, value_name = "DIR")]
    model_dir: Option<PathBuf>,

    /// Where to run the network: "auto" (GPU if available) or "cpu"
    #[arg(long, default_value = "auto")]
    device: Device,

    /// Also write the image with the detected masks drawn on it to this folder
    #[arg(long, value_name = "DIR")]
    overlay_dir: Option<PathBuf>,

    /// Process images whose CSV already exists (the default is to skip them)
    #[arg(long)]
    overwrite: bool,

    /// Testing aid: the input images have already been histogram-equalised
    /// (by OpenCV), do not equalise them again
    #[arg(long, hide = true)]
    pre_equalized: bool,
}

fn run(args: Args) -> Result<bool> {
    if args.padding.len() != 4 {
        bail!("--padding needs four values: left top right bottom");
    }
    if !args.input_dir.is_dir() {
        bail!("{} is not a folder", args.input_dir.display());
    }
    let model_dir = match &args.model_dir {
        Some(d) => engine::model_dir_in(d).with_context(|| format!("no model.json in {}", d.display()))?,
        None => engine::find_model_dir()
            .context("no model found; pass --model-dir with the folder written by tools/export_onnx.py")?,
    };
    let t0 = Instant::now();
    let engine = Engine::load(&model_dir, None, args.device)?;
    let auto = AutoFilter::embedded()?;
    eprintln!(
        "Model {} ({}) loaded in {:.1} s, running on {}",
        engine.meta().name,
        model_dir.display(),
        t0.elapsed().as_secs_f32(),
        engine.provider()
    );

    let class = if args.class.eq_ignore_ascii_case("all") {
        None
    } else {
        Some(
            engine
                .classes()
                .iter()
                .position(|c| c.eq_ignore_ascii_case(&args.class))
                .with_context(|| {
                    format!(
                        "unknown class '{}'; options: all, {}",
                        args.class,
                        engine.classes().join(", ")
                    )
                })?,
        )
    };
    let filter = FilterSettings {
        class,
        hidden_classes: Vec::new(),
        confidence: args.confidence,
        padding: [args.padding[0], args.padding[1], args.padding[2], args.padding[3]],
        autofilter: args.autofilter,
        strictness: args.strictness,
    };

    std::fs::create_dir_all(&args.out_dir).with_context(|| format!("cannot create {}", args.out_dir.display()))?;
    if let Some(d) = &args.overlay_dir {
        std::fs::create_dir_all(d).with_context(|| format!("cannot create {}", d.display()))?;
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(&args.input_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let mut all_ok = true;
    let mut done = 0usize;
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if !imgproc::is_supported_image(path) {
            eprintln!("Skipping {name}: not a jpg, png, tif or bmp image");
            continue;
        }
        let stem = path.file_stem().unwrap().to_string_lossy().to_string();
        let out_file = args.out_dir.join(format!("{stem}.csv"));
        if out_file.exists() && !args.overwrite {
            println!("File {} already exists. Skipping it.", out_file.display());
            continue;
        }
        match process(&engine, &auto, &filter, path, &name, &out_file, &args) {
            Ok(n) => {
                done += 1;
                println!("{}  ({n} objects)", out_file.display());
            }
            Err(e) => {
                all_ok = false;
                eprintln!("Error in {name}: {e:#}");
            }
        }
    }
    eprintln!("{done} image(s) processed in {:.1} s", t0.elapsed().as_secs_f32());
    Ok(all_ok)
}

fn process(
    engine: &Engine,
    auto: &AutoFilter,
    filter: &FilterSettings,
    path: &Path,
    name: &str,
    out_file: &Path,
    args: &Args,
) -> Result<usize> {
    let img = imgproc::load_rgb(path)?;
    let (mut analysis, equalized) = if args.pre_equalized {
        (Analysis::new(engine.detect(&img)?), img)
    } else {
        Analysis::run(engine, &img)?
    };
    let objects = analysis.select(engine, filter, auto)?;
    let rows = summarize(&objects, engine.classes(), name, args.scale, &[]);
    // like the original, no file is written for an image without objects
    if !rows.is_empty() {
        std::fs::write(out_file, to_csv(&rows)).with_context(|| format!("cannot write {}", out_file.display()))?;
    }
    if let Some(dir) = &args.overlay_dir {
        let stem = path.file_stem().unwrap().to_string_lossy();
        let overlay = render::render_overlay(
            &equalized,
            1.0,
            &analysis,
            &objects,
            &[],
            render::OverlayStyle::default(),
        );
        let out = dir.join(format!("{stem}.png"));
        overlay
            .save(&out)
            .with_context(|| format!("cannot write {}", out.display()))?;
    }
    Ok(rows.len())
}

fn main() -> ExitCode {
    // app-cli.py spells the scale option "-sc"
    let argv = std::env::args().map(|a| {
        if a == "-sc" {
            "--scale".to_string()
        } else if let Some(val) = a.strip_prefix("-sc=") {
            format!("--scale={val}")
        } else {
            a
        }
    });
    match run(Args::parse_from(argv)) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(e) => {
            eprintln!("Error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
