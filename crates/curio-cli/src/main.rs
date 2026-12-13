//! Команда `curio`: инструменты движка без Python.

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use curio::qc;

#[derive(Parser)]
#[command(name = "curio", version, about = "Curio — движок рисованной 2D-анимации: инструменты командной строки")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Проверка ролика на рябь: где кадр меняется, хотя должен стоять.
    Qc(QcArgs),
}

#[derive(clap::Args)]
struct QcArgs {
    /// Видео (декодирует ffmpeg из PATH) или папка с кадрами PNG/JPG.
    src: PathBuf,
    /// Куда сохранить карту (PNG): синий — что меняется, красный — что дрожит.
    #[arg(long)]
    heat: Option<PathBuf>,
    /// Рамки, которые обязаны стоять: x0,y0,x1,y1 (пиксели кадра).
    #[arg(long, num_args = 1..)]
    r#static: Vec<String>,
    /// С какой секунды.
    #[arg(long = "from", default_value_t = 0.0)]
    start: f64,
    /// По какую секунду.
    #[arg(long = "to")]
    stop: Option<f64>,
    /// Частота для папки кадров.
    #[arg(long, default_value_t = 24.0)]
    fps: f64,
    /// Масштаб анализа (0.5 — вдвое быстрее).
    #[arg(long, default_value_t = 1.0)]
    scale: f64,
    /// Порог видимого изменения, уровни 0..255.
    #[arg(long, default_value_t = qc::THR * 255.0)]
    thr: f64,
    /// Провал (код 1), если в зоне --static меняется больше этой доли пикселей.
    #[arg(long = "max-static")]
    max_static: Option<f64>,
}

fn rect(s: &str) -> Result<(f64, f64, f64, f64)> {
    let v: Vec<f64> = s.split(',').map(|x| x.trim().parse::<f64>()).collect::<Result<_, _>>().with_context(|| format!("рамка «{s}»: нужны числа x0,y0,x1,y1"))?;
    match v[..] {
        [a, b, c, d] => Ok((a, b, c, d)),
        _ => bail!("рамка «{s}»: нужно четыре числа x0,y0,x1,y1"),
    }
}

fn run_qc(a: QcArgs) -> Result<ExitCode> {
    let mut o = qc::Options::new();
    o.thr = a.thr / 255.0;
    o.statics = a.r#static.iter().map(|s| rect(s)).collect::<Result<_>>()?;
    if let Some(m) = a.max_static
        && (o.statics.is_empty() || !(0.0..=1.0).contains(&m))
    {
        bail!("для --max-static нужны --static и предел от 0 до 1");
    }
    o.start = a.start;
    o.stop = a.stop;
    o.fps = a.fps;
    o.scale = a.scale;
    let r = qc::ripple_path(&a.src, &o)?;
    if a.max_static.is_some() && r.n < 2 {
        bail!("для --max-static нужны хотя бы два кадра");
    }
    println!("{}", r.summary());
    if let Some(p) = &a.heat {
        qc::write_png(p, &r.heat(None), r.w, r.h, 3, false)?;
        println!("карта: {}", p.display());
    }
    if let Some(m) = a.max_static
        && r.stat().statics.iter().any(|z| z.worst > m)
    {
        println!("ПРОВАЛ: неподвижная зона меняется больше {:.2}%", m * 100.0);
        return Ok(ExitCode::from(1));
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Qc(a) => run_qc(a),
    };
    match res {
        Ok(c) => c,
        Err(e) => {
            eprintln!("curio: {e:#}");
            ExitCode::from(2)
        }
    }
}
