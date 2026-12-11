//! Entry point for the UCI engine and its standalone measurement tools.

use std::sync::Arc;

use _core::eval::Net;

use bench::{bench, time_to_depth};
use engine::{load_embedded_model, UciEngine};

mod bench;
mod engine;
mod limits;
mod position;
mod search_job;

/// Selects the executable mode from process arguments.
///
/// The executable name is argument 0 and the mode is argument 1:
///
/// ```text
/// uci bench [repetitions] [model.json]
/// uci ttd <depth> <positions> [limit_s] [model.json]
/// uci spsa    (only with the `tune` feature)
/// uci
/// ```
///
/// `bench` measures fixed-position search performance, `ttd` measures the time to reach a
/// depth for one FEN per line, and no mode starts the interactive UCI protocol on `stdin`.
fn main() {
    const USAGE: &str = "usage: uci [bench [repetitions] [model.json] | ttd <depth> <positions> [limit_s] [model.json] | spsa]";
    match std::env::args().nth(1).as_deref() {
        Some("ttd") => run_time_to_depth(),
        Some("bench") => run_bench(),
        #[cfg(feature = "tune")]
        Some("spsa") => print_spsa(),
        #[cfg(not(feature = "tune"))]
        Some("spsa") => {
            eprintln!("`uci spsa` requires a build with `--features tune`");
            std::process::exit(1);
        }
        Some("--help" | "-h") => {
            println!("{USAGE}");
            std::process::exit(0);
        }
        Some(other) => {
            eprintln!("unknown argument `{other}`\n{USAGE}");
            std::process::exit(1);
        }
        None => UciEngine::new(Arc::new(embedded_model())).run(),
    }
}

/// The parameters of a `tune` build, one per line, in the format of an SPSA tuner:
/// `name, int, value, min, max, c_end, r_end`.
#[cfg(feature = "tune")]
fn print_spsa() {
    for p in _core::search::PARAMS {
        println!(
            "{}, int, {}, {}, {}, {}, 0.002",
            p.name, p.default, p.min, p.max, p.step
        );
    }
}

/// The compiled-in network, parsed only by the modes that play it.
fn embedded_model() -> Net {
    load_embedded_model().expect("the compiled-in model is valid")
}

/// Runs the `ttd` tool.
///
/// Arguments begin at process argument 2 because argument 0 is the executable and argument 1 is
/// `ttd`:
///
/// ```text
/// uci ttd <depth> <positions> [limit_s] [model.json]
/// ```
///
/// `<depth>` is the target search depth, `<positions>` is a file containing one FEN per line,
/// `[limit_s]` is an optional per-position time limit in seconds and `[model.json]`, when
/// present, replaces the compiled-in network.
fn run_time_to_depth() {
    let args: Vec<String> = std::env::args().skip(2).collect();
    let depth = args.first().and_then(|depth| depth.parse().ok());
    let limit = args.get(2).map_or(Some(f64::INFINITY), |s| s.parse().ok());
    let result = match (depth, args.get(1), limit) {
        (Some(depth), Some(path), Some(limit)) => match args.get(3) {
            Some(model) => {
                load_model_file(model).and_then(|net| time_to_depth(&net, depth, path, limit))
            }
            None => time_to_depth(&embedded_model(), depth, path, limit),
        },
        _ => Err("usage: uci ttd <depth> <positions> [limit_s] [model.json]".to_string()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

/// Runs the `bench` tool.
///
/// Arguments begin at process argument 2 because argument 0 is the executable and argument 1 is
/// `bench`:
///
/// ```text
/// uci bench [repetitions] [model.json]
/// ```
///
/// `[repetitions]`, at least 1, defaults to 5. `[model.json]`, when present, replaces the compiled-in network.
fn run_bench() {
    let repetitions = match std::env::args().nth(2) {
        None => 5,
        Some(n) => match n.parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => {
                eprintln!("usage: uci bench [repetitions >= 1] [model.json]");
                std::process::exit(1);
            }
        },
    };
    match std::env::args().nth(3) {
        Some(path) => match load_model_file(&path) {
            Ok(net) => bench(&net, repetitions),
            Err(e) => {
                eprintln!("bench model {path}: {e}");
                std::process::exit(1);
            }
        },
        None => bench(&embedded_model(), repetitions),
    }
}

/// Reads a network from a JSON model file.
fn load_model_file(path: &str) -> Result<Net, String> {
    std::fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|text| Net::from_json(&text))
}
