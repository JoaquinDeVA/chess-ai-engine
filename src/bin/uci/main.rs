//! Entry point for the UCI engine and its standalone measurement tools.

use std::sync::Arc;

use chess_core::eval::{
    resolve_model_path, Net, ACTIVATION, FEATURES, INPUTS, KING_BUCKETS, MAX_BUCKETS, MAX_ENTRIES,
    PERSPECTIVE, PIECE_INPUTS, SCHEMA, THREAT_INPUTS, WIDTH_MULTIPLE,
};

use bench::{bench, time_to_depth};
use engine::{load_embedded_model, UciEngine, MODEL_NAME};

mod bench;
mod cli_encode;
mod cli_eval;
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
/// uci schema
/// uci encode [--features pst_threats_kb8] [--stream]
/// uci eval-batch <model-spec-or-path> [--format bin|text]
/// uci spsa    (only with the `tune` feature)
/// uci
/// ```
///
/// `bench` measures fixed-position search performance, `ttd` measures the time to reach a
/// depth for one FEN per line, and no mode starts the interactive UCI protocol on `stdin`.
fn main() {
    const USAGE: &str = "usage: uci [bench [repetitions] [model] | ttd <depth> <positions> [limit_s] [model] | schema | encode [--features pst_threats_kb8] [--stream] | eval-batch <model> [--format bin|text] | spsa]";
    match std::env::args().nth(1).as_deref() {
        Some("ttd") => run_time_to_depth(),
        Some("bench") => run_bench(),
        Some("schema") => print_schema(),
        Some("encode") => cli_encode::run(),
        Some("eval-batch") => cli_eval::run(),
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
    for p in chess_core::search::PARAMS {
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

/// The `CHESS_MODELS_DIR` directory, if set and not empty.
fn env_models_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("CHESS_MODELS_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// Reads a network: the compiled-in name, or a model spec/path resolved with `CHESS_MODELS_DIR`.
fn load_model_file(spec: &str) -> Result<Net, String> {
    if spec == MODEL_NAME {
        return load_embedded_model();
    }
    let path = resolve_model_path(spec, env_models_dir().as_deref())?;
    Net::from_path(&path)
}

/// Prints the compiled model and feature schema as JSON.
fn print_schema() {
    let schema = serde_json::json!({
        "core_version": env!("CARGO_PKG_VERSION"),
        "schema": SCHEMA,
        "features": FEATURES,
        "activations": [ACTIVATION],
        "perspectives": [PERSPECTIVE],
        "width_multiple": WIDTH_MULTIPLE,
        "max_output_buckets": MAX_BUCKETS,
        "king_buckets": KING_BUCKETS,
        "piece_inputs": PIECE_INPUTS,
        "feature_sets": {
            (FEATURES): {
                "inputs": INPUTS,
                "piece_inputs": PIECE_INPUTS,
                "dense_inputs": THREAT_INPUTS,
                "max_entries": MAX_ENTRIES,
                "king_buckets": KING_BUCKETS,
            }
        },
    });
    println!("{schema}");
}
