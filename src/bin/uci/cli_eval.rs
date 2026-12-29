//! `uci eval-batch`: the expected score of FENs with a network, and the median time per row.

use std::io::{self, BufRead, Write};
use std::time::Instant;

use chess_core::board::position_from_fen;
use chess_core::eval::NetState;
use shakmaty::Color;

use crate::load_model_file;

/// Runs `uci eval-batch <model-spec-or-path> [--format bin|text]`.
///
/// Each non-empty line of `stdin` is `<fen>`, `<fen>\tw` or `<fen>\tb`: the side whose
/// expected score is printed (White by default).
pub fn run() {
    let usage = "usage: uci eval-batch <model-spec-or-path> [--format bin|text]";
    let mut spec = None;
    let mut binary = false;
    let mut args = std::env::args().skip(2);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--format" => match args.next().as_deref() {
                Some("bin") => binary = true,
                Some("text") => binary = false,
                _ => fail(usage),
            },
            other if !other.starts_with("--") && spec.is_none() => spec = Some(arg),
            _ => fail(usage),
        }
    }
    let Some(spec) = spec else { fail(usage) };
    let net = load_model_file(&spec).unwrap_or_else(|e| fail(&format!("model {spec}: {e}")));
    if let Err(error) = evaluate_all(&net, binary) {
        fail(&error);
    }
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}

fn evaluate_all(net: &chess_core::eval::Net, binary: bool) -> Result<(), String> {
    let io_err = |e: io::Error| e.to_string();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut times = Vec::new();
    let mut state: Option<NetState<'_>> = None;
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line.map_err(io_err)?;
        if line.trim().is_empty() {
            continue;
        }
        let (fen, side) = match line.split_once('\t') {
            Some((fen, side)) => (fen.trim(), side.trim()),
            None => (line.trim(), "w"),
        };
        let player = match side {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("row {i}: side must be w or b, not `{other}`")),
        };
        let start = Instant::now();
        let pos = position_from_fen(fen).map_err(|e| format!("row {i} ({fen}): {e}"))?;
        let score = match state.as_mut() {
            Some(ns) => {
                ns.reset(&pos);
                ns.evaluate(&pos, player)
            }
            None => {
                let mut ns = NetState::new(net, &pos);
                let score = ns.evaluate(&pos, player);
                state = Some(ns);
                score
            }
        };
        times.push(start.elapsed().as_secs_f64() * 1e6);
        if binary {
            out.write_all(&score.to_le_bytes()).map_err(io_err)?;
        } else {
            writeln!(out, "{score:.12}").map_err(io_err)?;
        }
    }
    out.flush().map_err(io_err)?;
    times.sort_by(f64::total_cmp);
    let median = match times.len() {
        0 => 0.0,
        n if n % 2 == 1 => times[n / 2],
        n => (times[n / 2 - 1] + times[n / 2]) / 2.0,
    };
    eprintln!("{{\"rows\":{},\"median_us\":{median:.3}}}", times.len());
    Ok(())
}
