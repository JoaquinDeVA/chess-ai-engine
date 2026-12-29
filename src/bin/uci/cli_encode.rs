//! `uci encode`: the sparse features of FENs, for the training stage. It never loads a network.

use std::io::{self, BufRead, Read, Write};

use chess_core::board::position_from_fen;
use chess_core::eval::{encode, FEATURES, MAX_ENTRIES, THREAT_INPUTS};

/// One encoded position: the 1-based feature columns (0 pads) of the view of the side to move
/// and of its rival, and the dense threat inputs.
struct Row {
    mover: [u16; MAX_ENTRIES],
    rival: [u16; MAX_ENTRIES],
    dense: [f32; THREAT_INPUTS],
}

fn encode_fen(fen: &str) -> Result<Row, String> {
    let pos = position_from_fen(fen)?;
    let encoded = encode(&pos)?;
    let columns = |rows: &[usize]| {
        let mut index = [0u16; MAX_ENTRIES];
        for (slot, row) in index.iter_mut().zip(rows) {
            *slot = *row as u16 + 1;
        }
        index
    };
    Ok(Row {
        mover: columns(&encoded.mover),
        rival: columns(&encoded.rival),
        dense: encoded.dense,
    })
}

/// The three blocks of a batch: every mover row, every rival row, every dense row.
fn write_batch(out: &mut impl Write, rows: &[Row]) -> io::Result<()> {
    let mut col_buf = [0u8; MAX_ENTRIES * 2];
    let views: [fn(&Row) -> &[u16; MAX_ENTRIES]; 2] = [|r| &r.mover, |r| &r.rival];
    for view in views {
        for row in rows {
            for (dst, &v) in col_buf.as_chunks_mut::<2>().0.iter_mut().zip(view(row)) {
                *dst = v.to_le_bytes();
            }
            out.write_all(&col_buf)?;
        }
    }
    let mut dense_buf = [0u8; THREAT_INPUTS * 4];
    for row in rows {
        for (dst, &v) in dense_buf.as_chunks_mut::<4>().0.iter_mut().zip(&row.dense) {
            *dst = v.to_le_bytes();
        }
        out.write_all(&dense_buf)?;
    }
    Ok(())
}

/// Runs `uci encode [--features pst_threats_kb8] [--stream]`.
pub fn run() {
    let mut stream = false;
    let mut args = std::env::args().skip(2);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--stream" => stream = true,
            "--features" => match args.next() {
                Some(name) if name == FEATURES => {}
                other => fail(&format!(
                    "unsupported features {:?}; this build encodes `{FEATURES}`",
                    other.unwrap_or_default()
                )),
            },
            other => fail(&format!(
                "unknown argument `{other}`\nusage: uci encode [--features {FEATURES}] [--stream]"
            )),
        }
    }
    let result = if stream { run_stream() } else { run_once() };
    if let Err(error) = result {
        fail(&error);
    }
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}

/// One-shot: every non-empty line of `stdin` until EOF, in one `CENC` block.
fn run_once() -> Result<(), String> {
    let mut rows = Vec::new();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        let fen = line.trim();
        if fen.is_empty() {
            continue;
        }
        rows.push(encode_fen(fen).map_err(|e| format!("row {i} ({fen}): {e}"))?);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    let io_err = |e: io::Error| e.to_string();
    out.write_all(b"CENC").map_err(io_err)?;
    out.write_all(&2u32.to_le_bytes()).map_err(io_err)?;
    out.write_all(&(rows.len() as u64).to_le_bytes())
        .map_err(io_err)?;
    out.write_all(&(MAX_ENTRIES as u32).to_le_bytes())
        .map_err(io_err)?;
    out.write_all(&(THREAT_INPUTS as u32).to_le_bytes())
        .map_err(io_err)?;
    write_batch(&mut out, &rows).map_err(io_err)?;
    out.flush().map_err(io_err)
}

/// Stream: batches of `u32 LE count` + `count` lines; one reply per batch, until EOF or count 0.
fn run_stream() -> Result<(), String> {
    let mut stdin = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let io_err = |e: io::Error| e.to_string();
    loop {
        let mut head = [0u8; 4];
        let mut read_total = 0;
        while read_total < head.len() {
            match stdin.read(&mut head[read_total..]) {
                Ok(0) if read_total == 0 => return Ok(()),
                Ok(0) => return Err("stdin ended in the middle of a batch count header".into()),
                Ok(n) => read_total += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        let count = u32::from_le_bytes(head) as usize;
        if count == 0 {
            return Ok(());
        }
        let mut rows = Vec::with_capacity(count);
        let mut line = Vec::new();
        let mut error: Option<String> = None;
        for i in 0..count {
            line.clear();
            let read = stdin.read_until(b'\n', &mut line).map_err(io_err)?;
            if read == 0 {
                return Err(format!("stdin ended in the middle of a batch (row {i})"));
            }
            if error.is_some() {
                continue;
            }
            let fen = match std::str::from_utf8(&line) {
                Ok(text) => text.trim(),
                Err(e) => {
                    error = Some(format!("row {i}: not UTF-8: {e}"));
                    continue;
                }
            };
            match encode_fen(fen) {
                Ok(row) => rows.push(row),
                Err(e) => error = Some(format!("row {i} ({fen}): {e}")),
            }
        }
        match error {
            None => {
                out.write_all(&[0u8]).map_err(io_err)?;
                out.write_all(&(MAX_ENTRIES as u32).to_le_bytes())
                    .map_err(io_err)?;
                out.write_all(&(THREAT_INPUTS as u32).to_le_bytes())
                    .map_err(io_err)?;
                write_batch(&mut out, &rows).map_err(io_err)?;
            }
            Some(message) => {
                out.write_all(&[1u8]).map_err(io_err)?;
                out.write_all(&(message.len() as u32).to_le_bytes())
                    .map_err(io_err)?;
                out.write_all(message.as_bytes()).map_err(io_err)?;
            }
        }
        out.flush().map_err(io_err)?;
    }
}
