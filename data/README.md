# data/

Disk layout and retention policy for `data/`. Only this file and `knowledge/opening_book/opening_book.json` are tracked in git.

## Retention policy (4 levels)

1. **Irreplaceable / measurements (do not delete without an external backup)**
   * `knowledge/opening_book/opening_book.json` — the project opening book (`{fen: uci_move}`), tracked in git. Built from Lichess evaluations with `python -m chess_lab.datasets.build_opening_book`.
   * `LichessPositions/lichess_db_eval.jsonl.zst` — raw Lichess evaluation dump (~21 GB).
   * `models/` — trained model weights (`<model>.json` in `schema` 2 for the UCI engine and laboratory, plus historical `.npz` weights); model cards live in git under `src/chess_lab/models/store/cards/`.
   * `openings/openings.epd` — opening book suite used by fastchess matches and SPRT runs.
   * `results/nodo/` — cumulative local archive synced from the compute node (`h0/`, `lichess/`, `repo/`, `roundrobin/`).
   * `results/matches/` — fastchess match logs and PGNs (`match.log`, `match.pgn`).
   * `results/entrenar/` — training logs and checkpoints (`ckpt/`, `e15/`, `e30/`, `e100/`, etc.).
   * `results/roundrobin/` — round-robin and SPRT queue results.
   * `results/spsa/` — SPSA search-parameter tuning runs (`poda/`).
   * `results/game_positions.parquet` — game-position test set extracted from screening games (`evaluate --games`).

2. **Expensive to regenerate (keep unless disk space is tight)**
   * `LichessPositions/raw/` — sharded Parquet export of the Lichess evaluations (418 shards, `depth >= 20`, 391 M positions). Rebuilt with:
     ```bash
     python -m chess_lab.datasets.build_raw_shards --input data/LichessPositions/lichess_db_eval.jsonl.zst --min-depth 20
     ```
   * `LichessPositions/sidecar/` — one aligned sidecar per shard (418 files: split, quiet flag, side to move). Rebuilt with:
     ```bash
     python -m chess_lab.datasets.build_sidecars --raw data/LichessPositions/raw --out data/LichessPositions/sidecar --jobs 4
     ```
   * `LichessPositions/move_ranking/` — Stockfish-labelled move-ordering test set (`test.parquet`).
   * `knowledge/endgame_tablebase/` — Syzygy 3-4-5 piece endgame tablebases (290 `.rtbw`/`.rtbz` files, 939 MB). Not regenerable locally; re-download from `tablebase.lichess.ovh` or another Syzygy 3-4-5 distribution. Read by the UCI engine via its `Tablebase` option.

3. **Ephemeral / cache (safe to delete anytime)**
   * `cache/` — encoded training batch caches (`<hash>/`) and cached evaluation samples (`test_sample-*.parquet`); rebuilt automatically when needed.
   * `results/pipeline/` — `.done` markers and logs of `src/chess_lab/pipeline.sh`.
   * `results/reports/` — generated analysis reports and `diag/` diagnostic logs.
   * `results/entrenar_tmp/` — temporary scratch folder for training runs.
   * `results/lichess/` — `lichess-bot.log*` runtime logs.
   * Loose temporary files in `results/`: `raw_nuevo.out`, `descarga_eval.pid`.

4. **Purged orphans (delete once 0 code/script references are verified)**
   * Legacy pre-2026-11-16 conversion artifacts `LichessPositions/raw_viejo/` (2.6 GB) and `LichessPositions/sidecar_viejo/` (49 MB) were verified unused and removed on 2026-12-09.

## Layout summary

```text
data/
├── README.md
├── cache/
├── knowledge/
│   ├── endgame_tablebase/
│   └── opening_book/
├── LichessPositions/
│   ├── lichess_db_eval.jsonl.zst
│   ├── move_ranking/
│   ├── raw/
│   └── sidecar/
├── models/
├── openings/
└── results/
    ├── descarga_eval.pid
    ├── entrenar/
    ├── entrenar_tmp/
    ├── game_positions.parquet
    ├── lichess/
    ├── matches/
    ├── nodo/
    ├── pipeline/
    ├── raw_nuevo.out
    ├── reports/
    ├── roundrobin/
    └── spsa/
```

Dataset commands: see the docstrings under `src/chess_lab/datasets/`.
