#!/usr/bin/env bash
# The reproducible pipeline: sidecars, training, evaluation and the results table.
# Games are not played from here: they are played by the UCI engine and fastchess.
#
# Steps (STEPS, in this order): sidecars train evaluate report.
# Each step runs once and writes a parameter signature (MODELS, EFFORT, RAW, SIDECAR) into
# $STATE_DIR/<step>.done; a step is skipped only when its .done signature matches the current
# run (unless FORCE=1). A failing step is logged and stops the pipeline (non-zero exit). In train and
# evaluate a failed model does not stop the others: the step fails after them. Per-model training logs go to
# $STATE_DIR/logs/. DRY_RUN=1 prints every command (one per line, prefixed "+ ") and writes nothing.
#
# Variables (defaults): RAW and SIDECAR (chess_lab.defaults), EFFORT (100), MODELS (names of chess_lab.models.definitions.MODELS, space separated; default: the network that plays),
# STEPS (all of the above), FORCE (0), DRY_RUN (0), STATE_DIR (data/results/pipeline),
# PYTHON (.venv/bin/python if it exists, else python).
#
#   Dry run:   DRY_RUN=1 bash src/chess_lab/pipeline.sh
#   Real run:  nohup setsid bash src/chess_lab/pipeline.sh > data/results/pipeline/pipeline.log 2>&1 &
#   Help:      bash src/chess_lab/pipeline.sh --help (this text; the script takes no other argument)
set -euo pipefail
case "${1:-}" in
  "") ;;
  -h|--help) sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "$0"; exit 0 ;;
  *) echo "pipeline.sh takes no arguments, only variables (see --help): $1" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."

EFFORT="${EFFORT:-100}"
STEPS="${STEPS:-sidecars train evaluate report}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
STATE_DIR="${STATE_DIR:-data/results/pipeline}"
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi

# The model and the folders come from the laboratory, not from copies here.
MODELS="${MODELS:-$("$PYTHON" -c "from chess_lab.models.definitions import NeuralEvalModel as m; print(m.name)")}"
RAW="${RAW:-$("$PYTHON" -c "from chess_lab.defaults import RAW_DIR; print(RAW_DIR)")}"
SIDECAR="${SIDECAR:-$("$PYTHON" -c "from chess_lab.defaults import SIDECAR_DIR; print(SIDECAR_DIR)")}"
CARDS=$("$PYTHON" -c "from chess_lab.models.store.cards import CARDS_DIR; print(CARDS_DIR)")

log() { echo "=== $*"; }

# Run a command, or only print it when DRY_RUN=1.
run() {
  if [ "$DRY_RUN" = 1 ]; then echo "+ $*"; else "$@"; fi
}

# Whether the artifact of a model at the effort of this run exists.
trained() {
  "$PYTHON" -c "import sys; from chess_lab.models.store.loader import artifact_path as a; sys.exit(0 if a(sys.argv[1] + '@e' + sys.argv[2]).exists() else 1)" "$1" "$EFFORT" 2>/dev/null
}

# Models of MODELS that (outside a dry run) have a trained artifact.
present_models() {
  local m out=()
  for m in $MODELS; do
    if [ "$DRY_RUN" = 1 ]; then out+=("$m")
    elif trained "$m"; then out+=("$m"); fi
  done
  echo "${out[*]:-}"
}

step_sidecars() {
  run "$PYTHON" -m chess_lab.datasets.build_sidecars --raw "$RAW" --out "$SIDECAR"
}

step_train() {
  local model failed=0
  if [ "$DRY_RUN" != 1 ]; then
    mkdir -p "$STATE_DIR/logs"
    # New models: what was evaluated and reported before no longer holds.
    rm -f "$STATE_DIR/evaluate.done" "$STATE_DIR/report.done"
  fi
  for model in $MODELS; do
    log "train $model"
    if [ "$DRY_RUN" = 1 ]; then
      echo "+ $PYTHON -m chess_lab.training.train --model $model --effort $EFFORT --raw $RAW --sidecar $SIDECAR --checkpoint $STATE_DIR/ckpt_$model.npz"
    elif ! "$PYTHON" -m chess_lab.training.train --model "$model" --effort "$EFFORT" \
        --raw "$RAW" --sidecar "$SIDECAR" --checkpoint "$STATE_DIR/ckpt_$model.npz" \
        > "$STATE_DIR/logs/train_$model.log" 2>&1; then
      log "FAILED train $model (log: $STATE_DIR/logs/train_$model.log); the other models continue"
      failed=1
    fi
  done
  return $failed
}

step_evaluate() {
  local model failed=0 present missing=()
  present=$(present_models)
  if [ "$DRY_RUN" != 1 ]; then
    for model in $MODELS; do
      case " $present " in *" $model "*) ;; *) missing+=("$model") ;; esac
    done
    [ ${#missing[@]} -eq 0 ] || log "no trained artifact at effort $EFFORT for: ${missing[*]}"
    if [ -z "$present" ]; then
      log "FAILED evaluate: no trained model to evaluate (run the train step first)"
      return 1
    fi
  fi
  for model in $present; do
    log "evaluate $model"
    run "$PYTHON" -m chess_lab.measure.evaluate --model "$model@e$EFFORT" \
      --raw "$RAW" --sidecar "$SIDECAR" || { log "FAILED evaluate $model"; failed=1; }
  done
  return $failed
}

step_report() {
  run "$PYTHON" -m chess_lab.measure.report
}

# Short signature of the run parameters that affect a step (keeps .done from matching stale MODELS/EFFORT).
step_sig() {
  local norm_models key hash
  norm_models=$(printf '%s\n' $MODELS | LC_ALL=C sort | tr '\n' ' ')
  case "$1" in
    sidecars) key="raw=$RAW sidecar=$SIDECAR" ;;
    *)        key="models=${norm_models% } effort=$EFFORT raw=$RAW sidecar=$SIDECAR" ;;
  esac
  hash=$(printf '%s\n' "$key" | sha256sum | cut -c1-12)
  printf '%s %s\n' "$hash" "$key"
}

log "repository $(pwd)"
[ "$DRY_RUN" = 1 ] || mkdir -p "$STATE_DIR"
for step in $STEPS; do
  if ! declare -F "step_$step" > /dev/null; then
    echo "unknown step: $step (valid: sidecars train evaluate report)" >&2
    exit 2
  fi
done
for step in $STEPS; do
  done_file="$STATE_DIR/$step.done"
  sig=$(step_sig "$step")
  if [ "$FORCE" != 1 ] && [ -f "$done_file" ] && [ "$(cat "$done_file" 2>/dev/null || true)" = "$sig" ]; then
    log "skip $step: done"
    continue
  fi
  log "$step"
  if ! "step_$step"; then
    log "FAILED $step: pipeline stopped"
    exit 1
  fi
  [ "$DRY_RUN" = 1 ] || printf '%s\n' "$sig" > "$done_file"
done
log "Done. Review docs/RESULTS.md, data/results/reports/ and the cards in $CARDS and commit."
