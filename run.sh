#!/usr/bin/env bash
# run.sh — evolve a harness for one method config, then score a round on the test set.
#
# A thin, benchmark-agnostic wrapper over verse.evolution.driver and verse.evolution.eval.
# Serve the executor and optimizer models first (scripts/serve_*.sh) and list their
# endpoints in T2E_VLLM_MODELS before running this.
#
# Required env:
#   CONFIG   method config under verse/configs/, e.g. tb/officeqa_evimap
#   TASKS    task-definition entry for T2T_TB_TASKS, e.g. officeqa=/path/to/officeqa/data/tasks
#   TRAIN    training-split parquet
#   VAL      validation-split parquet
# Optional env:
#   TEST       test-split parquet (scored when DO_TEST=1)
#   OUT        output dir (default ./out/<config>)
#   EXEC_MODEL executor model name   (default qwen38-27b)
#   INT_MODEL  optimizer model name  (default qwen38-flash-next)
#   ROUNDS CONC            driver overrides (default from the config / _base.yaml)
#   EVAL_ROUND REPEATS     eval round (default -1, the last round) and test repeats
#   DO_TEST    1 to score the test set after evolution (default 1)
#
# Example:
#   CONFIG=tb/officeqa_evimap \
#   TASKS="officeqa=/data/officeqa/data/tasks" \
#   TRAIN=/data/officeqa/officeqa_dev.parquet \
#   VAL=/data/officeqa/officeqa_val.parquet \
#   TEST=/data/officeqa/officeqa_test.parquet \
#   bash run.sh
set -euo pipefail
: "${CONFIG:?set CONFIG, e.g. tb/officeqa_evimap}"
: "${TASKS:?set TASKS, e.g. officeqa=/path/to/officeqa/data/tasks}"
: "${TRAIN:?set TRAIN parquet}"
: "${VAL:?set VAL parquet}"

ROOT=$(cd "$(dirname "$0")" && pwd)
ARM=$(basename "$CONFIG")
OUT=${OUT:-$ROOT/out/$ARM}
EXEC_MODEL=${EXEC_MODEL:-qwen38-27b}
INT_MODEL=${INT_MODEL:-qwen38-flash-next}
DO_TEST=${DO_TEST:-1}
EVAL_ROUND=${EVAL_ROUND:--1}
export PYTHONPATH=$ROOT
mkdir -p "$OUT"

T2T_TB_TASKS="$TASKS" python -m verse.evolution.driver \
  --config "$ROOT/verse/configs/$CONFIG.yaml" --out "$OUT" \
  --set data.train_parquet="$TRAIN" \
  --set data.val_parquet="$VAL" \
  --set executor.model="$EXEC_MODEL" \
  --set intervener.model="$INT_MODEL" \
  ${ROUNDS:+--set rounds="$ROUNDS"} \
  ${CONC:+--set sweep.concurrency="$CONC"}

if [ "$DO_TEST" = "1" ] && [ -n "${TEST:-}" ]; then
  T2T_TB_TASKS="$TASKS" python -m verse.evolution.eval \
    --arm-dir "$OUT" --round "$EVAL_ROUND" \
    --test-parquet "$TEST" --model "$EXEC_MODEL" \
    ${CONC:+--conc "$CONC"} ${REPEATS:+--repeats "$REPEATS"}
fi
