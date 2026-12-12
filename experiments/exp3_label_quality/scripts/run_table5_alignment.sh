#!/usr/bin/env bash
# =============================================================================
# Table 5 正确复现流程：文本-标签对齐（paper Table 5, DS2-ABSA(PARA)）
#
# 论文原文："we train INSTRUCTABSA with all training data and engage this model
# as the standard ABSA model for assessment"
# 5%-shot 下 "all training data" = 122 条金标（origin SFT 基线），
# 裁判训练好后对 4 种合成数据分别推理，比较预测标签与合成标签：
#   Asp  = aspect 边界 F1
#   Senti= 仅统计成功召回 aspect 的 3 类 macro-F1（条件口径）
#   Pair = (aspect, polarity) 联合 F1
#
# 用法：screen -dmS table5align bash scripts/run_table5_alignment.sh
# 进度：tail -f logs/table5/alignment_run.out
# 报告：logs/table5/report_alignment.md / report_table5.md
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-${CONDA_PREFIX}/bin/python}"
LOG_DIR="${LOG_DIR:-logs/table5}"
JOURNAL="${LOG_DIR}/alignment_metrics.jsonl"
REPORT="${LOG_DIR}/report_alignment.md"
BACKBONE="${DS2_INSTRUCT_MODEL:-${AUTODL_TMP}/models/tk-instruct-large-def-pos}"
DEVICE="${DEVICE:-cuda}"
LIMIT="${LIMIT:-0}"   # 调试时可设 2000
mkdir -p "$LOG_DIR" "$LOG_DIR/alignment_preds"
exec 9>"${LOG_DIR}/.alignment.lock"
if ! flock -n 9; then
  echo "[supervise] 已有对齐任务在运行，本次退出"
  exit 0
fi
exec 9>"${LOG_DIR}/.alignment.lock"
if ! flock -n 9; then
  echo "[supervise] 已有对齐任务在运行，本次退出"
  exit 0
fi

cell_done() {
  "$PYTHON" - "$JOURNAL" "$1" "$2" "$3" <<'PY'
import json, os, sys
path, d, t, i = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
if not os.path.exists(path):
    print("no"); raise SystemExit
for line in open(path, encoding="utf-8"):
    line = line.strip()
    if not line: continue
    try: r = json.loads(line)
    except Exception: continue
    if (r.get("protocol") == "alignment" and r.get("domain") == d
            and r.get("type") == t and int(r.get("iter", -1)) == i):
        print("yes"); raise SystemExit
print("no")
PY
}

echo "==================== Table 5 alignment | $(date) ===================="

DOMAINS="${DOMAINS:-lap res}"
for DOMAIN in $DOMAINS; do
  JUDGE="outputs/checkpoints/instructabsa/${DOMAIN}_all5_origin_mix_sft_iter0_seed123_best.bin"
  if [ ! -f "$JUDGE" ]; then
    echo "[judge] ${DOMAIN}: training InstructABSA on gold 122 only ..."
    DOMAIN="$DOMAIN" KEEP_STATE=0 RESUME=0 PYTHON="$PYTHON" \
      bash scripts/train_instructabsa_origin.sh > "${LOG_DIR}/${DOMAIN}_judge_train.log" 2>&1
    if [ ! -f "$JUDGE" ]; then
      echo "[fail] judge checkpoint missing: ${JUDGE}; see ${LOG_DIR}/${DOMAIN}_judge_train.log"
      continue
    fi
  else
    echo "[judge] ${DOMAIN}: reuse ${JUDGE}"
  fi

  for TYPE in key ins; do
    for ITER in 0 1; do
      if [ "$(cell_done "$DOMAIN" "$TYPE" "$ITER")" = "yes" ]; then
        echo "[skip] ${DOMAIN}/${TYPE}/iter${ITER} already scored"
        continue
      fi
      echo "[score] ${DOMAIN}/${TYPE}/iter${ITER} | $(date)"
      "$PYTHON" scripts/score_alignment.py \
        --domain "$DOMAIN" --type "$TYPE" --iter "$ITER" \
        --judge "$JUDGE" --backbone "$BACKBONE" \
        --device "$DEVICE" --limit "$LIMIT" \
        --out "$JOURNAL" 2>&1 | tee -a "${LOG_DIR}/alignment_run.out"
    done
  done
done

echo "[report] $(date)"
"$PYTHON" scripts/summarize_table5.py --journal "$JOURNAL" \
  --senti-field macro_f1_matched --markdown "$REPORT" \
  > "${LOG_DIR}/alignment_summarize.out" 2>&1
if [ -f "$REPORT" ]; then cp -f "$REPORT" report_table5.md; fi
echo "[done] $(date) report=${REPORT}"
