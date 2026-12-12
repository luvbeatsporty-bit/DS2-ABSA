#!/usr/bin/env bash
# =============================================================================
# Table 5 监督进程：进度快照 + 断点续跑 + 结束后自动出报告
#
# 解决的问题：
#   1) 进度持久化 —— 每 2 分钟把「当前格 / 轮次 / 步数 / 已完成格数 / 显存 / 磁盘」
#      追加到 logs/table5/progress.md，另写一份覆盖式的 progress_last.txt，
#      断线、关机、换会话后看这两个文件就知道跑到哪了。
#   2) 断点续跑 —— 以 logs/table5/table5_metrics.jsonl 为唯一事实源：里面有
#      test 记录的格视为已完成，绝不重训（CLEAN_CKPT=1 会删掉 best，单凭
#      checkpoint 是否存在判断会误重跑 5 轮）。
#   3) 自愈 —— 若发现训练进程消失而仍有缺格，自动重新拉起那一格（FORCE=1
#      强制重新训练，避免拿半成品 best 去评分）。
#   4) 自动报告 —— 8 格全部有记录后调用 scripts/summarize_table5.py 生成
#      logs/table5/report_table5.md，并另存 report_table5.md 到项目根目录。
#
# 用法（可在训练进行中安全启动，会先等待现有进程结束再接管）：
#   nohup setsid bash scripts/supervise_table5.sh > logs/table5/watch.out 2>&1 &
#   tail -f logs/table5/progress.md          # 看进度
#   bash scripts/supervise_table5.sh --once  # 只打一次快照，不接管
# =============================================================================
set -uo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-${CONDA_PREFIX}/bin/python}"
LOG_DIR="${TABLE5_LOG_DIR:-logs/table5}"
JOURNAL="${LOG_DIR}/table5_metrics.jsonl"
PROGRESS="${LOG_DIR}/progress.md"
PROGRESS_LAST="${LOG_DIR}/progress_last.txt"
REPORT="${LOG_DIR}/report_table5.md"
ROOT_REPORT="report_table5.md"
INTERVAL="${MONITOR_INTERVAL:-120}"   # 快照间隔（秒）
MAX_HEALS="${MAX_HEALS:-8}"           # 最多自愈次数

DOMAINS="${DOMAINS:-lap res}"
TYPES="${TYPES:-key ins}"
ITERS="${ITERS:-0 1}"

mkdir -p "$LOG_DIR"
[ -f "$PROGRESS" ] || printf '# Table 5 运行进度\n\n' > "$PROGRESS"

# ---- 单格是否已有 test 记录（唯一事实源）------------------------------------
cell_done() {
  "$PYTHON" - "$JOURNAL" "$1" "$2" "$3" <<'PY'
import json, os, sys
path, domain, dtype, it = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
if not os.path.exists(path):
    print("no"); raise SystemExit
with open(path, encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if (rec.get("domain") == domain and rec.get("type") == dtype
                and int(rec.get("iter", -1)) == it
                and not rec.get("noise")
                and rec.get("split") == "test"
                and not rec.get("limit")):
            print("yes"); raise SystemExit
print("no")
PY
}

count_done() {
  local n=0
  for d in $DOMAINS; do for t in $TYPES; do for i in $ITERS; do
    [ "$(cell_done "$d" "$t" "$i")" = "yes" ] && n=$((n + 1))
  done; done; done
  echo "$n"
}

total_cells() {
  local n=0
  for d in $DOMAINS; do for t in $TYPES; do for i in $ITERS; do n=$((n + 1)); done; done; done
  echo "$n"
}

# ---- 训练是否正在跑 ---------------------------------------------------------
busy() {
  pgrep -f 'train_instructabsa[.]py' >/dev/null 2>&1 && return 0
  pgrep -f 'scripts/run_table5[.]sh' >/dev/null 2>&1 && return 0
  return 1
}

# ---- 进度快照 ---------------------------------------------------------------
snapshot() {
  local ts cur stem step epochs done_n total gpu free line
  ts="$(date '+%F %T')"
  cur="$(ls -t "$LOG_DIR"/*.log 2>/dev/null | head -1)"
  if [ -n "${cur:-}" ]; then
    stem="$(basename "$cur" .log)"
    step="$(grep -o 'Epoch: \[[0-9]*\]\[[0-9]*/[0-9]*\]' "$cur" 2>/dev/null | tail -1)"
    epochs="$(grep -oE '^Epoch [0-9]+ - Val' "$cur" 2>/dev/null | grep -oE '[0-9]+' | sort -un | wc -l | tr -d ' ')"
    [ -z "${step:-}" ] && step="(正在加载/评测)"
  else
    stem="(无日志)"; step="-"; epochs=0
  fi
  done_n="$(count_done)"
  total="$(total_cells)"
  gpu="$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
  free="$(df -h . 2>/dev/null | awk 'NR==2{print $4}')"
  line="- ${ts} | ${stem} | ${step} | 轮次 ${epochs}/5 | 完成 ${done_n}/${total} | GPU ${gpu:-n/a} | 剩余 ${free:-n/a}"
  printf '%s\n' "$line" >> "$PROGRESS"
  printf '%s\n' "$line" > "$PROGRESS_LAST"
  printf '%s\n' "$line"
}

# ---- 出报告 -----------------------------------------------------------------
make_report() {
  echo "[supervise] $(date '+%F %T') 全部单元格已完成，生成报告" | tee -a "$PROGRESS"
  # 主报告 Senti 用与论文 Table 5 对齐的条件口径（只统计成功召回的 aspect）
  "$PYTHON" scripts/summarize_table5.py --journal "$JOURNAL" --markdown "$REPORT" \
    --senti-matched --pred-dir "${LOG_DIR}/preds" \
    > "${LOG_DIR}/summarize.out" 2>&1
  local rc=$?
  # 附一份「全量 gold aspect」口径供对照
  "$PYTHON" scripts/summarize_table5.py --journal "$JOURNAL" \
    --markdown "${LOG_DIR}/report_table5_full.md" > "${LOG_DIR}/summarize_full.out" 2>&1
  if [ "$rc" = "0" ] && [ -f "$REPORT" ]; then
    cp -f "$REPORT" "$ROOT_REPORT"
    echo "[supervise] 报告已写入 ${REPORT} 与 ${ROOT_REPORT}" | tee -a "$PROGRESS"
  else
    echo "[supervise] 汇总失败 rc=${rc}，见 ${LOG_DIR}/summarize.out" | tee -a "$PROGRESS"
  fi
}

# ---- 只打一次快照 -----------------------------------------------------------
if [ "${1:-}" = "--once" ]; then
  snapshot
  exit 0
fi

# ---- 单实例锁（防止重复启动导致两路训练抢显存）------------------------------
exec 9>"${LOG_DIR}/.supervise.lock"
if ! flock -n 9; then
  echo "[supervise] 已有监督进程在运行，本次退出" >&2
  exit 0
fi

# ---- 监督主循环 -------------------------------------------------------------
SAMPLER=""
cleanup() { [ -n "$SAMPLER" ] && kill "$SAMPLER" 2>/dev/null; }
trap cleanup EXIT

(
  while :; do
    snapshot >/dev/null 2>&1
    sleep "$INTERVAL"
  done
) &
SAMPLER=$!

echo "[supervise] $(date '+%F %T') 启动，快照间隔 ${INTERVAL}s，日志 ${LOG_DIR}" | tee -a "$PROGRESS"

HEALS=0
STOP=0
while [ "$STOP" = "0" ]; do
  if [ "$(count_done)" -ge "$(total_cells)" ]; then
    break
  fi
  if busy; then
    sleep 60
    continue
  fi

  # 找出第一个缺格并拉起
  launched=""
  for d in $DOMAINS; do for t in $TYPES; do for i in $ITERS; do
    if [ "$(cell_done "$d" "$t" "$i")" = "yes" ]; then continue; fi
    HEALS=$((HEALS + 1))
    if [ "$HEALS" -gt "$MAX_HEALS" ]; then
      echo "[supervise] 自愈次数超过 ${MAX_HEALS}，停止接管" | tee -a "$PROGRESS"
      STOP=1
      break 3
    fi
    echo "[supervise] $(date '+%F %T') 拉起缺格 ${d}/${t}/iter${i}（第 ${HEALS} 次自愈）" | tee -a "$PROGRESS"
    DOMAINS="$d" TYPES="$t" ITERS="$i" \
    SAVE_STATE=0 RESUME=0 CLEAN_CKPT=1 KEEP_STATE=0 DUMP_PREDS=1 FORCE=1 \
    DEVICE="${DEVICE:-cuda}" WORKERS="${WORKERS:-8}" \
    DS2_INSTRUCT_MODEL="${DS2_INSTRUCT_MODEL:-${AUTODL_TMP}/models/tk-instruct-large-def-pos}" \
      bash scripts/run_table5.sh >> "${LOG_DIR}/supervisor.out" 2>&1
    launched="1"
    break 3
  done; done; done
  [ -z "$launched" ] && [ "$(count_done)" -lt "$(total_cells)" ] && sleep 60
done

snapshot >/dev/null 2>&1
make_report
echo "[supervise] $(date '+%F %T') 监督进程结束" | tee -a "$PROGRESS"
