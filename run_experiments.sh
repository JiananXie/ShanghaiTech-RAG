#!/bin/bash
# run_experiments.sh — 批量实验：先全部推理，再全部裁判
#
# Usage:
#   bash run_experiments.sh                      # 推理 + 裁判（跳过已完成的推理）
#   bash run_experiments.sh --infer-only         # 只推理
#   bash run_experiments.sh --judge-only         # 只裁判（自动找已有 answers 文件）
#   bash run_experiments.sh --force              # 强制重新推理（覆盖已有文件）
#   LLM_MODEL=qwen2.5-7b bash run_experiments.sh  # 指定 LLM
#
# 可编辑下方的 EXPERIMENTS 数组来定制组合

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ── 解析命令行参数 ──────────────────────────────────────────────
MODE="all"
FORCE=""
for arg in "$@"; do
    case "$arg" in
        --infer-only) MODE="infer" ;;
        --judge-only) MODE="judge" ;;
        --force)      FORCE="1" ;;
        *)            echo "未知参数: $arg"; echo "用法: bash run_experiments.sh [--infer-only|--judge-only|--force]"; exit 1 ;;
    esac
done

# ── 配置 ────────────────────────────────────────────────────────
LLM_MODEL="${LLM_MODEL:-qwen2.5-7b}"
TEST_SET="${TEST_SET:-datasets/test.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-50}"

# 实验组合: "EMBED_MODEL TOP_K RERANKER"
# RERANKER=1 表示启用重排器 (需要 reranker_service.py 在 :8300 运行)
# RERANKER=0 表示不启用重排
# RETRIEVAL_K 默认为 TOP_K×10（evaluate.py 自动计算）
EXPERIMENTS=(
    # embed       top_k  reranker
    "qwen3-4b     1     1"
    "qwen3-4b     5      1"
    "qwen3-4b     10     1"
)

RESULTS_DIR="results/${LLM_MODEL}"

# ══════════════════════════════════════════════════════════════════
# Phase 1: 批量推理
# ══════════════════════════════════════════════════════════════════

run_phase1() {
    echo "╔══════════════════════════════════════════════╗"
    echo "║   Phase 1: 批量推理 (${#EXPERIMENTS[@]} 组)                ║"
    echo "╚══════════════════════════════════════════════╝"
    echo ""

    INFER_RESULTS=()

    for exp in "${EXPERIMENTS[@]}"; do
        [[ -z "$exp" || "$exp" == \#* ]] && continue
        read -r EMBED TOP_K USE_RERANKER <<< "$exp"

        ANSWERS_FILE="${RESULTS_DIR}/answers_${EMBED}_${TOP_K}.jsonl"

        RERANKER_TAG=""
        [ "$USE_RERANKER" = "1" ] && RERANKER_TAG=" +rerank"

        # 检查是否已存在（跳过已完成）
        if [ -f "$ANSWERS_FILE" ] && [ "$FORCE" != "1" ]; then
            LINES=$(wc -l < "$ANSWERS_FILE" 2>/dev/null || echo 0)
            echo "⏭️  跳过 [${EMBED}] top_k=${TOP_K}${RERANKER_TAG} — 已存在 (${LINES} 行)"
            INFER_RESULTS+=("${ANSWERS_FILE}|${USE_RERANKER}")
            continue
        fi

        echo "──────────────────────────────────────────────"
        echo ">>> [${EMBED}] top_k=${TOP_K}${RERANKER_TAG}"
        echo "    → ${ANSWERS_FILE}"
        echo ""

        EMBED_MODEL="${EMBED}" TOP_K="${TOP_K}" BATCH_SIZE="${BATCH_SIZE}" LLM_MODEL="${LLM_MODEL}" \
            python3 evaluate.py infer "${TEST_SET}"
        echo ""

        INFER_RESULTS+=("${ANSWERS_FILE}|${USE_RERANKER}")
    done

    echo ""
    echo "╔══════════════════════════════════════════════╗"
    echo "║   Phase 1 完成! 共 ${#INFER_RESULTS[@]} 组                    ║"
    echo "╚══════════════════════════════════════════════╝"
    echo ""

    # 将结果列表写入临时文件供 phase 2 读取
    printf '%s\n' "${INFER_RESULTS[@]}" > /tmp/experiment_infer_results.txt
}

# ══════════════════════════════════════════════════════════════════
# Phase 2: 批量裁判
# ══════════════════════════════════════════════════════════════════

run_phase2() {
    local RESULTS_LIST=()

    if [ -f /tmp/experiment_infer_results.txt ] && [ "$MODE" != "judge" ]; then
        mapfile -t RESULTS_LIST < /tmp/experiment_infer_results.txt
    else
        # --judge-only: 扫描所有匹配的 answers 文件
        for exp in "${EXPERIMENTS[@]}"; do
            [[ -z "$exp" || "$exp" == \#* ]] && continue
            read -r EMBED TOP_K USE_RERANKER <<< "$exp"
            ANSWERS_FILE="${RESULTS_DIR}/answers_${EMBED}_${TOP_K}.jsonl"
            if [ -f "$ANSWERS_FILE" ]; then
                RESULTS_LIST+=("${ANSWERS_FILE}|${USE_RERANKER}")
            fi
        done
    fi

    echo "╔══════════════════════════════════════════════╗"
    echo "║   Phase 2: 批量裁判                        ║"
    echo "╚══════════════════════════════════════════════╝"
    echo ""

    for result in "${RESULTS_LIST[@]}"; do
        ANSWERS_FILE="${result%%|*}"
        JUDGED_FILE="${ANSWERS_FILE%.jsonl}_judged.jsonl"

        if [ ! -f "$ANSWERS_FILE" ]; then
            echo "⚠️  跳过: ${ANSWERS_FILE} (文件不存在)"
            continue
        fi

        echo "──────────────────────────────────────────────"
        echo ">>> judge: ${ANSWERS_FILE}"
        echo ""

        python3 evaluate.py judge "$ANSWERS_FILE"
        echo ""
    done

    echo ""
    echo "╔══════════════════════════════════════════════╗"
    echo "║   全部完成!                                 ║"
    echo "╚══════════════════════════════════════════════╝"
    echo ""
    echo "结果目录: ${RESULTS_DIR}/"
    echo ""
    echo "快速查看所有 summary:"
    echo "  grep '_type.*summary' ${RESULTS_DIR}/*_judged.jsonl"
    rm -f /tmp/experiment_infer_results.txt
}

# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

case "$MODE" in
    infer) run_phase1 ;;
    judge) run_phase2 ;;
    all)
        run_phase1
        run_phase2
        ;;
esac
