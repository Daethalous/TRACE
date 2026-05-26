#!/usr/bin/env bash
# Full pipeline for examples/recombiner.md (o3-mini) + dual-model dual-eval.
#
# Stages (all under OUTPUT_DIR, default outputs/recombiner_md_pipeline):
#   1_translating -> 1_5_reference_extraction -> 2_reconciling -> 3_architecting
#   3_5_info_seperating -> 4_contracting -> 5_engineering
#   eval: ref_free + ref_based x gpt-5-mini + o3-mini
#
# Usage:
#   bash scripts/run_recombiner_md_pipeline.sh
#   OUTPUT_DIR=outputs/recombiner_md_v2 bash scripts/run_recombiner_md_pipeline.sh
#   FORCE_RERUN=1 bash scripts/run_recombiner_md_pipeline.sh
#   SKIP_PLANNING=1 SKIP_ALIGNING=1 ... bash scripts/run_recombiner_md_pipeline.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${ROOT}/data"

PAPER_NAME="${PAPER_NAME:-recombiner}"
MARKDOWN_PATH="${MARKDOWN_PATH:-${ROOT}/examples/recombiner.md}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/recombiner_md_pipeline}"
if [[ "${OUTPUT_DIR}" != /* ]]; then
    OUTPUT_DIR="${ROOT}/${OUTPUT_DIR#./}"
fi
GOLD_REPO_DIR="${GOLD_REPO_DIR:-${ROOT}/gold_repos/RECOMBINER}"

GPT_VERSION="${GPT_VERSION:-o3-mini}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
GENERATED_N="${GENERATED_N:-8}"
FORCE_RERUN="${FORCE_RERUN:-0}"

SKIP_PLANNING="${SKIP_PLANNING:-0}"
SKIP_REFERENCE="${SKIP_REFERENCE:-0}"
SKIP_ALIGNING="${SKIP_ALIGNING:-0}"
SKIP_ROUTING="${SKIP_ROUTING:-0}"
SKIP_ANALYZING="${SKIP_ANALYZING:-0}"
SKIP_CODING="${SKIP_CODING:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"

EVAL_MODELS=("gpt-5-mini" "o3-mini")
EVAL_TYPES=("ref_free" "ref_based")

RUN_LOG="${OUTPUT_DIR}/pipeline_run.log"
MANIFEST="${OUTPUT_DIR}/pipeline_manifest.jsonl"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    else
        PYTHON_BIN="python"
    fi
fi

mkdir -p "${OUTPUT_DIR}"
touch "${RUN_LOG}"

log() {
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] $*" | tee -a "${RUN_LOG}"
}

append_manifest() {
    "${PYTHON_BIN}" - "$@" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone

status, exit_code, duration, manifest, extra_json = sys.argv[1:6]
extra = json.loads(extra_json) if extra_json else {}
row = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "stage": "recombiner_md_pipeline",
    "paper_name": os.environ.get("PAPER_NAME", "recombiner"),
    "output_dir": os.environ.get("OUTPUT_DIR", ""),
    "markdown_path": os.environ.get("MARKDOWN_PATH", ""),
    "gpt_version": os.environ.get("GPT_VERSION", "o3-mini"),
    "status": status,
    "exit_code": int(exit_code),
    "duration_sec": int(duration),
}
row.update(extra)
with open(manifest, "a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
}

publish_downstream_aliases() {
    if [[ -f "${OUTPUT_DIR}/reconciling_spec.json" ]]; then
        cp -f "${OUTPUT_DIR}/reconciling_spec.json" "${OUTPUT_DIR}/reconciling_dag.json"
    fi
    if [[ -f "${OUTPUT_DIR}/architecting_plan.json" ]]; then
        cp -f "${OUTPUT_DIR}/architecting_plan.json" "${OUTPUT_DIR}/architecting_structure.json"
    fi
}

is_planning_done() {
    [[ -f "${OUTPUT_DIR}/translating_blueprint.txt" ]] \
        && [[ -s "${OUTPUT_DIR}/translating_blueprint.txt" ]]
}

is_aligning_done() {
    [[ -f "${OUTPUT_DIR}/reconciling_spec.json" ]] \
        && [[ -s "${OUTPUT_DIR}/reconciling_spec.json" ]]
}

is_reference_done() {
    [[ -f "${OUTPUT_DIR}/reference_registry.json" ]] \
        && [[ -s "${OUTPUT_DIR}/reference_registry.json" ]]
}

is_routing_done() {
    [[ -f "${OUTPUT_DIR}/architecting_plan.json" ]] \
        && [[ -s "${OUTPUT_DIR}/architecting_plan.json" ]] \
        && "${PYTHON_BIN}" - "${OUTPUT_DIR}/architecting_plan.json" <<'PY'
import json
import sys
from pathlib import Path

obj = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
payload = obj
nested = obj.get("routing_json") if isinstance(obj, dict) else None
if isinstance(nested, dict):
    payload = nested
file_tree = payload.get("file_tree", []) if isinstance(payload, dict) else []
raise SystemExit(0 if isinstance(file_tree, list) and file_tree else 1)
PY
}

is_preprocess_done() {
    [[ -f "${OUTPUT_DIR}/info_seperating_inputs/index.json" ]] \
        && [[ -s "${OUTPUT_DIR}/info_seperating_inputs/index.json" ]]
}

is_analyzing_done() {
    [[ -f "${OUTPUT_DIR}/contracting_implementation_contract.json" ]] \
        && [[ -s "${OUTPUT_DIR}/contracting_implementation_contract.json" ]]
}

is_coding_done() {
    [[ -f "${OUTPUT_DIR}/unified_engineering_index.json" ]] \
        && [[ -d "${OUTPUT_DIR}/final_repo" ]] \
        && [[ -n "$(find "${OUTPUT_DIR}/final_repo" -name '*.py' -print -quit 2>/dev/null)" ]]
}

is_eval_done() {
    local eval_dir="$1"
    local eval_type="$2"
    local model="$3"
    [[ -n "$(find "${eval_dir}" -maxdepth 1 -name "${PAPER_NAME}_eval_${eval_type}_${model}_*.json" -print -quit 2>/dev/null)" ]]
}

run_planning() {
    local start_ts end_ts duration exit_code=0

    if [[ "${FORCE_RERUN}" != "1" ]] && is_planning_done; then
        log "SKIP 1_translating"
        return 0
    fi

    log "START 1_translating"
    start_ts="$(date +%s)"
    (
        cd "${ROOT}/codes"
        GPT_VERSION="${GPT_VERSION}" "${PYTHON_BIN}" 1_translating.py \
            --paper_name "${PAPER_NAME}" \
            --gpt_version "${GPT_VERSION}" \
            --paper_format Markdown \
            --pdf_markdown_path "${MARKDOWN_PATH}" \
            --output_dir "${OUTPUT_DIR}"
    ) >> "${OUTPUT_DIR}/translating.log" 2>&1
    exit_code=$?
    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))

    if [[ ${exit_code} -eq 0 ]] && is_planning_done; then
        log "END 1_translating: success (${duration}s)"
        return 0
    fi
    log "END 1_translating: failed exit=${exit_code} (${duration}s)"
    return "${exit_code}"
}

run_aligning() {
    local start_ts end_ts duration exit_code=0

    if [[ "${FORCE_RERUN}" != "1" ]] && is_aligning_done; then
        log "SKIP 2_reconciling"
        publish_downstream_aliases
        return 0
    fi

    if ! is_planning_done; then
        log "ERROR 2_reconciling: translating_blueprint.txt missing"
        return 1
    fi

    log "START 2_reconciling"
    start_ts="$(date +%s)"
    (
        cd "${ROOT}/codes"
        GPT_VERSION="${GPT_VERSION}" "${PYTHON_BIN}" 2_reconciling.py \
            --paper_name "${PAPER_NAME}" \
            --gpt_version "${GPT_VERSION}" \
            --paper_format Markdown \
            --pdf_markdown_path "${MARKDOWN_PATH}" \
            --output_dir "${OUTPUT_DIR}" \
            --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt"
    ) >> "${OUTPUT_DIR}/reconciling.log" 2>&1
    exit_code=$?
    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))
    publish_downstream_aliases

    if [[ ${exit_code} -eq 0 ]] && is_aligning_done; then
        log "END 2_reconciling: success (${duration}s)"
        return 0
    fi
    if [[ ${exit_code} -ne 0 ]]; then
        log "END 2_reconciling: failed exit=${exit_code} (${duration}s)"
        return "${exit_code}"
    fi
    log "END 2_reconciling: failed exit=0 (reconciling_spec.json missing or unparsable)"
    return 1
}

run_reference() {
    local start_ts end_ts duration exit_code=0

    if [[ "${FORCE_RERUN}" != "1" ]] && is_reference_done; then
        log "SKIP 1_5_reference_extraction"
        return 0
    fi

    if ! is_planning_done; then
        log "ERROR 1_5_reference_extraction: translating_blueprint.txt missing"
        return 1
    fi

    log "START 1_5_reference_extraction"
    start_ts="$(date +%s)"
    (
        cd "${ROOT}/codes"
        GPT_VERSION="${GPT_VERSION}" "${PYTHON_BIN}" 1_5_reference_extraction.py \
            --paper_name "${PAPER_NAME}" \
            --gpt_version "${GPT_VERSION}" \
            --paper_format Markdown \
            --pdf_markdown_path "${MARKDOWN_PATH}" \
            --output_dir "${OUTPUT_DIR}" \
            --s1_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt"
    ) >> "${OUTPUT_DIR}/reference_extraction.log" 2>&1
    exit_code=$?
    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))

    if [[ ${exit_code} -eq 0 ]] && is_reference_done; then
        log "END 1_5_reference_extraction: success (${duration}s)"
        return 0
    fi
    log "END 1_5_reference_extraction: failed exit=${exit_code} (${duration}s)"
    return "${exit_code}"
}

run_routing() {
    local start_ts end_ts duration exit_code=0

    if [[ "${FORCE_RERUN}" != "1" ]] && is_routing_done; then
        log "SKIP 3_architecting"
        publish_downstream_aliases
        return 0
    fi

    if ! is_aligning_done; then
        log "ERROR 3_architecting: reconciling_spec.json missing"
        return 1
    fi

    log "START 3_architecting"
    start_ts="$(date +%s)"
    (
        cd "${ROOT}/codes"
        GPT_VERSION="${GPT_VERSION}" "${PYTHON_BIN}" 3_architecting.py \
            --paper_name "${PAPER_NAME}" \
            --gpt_version "${GPT_VERSION}" \
            --paper_format Markdown \
            --pdf_markdown_path "${MARKDOWN_PATH}" \
            --output_dir "${OUTPUT_DIR}" \
            --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt" \
            --reconciling_spec_path "${OUTPUT_DIR}/reconciling_spec.json"
    ) >> "${OUTPUT_DIR}/architecting.log" 2>&1
    exit_code=$?
    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))
    publish_downstream_aliases

    if [[ ${exit_code} -eq 0 ]] && is_routing_done; then
        log "END 3_architecting: success (${duration}s)"
        return 0
    fi
    if [[ ${exit_code} -ne 0 ]]; then
        log "END 3_architecting: failed exit=${exit_code} (${duration}s)"
        return "${exit_code}"
    fi
    log "END 3_architecting: failed exit=0 (architecting_plan.json missing, empty, or missing file_tree)"
    return 1
}

run_preprocess() {
    local start_ts end_ts duration exit_code=0

    if [[ "${FORCE_RERUN}" != "1" ]] && is_preprocess_done; then
        log "SKIP 3_5_info_seperating"
        return 0
    fi

    if ! is_routing_done; then
        log "ERROR 3_5_info_seperating: architecting_plan.json missing"
        return 1
    fi

    publish_downstream_aliases

    log "START 3_5_info_seperating"
    start_ts="$(date +%s)"
    (
        cd "${ROOT}/codes"
        "${PYTHON_BIN}" 3_5_info_seperating.py \
            --output_dir "${OUTPUT_DIR}" \
            --reconciling_spec_path "${OUTPUT_DIR}/reconciling_spec.json" \
            --architecting_plan_path "${OUTPUT_DIR}/architecting_plan.json" \
            --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt" \
            --preprocess_subdir info_seperating_inputs \
            --use_generation_order
    ) >> "${OUTPUT_DIR}/3_5_info_seperating.log" 2>&1
    exit_code=$?
    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))

    if [[ ${exit_code} -eq 0 ]] && is_preprocess_done; then
        log "END 3_5_info_seperating: success (${duration}s)"
        return 0
    fi
    log "END 3_5_info_seperating: failed exit=${exit_code} (${duration}s)"
    return "${exit_code}"
}

run_analyzing() {
    local overwrite_flag=()
    local start_ts end_ts duration exit_code=0

    if [[ "${FORCE_RERUN}" == "1" ]]; then
        overwrite_flag=(--overwrite)
    fi

    if [[ "${FORCE_RERUN}" != "1" ]] && is_analyzing_done; then
        log "SKIP 4_contracting"
        return 0
    fi

    if ! is_preprocess_done; then
        log "ERROR 4_contracting: preprocess inputs missing"
        return 1
    fi

    log "START 4_contracting"
    start_ts="$(date +%s)"
    (
        cd "${ROOT}/codes"
        GPT_VERSION="${GPT_VERSION}" "${PYTHON_BIN}" 4_contracting.py \
            --paper_name "${PAPER_NAME}" \
            --gpt_version "${GPT_VERSION}" \
            --reasoning_effort "${REASONING_EFFORT}" \
            --output_dir "${OUTPUT_DIR}" \
            --preprocess_dir "${OUTPUT_DIR}/info_seperating_inputs" \
            --artifact_subdir contracting_artifacts \
            "${overwrite_flag[@]}"
    ) >> "${OUTPUT_DIR}/contracting.log" 2>&1
    exit_code=$?
    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))

    if [[ ${exit_code} -eq 0 ]] && is_analyzing_done; then
        log "END 4_contracting: success (${duration}s)"
        return 0
    fi
    log "END 4_contracting: failed exit=${exit_code} (${duration}s)"
    return "${exit_code}"
}

run_engineering() {
    local start_ts end_ts duration exit_code=0

    if [[ "${FORCE_RERUN}" != "1" ]] && is_coding_done; then
        log "SKIP 5_engineering"
        return 0
    fi

    if ! is_analyzing_done; then
        log "ERROR 5_engineering: contracting_implementation_contract.json missing"
        return 1
    fi

    publish_downstream_aliases

    if [[ ! -f "${OUTPUT_DIR}/reference_registry.json" ]] || [[ ! -s "${OUTPUT_DIR}/reference_registry.json" ]]; then
        log "WARNING 5_engineering: reference_registry.json missing; run 1_5_reference_extraction for stronger grounding."
    fi

    log "START 5_engineering"
    start_ts="$(date +%s)"
    (
        cd "${ROOT}/codes"
        GPT_VERSION="${GPT_VERSION}" "${PYTHON_BIN}" 5_engineering.py \
            --paper_name "${PAPER_NAME}" \
            --gpt_version "${GPT_VERSION}" \
            --paper_format Markdown \
            --pdf_markdown_path "${MARKDOWN_PATH}" \
            --output_dir "${OUTPUT_DIR}" \
            --output_repo_dir "${OUTPUT_DIR}/final_repo" \
            --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt" \
            --reconciling_dag_path "${OUTPUT_DIR}/reconciling_dag.json" \
            --architecting_structure_path "${OUTPUT_DIR}/architecting_structure.json" \
            --contracting_contract_path "${OUTPUT_DIR}/contracting_implementation_contract.json" \
            --reference_registry_path "${OUTPUT_DIR}/reference_registry.json"
    ) >> "${OUTPUT_DIR}/engineering.log" 2>&1
    exit_code=$?
    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))

    if [[ ${exit_code} -eq 0 ]] && is_coding_done; then
        log "END 5_engineering: success (${duration}s)"
        return 0
    fi
    log "END 5_engineering: failed exit=${exit_code} (${duration}s)"
    return "${exit_code}"
}

run_eval_one() {
    local eval_type="$1"
    local model="$2"
    local eval_dir="${OUTPUT_DIR}/eval"
    local gold_arg=()
    local start_ts end_ts duration exit_code=0

    mkdir -p "${eval_dir}"

    if [[ "${FORCE_RERUN}" != "1" ]] && is_eval_done "${eval_dir}" "${eval_type}" "${model}"; then
        log "SKIP eval ${eval_type} / ${model}"
        return 0
    fi

    if ! is_coding_done; then
        log "ERROR eval ${eval_type}/${model}: final_repo not ready"
        return 1
    fi

    if [[ "${eval_type}" == "ref_based" ]]; then
        if [[ ! -d "${GOLD_REPO_DIR}" ]]; then
            log "ERROR eval ref_based: gold repo missing at ${GOLD_REPO_DIR}"
            return 1
        fi
        gold_arg=(--gold_repo_dir "${GOLD_REPO_DIR}")
    else
        gold_arg=(--gold_repo_dir "")
    fi

    log "START eval ${eval_type} / ${model}"
    start_ts="$(date +%s)"
    (
        cd "${ROOT}/codes"
        "${PYTHON_BIN}" eval.py \
            --paper_name "${PAPER_NAME}" \
            --paper_format Markdown \
            --pdf_markdown_path "${MARKDOWN_PATH}" \
            --data_dir "${DATA_DIR}" \
            --output_dir "${OUTPUT_DIR}" \
            --target_repo_dir "${OUTPUT_DIR}/final_repo" \
            "${gold_arg[@]}" \
            --eval_result_dir "${eval_dir}" \
            --eval_type "${eval_type}" \
            --generated_n "${GENERATED_N}" \
            --gpt_version "${model}"
    ) >> "${eval_dir}/eval_${eval_type}_${model}.log" 2>&1
    exit_code=$?
    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))

    if [[ ${exit_code} -eq 0 ]] && is_eval_done "${eval_dir}" "${eval_type}" "${model}"; then
        log "END eval ${eval_type} / ${model}: success (${duration}s)"
        return 0
    fi
    log "END eval ${eval_type} / ${model}: failed exit=${exit_code} (${duration}s)"
    return "${exit_code}"
}

run_eval_all() {
    local eval_ok=0
    local eval_type model

    for model in "${EVAL_MODELS[@]}"; do
        for eval_type in "${EVAL_TYPES[@]}"; do
            run_eval_one "${eval_type}" "${model}" || eval_ok=1
        done
    done
    return "${eval_ok}"
}

main() {
    local plan_ok=0 ref_ok=0 align_ok=0 route_ok=0 analyze_ok=0 code_ok=0 eval_ok=0
    local start_ts end_ts total_duration extra

    export PAPER_NAME MARKDOWN_PATH OUTPUT_DIR GPT_VERSION

    if [[ ! -f "${MARKDOWN_PATH}" ]]; then
        log "ERROR: markdown not found at ${MARKDOWN_PATH}"
        append_manifest "failed_no_markdown" 1 0 "${MANIFEST}" "{}"
        exit 1
    fi

    if [[ -z "${OPENAI_API_KEY:-}" ]]; then
        log "WARNING: OPENAI_API_KEY is not set."
    fi

    log "recombiner.md full pipeline"
    log "  markdown=${MARKDOWN_PATH}"
    log "  output_dir=${OUTPUT_DIR}"
    log "  model=${GPT_VERSION}"
    log "  eval: ${EVAL_TYPES[*]} x ${EVAL_MODELS[*]}"
    log "  gold_repo=${GOLD_REPO_DIR}"

    start_ts="$(date +%s)"

    if [[ "${SKIP_PLANNING}" != "1" ]]; then
        run_planning || plan_ok=1
    elif ! is_planning_done; then
        log "ERROR: SKIP_PLANNING but planning missing"
        plan_ok=1
    fi

    if [[ "${SKIP_REFERENCE}" != "1" && ${plan_ok} -eq 0 ]]; then
        run_reference || ref_ok=1
    elif [[ "${SKIP_REFERENCE}" == "1" ]]; then
        log "SKIP reference extraction (SKIP_REFERENCE=1)"
    else
        ref_ok=1
    fi

    if [[ "${SKIP_ALIGNING}" != "1" && ${plan_ok} -eq 0 && ${ref_ok} -eq 0 ]]; then
        run_aligning || align_ok=1
    elif [[ "${SKIP_ALIGNING}" == "1" ]]; then
        log "SKIP reconciling (SKIP_ALIGNING=1)"
        publish_downstream_aliases
        if ! is_aligning_done; then align_ok=1; fi
    else
        align_ok=1
    fi

    if [[ "${SKIP_ROUTING}" != "1" && ${align_ok} -eq 0 ]]; then
        run_routing || route_ok=1
    elif [[ "${SKIP_ROUTING}" == "1" ]]; then
        log "SKIP architecting (SKIP_ROUTING=1)"
        publish_downstream_aliases
        if ! is_routing_done; then route_ok=1; fi
    else
        route_ok=1
    fi

    if [[ "${SKIP_ANALYZING}" != "1" && ${route_ok} -eq 0 ]]; then
        run_preprocess || analyze_ok=1
        if [[ ${analyze_ok} -eq 0 ]]; then
            run_analyzing || analyze_ok=1
        fi
    elif [[ "${SKIP_ANALYZING}" == "1" ]]; then
        log "SKIP contracting (SKIP_ANALYZING=1)"
        if ! is_analyzing_done; then analyze_ok=1; fi
    else
        analyze_ok=1
    fi

    if [[ "${SKIP_CODING}" != "1" && ${analyze_ok} -eq 0 ]]; then
        run_engineering || code_ok=1
    elif [[ "${SKIP_CODING}" == "1" ]]; then
        log "SKIP engineering (SKIP_CODING=1)"
        if ! is_coding_done; then code_ok=1; fi
    else
        code_ok=1
    fi

    if [[ "${SKIP_EVAL}" != "1" && ${code_ok} -eq 0 ]]; then
        run_eval_all || eval_ok=1
    elif [[ "${SKIP_EVAL}" == "1" ]]; then
        log "SKIP eval (SKIP_EVAL=1)"
    else
        eval_ok=1
    fi

    end_ts="$(date +%s)"
    total_duration=$((end_ts - start_ts))

    extra=$(printf '{"repo_dir":"%s","eval_dir":"%s"}' \
        "${OUTPUT_DIR}/final_repo" "${OUTPUT_DIR}/eval")

    if [[ ${plan_ok} -eq 0 && ${ref_ok} -eq 0 && ${align_ok} -eq 0 && ${route_ok} -eq 0 \
        && ${analyze_ok} -eq 0 && ${code_ok} -eq 0 && ${eval_ok} -eq 0 ]]; then
        log "=== Finished OK (${total_duration}s) ==="
        append_manifest "success" 0 "${total_duration}" "${MANIFEST}" "${extra}"
        exit 0
    fi

    log "=== Finished with errors (${total_duration}s) ==="
    append_manifest "failed" 1 "${total_duration}" "${MANIFEST}" "${extra}"
    exit 1
}

main "$@"
