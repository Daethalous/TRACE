#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PAPER_DIR="${ROOT}/data/paper2code_new/iclr2024"
GOLD_REPO_BASE="${ROOT}/gold_repos"
NUM_RUNS="${NUM_RUNS:-3}"
GENERATED_N="${GENERATED_N:-8}"
EVAL_MODELS=("o3-mini" "gpt-5-mini")
DATA_DIR="${ROOT}/data"
PIPELINE="new_analyzing"
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    else
        PYTHON_BIN="python"
    fi
fi
BATCH_ROOT="${BATCH_ROOT:-${ROOT}/outputs/batch_iclr2024}"
FORCE_RERUN="${FORCE_RERUN:-0}"
STATS_CSV="${BATCH_ROOT}/batch_stats.csv"
STATS_JSON="${BATCH_ROOT}/batch_stats.json"
SUMMARY_TXT="${BATCH_ROOT}/batch_summary.txt"
RUN_LOG="${BATCH_ROOT}/batch_run.log"
RUN_SCRIPT="${SCRIPT_DIR}/run_new.sh"

mkdir -p "${BATCH_ROOT}"

log() {
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] $*" | tee -a "${RUN_LOG}"
}

collect_stats() {
    "${PYTHON_BIN}" - "${BATCH_ROOT}" "${STATS_CSV}" "${STATS_JSON}" "${SUMMARY_TXT}" <<'PY'
import csv
import json
import re
import sys
from pathlib import Path

batch_root = Path(sys.argv[1])
csv_path = Path(sys.argv[2])
json_path = Path(sys.argv[3])
summary_path = Path(sys.argv[4])

eval_pattern = re.compile(r"_eval_(ref_free|ref_based)_.*\.json$")
rows = []

for eval_json in sorted(batch_root.rglob("*_eval_*.json")):
    if eval_json.name.endswith("_parsed.json"):
        continue
    if not eval_pattern.search(eval_json.name):
        continue
    try:
        obj = json.loads(eval_json.read_text(encoding="utf-8"))
    except Exception:
        continue

    paper_name = obj.get("paper_name")
    eval_type = obj.get("eval_type")
    try:
        rel_parts = eval_json.relative_to(batch_root).parts
    except ValueError:
        continue
    if len(rel_parts) < 5 or rel_parts[3] != "eval":
        continue
    pipeline = rel_parts[0]
    run_name = rel_parts[2]
    run_match = re.match(r"run(\d+)$", run_name)
    if not (paper_name and eval_type and run_match and pipeline in ("legacy", "new", "new_analyzing")):
        continue

    gpt_version = obj.get("gpt_version")
    result = obj.get("eval_result", {})
    rows.append(
        {
            "paper_name": paper_name,
            "pipeline": pipeline,
            "run": int(run_match.group(1)),
            "eval_type": eval_type,
            "score": result.get("score"),
            "valid_n": result.get("valid_n"),
            "gpt_version": gpt_version,
            "eval_json": str(eval_json),
        }
    )

run_status = {}
run_index_path = batch_root / "run_index.jsonl"
if run_index_path.exists():
    for line in run_index_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            run_row = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = (run_row.get("paper_name"), run_row.get("pipeline"), run_row.get("run"))
        if all(key):
            run_status[key] = run_row
run_rows = list(run_status.values())

merged = {}
for row in rows:
    key = (row["paper_name"], row["pipeline"], row["run"], row.get("gpt_version"))
    merged.setdefault(
        key,
        {
            "paper_name": row["paper_name"],
            "pipeline": row["pipeline"],
            "run": row["run"],
            "gpt_version": row.get("gpt_version"),
        },
    )
    merged[key][f"{row['eval_type']}_score"] = row["score"]
    merged[key][f"{row['eval_type']}_valid_n"] = row["valid_n"]
    merged[key][f"{row['eval_type']}_json"] = row["eval_json"]

for run_row in run_rows:
    run_tuple = (run_row["paper_name"], run_row["pipeline"], run_row["run"])
    status_payload = {
        "status": run_row.get("status"),
        "exit_code": run_row.get("exit_code"),
        "duration_sec": run_row.get("duration_sec"),
        "log_path": run_row.get("log_path"),
    }
    matched = False
    for key in merged:
        if key[0] == run_tuple[0] and key[1] == run_tuple[1] and key[2] == run_tuple[2]:
            merged[key].update(status_payload)
            matched = True
    if not matched:
        merged[(run_tuple[0], run_tuple[1], run_tuple[2], "")] = {
            "paper_name": run_tuple[0],
            "pipeline": run_tuple[1],
            "run": run_tuple[2],
            "gpt_version": "",
            **status_payload,
        }

table_rows = [merged[k] for k in sorted(merged)]
fieldnames = [
    "paper_name",
    "pipeline",
    "run",
    "status",
    "exit_code",
    "duration_sec",
    "gpt_version",
    "ref_free_score",
    "ref_free_valid_n",
    "ref_based_score",
    "ref_based_valid_n",
    "ref_free_json",
    "ref_based_json",
    "log_path",
]
csv_path.parent.mkdir(parents=True, exist_ok=True)
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in table_rows:
        writer.writerow({k: row.get(k, "") for k in fieldnames})

json_path.write_text(
    json.dumps({"rows": table_rows, "row_count": len(table_rows)}, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

summary_lines = [
    "=== ICLR2024 batch summary ===",
    f"batch_root: {batch_root}",
    f"completed_runs: {len(table_rows)}",
    "",
]
groups = {}
for row in table_rows:
    key = (row["paper_name"], row["pipeline"], row.get("gpt_version"))
    groups.setdefault(key, []).append(row)

for (paper_name, pipeline, gpt_version), group_rows in sorted(groups.items()):
    ref_free = [r.get("ref_free_score") for r in group_rows if r.get("ref_free_score") is not None]
    ref_based = [r.get("ref_based_score") for r in group_rows if r.get("ref_based_score") is not None]
    ok = sum(1 for r in group_rows if r.get("status") == "success")
    model_label = gpt_version or "unknown"
    summary_lines.append(f"[{paper_name} | {pipeline} | {model_label}] success={ok}/{len(group_rows)}")
    if ref_free:
        summary_lines.append(f"  ref_free avg={sum(ref_free)/len(ref_free):.4f} scores={ref_free}")
    if ref_based:
        summary_lines.append(f"  ref_based avg={sum(ref_based)/len(ref_based):.4f} scores={ref_based}")
    summary_lines.append("")

summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
print(summary_path.read_text(encoding="utf-8"))
print(f"Wrote stats csv: {csv_path}")
print(f"Wrote stats json: {json_path}")
PY
}

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    log "WARNING: OPENAI_API_KEY is not set. Pipeline/eval may fail."
fi

mapfile -t PDF_FILES < <(find "${PAPER_DIR}" -maxdepth 1 -type f -name '*.pdf' | sort)
if [[ ${#PDF_FILES[@]} -eq 0 ]]; then
    log "ERROR: No PDF files found in ${PAPER_DIR}"
    exit 1
fi

log "Batch root: ${BATCH_ROOT}"
log "Pipeline: ${PIPELINE} (planning -> aligning -> routing -> analyzing -> new_coding)"
log "Papers: ${#PDF_FILES[@]}, runs: ${NUM_RUNS}"
log "Eval models: ${EVAL_MODELS[*]}, generated_n: ${GENERATED_N}"
log "Resume: enabled (FORCE_RERUN=${FORCE_RERUN})"

RUN_INDEX="${BATCH_ROOT}/run_index.jsonl"
touch "${RUN_INDEX}"

has_repo_code() {
    local repo_dir="$1"
    [[ -d "${repo_dir}" ]] && [[ -n "$(find "${repo_dir}" -type f -name '*.py' 2>/dev/null | head -n 1)" ]]
}

has_eval_artifact() {
    local eval_dir="$1"
    local paper_name="$2"
    local eval_type="$3"
    local eval_model="$4"
    local pattern="${eval_dir}/${paper_name}_eval_${eval_type}_${eval_model}_"*.json
    local match
    for match in ${pattern}; do
        if [[ -f "${match}" ]] && [[ "${match}" != *"_parsed.json" ]]; then
            return 0
        fi
    done
    return 1
}

is_eval_complete() {
    local eval_dir="$1"
    local paper_name="$2"
    for eval_model in "${EVAL_MODELS[@]}"; do
        has_eval_artifact "${eval_dir}" "${paper_name}" "ref_free" "${eval_model}" || return 1
        has_eval_artifact "${eval_dir}" "${paper_name}" "ref_based" "${eval_model}" || return 1
    done
    return 0
}

is_pipeline_complete() {
    local output_dir="$1"
    local repo_dir="$2"

    has_repo_code "${repo_dir}" || return 1
    [[ -f "${output_dir}/translating_blueprint.txt" || -f "${output_dir}/planning_blueprint.txt" ]] || return 1
    [[ -f "${output_dir}/reconciling_dag.json" || -f "${output_dir}/aligning_dag.json" ]] || return 1
    [[ -f "${output_dir}/architecting_structure.json" || -f "${output_dir}/routing_structure.json" ]] || return 1
    [[ -f "${output_dir}/contracting_implementation_contract.json" || -f "${output_dir}/analyzing_implementation_contract.json" ]] || return 1
    [[ -f "${output_dir}/unified_engineering_index.json" || -f "${output_dir}/new_coding_index.json" || -f "${output_dir}/unified_coding_index.json" ]] || return 1
    return 0
}

is_run_complete() {
    local paper_name="$1"
    local output_dir="$2"
    local repo_dir="$3"
    is_pipeline_complete "${output_dir}" "${repo_dir}" || return 1
    is_eval_complete "${output_dir}/eval" "${paper_name}" || return 1
    return 0
}

append_run_index() {
    local paper_name="$1"
    local pipeline="$2"
    local run_id="$3"
    local status="$4"
    local exit_code="$5"
    local duration="$6"
    local log_path="$7"
    printf '%s\n' "$("${PYTHON_BIN}" - <<PY
import json
print(json.dumps({
    "paper_name": "${paper_name}",
    "pipeline": "${pipeline}",
    "run": ${run_id},
    "status": "${status}",
    "exit_code": ${exit_code},
    "duration_sec": ${duration},
    "log_path": "${log_path}",
}))
PY
)" >> "${RUN_INDEX}"
}

run_batch_eval() {
    local paper_name="$1"
    local output_dir="$2"
    local repo_dir="$3"
    local gold_repo="$4"
    local eval_result_dir="${output_dir}/eval"
    local pdf_markdown="${PAPER_DIR}/${paper_name}/hybrid_auto/${paper_name}.md"
    local eval_exit=0

    if [[ ! -f "${pdf_markdown}" ]]; then
        log "EVAL SKIP ${PIPELINE} ${paper_name}: markdown missing at ${pdf_markdown}"
        return 1
    fi

    if [[ ! -d "${repo_dir}" ]] || [[ -z "$(find "${repo_dir}" -type f -name '*.py' 2>/dev/null | head -n 1)" ]]; then
        log "EVAL SKIP ${PIPELINE} ${paper_name}: repo empty or missing at ${repo_dir}"
        return 1
    fi

    mkdir -p "${eval_result_dir}"

    for eval_model in "${EVAL_MODELS[@]}"; do
        for eval_type in ref_free ref_based; do
            if [[ "${FORCE_RERUN}" != "1" ]] && has_eval_artifact "${eval_result_dir}" "${paper_name}" "${eval_type}" "${eval_model}"; then
                log "EVAL SKIP ${PIPELINE} ${paper_name}: ${eval_type} ${eval_model} already exists"
                continue
            fi
            log "EVAL ${PIPELINE} ${paper_name}: model=${eval_model} type=${eval_type}"
            if ! "${PYTHON_BIN}" "${ROOT}/codes/eval.py" \
                --paper_name "${paper_name}" \
                --paper_format Markdown \
                --pdf_markdown_path "${pdf_markdown}" \
                --data_dir "${DATA_DIR}" \
                --output_dir "${output_dir}" \
                --target_repo_dir "${repo_dir}" \
                --gold_repo_dir "${gold_repo}" \
                --eval_result_dir "${eval_result_dir}" \
                --eval_type "${eval_type}" \
                --generated_n "${GENERATED_N}" \
                --gpt_version "${eval_model}"; then
                log "EVAL FAILED ${PIPELINE} ${paper_name}: model=${eval_model} type=${eval_type}"
                eval_exit=1
            fi
        done
    done

    return "${eval_exit}"
}

run_one() {
    local paper_name="$1"
    local run_id="$2"
    local output_dir="${BATCH_ROOT}/${PIPELINE}/${paper_name}/run${run_id}"
    local repo_dir="${BATCH_ROOT}/${PIPELINE}/${paper_name}/run${run_id}_repo"
    local gold_repo="${GOLD_REPO_BASE}/${paper_name}"
    local run_log_file="${output_dir}/pipeline.log"

    mkdir -p "${output_dir}" "${repo_dir}"

    if [[ ! -d "${gold_repo}" ]]; then
        log "SKIP ${PIPELINE} ${paper_name} run${run_id}: gold repo missing at ${gold_repo}"
        append_run_index "${paper_name}" "${PIPELINE}" "${run_id}" "skipped_no_gold" 2 0 "${run_log_file}"
        return 0
    fi

    if [[ "${FORCE_RERUN}" != "1" ]] && is_run_complete "${paper_name}" "${output_dir}" "${repo_dir}"; then
        log "SKIP ${PIPELINE} ${paper_name} run${run_id}: already complete"
        return 0
    fi

    local start_ts end_ts duration exit_code eval_exit=0
    start_ts="$(date +%s)"

    if [[ "${FORCE_RERUN}" != "1" ]] && is_pipeline_complete "${output_dir}" "${repo_dir}"; then
        log "RESUME eval-only ${PIPELINE} ${paper_name} run${run_id}"
        exit_code=0
        if run_batch_eval "${paper_name}" "${output_dir}" "${repo_dir}" "${gold_repo}" >> "${run_log_file}" 2>&1; then
            :
        else
            eval_exit=$?
        fi
    else
        log "START ${PIPELINE} ${paper_name} run${run_id}"
        set -o pipefail
        (
            cd "${SCRIPT_DIR}"
            export PAPER_NAME="${paper_name}"
            export RUN_ID="${run_id}"
            export OUTPUT_DIR_OVERRIDE="${output_dir}"
            export OUTPUT_REPO_DIR_OVERRIDE="${repo_dir}"
            export GOLD_REPO_DIR_OVERRIDE="${gold_repo}"
            export SKIP_EVAL=1
            bash "${RUN_SCRIPT}"
        ) 2>&1 | tee -a "${run_log_file}"
        exit_code=${PIPESTATUS[0]}

        if run_batch_eval "${paper_name}" "${output_dir}" "${repo_dir}" "${gold_repo}" >> "${run_log_file}" 2>&1; then
            :
        else
            eval_exit=$?
        fi
    fi

    end_ts="$(date +%s)"
    duration=$((end_ts - start_ts))

    local status="success"
    if [[ ${exit_code} -ne 0 ]] || [[ ${eval_exit} -ne 0 ]]; then
        status="failed"
    fi

    log "END ${PIPELINE} ${paper_name} run${run_id}: ${status} pipeline=${exit_code} eval=${eval_exit} duration=${duration}s"
    append_run_index "${paper_name}" "${PIPELINE}" "${run_id}" "${status}" "${exit_code}" "${duration}" "${run_log_file}"

    collect_stats
    return $((exit_code != 0 ? exit_code : eval_exit))
}

for pdf_path in "${PDF_FILES[@]}"; do
    paper_name="$(basename "${pdf_path}" .pdf)"
    log "=== Paper: ${paper_name} ==="

    for run_id in $(seq 1 "${NUM_RUNS}"); do
        run_one "${paper_name}" "${run_id}" || true
    done
done

collect_stats
log "=== Batch finished ==="
log "Stats csv: ${STATS_CSV}"
log "Stats json: ${STATS_JSON}"
log "Summary: ${SUMMARY_TXT}"
