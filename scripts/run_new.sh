#!/usr/bin/env bash
# export OPENAI_API_KEY=""
set -euo pipefail

GPT_VERSION="o3-mini"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
EVAL_MODEL="gpt-5-mini"
GENERATED_N=8

PAPER_NAME="${PAPER_NAME:-iTransformer}"
PAPER_DIR="../data/paper2code_new/iclr2024"
PDF_PATH="${PAPER_DIR}/${PAPER_NAME}.pdf"
PDF_MARKDOWN_PATH="${PAPER_DIR}/${PAPER_NAME}/hybrid_auto/${PAPER_NAME}.md"
if [[ -n "${OUTPUT_DIR_OVERRIDE:-}" ]]; then
    OUTPUT_DIR="${OUTPUT_DIR_OVERRIDE}"
    OUTPUT_REPO_DIR="${OUTPUT_REPO_DIR_OVERRIDE}"
else
    RUN_TAG=""
    if [[ -n "${RUN_ID:-}" ]]; then
        RUN_TAG="_run${RUN_ID}"
    fi
    OUTPUT_DIR="../outputs/${PAPER_NAME}_new${RUN_TAG}"
    OUTPUT_REPO_DIR="../outputs/${PAPER_NAME}_new_repo${RUN_TAG}"
fi
DATA_DIR="../data"
GOLD_REPO_DIR="${GOLD_REPO_DIR_OVERRIDE:-../gold_repos/${PAPER_NAME}}"
EVAL_RESULT_DIR="${OUTPUT_DIR}/eval"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_REPO_DIR"
mkdir -p "$EVAL_RESULT_DIR"

if [[ ! -f "${PDF_MARKDOWN_PATH}" ]]; then
    if [[ ! -f "${PDF_PATH}" ]]; then
        echo "Error: PDF not found at ${PDF_PATH}" >&2
        exit 1
    fi
    echo "------- MinerU parsing -------"
    mineru -p "${PDF_PATH}" -o "${PAPER_DIR}"
    if [[ ! -f "${PDF_MARKDOWN_PATH}" ]]; then
        echo "Error: Parsed markdown not found at ${PDF_MARKDOWN_PATH}" >&2
        exit 1
    fi
else
    echo "------- MinerU: using existing parsed markdown -------"
fi

echo "$PAPER_NAME"

echo "------- PaperCoder -------"

python ../codes/1_translating.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}"

python ../codes/1_5_reference_extraction.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --s1_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt"

python ../codes/2_reconciling.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt"
cp -f "${OUTPUT_DIR}/reconciling_spec.json" "${OUTPUT_DIR}/reconciling_dag.json"

python ../codes/3_architecting.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt" \
    --reconciling_spec_path "${OUTPUT_DIR}/reconciling_spec.json"
cp -f "${OUTPUT_DIR}/architecting_plan.json" "${OUTPUT_DIR}/architecting_structure.json"

# Stage 3.5 preprocess: build compact contracting contexts.
python ../codes/3_5_info_seperating.py \
    --output_dir "${OUTPUT_DIR}" \
    --reconciling_spec_path "${OUTPUT_DIR}/reconciling_spec.json" \
    --architecting_plan_path "${OUTPUT_DIR}/architecting_plan.json" \
    --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt" \
    --preprocess_subdir info_seperating_inputs \
    --use_generation_order

# Stage 4: implementation contract contracting (no paper args; uses S3.5 compact contexts only).
python ../codes/4_contracting.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --reasoning_effort "${REASONING_EFFORT}" \
    --output_dir "${OUTPUT_DIR}" \
    --preprocess_dir "${OUTPUT_DIR}/info_seperating_inputs" \
    --artifact_subdir contracting_artifacts

# Stage 5: new engineering (full-file sequential generation with prior code context).
# Original stub + encoding stages remain in codes/4_stub_designing.py and codes/5_encoding.py.
ENGINEERING_ARGS=(
    --paper_name "$PAPER_NAME"
    --gpt_version "${GPT_VERSION}"
    --paper_format Markdown
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}"
    --output_dir "${OUTPUT_DIR}"
    --output_repo_dir "${OUTPUT_REPO_DIR}"
    --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt"
    --reconciling_dag_path "${OUTPUT_DIR}/reconciling_dag.json"
    --architecting_structure_path "${OUTPUT_DIR}/architecting_structure.json"
    --contracting_contract_path "${OUTPUT_DIR}/contracting_implementation_contract.json"
    --reference_registry_path "${OUTPUT_DIR}/reference_registry.json"
)
python ../codes/5_engineering.py "${ENGINEERING_ARGS[@]}"

if [[ -z "${SKIP_EVAL:-}" ]]; then
echo "------- Evaluation -------"

python ../codes/eval.py \
    --paper_name "$PAPER_NAME" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --data_dir "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --target_repo_dir "${OUTPUT_REPO_DIR}" \
    --gold_repo_dir "${GOLD_REPO_DIR}" \
    --eval_result_dir "${EVAL_RESULT_DIR}" \
    --eval_type ref_free \
    --generated_n "${GENERATED_N}" \
    --gpt_version "${EVAL_MODEL}"

python ../codes/eval.py \
    --paper_name "$PAPER_NAME" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --data_dir "${DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --target_repo_dir "${OUTPUT_REPO_DIR}" \
    --gold_repo_dir "${GOLD_REPO_DIR}" \
    --eval_result_dir "${EVAL_RESULT_DIR}" \
    --eval_type ref_based \
    --generated_n "${GENERATED_N}" \
    --gpt_version "${EVAL_MODEL}"
fi
