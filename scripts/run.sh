#!/usr/bin/env bash
# TRACE: contract-driven paper-to-code repository synthesis.
#
# Quick start:
#   export OPENAI_API_KEY="sk-..."
#   cd scripts
#   bash run.sh
#
# By default this runs the bundled example paper (examples/Transformer.md).
# To run your own paper, set PAPER_NAME / PAPER_DIR and provide either a
# parsed <name>.md or a <name>.pdf (which is parsed with MinerU on the fly):
#   PAPER_NAME=MyPaper PAPER_DIR=../path/to/papers bash run.sh
#
# Useful overrides:
#   SKIP_EVAL=1        skip the evaluation stage (generation only)
#   GPT_VERSION=...    generation backbone (default: o3-mini)
set -euo pipefail

GPT_VERSION="${GPT_VERSION:-o3-mini}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
EVAL_MODEL="${EVAL_MODEL:-o3-mini}"
GENERATED_N="${GENERATED_N:-8}"

PAPER_NAME="${PAPER_NAME:-Transformer}"
PAPER_DIR="${PAPER_DIR:-../examples}"
PDF_PATH="${PAPER_DIR}/${PAPER_NAME}.pdf"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "Error: OPENAI_API_KEY is not set. Run: export OPENAI_API_KEY=\"sk-...\"" >&2
    exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR_OVERRIDE:-../outputs/${PAPER_NAME}}"
OUTPUT_REPO_DIR="${OUTPUT_REPO_DIR_OVERRIDE:-../outputs/${PAPER_NAME}_repo}"
DATA_DIR="../data"
GOLD_REPO_DIR="${GOLD_REPO_DIR_OVERRIDE:-../gold_repos/${PAPER_NAME}}"
EVAL_RESULT_DIR="${OUTPUT_DIR}/eval"

mkdir -p "$OUTPUT_DIR" "$OUTPUT_REPO_DIR" "$EVAL_RESULT_DIR"

# Resolve the parsed-markdown input: prefer an existing MinerU parse, then a
# flat <name>.md, otherwise parse the PDF with MinerU.
MINERU_MD="${PAPER_DIR}/${PAPER_NAME}/auto/${PAPER_NAME}.md"
FLAT_MD="${PAPER_DIR}/${PAPER_NAME}.md"
if [[ -f "$MINERU_MD" ]]; then
    PDF_MARKDOWN_PATH="$MINERU_MD"
    echo "------- Using existing parsed markdown: ${PDF_MARKDOWN_PATH} -------"
elif [[ -f "$FLAT_MD" ]]; then
    PDF_MARKDOWN_PATH="$FLAT_MD"
    echo "------- Using markdown: ${PDF_MARKDOWN_PATH} -------"
elif [[ -f "$PDF_PATH" ]]; then
    echo "------- MinerU parsing ${PDF_PATH} -------"
    mineru -p "${PDF_PATH}" -o "${PAPER_DIR}" -b pipeline
    PDF_MARKDOWN_PATH="$MINERU_MD"
    [[ -f "$PDF_MARKDOWN_PATH" ]] || { echo "Error: parsed markdown not found at ${PDF_MARKDOWN_PATH}" >&2; exit 1; }
else
    echo "Error: no markdown (${FLAT_MD}) or PDF (${PDF_PATH}) found for ${PAPER_NAME}" >&2
    exit 1
fi

echo "======= TRACE pipeline: ${PAPER_NAME} ======="

# Stage 1: Translating — paper -> evidence-preserving blueprint.
python ../codes/1_translating.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}"

# Auxiliary: extract bulky / exact-format references requested by Translating.
python ../codes/reference_extraction.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --s1_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt"

# Stage 2: Reconciling — blueprint -> non-degradation contracts.
python ../codes/2_reconciling.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt"
cp -f "${OUTPUT_DIR}/reconciling_spec.json" "${OUTPUT_DIR}/reconciling_dag.json"

# Stage 3: Architecting — contracts -> repository ownership graph.
python ../codes/3_architecting.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt" \
    --reconciling_spec_path "${OUTPUT_DIR}/reconciling_spec.json"
cp -f "${OUTPUT_DIR}/architecting_plan.json" "${OUTPUT_DIR}/architecting_structure.json"

# Auxiliary: deterministic context slicing — build a compact per-file context.
python ../codes/context_slicing.py \
    --output_dir "${OUTPUT_DIR}" \
    --reconciling_spec_path "${OUTPUT_DIR}/reconciling_spec.json" \
    --architecting_plan_path "${OUTPUT_DIR}/architecting_plan.json" \
    --translating_blueprint_path "${OUTPUT_DIR}/translating_blueprint.txt" \
    --preprocess_subdir context_slicing_inputs \
    --use_generation_order

# Stage 4: Contracting — file-level implementation contracts (uses compact contexts only).
python ../codes/4_contracting.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --reasoning_effort "${REASONING_EFFORT}" \
    --output_dir "${OUTPUT_DIR}" \
    --preprocess_dir "${OUTPUT_DIR}/context_slicing_inputs" \
    --artifact_subdir contracting_artifacts

# Stage 5: Engineering — generate the repository under file-level contracts.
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

echo "======= Generated repository: ${OUTPUT_REPO_DIR} ======="

if [[ -z "${SKIP_EVAL:-}" ]]; then
    echo "------- Evaluation (reference-free) -------"
    python ../codes/eval.py \
        --paper_name "$PAPER_NAME" \
        --paper_format Markdown \
        --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
        --data_dir "${DATA_DIR}" \
        --output_dir "${OUTPUT_DIR}" \
        --target_repo_dir "${OUTPUT_REPO_DIR}" \
        --eval_result_dir "${EVAL_RESULT_DIR}" \
        --eval_type ref_free \
        --generated_n "${GENERATED_N}" \
        --gpt_version "${EVAL_MODEL}"

    # Reference-based evaluation needs an author-released gold repository.
    if [[ -d "${GOLD_REPO_DIR}" ]]; then
        echo "------- Evaluation (reference-based) -------"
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
    else
        echo "------- Skipping reference-based eval (no gold repo at ${GOLD_REPO_DIR}) -------"
    fi
fi
