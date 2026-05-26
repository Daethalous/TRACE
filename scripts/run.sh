#!/usr/bin/env bash
# export OPENAI_API_KEY=""

GPT_VERSION="o3-mini"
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
    OUTPUT_DIR="../outputs/${PAPER_NAME}${RUN_TAG}"
    OUTPUT_REPO_DIR="../outputs/${PAPER_NAME}_repo${RUN_TAG}"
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

python ../codes/1_planning.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}"

python ../codes/1.1_extract_config.py \
    --paper_name "$PAPER_NAME" \
    --output_dir "${OUTPUT_DIR}"

cp -rp "${OUTPUT_DIR}/planning_config.yaml" "${OUTPUT_REPO_DIR}/config.yaml"

python ../codes/2_analyzing.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}"

python ../codes/3_coding.py \
    --paper_name "$PAPER_NAME" \
    --gpt_version "${GPT_VERSION}" \
    --paper_format Markdown \
    --pdf_markdown_path "${PDF_MARKDOWN_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --output_repo_dir "${OUTPUT_REPO_DIR}"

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
    --gpt_version "${EVAL_MODEL}" \
    --papercoder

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
    --gpt_version "${EVAL_MODEL}" \
    --papercoder
fi
