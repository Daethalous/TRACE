# TRACE: Traceable Contract-Driven Architecture for Paper-to-Code Repository Synthesis

TRACE turns a machine-learning paper into a runnable code repository by treating
the intermediate artifacts between stages as **structured, enforceable contracts**
rather than free-form summaries. This prevents the common failure modes of staged
paper-to-code pipelines: algorithmic degradation, dropped components, misplaced
file responsibilities, and inconsistent cross-file interfaces.

TRACE is a five-stage pipeline — **T**ranslating, **R**econciling, **A**rchitecting,
**C**ontracting, **E**ngineering — plus two auxiliary steps (reference extraction
and deterministic context slicing).

---

## Pipeline

| Stage | File | Role |
|-------|------|------|
| 1. Translating | `codes/1_translating.py` | Paper → evidence-preserving blueprint (tagged facts, assumptions, external protocols) |
| — Reference extraction | `codes/reference_extraction.py` | Preserve bulky / exact-format source material in a reference registry |
| 2. Reconciling | `codes/2_reconciling.py` | Blueprint → non-degradation contracts (required behavior, boundaries, forbidden substitutions) |
| 3. Architecting | `codes/3_architecting.py` | Contracts → repository ownership graph (files, APIs, producer–consumer edges) |
| — Context slicing | `codes/context_slicing.py` | Build a compact, file-specific context for each routed file (no LLM) |
| 4. Contracting | `codes/4_contracting.py` | Per-file implementation contracts `S_i = (I, A, R, H, D)` |
| 5. Engineering | `codes/5_engineering.py` | Generate the repository in dependency order under file-level contracts |
| Evaluation | `codes/eval.py` | Model-based reference-free / reference-based scoring |

---

## Quick start

The default run reproduces the bundled example paper (`examples/Transformer.md`).

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."        # or: cp .env.example .env && edit

cd scripts
bash run.sh
```

The generated repository is written to `outputs/Transformer_repo/`, and
evaluation results to `outputs/Transformer/eval/`.

- 💵 A single example run on `o3-mini` costs roughly **$0.50–$0.70**.
- Generation only (skip evaluation): `SKIP_EVAL=1 bash run.sh`.

### Run your own paper

Provide either a parsed Markdown file `<name>.md` or a PDF `<name>.pdf`
(parsed on the fly with [MinerU](https://github.com/opendatalab/MinerU)):

```bash
PAPER_NAME=MyPaper PAPER_DIR=../path/to/papers bash run.sh
```

Useful overrides: `GPT_VERSION` (generation backbone, default `o3-mini`),
`EVAL_MODEL`, `GENERATED_N`, `OUTPUT_DIR_OVERRIDE`, `GOLD_REPO_DIR_OVERRIDE`.

---

## Evaluation

`codes/eval.py` critiques the generated repository and assigns a 1–5 correctness
score averaged over `--generated_n` samples. Two protocols are supported:

- **Reference-free** (`--eval_type ref_free`): judges the repository against the
  paper alone. Run automatically by `run.sh`.
- **Reference-based** (`--eval_type ref_based`): additionally compares against an
  author-released gold repository. `run.sh` runs this only if a gold repo exists
  at `gold_repos/<PAPER_NAME>/`.

```bash
cd codes
python eval.py \
    --paper_name Transformer \
    --paper_format Markdown \
    --pdf_markdown_path ../examples/Transformer.md \
    --data_dir ../data \
    --output_dir ../outputs/Transformer \
    --target_repo_dir ../outputs/Transformer_repo \
    --eval_result_dir ../outputs/Transformer/eval \
    --eval_type ref_free \
    --generated_n 8 \
    --gpt_version o3-mini
```

Evaluation prompt templates live in `data/prompts/` (`ref_free.txt`,
`ref_based.txt`).

---

## Repository layout

```
codes/        TRACE pipeline stages + eval + shared utils
scripts/      run.sh  (the end-to-end pipeline)
data/prompts/ evaluation prompt templates
examples/     bundled demo paper inputs (Transformer, iTransformer, ...)
requirements.txt
```

**Not included in this repository.** The full Paper2CodeBench corpus, generated
`outputs/`, and author-released `gold_repos/` are not redistributed here (size and
licensing). The bundled example is sufficient to run the pipeline end to end; see
the paper for the full benchmark setup and results.

---

## Requirements

- Python 3.10+
- An OpenAI API key (`OPENAI_API_KEY`)
- See `requirements.txt`. [MinerU](https://github.com/opendatalab/MinerU) is only
  needed if you start from a PDF rather than parsed Markdown.

---

## License

See [LICENSE](./LICENSE).
