# CORA

An agentic retrieval-augmented generation (RAG) pipeline for clinical question
answering, evaluated against physicians in reader studies in four specialties:
**dermatology, urology, gastroenterology and ophthalmology**.

The pipeline has five stages, each a standalone script driven by a YAML config:

```
corpus → ChromaDB index → agentic retrieval → cross-encoder rerank → answer generation → LLM judge
```

The reader studies have two arms:

- **MCQ arm** (all four specialties): the physician answers a multiple-choice
  question, sees CORA's answer and its cited sources, rates whether each source
  supports the answer, and answers again.
- **Ranking arm** (urology, gastroenterology, ophthalmology): the physician ranks
  the differential diagnoses before and after seeing CORA's answer, then picks the
  next investigation.

This README is written so a reviewer can check the reader-study numbers in seconds,
regenerate the reader-study figures, install the code, run a self-contained demo
that needs none of the licensed study data, and see which of the manuscript's
results can be reproduced from the files in this repository. Sections 1–4 follow
the Nature Research code submission checklist.

**Contents**

- [Quick check: reader-study numbers](#quick-check-reader-study-numbers)
- [1. System requirements](#1-system-requirements)
- [2. Installation guide](#2-installation-guide)
- [3. Demo](#3-demo)
- [4. Instructions for use](#4-instructions-for-use)
- [Reproducing the manuscript results](#reproducing-the-manuscript-results)
- [Repository layout](#repository-layout)
- [Data availability](#data-availability)

---

## Quick check: reader-study numbers

The fastest way to verify the reader-study results: **no GPU, no LLM API key, no
data download, a few seconds per run.** The manuscript's main reader-study numbers
come from the **four MCQ arms pooled** (dermatology, urology, gastroenterology,
ophthalmology), which is the first command below. The de-identified reader-study data for all
four specialties ships with the repo (see [Reader-study data](#reader-study-data)),
and the analysis script needs only five common Python packages, not the full
pipeline environment:

```bash
git clone https://github.com/DBO-DKFZ/CORA cora && cd cora
pip install pandas numpy scipy scikit-learn statsmodels

# Main manuscript numbers: all four MCQ arms pooled (the cohort of Fig. 3)
python scripts/reader_study_analysis.py --domain derma uro gastro ophtho --arm mcq

# Per specialty (dermatology is the default when --domain is omitted)
python scripts/reader_study_analysis.py
python scripts/reader_study_analysis.py --domain urology --arm mcq

# Ranking arm, three specialties pooled
python scripts/reader_study_analysis.py --domain uro gastro ophtho --arm ranking
```

`--domain` takes one or more specialties (`dermatology`, `urology`,
`gastroenterology`, `ophthalmology`, or `derma` / `uro` / `gastro` / `ophtho`);
two or more are pooled. `--arm` picks `mcq` or `ranking` (dermatology has only the
MCQ arm). The header of each run lists the input files and the cohort size; with
the shipped data:

| Run | Physicians | Physician–question pairs |
|---|---|---|
| Dermatology MCQ (default) | 46 | 736 |
| Four MCQ arms pooled | 84 | 1344 |
| Ranking arm, three specialties pooled | 26 | 260 |

Key values the pooled MCQ run prints (the run also gives 95 % CIs):

| Result | Value |
|---|---|
| Accuracy, unaided → LLM-assisted | 68.2 % → 80.8 % |
| Mean per-physician improvement | +12.6 points; one-sided Wilcoxon signed-rank p < 0.0001 |
| CORA alone | 84.7 % |
| RAIR (adopting correct advice) / RSR (resisting incorrect advice) | 64.3 % / 71.9 % |
| RSR when no cited source vs. ≥1 cited source was rated supportive | 93.0 % (40/43) vs. 52.2 % (24/46) |

Specialty pooling prefixes physician and question ids with the specialty, so ids
that repeat across specialties are kept apart, and readers are resampled across the
whole pool. The per-specialty breakdown is in
[notebooks/ed_specialty_accuracy.ipynb](notebooks/ed_specialty_accuracy.ipynb),
and the Fig. 3 notebooks reproduce the same pooled numbers (see
[Reader-study figures](#reader-study-figures)).

Each run prints, in order:

- the primary result: accuracy improvement, unaided vs. LLM-assisted (Wilcoxon
  signed-rank)
- beneficial and harmful change rates, citation precision and support rate
- RAIR / RSR (appropriate reliance), overall and by citation support
- for the ranking arm: MRR and rank-based reliance
- inter-rater agreement on citation support
- the preregistered hypotheses A/B/C (citation support → correctness)

Bootstrap CIs use 10,000 resamples with a fixed seed (`--bootstrap_n`, `--seed`).

Everything below the next section break covers the full pipeline environment, the
pipeline demo, and re-running the retrieval/answering stages; it is only needed to
go beyond the reader-study numbers.

---

## 1. System requirements

### Software dependencies

| Component | Version used | Notes |
|---|---|---|
| Python | 3.12.3 (`~3.12` required) | 3.13 is not supported by all pinned dependencies |
| Poetry | 2.1.4 | dependency manager; `pip` also works (see below) |
| PyTorch | 2.7.1 + CUDA 12.6 | CPU-only PyTorch is sufficient for the demo |
| transformers | 4.57.1 (pinned) | |
| sentence-transformers | 5.2.0 | cross-encoder reranking |
| chromadb | 1.4.1 | persistent vector store |
| llama-index | 0.14.13 | chunking, embedding, Chroma vector store |
| pandas | 2.3.3 | |
| openai | ≥1.100 | OpenAI-compatible clients (also used for local vLLM/TGI) |
| together | ≥1.5.35 | Together-hosted open-weight models |
| anthropic | 0.104.1 | LLM judge and annotation scripts |
| statsmodels, scikit-learn, nltk, sacrebleu, bert-score, rouge-score | see `pyproject.toml` | metrics and statistics |

The complete, exactly resolved dependency set is in [pyproject.toml](pyproject.toml)
and [poetry.lock](poetry.lock).

### Operating systems

- **Tested on:** Ubuntu 24.04.2 LTS (x86-64), Linux kernel 6.x/7.x, Python 3.12.3.
- Expected to work on any Linux distribution and on macOS (Apple Silicon included;
  the embedding and reranking stages then run on CPU or MPS instead of CUDA).
- Not tested on Windows; use WSL2 there.

### Hardware

No non-standard hardware is required.

- **Demo (§3):** CPU only. ~8 GB RAM, ~2 GB free disk beyond the environment.
- **Full reproduction (§4):** the answering, retrieval-agent, and judge models are
  called over HTTP APIs, so no local GPU is needed for them. A CUDA GPU is
  recommended for the two local model stages — embedding the corpus
  (`build_index.py`) and cross-encoder reranking (`run_reranker.py`). Any GPU with
  ≥16 GB memory is sufficient; both stages also run on CPU, more slowly. The
  reported runs used NVIDIA H100 NVL GPUs (driver 580.173.02, CUDA 12.6).
- Running an open-weight answerer locally instead of via Together/Fireworks (the
  `provider: local` option, e.g. behind vLLM) is the only setting that requires
  large GPU memory; it is optional and not needed to reproduce the reported numbers.

### API access

All LLM stages call hosted models. Set only the keys for the providers you intend
to use, in the shell or in a `.env` file at the repository root:

```bash
export OPENAI_API_KEY=...      # GPT-5 family; used by the demo
export TOGETHER_API_KEY=...    # retrieval agent (Qwen3-235B) and Together-hosted open-weight models
export ANTHROPIC_API_KEY=...   # Claude answerer (Opus 4.6), LLM judge, annotation scripts
export FIREWORKS_API_KEY=...
export NCBI_API_KEY=...        # PubMed/PMC corpus building only
```

Local OpenAI-compatible endpoints (vLLM, TGI) are addressed with `provider: local`
plus `local_base_url` in the relevant config. The main pipeline scripts (retrieval,
answering) don't require an API key for `local`; the judge and annotation scripts
under `scripts/` additionally honour `LOCAL_BASE_URL`/`LOCAL_API_KEY` env vars as
defaults when no `base_url` is passed explicitly.

---

## 2. Installation guide

```bash
git clone https://github.com/DBO-DKFZ/CORA cora
cd cora

poetry install          # creates ./.venv from poetry.lock
```

Then either prefix commands with `poetry run`, or activate the environment
(`source .venv/bin/activate`). All commands below assume the repository root as the
working directory.

Without Poetry:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r <(poetry export --without-hashes -f requirements.txt)   # or install
                                                                       # pyproject deps manually
```

### Typical install time

On a normal desktop with a 100 Mbit connection: **10–25 minutes**, dominated by the
PyTorch/CUDA and Hugging Face wheels. The resolved environment is ~10 GB on disk.
The demo additionally downloads two small models on first use (~150 MB total,
cached in `~/.cache/huggingface`).

---

## 3. Demo

The demo runs the complete pipeline — index → agentic retrieval → rerank → answer —
on a **small real slice of the study's own data, shipped in [demo/](demo/)**, so a
reviewer needs no external downloads. The demo questions are multiple-choice, so it
stops at answer generation; the LLM judge (§4) grades free-text answers and has
nothing to do on a fixed answer set.

- [demo/corpus/](demo/corpus/) — two real EADV acne guideline documents copied
  verbatim from `Data/EADV/Acne/` (the European S3 guideline on acne treatment, and a
  cross-guideline comparison of oral isotretinoin recommendations). EADV guidelines
  are publicly available and redistributable, unlike the copyrighted textbooks, so
  only `EADV/` is included here; the `books` collection is built empty.
- [demo/questions_demo.json](demo/questions_demo.json) — six real questions copied
  verbatim from the study's own question set (`medqa_derma_final.json`), all about
  acne/isotretinoin management, so their answers are at least partly grounded in the
  two guideline documents above.
- [demo/configs/](demo/configs/) — demo counterparts of the configs in `configs/`,
  pointing at a small CPU-friendly embedder (`all-MiniLM-L6-v2`), the xsmall
  cross-encoder, and `gpt-5-mini` for the agent/answerer/judge.

Because this is real guideline text rather than a passage written to guarantee a
clean retrieval, the demo also shows a real failure mode: on one question the
planning step routed to the (empty) `books` collection and came back with zero
documents. That is expected — see [Expected output](#expected-output) below.

Requires `OPENAI_API_KEY` (about 20 LLM calls in total, all with `gpt-5-mini`).

```bash
# 1. Build the demo ChromaDB index (CPU)
python build_index.py --data-dir demo/corpus --chroma-path demo/chromadb_demo \
                      --embed-model sentence-transformers/all-MiniLM-L6-v2 \
                      --device cpu --batch-size 8

# 2. Agentic retrieval (plan → decompose → retrieve → self-critique → reformulate)
python run_agentic_retrieval.py --config demo/configs/agentic_retrieval_demo.yaml

# 3. Cross-encoder reranking
python run_reranker.py --config demo/configs/reranker_demo.yaml

# 4a. Answer the questions with the retrieved context (multiple choice)
python run_answerer.py --config demo/configs/answerer_demo_rag.yaml
# 4b. Same questions, context withheld (no-retrieval baseline)
python run_answerer.py --config demo/configs/answerer_demo_base.yaml

# 5. Score the two conditions
python demo/score_demo.py demo/outputs/results_demo_rag.csv \
                          demo/outputs/results_demo_base.csv
```

Single questions can be put through the same pipeline interactively:

```bash
python query.py --config demo/configs/query_demo.yaml \
  "What is the first-line topical treatment for mild to moderate papulopustular acne?"
```

### Using the paper's actual embedding model

Step 1 above defaults to `all-MiniLM-L6-v2` — small and CPU-fast, but not the model
the paper actually uses. To build the demo index with the real embedder
(`Snowflake/snowflake-arctic-embed-l-v2.0`, the same one `build_index.py` defaults
to for the full pipeline), build into a separate `--chroma-path` so it doesn't
collide with the MiniLM index, then generate a matching retrieval config (the
`embed_model` **must** match what the index was built with):

```bash
# 1'. Build the demo index with the paper's real embedder
python build_index.py --data-dir demo/corpus --chroma-path demo/chromadb_demo_snowflake \
                      --embed-model Snowflake/snowflake-arctic-embed-l-v2.0 \
                      --device cuda --batch-size 2   # --device cpu if no GPU; keep batch-size small

# Point a copy of the retrieval config at that index/model
sed -e 's|demo/chromadb_demo|demo/chromadb_demo_snowflake|g' \
    -e 's|sentence-transformers/all-MiniLM-L6-v2|Snowflake/snowflake-arctic-embed-l-v2.0|g' \
    demo/configs/agentic_retrieval_demo.yaml > demo/configs/agentic_retrieval_demo_snowflake.yaml

# 2'. Retrieval against the real-embedder index
python run_agentic_retrieval.py --config demo/configs/agentic_retrieval_demo_snowflake.yaml
```

Steps 3–5 are unchanged (`reranker_demo.yaml`, `answerer_demo_rag.yaml`,
`answerer_demo_base.yaml` don't reference the embedder). Step 2' writes to the same
`demo/outputs/retrieved_docs_demo/` as step 2, so it overwrites the MiniLM-based
retrieval output — the same as any repeated run of the demo.

`Snowflake/snowflake-arctic-embed-l-v2.0` is a much larger model than
`all-MiniLM-L6-v2` — `build_index.py`'s own default batch size is `2` precisely
because large embedders are memory-heavy (see the comment next to
`DEFAULT_BATCH_SIZE` in [build_index.py](build_index.py)). **If this OOMs** (CPU RAM
or GPU memory), lower `--batch-size` further (`1` if needed) or add `--device cpu`;
if it still doesn't fit, fall back to the default `all-MiniLM-L6-v2` command above —
the demo's purpose is to verify the pipeline runs end to end, not to reproduce the
paper's retrieval quality on this two-document corpus.

### Expected output

Step 1 loads 0 book documents (the `books` collection is created empty — no
copyrighted textbook content ships with this repo) and 2 EADV guideline documents
(58 chunks) and writes `demo/chromadb_demo/` (~1 MB).

Step 2 writes one JSON record per question to
`demo/outputs/retrieved_docs_demo/{0..5}.json`, each containing the agent's plan,
sub-queries, per-iteration critiques (`sufficient`, `confidence`, `gaps`), and the
retrieved passages. In our run it reported ~6 documents and 1.5 iterations per
question on average. Four of the six records ended `final_sufficient=False` — the
real EADV guideline text doesn't spell out a US-style iPLEDGE pregnancy-prevention
protocol as explicitly as a synthetic passage would, so the self-critique correctly
flagged those retrievals as incomplete even though the answerer still had enough to
work with. One record (`2`) got zero documents: the planning step routed that
question to the (empty) `books` collection instead of `eadv_guidelines`. The demo
configs deliberately keep such records (`sufficient_only: false`) so every stage
still processes all six questions — this is what a real, imperfect corpus looks
like, not a bug.

Step 3 writes the same records to `demo/outputs/retrieved_docs_demo_reranked/`, with
`documents` re-sorted by cross-encoder score, plus `reranker_scores`, truncated to
`top_k: 5`.

Steps 4–5 write one CSV row per question (`question_id`, `question`,
`answer_options`, `correct_choice`, `llm_response`, `used_sources`,
`retrieval_iterations`, `final_doc_count`, `final_sufficient`, `retrieved_documents`,
…) and print:

```
=== demo/outputs/results_demo_rag.csv ===
answered: 6   correct: 6   accuracy: 100.00%
 question_id correct_choice llm_response  correct  final_doc_count                                          used_sources
           0              B            B     True                5                            [Document ID 2], [Document ID 4]
           1              B            B     True                5           [Document ID 3], [Document ID 4], [Document ID 5]
           2              B            B     True                0                                                       NaN
           ...
```

Both the RAG and no-retrieval-baseline conditions score 6/6 in our run — these are
real MedQA-style questions with a small, fixed answer set, and `gpt-5-mini` has
enough general medical knowledge to get isotretinoin management right from the
options alone. That the baseline matches RAG here is expected on multiple-choice
questions the model already knows; the manuscript's RAG-vs-base comparison is run on
the full open-ended reader-study format (§4), where the model can't rely on option
elimination and grading requires the LLM judge (`run_answer_judge.py`).

Reference outputs from our run are committed under
[demo/outputs_reference/](demo/outputs_reference/) for comparison — `demo/outputs/`
itself is gitignored and starts empty; running the commands above creates it fresh, so
your run's LLM calls are real and not silently skipped as already-done. Exact
agreement is not expected: the retrieval agent and the answerer are
non-deterministic LLM calls (only the sampling code is seeded), so the retrieved
documents and the wording of sub-queries can differ between runs. What should
reproduce is the shape of the output — six records at every stage, cited
`used_sources` for the RAG condition — and roughly this pattern of results: strong
multiple-choice accuracy in both conditions, and at least one record that is not
perfectly retrieved. The demo verifies that the pipeline runs end to end on real
data, not the manuscript's effect size.

### Expected run time

On a normal desktop (CPU-only, models already downloaded), measured end to end:

| Step | Time |
|---|---|
| 1 — build demo index | ~15 s |
| 2 — agentic retrieval (6 questions) | ~3 min |
| 3 — rerank | ~15 s |
| 4a/4b — answer, MCQ + baseline | ~10 s each |
| 5 — scoring | instant |
| **Total** | **~3.5 minutes** |

Add ~2–5 minutes on the first run for the Hugging Face model downloads.

---

## 4. Instructions for use

### Running the pipeline on your own data

Two inputs are needed: a corpus to retrieve from, and a question set.

**1. Corpus.** Markdown files laid out as the demo corpus is:

```
<corpus-root>/EADV/<condition>/<document_title>/vlm/*.md   → collection "eadv_guidelines"
<corpus-root>/books/<book_title>/vlm/*.md                  → collection "books"
```

Files are chunked on markdown headers (`MarkdownNodeParser`), so keep `##`/`###`
structure. Index them with:

```bash
python build_index.py --data-dir <corpus-root> --chroma-path <db-dir> \
                      --embed-model <hf-model> [--device cuda|cpu] [--batch-size N]
```

`--embed-model` **must** match the `embed_model` in the retrieval config that later
queries this index; querying with a different embedder silently returns meaningless
neighbours. Defaults reproduce the paper's index
(`Snowflake/snowflake-arctic-embed-l-v2.0` into `./chromadbs/dermatology`).
`python build_index.py --help` lists all flags. PMC case reports are added to a
third collection (`case_reports`) by [ingest_case_reports.py](ingest_case_reports.py),
which also enforces the leakage exclusion described in its docstring.

**2. Question set.** JSON in the schema used throughout:

```json
{"questions": {"0": {"id": "...",
                     "question": "clinical stem …",
                     "answer_options": {"A": "…", "B": "…", "C": "…", "D": "…"},
                     "correct_choice": ["A"],
                     "correct_answer": "text of the correct option"}}}
```

See [demo/questions_demo.json](demo/questions_demo.json) for a complete example.
The manuscript's question sets, including the PMC-case-report-derived vignettes,
are distributed via figshare — see [Data availability](#data-availability).

**3. Run the stages.** Copy the configs in [demo/configs/](demo/configs/) or
[configs/](configs/) and edit the paths. The knobs that matter most:

| Config key | Stage | Meaning |
|---|---|---|
| `input_json`, `output_dir` | retrieval | question set in, one JSON record per question out |
| `chroma_path`, `collection_name`, `books_collection_name`, `embed_model`, `topk` | retrieval | index and per-query document budget |
| `agent_model`, `provider`, `max_iterations`, `confidence_threshold`, `enable_query_decomposition`, `enable_self_critique` | retrieval | the agent loop; `max_iterations: 1` with both flags off approximates naive RAG |
| `reranker_model`, `top_k`, `sufficient_only` | rerank | cross-encoder and how many passages survive |
| `rag_mode`, `open_ended`, `retrieved_docs_dir`, `model`, `provider`, `sufficient_only` | answerer | `rag_mode: false` is the no-retrieval baseline; `open_ended: true` withholds the options |
| `question_ids_file` | answerer | optional list of question ids to answer (one per line), e.g. the post-cutoff subsets |
| `input_csv`, `model`, `provider`, `include_question` | judge | grades free-text answers as Correct / Partially correct / Incorrect |

Supported `provider` values: `openai`, `together`, `fireworks` and `local` for
retrieval and answering; `anthropic` additionally for answering and the answer
judge. With `local`, point `local_base_url` at any OpenAI-compatible server. Every stage
checkpoints and resumes — re-running skips questions that already have output — so
interrupted runs are safe to restart.

---

## Reproducing the manuscript results

What can be reproduced from this repository alone, and what needs data that cannot
be shipped:

| Result | From this repo? | How |
|---|---|---|
| Reader-study statistics, all specialties and arms | **Yes**: no key, no GPU | [Quick check](#quick-check-reader-study-numbers) |
| Fig. 3 and most reader-study Extended Data figures | **Yes**: no key, no GPU | [Reader-study figures](#reader-study-figures) |
| Benchmark accuracy, base vs. RAG (all specialties, the manuscript's five models) | **Yes**: from the committed result CSVs | [Benchmark results](#benchmark-results) |
| Biomni / DeepEvidence head-to-head | **Yes**: from the committed result CSVs | [Agent head-to-head](#agent-head-to-head) |
| Retrieval itself (agentic search, reranking) | No: the retrieval corpora cannot be redistributed | [Re-running the pipeline](#re-running-the-pipeline) |

### Reader-study data

The two files every reader-study result is computed from ship with the repo for
each specialty and arm. Answers have one row per physician × case; citation ratings
have one row per physician × source CORA cited.

| Specialty / arm | Answers | Citation ratings |
|---|---|---|
| Dermatology (MCQ) | `results/dermatology/reader_study/responses.csv` | `results/dermatology/reader_study/source_ratings.csv` |
| Urology, gastroenterology, ophthalmology: MCQ | `results/<specialty>/reader_study/mcq/<specialty>_mcq_responses.csv` | `results/<specialty>/reader_study/mcq/<specialty>_mcq_source_ratings.csv` |
| Urology, gastroenterology, ophthalmology: ranking | `results/<specialty>/reader_study/ranking/<specialty>_ranking_responses.csv` | `results/<specialty>/reader_study/ranking/<specialty>_ranking_source_ratings.csv` |

Physicians are identified only by a pseudonymous id (`pid`) with their role and
years of experience. The files were built from the per-group survey exports by
[scripts/reader_study/combine_results.py](scripts/reader_study/combine_results.py);
the raw exports are not shipped.

### Reader-study figures

The figure notebooks need `matplotlib` and Jupyter on top of the Quick-check
packages. Run [notebooks/fig3_0_data.ipynb](notebooks/fig3_0_data.ipynb) first: it
pools the four MCQ answer files into
`results/reader_study_pooled/pooled_mcq_all4_responses.csv`, which the other
notebooks read.

```bash
pip install matplotlib jupyter
cd notebooks
jupyter nbconvert --to notebook --execute --inplace fig3_0_data.ipynb
jupyter nbconvert --to notebook --execute --inplace fig3_a_accuracy.ipynb   # … and so on
```

Plots are written to `plots/` (created on first run), stats tables to
`results/reader_study_pooled/`. These notebooks run from a fresh clone:

| Figure | Notebook |
|---|---|
| Fig. 3a–e: accuracy, answer changes, citation support vs. correctness, reliance map, RAIR/RSR by citation support | [fig3_a_accuracy](notebooks/fig3_a_accuracy.ipynb), [fig3_b_change_contingency](notebooks/fig3_b_change_contingency.ipynb), [fig3_c_support_correctness](notebooks/fig3_c_support_correctness.ipynb), [fig3_d_reliance_quadrant](notebooks/fig3_d_reliance_quadrant.ipynb), [fig3_e_reliance_support_slope](notebooks/fig3_e_reliance_support_slope.ipynb) |
| Accuracy by subgroup (unaided vs. assisted vs. LLM alone) | [fig3_dumbbell_subgroups](notebooks/fig3_dumbbell_subgroups.ipynb) |
| Accuracy by specialty / by experience | [ed_specialty_accuracy](notebooks/ed_specialty_accuracy.ipynb), [ed_experience_accuracy](notebooks/ed_experience_accuracy.ipynb) |
| RAIR / RSR by citation support, per specialty / question type / experience group | [ed_specialty_support_reliance](notebooks/ed_specialty_support_reliance.ipynb), [ed_question_type_support_slope](notebooks/ed_question_type_support_slope.ipynb), [ed_experience_support_slope](notebooks/ed_experience_support_slope.ipynb) |
| Reliance after removing low-agreement questions or contested citations | [ed_agreement_support_slope](notebooks/ed_agreement_support_slope.ipynb) |
| Citation-list length, perceived support and RSR | [ed_citation_count_support](notebooks/ed_citation_count_support.ipynb) |
| LLM gain by disease category | [ed_disease_category_gain](notebooks/ed_disease_category_gain.ipynb) |
| Physician agreement on citation support | [ed_fig4_citation_agreement](notebooks/ed_fig4_citation_agreement.ipynb) |
| Preregistered hypotheses A/B/C (dermatology) | [support_correctness_relationship](notebooks/support_correctness_relationship.ipynb) |

These need files that are not in the repo and do not run from a fresh clone:
[ed_citation_count_distribution](notebooks/ed_citation_count_distribution.ipynb) and
[ed_citation_count_distribution_all](notebooks/ed_citation_count_distribution_all.ipynb)
(retrieved documents), [ed_iteration_sufficiency](notebooks/ed_iteration_sufficiency.ipynb)
(retrieval records), [ed_fig4e_llm_agreement](notebooks/ed_fig4e_llm_agreement.ipynb)
(LLM citation-judge ratings from
[scripts/reader_study/llm_citation_judge.py](scripts/reader_study/llm_citation_judge.py)),
and [question_type_distribution](notebooks/question_type_distribution.ipynb) and
[dermatology_radial_tree](notebooks/dermatology_radial_tree.ipynb) (question
metadata and retrieved documents; its sunburst cell writes Fig. 1c,
`plots/final/fig1c_reader_study_items_sunburst.png`).

Ranking-arm and Fig. 1d plots are scripts, run from the repository root:
[plot_ranking_reliance.py](scripts/reader_study/plot_ranking_reliance.py),
[plot_fig1d_question_types.py](scripts/reader_study/plot_fig1d_question_types.py).

### Benchmark results

The manuscript compares **five models** on the dermatology benchmarks: GPT-5,
Llama 4, Mistral Large 2, Qwen 2.5 and Gemma 3; Llama 4 is also run on the other
three specialties. Per-question answers are committed for every model and condition
below, so benchmark accuracy reproduces **with no API key and no cost** by reading
the CSVs.
Each row holds the question, options, correct choice, the model's answer and cited
sources, and retrieval metadata. The retrieved passages are not included, because they
contain text from copyrighted textbooks; the number of retrieved passages
(`final_doc_count`) is kept.

| Specialty | Models | Files |
|---|---|---|
| Dermatology | GPT-5, Llama 4, Mistral Large 2, Qwen 2.5, Gemma 3 | `results/dermatology/<model>/results_<model>_{medqa,pubmed}_{base,rag}.csv` (MedQA and PubMed case-report vignettes, without / with retrieval; `_cleaned` = answer letter extracted by [clean_llm_outputs.py](clean_llm_outputs.py)) |
| Dermatology, post-cutoff check | GPT-5.4, Claude Opus 4.6 | `results/dermatology/{gpt54,opus46}/results_*_pubmed_{base,rag}.csv`: case-report questions first published after each model's knowledge cutoff (dates per question in `results/dermatology/gpt54/dermcaseqa_dates.csv`) |
| Urology, gastroenterology, ophthalmology | Llama 4 | `results/<specialty>/results_llama4_<specialty>_*.csv`: `base` / `rag` (MedQA, without / with retrieval), `ranked_choice` (MedQA ranking-arm items, with retrieval), `pubmed_base` / `pubmed_ranked_choice` (case-report items, without / with retrieval) |

Analyses: [notebooks/llm_accuracy.ipynb](notebooks/llm_accuracy.ipynb) (dermatology,
per model) and [notebooks/ed_llm_accuracy_specialties.ipynb](notebooks/ed_llm_accuracy_specialties.ipynb)
(Llama 4 baseline vs. CORA by specialty). Free-text answers are graded with
[run_answer_judge.py](run_answer_judge.py) (Correct / Partially correct /
Incorrect).

### Agent head-to-head

Biomni and DeepEvidence answered all 998 DermCaseQA case-report questions with the
same Llama 4 Scout backbone and Claude Sonnet 4.6 judge as CORA. The comparison is
reported on the 437 questions where CORA's retrieval was judged sufficient, the 561
where it was not, and all 998. The judged answers ship with the repo
(per-question agent logs do not):

| Files | Contents |
|---|---|
| `results/dermatology/{biomni_full,deepevidence_full}/results_*_llama4_pubmed.csv` | Biomni / DeepEvidence, sufficient set |
| `results/dermatology/{biomni_full,deepevidence_full}_nonsufficient/results_*_llama4_pubmed.csv` | Biomni / DeepEvidence, non-sufficient set |
| `results/dermatology/llama4/results_llama4_pubmed_{base,rag}.csv` | Llama 4 alone and CORA, sufficient set |
| `results/dermatology/llama4/results_llama4_pubmed_{base,rag}_nonsufficient.csv` | Llama 4 alone and CORA, non-sufficient set |

Reproduce the numbers from the repository root (strict = "Correct" only, as in the
paper; a lenient column also counts "Partially correct"):

```bash
python scripts/biomni/compare_all.py         # Biomni vs CORA vs Llama 4 alone
python scripts/deepevidence/compare_all.py   # adds DeepEvidence
```

Accuracy with 95 % CIs per set and system, and paired differences with exact McNemar
tests, are printed. The figure is drawn by
[notebooks/ed_llm_accuracy_specialties.ipynb](notebooks/ed_llm_accuracy_specialties.ipynb).

Re-running the agents needs a separate checkout of each:
[run_biomni_pilot.py](scripts/biomni/run_biomni_pilot.py) expects Biomni and its
virtual environment in `$BIOMNI_DIR` (default `~/biomni_pilot`), and
[run_deepevidence_pilot.py](scripts/deepevidence/run_deepevidence_pilot.py) expects
the BioDSA repository (commit `1c7f7d1a`) and its environment in
`$DEEPEVIDENCE_DIR` (default `~/deepevidence_pilot`). Both call a local Llama 4
Scout server; the leakage guards are described in each runner's docstring.

### Re-running the pipeline

The retrieval corpora (`Data/`) cannot be redistributed (see
[below](#data-availability)), so the retrieval stage cannot be re-run verbatim.
Re-running answering or judging on your own retrieval output needs API keys for the
chosen providers (see [API access](#api-access)), or `provider: local` with a GPU.
Download the question sets (see [Data availability](#data-availability)) and point
the configs' `input_json` at them: the dermatology configs expect `data/derma/`,
while the urology, gastroenterology and ophthalmology configs still contain
absolute paths from our machine that need editing.

```bash
# Index (needs Data/; defaults match the paper)
python build_index.py
python ingest_case_reports.py --input <path-to-pmc-case-reports.jsonl> --embed

# Retrieval: agentic, per specialty and question set
python run_agentic_retrieval.py        --config configs/retrieval/agentic_retrieval_dermatology.yaml
python run_agentic_retrieval_pubmed.py --config configs/retrieval/agentic_retrieval_dermatology_pubmed.yaml
#   … configs/retrieval/agentic_retrieval_{urology,gastroenterology,ophthalmology}*.yaml

# Rerank
python run_reranker.py --config configs/reranker/reranker_mixedbread.yaml
#   … configs/reranker/reranker_mixedbread_<specialty>*.yaml

# Answer: one config per model × condition, e.g.
python run_answerer.py --config configs/answerer/gpt5/answerer_gpt5_pubmed_rag.yaml
python run_answerer.py --config configs/answerer/gpt5/answerer_gpt5_pubmed_base.yaml
#   … configs/answerer/{gemma3,gpt5,llama4,mistrallarge2,qwen2.5}/ and the
#     post-cutoff configs configs/answerer/answerer_opus46_*.yaml, configs/answerer/gpt5/answerer_gpt54_*.yaml

# Score
python run_answer_judge.py       --config configs/judge/answer_judge.yaml
python run_faithfulness_judge.py --config configs/judge/faithfulness_judge.yaml
```

Building the reader-study items and surveys is documented separately:
[item_generation/README.md](item_generation/README.md) covers question generation
from PubMed case reports and MedQA, and
[scripts/reader_study/00_pipeline.py](scripts/reader_study/00_pipeline.py) runs one
study arm (`configs/reader_study/arms/*.yaml`) through sampling, spell-checking,
source highlighting, rendering and survey creation, one step at a time.

Other analyses, all of which need the full pipeline output:

| Analysis | Entry point |
|---|---|
| Question metadata (disease category, type, structure, quality) | [scripts/categorize_questions.py](scripts/categorize_questions.py), [scripts/label_question_structure.py](scripts/label_question_structure.py), [scripts/flag_question_quality.py](scripts/flag_question_quality.py), [scripts/assign_subcategories.py](scripts/assign_subcategories.py), [scripts/dedup_diseases.py](scripts/dedup_diseases.py) |
| Retrieval quality: document relevance and context sufficiency | [scripts/run_relevance_scoring.py](scripts/run_relevance_scoring.py) → [scripts/analyze_doc_relevance.py](scripts/analyze_doc_relevance.py), [scripts/analyze_context_sufficiency.py](scripts/analyze_context_sufficiency.py) |
| Citation faithfulness | [run_faithfulness_judge.py](run_faithfulness_judge.py) → [analyze_faithfulness.py](analyze_faithfulness.py); counterfactual evidence swaps: [analyze_counterfactual.py](analyze_counterfactual.py) |
| LLM citation judge vs. physicians | [scripts/reader_study/llm_citation_judge.py](scripts/reader_study/llm_citation_judge.py) → [llm_citation_judge_analysis.py](scripts/reader_study/llm_citation_judge_analysis.py) |
| Ranking-arm work-up (which test readers ordered) | [scripts/reader_study/ranking_workup_coding/](scripts/reader_study/ranking_workup_coding/), [plot_ranking_workup.py](scripts/reader_study/plot_ranking_workup.py) |
| Case-mix / difficulty sensitivity | [scripts/reader_study/casemix_sensitivity.py](scripts/reader_study/casemix_sensitivity.py) |
| Error taxonomy of wrong answers | [scripts/classify_error_types.py](scripts/classify_error_types.py) |
| Skin-tone and sex subgroup analyses | [scripts/classify_skin_tone.py](scripts/classify_skin_tone.py), [scripts/analyze_skin_gender_llm.py](scripts/analyze_skin_gender_llm.py) |

---

## Repository layout

| Path | Contents |
|---|---|
| [build_index.py](build_index.py), [ingest_case_reports.py](ingest_case_reports.py) | corpus indexing |
| `run_agentic_retrieval*.py`, [run_naive_retrieval.py](run_naive_retrieval.py) | retrieval stage |
| [run_reranker.py](run_reranker.py) | cross-encoder reranking |
| [run_answerer.py](run_answerer.py) | answer generation (base / RAG, MCQ / open-ended) |
| [run_answer_judge.py](run_answer_judge.py), [run_faithfulness_judge.py](run_faithfulness_judge.py) | LLM judges |
| [query.py](query.py) | interactive single-question tool over the same pipeline |
| [configs/](configs/) | YAML configs: `retrieval/`, `reranker/`, `answerer/<model>/`, `judge/`, `domains/` (per-specialty settings), `item_generation/`, `reader_study/` |
| [demo/](demo/) | small real corpus/question slice, demo configs, reference outputs |
| [item_generation/](item_generation/) | reader-study question generation from PubMed case reports and MedQA |
| [scripts/reader_study/](scripts/reader_study/) | reader-study pipeline (sampling → surveys), result combining, reader-study plots and analyses |
| [scripts/biomni/](scripts/biomni/), [scripts/deepevidence/](scripts/deepevidence/) | agent head-to-head runners and comparisons |
| [scripts/](scripts/) | reader-study statistics, question annotation, retrieval/faithfulness analyses, error typing |
| [notebooks/](notebooks/) | figure generation (`fig3_*`, `ed_*` for Fig. 3 and Extended Data) |
| [results/](results/) | per-question model outputs and reader-study data, by specialty |

## Data availability

- **In this repository:** de-identified reader-study data for all four specialties
  and per-question model outputs (see
  [Reproducing the manuscript results](#reproducing-the-manuscript-results)).
- **Question sets:** figshare, https://figshare.com/s/fa2ff8eb45984acfecf6
- **Retrieval corpora (`Data/`) are not distributed here.** The EADV guidelines are
  publicly available from the EADV; the textbooks are copyrighted and cannot be
  redistributed. See the data availability statement in the paper.
  For the same reason, the passages retrieved for each question were removed from the
  result files in `results/`. Scripts that read them (the `retrieved_documents` column),
  such as the faithfulness judge and the reader-study question sampling, need the
  retrieval stage to be re-run on your own copy of the corpora.
- **Demo data** in [demo/](demo/) is a small real slice of the data above: two public
  EADV guideline documents (`demo/corpus/`, copied from `Data/EADV/Acne/`) and six
  real questions (`demo/questions_demo.json`, copied from `medqa_derma_final.json`).
  It is not the copyrighted textbook content and not the full question set.
