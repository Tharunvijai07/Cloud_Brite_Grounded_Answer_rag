# Calder County Policy Manual — Grounded Answer System

A lightweight, plain-Python Grounded RAG assistant for the **Calder County Social Services Policy Manual** and **Amendment No. 2026-01**.

---

## Key Features

1. **Plain Python Architecture**: Clean modular pipeline (`loader` → `chunker` → `retriever` → `verifier` → `generator`) with no framework bloat.
2. **Dynamic Corpus Loader**: Automatically discovers and ingests **all `.md` files** in the `corpus/` directory — drop in a new policy document or amendment and it is indexed automatically, no code change needed.
3. **Effective-Date Extraction**: Reads the effective date directly from each document's header (e.g., `Effective 1 March 2026`) instead of hardcoding it.
4. **In-Memory Hybrid Retrieval**: Combines **BM25 keyword search** (exact clauses/terms) and **BAAI/bge-small-en-v1.5** dense embeddings (NumPy dot-product cosine similarity), with a **tunable `--alpha` weight**.
5. **Temporal Date Awareness**:
   - Explicit claim dates via `--date 2026-01-15`.
   - Automatic date extraction from natural language (`"...on 20 January 2026?"`).
   - **Dual-Temporal Branching**: surfaces pre- and post-1 March 2026 rules side-by-side when date is unspecified.
6. **Policy Verification Engine**:
   - Detects internal **contradictions** (§4.3.2 vs §9.1.4 — now triggers even with a single clause retrieved).
   - Detects **dangling cross-references** (§7.1.3 → §5.4).
   - Rejects **out-of-scope** queries via keyword blocklist + relevance-score threshold.
   - Flags **ambiguous** queries missing required facts.
7. **Multi-Clause Grounded Answers**: The top **3 retrieved clauses** (configurable) are forwarded to the LLM, producing richer, multi-clause answers.
8. **Pluggable LLM Providers** with retry/backoff:
   - `gemini` (default: `gemini-3.6-flash`)
   - `groq` (default: `llama-3.3-70b-versatile`)
   - `openai` (default: `gpt-4o-mini`)
   - `anthropic` (default: `claude-3-5-sonnet`)
   - `ollama` / `local` (offline deterministic fallback, no API key required)

---

## Installation

```bash
pip install -r requirements.txt
```

> **Python 3.10+** required. No additional framework dependencies beyond `requirements.txt`.

---

## Configuration — API Keys

Set your API key in the `.env` file at the project root:

```env
# Recommended — free tier available
GEMINI_API_KEY=your_gemini_api_key_here

# Alternatives
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

- **Gemini key**: [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
- **Groq key**: [console.groq.com/keys](https://console.groq.com/keys) (free, ultra-fast)

To verify your key is working before running the full system:

```bash
python tests/check_gemini_key.py
```

---

## Usage

### 1. Command-Line (Single Query)

```bash
# Default provider (Gemini)
python src/main.py "What is the monthly earnings disregard?" --provider gemini

# Pre-amendment claim date (before 1 March 2026)
python src/main.py "What is the monthly earnings disregard?" --provider gemini --date 2026-01-15

# Post-amendment claim date (on or after 1 March 2026)
python src/main.py "What is the monthly earnings disregard?" --provider gemini --date 2026-04-01

# No date — shows dual-temporal (pre & post amendment) rules
python src/main.py "What is the monthly earnings disregard?" --provider gemini

# Use Groq (ultra-fast, free tier)
python src/main.py "What are the shelter allowance rules?" --provider groq

# Use OpenAI
python src/main.py "What are the shelter allowance rules?" --provider openai --model gpt-4o-mini --api-key YOUR_KEY

# Run fully offline (no API key needed)
python src/main.py "What is the resource limit?" --provider local
```

### 2. Interactive REPL Mode

Launch without a query argument to enter an interactive session:

```bash
python src/main.py --provider gemini
```

**Interactive Prompts:**
- `Question >` — Enter your plain-language policy question.
- `Claim Date (YYYY-MM-DD or Month YYYY, press Enter if unknown) >` — Enter a date or press Enter.
- `/config` or `/model` — Switch LLM provider, model, or API key at runtime without restarting.
- `exit` / `quit` — Exit the session.

### 3. Advanced CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--provider` | `gemini` | LLM provider: `gemini`, `groq`, `openai`, `anthropic`, `ollama`, `local` |
| `--model` | *(provider default)* | Model name (e.g., `gemini-3.6-flash`, `gpt-4o-mini`) |
| `--api-key` | *(from `.env`)* | API key (overrides `.env`) |
| `--date` | *(auto-extracted)* | Claim date in `YYYY-MM-DD` or `Month YYYY` format |
| `--alpha` | `0.9` | Hybrid retrieval weight — `1.0` = pure dense, `0.0` = pure BM25 |
| `--top-k` | `5` | Number of clauses retrieved per query |
| `--verbose` / `-v` | off | Enable DEBUG-level logging for all pipeline stages |

---

## Known Policy Scenarios

| Query | Date | Expected Decision |
|---|---|---|
| `"How many days to report a change?"` | `2025-10-01` | `REFUSE_CONTRADICTION` (§4.3.2 vs §9.1.4) |
| `"How many days to report a change?"` | `2026-05-01` | `ANSWER` (Amendment resolves to 14 days) |
| `"Are full-time students eligible?"` | any | `REFUSE_DANGLING` (§7.1.3 → §5.4 missing) |
| `"Am I eligible?"` | any | `REFUSE_AMBIGUOUS` (insufficient facts) |
| `"What is the weather today?"` | any | `REFUSE_OUT_OF_SCOPE` |

Other decisions:

| Decision | When |
|---|---|
| `REFUSE_UNGROUNDED` | The LLM's answer contained a figure (amount, days, percentage) that is not in the clauses it was given, twice in a row. |
| `EXTRACTIVE_FALLBACK` | No LLM was available (no API key, or the call failed). The retrieved clauses are shown verbatim and must be read by a caseworker. |

Every result also carries `reasons`, a list explaining the decision (shown with `--verbose`).

### How refusals are decided

- **Out of scope:** a question is refused when the best clause's cosine similarity is below `MIN_RELEVANCE_SCORE` (0.60), or when none of its content words appears in the corpus and the similarity is below `NO_OVERLAP_MIN_SCORE` (0.65). Both are in `src/verifier.py`, calibrated with `python scripts/calibrate_scope.py` on the dev questions in `tests/data/scope_questions.json` (97% of 102). Re-run it if you change the embedding model or the corpus. Known weakness: off-topic questions that sound like the manual ("Who is the mayor of Calder County?") still score high enough to be answered.
- **Conflicts and gaps** are listed in `corpus/known_issues.json`, not in code. A conflict fires when the question is about that rule, judged by term lists plus the conflict ranking in the top 3, or by similarity to its `example_questions` (threshold calibrated with `python scripts/calibrate_intent.py`). Add an entry there when a new defect is found.
- **Date of the change (Amendment §5.2):** the reporting-deadline fix applies to changes occurring on or after 1 March 2026, whatever the claim date. A date written in the question ("my hours were cut on 5 May 2026") is taken as the date of the change; `--date` is the claim date. With a later claim date and no change date, the answer says which period applies in each case.
- **Dates** given with `--date`, at the interactive prompt, or inside the question must be a full date or a month + year (`2026-02-01`, `1 February 2026`, `February 2026`). A bare year such as "2025" is ignored, and an unreadable `--date` is an error.
- **Amendments are applied to the clause text** (`src/versions.py`). Each amended clause has a version before and a version from the amendment's effective date (read from its `Effective:` line), e.g. `§6.4.1 (before 1 March 2026)` with $120 and `§6.4.1 (as amended by Amendment No. 2026-01 §1.1, from 1 March 2026)` with $175. With a claim date only the version in force is used; with no date both are sent so the answer can give each period. Substitutions, table replacements and inserted clauses are supported; an edit whose old text is not found in the manual stops the load with an error.

### Measuring it

| Script / test | What it measures |
|---|---|
| `python scripts/eval_retrieval.py` | Recall@3/@5 on `tests/data/retrieval_gold.json` for each `--alpha` (0.9 chosen: 80% / 83%) |
| `python scripts/calibrate_scope.py` | Out-of-scope thresholds on dev questions |
| `python scripts/calibrate_intent.py` | Threshold for matching deadline questions by meaning |
| `python -m pytest tests/test_holdout.py -s` | **Sealed** evaluation on 40 questions never used for tuning: 30/40 (75%) at first run. Do not tune on it. |

---

## Project Structure

```
corpus/
│   policy-manual.md          ← Base policy (auto-loaded)
│   Amendment No. 2026-01.md  ← Amendment (auto-loaded)
│   *.md                      ← Any future documents (auto-loaded)
│   known_issues.json         ← Known conflicts and dangling references to refuse on
scripts/
│   calibrate_scope.py        ← Suggests the out-of-scope thresholds
│   calibrate_intent.py       ← Suggests the deadline-question similarity threshold
│   eval_retrieval.py         ← Retrieval recall for each alpha
src/
│   loader.py       ← Dynamic glob-based corpus loader
│   chunker.py      ← Markdown-aware clause parser (effective-date aware)
│   retriever.py    ← Hybrid BM25 + dense retriever (tunable alpha)
│   verifier.py     ← Contradiction / dangling-ref / scope verifier
│   generator.py    ← Multi-clause LLM answer generator
│   llm_client.py   ← Pluggable LLM client with retry/backoff
│   messages.py     ← Centralised refusal & routing message strings
│   dates.py        ← All date parsing (user input and questions)
│   pipeline.py     ← Retrieval → verification → generation for one question
│   versions.py     ← Applies amendments to clauses (one version per period)
│   main.py         ← CLI entrypoint (single query + interactive REPL)
tests/
│   test_chunker.py       ← Unit tests for parser (run: pytest tests/ -v)
│   check_gemini_key.py   ← Standalone Gemini API key validator
requirements.txt
.env                        ← API keys (never commit this file)
```

---

## Running Tests

```bash
python -m pytest tests -v
```

`tests/test_verification_and_dates.py` covers date parsing, amendment dates, the out-of-scope check on every labelled question, conflict and gap refusals, and the grounding check (with a fake LLM, so no API key is needed).

All 20 tests cover effective-date extraction, amendment ID derivation, cross-reference detection, clause/section/part assignment, and the generic amendment parser.
