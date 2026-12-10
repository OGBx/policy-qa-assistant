# Kestrel Nova Policy Q&A Assistant (RAG with citations)

A small REST service that answers employee questions using **only** the 10 Kestrel Nova
policy documents in [`policies/`](policies/). Every answer cites the document and section it
came from, with a quote that appears word for word in the source. If the documents
do not cover the question, the service says so instead of guessing.

*All policy content is fictional (recruitment assessment).*

**Demo video (1:56):** [watch on Google Drive](https://drive.google.com/file/d/15NRj6H54KjdaPflPiwBOtjlS-CXDxVL7/view?usp=sharing): starting the
service, asking questions from the terminal (answer, cross-document answer, refusal, error
handling) and running the evaluation. Silent stretches are sped up, and labelled on screen.

## Quick start

Requires Python 3.10+ (tested on 3.12, macOS Intel and Windows) and a free Groq API key
([console.groq.com/keys](https://console.groq.com/keys)).

macOS / Linux (Windows steps below):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your key in LLM_API_KEY
python -m app.main          # serves on http://localhost:8000 (set PORT to change)
```

On first start the embedding model (~70 MB) is downloaded to `.cache/`. Startup then
takes a few seconds; `/health` responds once the index is ready.

```bash
curl -s localhost:8000/health
# {"status":"ok"}

curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How much paternity leave do I get?"}'
# {"question":"How much paternity leave do I get?","answered":true,
#  "answer":"You are entitled to 10 working days of paternity leave at full pay.",
#  "citations":[{"doc_id":"08_parental_leave_policy","section":"2",
#                "quote":"Fathers and partners receive **10 working days** of paternity leave at full pay."}]}
```

Run the evaluation (service must be running) and the offline unit tests:

```bash
python eval/run_eval.py     # writes results.csv
python -m pytest -q         # 16 tests, stubbed LLM, no API key needed
```

### Windows (Command Prompt)

Install Python 3.12 from [python.org](https://www.python.org/downloads/windows/) and tick
**"Add python.exe to PATH"** in the installer. If `python` opens the Microsoft Store instead, turn off
the `python.exe` / `python3.exe` entries under *Settings → Apps → Advanced app settings → App
execution aliases*, then open a new Command Prompt.

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
copy .env.example .env
notepad .env
python -m app.main
```

In a second Command Prompt (`curl` ships with Windows 10+; in cmd, quotes inside the JSON must be
escaped as `\"`):

```cmd
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"How much paternity leave do I get?\"}"
```

Evaluation and tests (with the virtual environment activated):

```cmd
python eval\run_eval.py
python -m pytest -q
```

PowerShell users: activate with `.venv\Scripts\Activate.ps1` (run
`Set-ExecutionPolicy -Scope Process Bypass` first if scripts are blocked) and send requests with
`Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType 'application/json' -Body '{"question":"How much paternity leave do I get?"}'`.

### Configuration (environment variables, see `.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | – (required) | API key for the LLM endpoint (`GROQ_API_KEY` also accepted) |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible endpoint (OpenAI, Ollama, Gemini, …) |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Chat model |
| `PORT` / `HOST` | `8000` / `0.0.0.0` | Where the service listens |
| `TOP_K` | `6` | Number of sections retrieved per question |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |

## API

Follows `API_CONTRACT.md` exactly:

- `GET /health` → `200 {"status": "ok"}`
- `POST /ask` with `{"question": "..."}` (1–1000 chars) → `200` with
  `question` (echoed exactly), `answered`, `answer`, `citations[{doc_id, section, quote}]`.
  Refusals have `answered: false` and `citations: []`.
- Missing / empty / whitespace-only / >1000-char / non-string / non-JSON question → `422 {"error": "..."}`.
- Model provider failure (auth, outage, timeout, invalid output) → `500 {"error": "..."}`, **never**
  a `200` refusal.

## Models used

| Role | Model | Why |
|---|---|---|
| Generation | `openai/gpt-oss-120b` on Groq (temperature 0, JSON mode) | Free tier, fast (~1–3 s/answer), strong instruction-following. Llama 3.3 70B was the original plan but is no longer served by Groq. |
| Embeddings | `BAAI/bge-small-en-v1.5` via `fastembed` (ONNX, runs locally on CPU) | Small (384-dim), good retrieval quality on short English text, no API key or GPU needed. |

The LLM client is the standard OpenAI SDK pointed at a configurable base URL, so switching
provider is a change to `.env`, not code.

## Design choices

```
question ─► hybrid retrieval (dense + BM25, RRF) ─► top 6 sections ─► LLM (JSON) ─► citation verifier ─► response
```

**How documents are split — one chunk per top-level section (`## N. Heading`).**
The policies are short and well structured; each section is a self-contained rule set
(4–6 lines). The contract requires citing `doc_id` + top-level section number, so making
the section the chunk means every retrieved chunk maps to exactly one valid citation, and
the model can never cite a section number that doesn't exist. Each chunk is prefixed with
the document title and section heading (e.g. *"Business Travel Policy - Accommodation"*)
before embedding, so topic words outside the body still count. Result: 48 chunks.
Smaller (sentence) chunks would lose context such as "Domestic travel" headings;
whole-document chunks would make retrieval coarse and dilute the prompt.

**Retrieval — hybrid dense + BM25, fused with Reciprocal Rank Fusion.**
Dense embeddings handle paraphrase ("training and courses" → *Learning budget*;
"lost my laptop" → *Loss or theft*). BM25 handles exact terms that small embedding models
blur (amounts, "paternity", "certificate"). RRF combines ranks without calibrating score
scales. On the 15 test questions every gold section is in the top 6, including both
documents for the two cross-policy questions (Q11 travel + expenses, Q12 L&D + annual leave).

**How many chunks — top 6.** Multi-part questions need sections from two documents, and
the second document is sometimes ranked 4th (Q11). Six sections are ~600 tokens, so the
cost is negligible, and extra irrelevant sections did not cause false answers in testing.
(At this corpus size the whole corpus, ~5k tokens, would fit in the prompt; retrieval is
kept so the design scales to a real policy library.)

**Prompt design.** The system prompt makes the model a closed-book assistant: use only the
excerpts, no general knowledge or local law, refuse if not covered (a related topic being
nearby doesn't count), answer the covered parts of multi-part questions and name the gap,
apply rules to the user's numbers and show the arithmetic, and copy quotes character for
character from one excerpt. Each excerpt is wrapped in `<excerpt doc_id=".." section="..">`
tags so the model copies the identifiers rather than inventing them. Output is forced to
JSON (`response_format=json_object`), with one retry on malformed JSON.

**Citation verification (deterministic, after the LLM).** The contract checks quotes
automatically, so the service does not trust the model's quotes:
1. Normalise both sides the same way the grader does (ignore `**`, `#`, bullet `-`, extra whitespace).
2. If the quote is in the cited section: keep it, or replace it with the exact source line
   when it only matches after normalisation.
3. If it is found in a *different* section/document: re-label the citation to where it actually lives.
4. If it is a close paraphrase of one line (≥ 0.85 similarity): substitute the real line.
5. Otherwise: drop the citation.

**How refusal works — two layers.**
1. *Model-level:* the prompt instructs the model to return `answered: false` when the
   excerpts don't contain the answer. Retrieval always returns 6 sections (no score
   threshold) because similarity scores on such a small corpus are poorly separated (e.g. the
   "pension" question's nearest section is "Leaving the company", which mentions salary), so a
   threshold would either let wrong questions through or refuse real ones. The decision is left
   to the model, which reads the actual text.
2. *Grounding guardrail:* if the model claims an answer but **no citation survives
   verification**, the service returns a refusal instead. An answer that can't be backed by
   a verbatim quote from the documents is treated as a guess.

Refusals always use the fixed text *"The policy documents do not contain information
about this."*, so a refusal can't contain a guess.

**Robustness.** The question is echoed byte-for-byte. Provider errors become HTTP 500
(never a fake refusal). The OpenAI client retries 429 rate-limit responses with back-off.
Non-ASCII spaces/hyphens some models emit (`U+202F`, `U+2011`) are converted to plain ASCII.
LLM calls run in a thread pool so `/health` stays responsive.

## Project layout

```
app/
  config.py      env-driven settings
  documents.py   Markdown loader + section chunker
  retriever.py   hybrid dense/BM25 retriever with RRF
  qa.py          prompt, LLM call, refusal guardrail
  citations.py   quote verification / repair
  main.py        FastAPI app (/health, /ask, error handlers)
eval/
  run_eval.py        runs test_questions.csv against the live service → results.csv
  expected.json      hand-written grading key (required facts + documents per question)
  manual_review.json human judgements that override the automatic grade
tests/test_service.py  offline unit + contract tests (stubbed LLM)
policies/              the 10 source documents
results.csv            evaluation output
WRITEUP.md             failures, improvements, limitations
```

## Evaluation

`eval/run_eval.py` sends all 15 questions to the running service and grades each one
automatically against `eval/expected.json` (required facts, required documents, refusal
expected or not). It also checks every quote word for word against the source file, using
the contract's normalisation. I then read every answer myself. Where my judgement differs
from the automatic grade, it is recorded in `eval/manual_review.json` and overrides it.

Results (`openai/gpt-oss-120b`, top-6 hybrid retrieval, run on 10 Dec 2026):

| id | question (short) | outcome | citations |
|---|---|---|---|
| 1 | Annual leave after probation | correct | 01#3 |
| 2 | Carry-over limit and deadline | correct | 01#5 |
| 3 | When a medical certificate is needed | correct | 02#3 |
| 4 | Which days in the office | correct | 03#1 |
| 5 | Notice for international trip | correct | 04#2 |
| 6 | Expense claim deadline | correct | 05#2 |
| 7 | Lost laptop | **partially_correct** | 06#2 |
| 8 | Training budget | correct | 07#1 |
| 9 | Paternity leave | correct | 08#2 |
| 10 | NGN 25,000 supplier gift | correct | 09#2 |
| 11 | NGN 70,000 hotel + who approves | correct | 04#4; 05#3 |
| 12 | Certification repayment + unused leave | correct | 07#4; 01#6 |
| 13 | Pension contribution | correct_refusal | – |
| 14 | Dog in the office | correct_refusal | – |
| 15 | Stock option vesting | correct_refusal | – |

All 15 answers' quotes passed the verbatim check. The one failure:

- **Q7 (partially_correct):** the IT Support/24-hour instruction is right, but the answer
  also tells the user to "report the theft to the police". The user said the laptop was
  *lost*. The policy only requires a police report for theft, so the model applied a
  conditional rule unconditionally.

An earlier run had Q11 and Q13 fail with HTTP 500 because of Groq free-tier rate limits.
These were fixed by client retries with back-off and pacing in the eval script, not by
changing answers. See [WRITEUP.md](WRITEUP.md) for failure analysis, extra probe questions
(including one wrong answer outside the test set), improvements and limitations.

### Summary

| | Count |
|---|---|
| **Correct answers** | **11** / 12 answerable |
| **Correct refusals** | **3** / 3 unanswerable |
| **Failures** | **1** (Q7 partially correct; 0 wrong refusals, 0 missed refusals) |
