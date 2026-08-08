# Message Notification Router

An AI-powered **Message Notification Router** for WhatsApp, built for the **HackerRank Orchestrate** 24-hour hackathon.

## Overview

Build an AI-powered system for WhatsApp that decides which messages deserve immediate attention, which should wait, and which should be muted.

The system must reason over multimodal messages, including text messages, image posters/screenshots, and voice notes.

WhatsApp is noisy. A user can receive family chats, society notices, school updates, co-worker messages, business account promotions, image posters, voice notes, and scams in the same message stream. Treating every message the same creates two bad outcomes: important messages get missed, and unwanted or risky messages interrupt the user.

Read [`problem_statement.md`](./problem_statement.md) for the full task spec, input/output schema, allowed values, and submission format.

---

## Repository Layout

```text
.
├── AGENTS.md                         # Rules for AI coding tools + transcript logging
├── problem_statement.md              # Full challenge statement
├── README.md                         # You are here
└── dataset/
    ├── messages.csv                  # Messages to route
    ├── output.csv                    # Blank submission template
    ├── sample_messages.csv           # Solved examples
    ├── users.csv                     # User notification behavior
    ├── groups.csv                    # Group metadata
    ├── group_members.csv             # User-group relationships
    ├── business_accounts.csv         # Business sender metadata
    ├── user_business_history.csv     # User-business history
    ├── message_history.csv           # Historical messages
    ├── message_events.csv            # User reactions to historical messages
    ├── images.csv                    # Image IDs and media file paths
    ├── voice_notes.csv               # Voice note IDs and media file paths
    ├── daily_notification_summary.csv
    └── media/
        ├── images/
        └── audio/
```

---

## What You Need to Build

For every row in `dataset/messages.csv`, produce one row in `output.csv` with:

| Column | Meaning |
|---|---|
| `message_id` | Incoming message ID |
| `action` | One of `notify`, `digest`, or `mute` |
| `message_type` | Best-fit message category |
| `reason` | Short human-readable explanation |
| `confidence` | Number from `0` to `1` |
| `evidence_message_ids` | Historical message IDs used as evidence; write `none` if there is no useful evidence |

Your system should make personalized decisions using the provided message, user, group, business, media, and historical interaction data.
For image and voice-note messages, `images.csv` and `voice_notes.csv` only provide file paths; your system should inspect the media files themselves.

---

## Suggested Workflow

1. Inspect `dataset/sample_messages.csv` to understand the expected output format.
2. Load `dataset/messages.csv` and all relevant context files.
3. Build your routing system using any approach: LLMs, retrieval, rules, classifiers, agents, or hybrids.
4. Write predictions to `output.csv`.
5. Evaluate your approach on the solved sample rows before submitting.

You may use any language or runtime. Python, JavaScript, and TypeScript are all reasonable choices.

---

## Requirements

Your solution must:

- be runnable from the terminal
- read the provided files from `dataset/`
- produce a valid `output.csv`
- include one prediction for every `message_id` in `dataset/messages.csv`
- not use organizer-only files or hardcoded labels

If you use API keys or secrets, read them from environment variables. Never hardcode secrets in the repo.

---

## Evaluation

Your `output.csv` will be compared against hidden ground-truth labels.

The scoring will consider:

- correctness of `action`
- correctness of `message_type`
- usefulness and consistency of `reason`
- whether `evidence_message_ids` point to relevant historical messages
- reasonable confidence calibration

Strong systems will combine retrieval, structured metadata, behavioral history, safety checks, OCR/ASR handling, and contextual reasoning.

---

## Chat Transcript Logging

This repo includes an [`AGENTS.md`](./AGENTS.md) file for AI coding tools. It asks compatible tools to append conversation summaries to:

| Platform | Path |
|---|---|
| macOS / Linux | `$HOME/hackerrank_orchestrate_august26/log.txt` |
| Windows | `%USERPROFILE%\hackerrank_orchestrate_august26\log.txt` |

Upload this log as your chat transcript at submission time. Do not paste secrets into the chat.

---

## Running the Solution

Requires Python 3.10+.

```text
pip install -r requirements.txt
python code/main.py            # regenerates dataset/output.csv (110 predictions)
python code/evaluation/main.py # scores the solution on dataset/sample_messages.csv gold
```

`dataset/media_analysis_cache.json` contains ASR transcripts for voice notes and
OCR text for image posters, derived from the provided media files by
`code/build_media_cache.py` (re-run it to refresh; it preserves existing cache
entries when no OCR/ASR library is installed).

### Evidence Retrieval & Embedder Fallback Chain

Historical evidence (`evidence_message_ids`) is produced by the RAG pipeline in
`code/rag.py`:

1. **Template-family clustering.** Each user's history is grouped into
   "template families" of near-duplicate messages using a hybrid similarity
   score (`_blend` = semantic cosine blended with token overlap).
2. **Best-family selection.** The incoming message is scored against every
   family by its best-matching member, the best family above the match
   threshold is kept, and its earliest (smallest-id) instance is returned as
   the evidence citation — i.e. the first time that template family appeared.
   Media messages are matched on ASR/OCR content, so voice notes and image
   posters participate in retrieval too.
3. **`none` when nothing matches** — genuinely novel messages get no evidence.

The embedder (`sentence-transformers/all-MiniLM-L6-v2`, overridable via the
`RAG_EMBED_MODEL` env var) resolves in this order:

1. **Local HuggingFace cache** (`local_files_only=True`) — fast, fully offline.
2. **On-demand network download** — if the weights are not cached, they are
   fetched from HuggingFace Hub once (no API key required).
3. **Token-overlap (jaccard) fallback** — if the weights are neither cached nor
   downloadable (fully offline judge machine), the pipeline emits a loud
   one-time `[rag] DEGRADED MODE` warning to stderr and runs the same selector
   on jaccard blends instead of silently returning `none` for every message.

Because the matching path uses `_blend`, even a mid-run embedder failure
degrades gracefully to token overlap rather than collapsing to no evidence.
To pre-cache weights for offline grading, run once with network access:
`python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"`.

### Secrets

Secrets are read from environment variables only. Copy `code/.env.example` to
`code/.env` and fill in values; `.env` is gitignored and must **not** be
included in the submission zip. The router works fully offline with no key.
Optional env vars:

- `OPENAI_API_KEY` **or** `ANTHROPIC_API_KEY` — enables the model-backed
  verifier (`code/llm_client.py`). When set, the rule pipeline first produces
  a candidate decision with evidence, then the LLM verifier receives the
  message, sender/business/group metadata, retrieved evidence snippets, and the
  candidate decision, and emits the final `action`/`message_type`/`reason`/
  `confidence`. The key is read from the environment only, sent only to the
  provider endpoint, and never logged. Without a key (or on any provider
  failure) the deterministic rule decision is used unchanged.
- `LLM_MODEL` — overrides the verifier model (defaults: `gpt-4o-mini` for
  OpenAI, `claude-3-5-haiku-20241022` for Anthropic).
- `GROQ_API_KEY` — reserved for remote embeddings. (Tested: trial Groq keys do
  not expose an embeddings model, so the local-download fallback below is the
  supported path.)
- `HF_TOKEN` — optional HuggingFace token for authenticated on-demand
  downloads of the embedder weights (only needed when the model is not already
  cached and the hub request is rate-limited).
- `RAG_EMBED_MODEL` — overrides the embedding model name.

---

## Submission

Submit the following files as instructed by HackerRank:

1. **Code zip**: full runnable solution, prompts/configs, README, and any evaluation files.
2. **Predictions CSV**: final `output.csv` for all rows in `dataset/messages.csv`.
3. **Chat transcript**: the `log.txt` described above.

Before submitting, confirm:

- `output.csv` has one row per row in `dataset/messages.csv`.
- `output.csv` has the exact required columns in the exact required order.
- Your runnable code and setup instructions are included in `code.zip`.
