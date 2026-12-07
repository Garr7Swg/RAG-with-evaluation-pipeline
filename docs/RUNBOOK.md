# Runbook

## Commands

```bash
make install-dev        # dependencies (runtime + dev)
make seed               # (re)write the bundled demo corpus — already committed
make ingest             # build storage/chroma + storage/bm25 + manifest
make ingest ARGS="--rebuild"
make serve              # Streamlit on 127.0.0.1:8501, sign-in required
make demo               # ingest + serve
make test               # 66 offline unit tests
make eval-offline       # deterministic judge, no model server (CI gate)
make eval               # Ragas judge (needs Ollama or RAG_OPENAI_API_KEY)
make check              # tests + offline eval
python scripts/check_env.py
```

## Ports

| Port | Service |
| --- | --- |
| 8501 | Streamlit UI: sign in / sign up (loopback by default) |
| 11434 | Ollama (local models) |

## Cold start expectations

| Phase | Time (Codespaces CPU) | Time (i7-9700K + RTX 2060) |
| --- | --- | --- |
| `pip install -r requirements.txt` | 3-6 min (first time) | 2-4 min |
| First ingest (model download 130 MB + 90 MB) | 2-4 min | 1-2 min |
| Later ingest (3 docs, ~30 chunks) | 3-8 s | 2-4 s |
| First question after restart | 20-60 s | 3-6 s |
| Subsequent questions | 3-15 s (hosted) | 1-4 s |

These are estimates for this hardware class, not benchmarks from a specific run.

## Incident playbook

### "I don't know." for everything

1. `python scripts/check_env.py` → is the index non-empty?
2. In the UI, expand **Retrieval trace**: if all scores are `< 0.20`, the re-ranker floor is too
   high for your corpus → set `RAG_RERANK_MIN_SCORE=0.10`.
3. If retrieval looks right but the answer still abstains, check the reason shown in the answer
   footer: `low_grounding` means the model paraphrased away from the source (use a stronger
   model or lower `RAG_GROUNDING_MIN_OVERLAP` to 0.20);
   `unsupported_number:…` means it invented or converted a number — that is the guardrail working.

### Cannot sign in

1. The credentials must match an account in `storage/auth/users.json`;
   `python scripts/check_env.py` prints how many accounts exist.
2. Five failed attempts lock that email for five minutes. Wait, or restart the app.
3. On Streamlit Cloud a redeploy wipes the account file: seed `RAG_AUTH_ADMIN_EMAIL` and
   `RAG_AUTH_ADMIN_PASSWORD` in Secrets (README §6) and the account is recreated at startup.
4. `Sign-up is closed` means `RAG_AUTH_ALLOW_SIGNUP=false`; use the seeded admin account.

### Reset an account

Change `RAG_AUTH_ADMIN_PASSWORD` in Secrets (or `.env`) and restart: the seeded account's hash is
refreshed at startup. For any other account, delete its entry from `storage/auth/users.json`
(git-ignored) and create it again. Deleting that file removes every account.

### Ragas score dropped

```bash
git log --oneline eval/reports | head
git diff HEAD~1 eval/baseline.json
python scripts/evaluate.py --judge ragas --json | head -100
```

Look at the per-question rows: a single broken document or a stricter judge model shifts scores.
Never "fix" a regression by lowering a floor without a written reason — update the baseline
deliberately instead.

### Index corruption / wrong embedding model

```bash
make ingest ARGS="--rebuild"
```

`check_env.py` compares the configured embedding model with the manifest and warns on mismatch.
Changing `RAG_EMBED_MODEL` without a rebuild produces meaningless similarities — always rebuild.

### Ollama out of memory (6 GB GPU)

```bash
ollama ps                       # what is loaded
ollama stop qwen2.5:3b-instruct
# prefer a smaller quantisation
ollama pull qwen2.5:3b-instruct-q4_K_M
```

Only one model should be resident; the embedder and re-ranker run on CPU by default
(`sentence-transformers` uses CUDA if available, which is fine at ~130 MB).

### Streamlit Cloud app won't start

1. Check the app logs in the Streamlit dashboard.
2. `runtime.txt` must say `python-3.12` — several dependencies have no 3.13 wheels on the cloud image.
3. Secrets: keys must match the env var names exactly (`RAG_OPENAI_API_KEY`, not `openai_api_key`).
4. `server.maxUploadSize = 10` in `.streamlit/config.toml` — not `max_upload_size`.

### Leaked credential

1. Revoke in Groq / Pinecone.
2. Issue a new key, update `.env` and Streamlit secrets (and the GitHub repo secret).
3. `git log -p -- .env` should show nothing — if it does, rotate, then rewrite history.
4. Check `storage/audit/*.jsonl` for unexpected usage patterns (values are redacted by design).

## Backups

| Artefact | How to back up |
| --- | --- |
| Corpus + golden set | git (this repo) |
| Chroma index | rebuilt from `chunks.jsonl`; no backup needed |
| Evaluation history | committed under `eval/reports/` by CI |
| Chat transcripts | `st.session_state` only — download them from the app if you need a copy |

## Useful one-liners

```bash
# how many chunks per document?
python -c "import json;m=json.load(open('storage/manifest.json'));print({v['source']:v['chunks'] for v in m['documents'].values()})"

# inspect a chunk
head -1 storage/chunks.jsonl | python -m json.tool

# was anything flagged for prompt injection?
python -c "import json;print([json.loads(l)['source'] for l in open('storage/chunks.jsonl') if json.loads(l)['injection_flags']])"
```
