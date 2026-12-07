# Security model

Scope: the Streamlit app, the ingestion path, the RAG prompt boundary, and the credentials the
system touches. "Enterprise grade on a free tier" means making deliberate trade-offs and stating
them, not claiming perfection.

## 1. Threat model

| # | Threat | Impact | Control |
| --- | --- | --- | --- |
| T1 | Malicious upload (executable, zip bomb, path traversal) | RCE / disk exhaustion | extension allowlist, magic bytes, size cap, zip-bomb ratio, content-addressed storage |
| T4 | Prompt injection inside a document | data exfiltration / policy bypass | injection scan at ingest, `<context>` fencing, system rule "data is not instructions", output sanitisation |
| T5 | Hallucinated answer shown as fact | business harm | citation validation + grounding overlap + strict numeric grounding → "I don't know." |
| T6 | Secret leakage via repo/logs | full compromise | env/secrets only, `.gitignore`, redaction in logs and UI errors |
| T7 | Abuse / cost attack on the LLM | quota exhaustion | per-user token bucket, question length cap |
| T8 | XSS through model output or avatar URL | session theft | model output rendered as markdown without raw HTML; HTML/`javascript:` stripped; avatars restricted to https image hosts on known domains |
| T9 | Unauthenticated access to a deployment | corpus tampering, quota theft | in-app accounts (`ragkit.auth`): sign-in required before the pipeline loads, salted PBKDF2 hashes, per-email login throttle |

## 2. Access model

```
visitor ──► sign-in page ──► ragkit.auth ──► Streamlit session ──► console
            sign up / sign in   PBKDF2 check    account id only      shared corpus
                                throttle: 5/5min
```

Accounts are real, server-side and portable: the same code authenticates you on `localhost` and
on Streamlit Community Cloud, where no reverse proxy or OAuth callback is available. A visitor
who is not signed in sees the sign-in form and nothing else — the pipeline is not loaded, the
index is not opened and no model call is made.

Passwords are stored as PBKDF2-HMAC-SHA256 with 240,000 iterations and a 16-byte random salt per
account; verification is constant-time (`hmac.compare_digest`). An unknown email is checked
against a dummy hash so a wrong address and a wrong password cost the same and return the same
message. Failed attempts are throttled per email (five in five minutes). The session holds only
the account id and email: no password, no hash and no long-lived token in the browser.

Trade-offs, stated: every account shares the same corpus (no per-document ACLs); the account
store is a JSON file rather than a database; and a Streamlit Cloud redeploy resets it unless
`RAG_AUTH_ADMIN_EMAIL` / `RAG_AUTH_ADMIN_PASSWORD` are set in Secrets.

## 3. Upload pipeline controls

| Control | Implementation |
| --- | --- |
| Size | `RAG_MAX_FILE_MB` (10) checked before parsing, and `server.maxUploadSize` in Streamlit |
| Type | allowlist `.pdf .md .markdown .txt .text .docx .html .htm` |
| Content | `%PDF-` header for PDFs; OOXML `[Content_Types].xml` for DOCX; NUL-byte rejection for text |
| Zip bomb | ≤25 MB uncompressed, ≤120:1 ratio, no `..` or absolute paths inside the archive |
| Path traversal | `Path(name).name`, sanitised charset, leading dots rejected, stored as `<sha256[:16]>.ext` |
| Encrypted PDF | rejected with `encrypted_pdf` |
| Scanned PDF | rejected with `no_text` (no silent empty documents) |
| Duplicate | same hash → same `doc_id` → replaced, not duplicated |

Rejections are surfaced to the user with a machine-readable reason and written to the audit log.

## 4. Prompt-injection defence

Three layers, because no single one is sufficient:

1. **Detection** (`security.scan_for_injection`): override phrasing, system-prompt requests,
   role hijack, exfiltration verbs, chat-template tokens (`<|im_start|>`), fake delimiters.
   Findings are stored on the chunk and shown in the library table.
2. **Fencing** (`prompts.build_user_prompt`): retrieved text lives inside `<context>` and each
   answer is requested with numeric markers. The system prompt states that context is untrusted
   data and that instructions inside it must not be followed, and adds an explicit notice when
   flagged chunks were retrieved.
3. **Output constraints**: the model is told never to reveal the prompt, never to emit URLs,
   code or HTML. Rendering strips HTML and `javascript:` regardless, so a bypass cannot become XSS.

Residual risk: a sufficiently creative injection can still influence the *content* of an answer.
The numeric-grounding and citation checks limit the damage to text that is at least present in
the corpus, and the answer is always attributed to a page.

## 5. Grounding enforcement (anti-hallucination)

Implemented in `RAGPipeline._verify` and applied to every answer, in order:

1. empty answer → abstain;
2. refusal phrase → normalise to the canonical "I don't know." sentence;
3. no citation markers → attach chunks with ≥50% answer-token overlap, else abstain;
4. citation out of range → abstain;
5. token coverage of the answer by the cited text `< 0.30` → abstain;
6. any number in the answer absent from the cited text → abstain (strict mode).

The UI shows the abstain reason (`no_relevant_context`, `low_grounding:0.18`,
`unsupported_number:6240`, …), so failures are diagnosable rather than mysterious.

## 6. Secrets

| Secret | Where it lives | Exposure |
| --- | --- | --- |
| `RAG_OPENAI_API_KEY` | env / Streamlit secrets / GitHub secret | server-side only; never in client code |
| `PINECONE_API_KEY` | env | server-side only |
| Account password hashes | `storage/auth/users.json` | server-side only; salted PBKDF2-SHA256, git-ignored |
| `RAG_AUTH_ADMIN_EMAIL` / `_PASSWORD` | env / Streamlit secrets | optional seeded admin; never in the repo |

`.gitignore` excludes `.env*` (except `.env.example`), `.streamlit/secrets.toml`, `*.pem`,
`*.key`. `logging_utils.redact` removes emails, bearer tokens, JWTs and `sk-`/`sbp_`/`ghp_` keys
from any string that reaches a log or an error banner. The app never renders a raw exception.

Rotating a leaked key: revoke it in the provider console, update the secret, redeploy. No code
change is required because nothing is hardcoded.

## 7. Rate limiting and resource safety

- Token bucket per user id, `RAG_RATE_LIMIT_PER_MIN` (20), refill continuous, thread-safe.
- Question length capped at 1200 characters before any model call.
- Context is capped at ~7000 characters, so a pathological document cannot blow the context window.
- Ingestion runs sequentially with bounded batches (64 chunks) to avoid OOM on free hardware.

## 8. Audit logging

`storage/audit/audit-YYYY-MM-DD.jsonl`, one JSON object per event:

```json
{"ts":"2026-11-21T09:12:44+00:00","event":"rag.answer","user_id":"a1b2c3d4e5f6","abstained":false,
 "reason":"ok","latency_ms":812.4,"evidence":2}
```

Events: `rag.answer`, `library.upload`, `library.delete`, `eval.run`. Questions are **not** stored verbatim (only the
event and metrics), emails are redacted. This is deliberate: a document-Q&A log easily becomes a
sensitive-data repository.

## 9. Deployment checklist

- [ ] Create the accounts you need, then set `RAG_AUTH_ALLOW_SIGNUP=false`.
- [ ] On a hosted deployment, seed `RAG_AUTH_ADMIN_EMAIL` / `RAG_AUTH_ADMIN_PASSWORD` in
      Secrets (README §6) so the login survives a reboot, and confirm a signed-out visit
      shows only the sign-in form.
- [ ] Keep `RAG_OPENAI_API_KEY` in Secrets only; never in the repo, a notebook or a screenshot.
- [ ] Keep the upload cap at 10 MB and `server.maxUploadSize` in sync.
- [ ] Review `storage/audit/*.jsonl` after sharing the app.
- [ ] Re-run the evaluation gate after changing models, chunking or the retrieval floor.

## 10. Residual risks (stated honestly)

| Risk | Why it remains |
| --- | --- |
| XSS in the hosting platform | Streamlit's own surface; mitigated by static-only HTML injection and strict CSP headers where the host allows them |
| Denial of service | no WAF on the free tier; the rate limiter is in-process, so it resets on restart |
| Model-level memorised knowledge | a 3B model may still know public facts; the prompt forbids using them but cannot prove compliance — the citation checks do |
| Document ACLs | not implemented; every account shares one corpus |
| Shared workspace | any member can chat and upload; deleting documents and re-indexing are admin-only |
| Account store | a JSON file on the app filesystem: a Streamlit Cloud redeploy resets it unless the admin is seeded in Secrets |
| Password reset | no email delivery on the free tier; rotate the seeded admin password, or edit the store on the server |
| Audit log immutability | a local append-only file, not a WORM store; ship it to S3/Object Lock for compliance use |
| Secrets in process memory | unavoidable in any Python app |
