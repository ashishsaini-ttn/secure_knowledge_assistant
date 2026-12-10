# Secure Knowledge Assistant

Employees ask questions. The assistant answers only from company documents their team is allowed to read, cites the section, and says **I don't know** when the documents do not contain the answer. A hidden document gets that same reply as a missing one.

## What it covers

| Requirement | Where |
| --- | --- |
| Split by section, keep team, date, and version, embed, rerank | `app/corpus.py`, `app/index.py` |
| Drop the old version when two files share a `doc_id` | `latest_documents` — Leave Policy v1 stays on disk and is not searchable |
| MCP tools `search_knowledge`, `get_document_section`, `list_sources` | `app/mcp_server.py` |
| Team comes from the API key, never from the question | `app/auth.py` |
| LangGraph: route, retrieve, grade, rewrite once, answer or refuse | `app/agent.py`, `docs/graph.md` |
| `POST /ask` with API key auth | `app/api.py` |
| Docker | `docker-compose.yml` |
| Retrieval and answer scores | `eval/report.md` |

Permissions are enforced in the retrieval code before any score is computed. The model prompt is not the access check. The audit log stores time, team, tool, query, and outcome. It does not store the API key or document text.

```mermaid
flowchart TD
  A[Question plus API key] --> B[Resolve team in server code]
  B --> C{Route}
  C -->|no content words| R[Refuse: I don't know]
  C -->|knowledge question| D[Retrieve allowed chunks only]
  D --> E{Grade}
  E -->|supported| G[Answer with citations]
  E -->|safe synonym, first try| H[Rewrite once]
  H --> D
  E -->|still nothing| R
```

## Keys

These are the local demo keys from the brief.

| Key | Team | Can read |
| --- | --- | --- |
| `hr_key` | hr | `hr` and `all` |
| `finance_key` | finance | `finance` and `all` |
| `general_key` | general | `all` only |
| `revoked_key` | — | rejected, same 401 as an unknown key |

Send the key in the `X-API-Key` header.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. uvicorn app.main:app --port 8000
```

```bash
curl -s -H "X-API-Key: hr_key" -H "Content-Type: application/json" \
  -d '{"question":"How many days of annual leave do employees get?"}' \
  http://localhost:8000/ask
```

```bash
docker compose up --build
```

The service listens on port 8000. `GET /health` does not need a key.

Other routes:

- `POST /ask` with `{"question": "..."}`
- `POST /tools/search_knowledge` with `{"query": "..."}`
- `POST /tools/get_document_section` with `{"doc_id": "...", "section": "..."}`
- `POST /tools/list_sources`
- MCP streamable HTTP at `http://localhost:8000/mcp` (same `X-API-Key` header)

Claude Desktop stdio config:

```json
{
  "mcpServers": {
    "knowledge": {
      "command": ".venv/bin/python",
      "args": ["-m", "app.mcp_server"],
      "env": {"API_KEY": "general_key", "PYTHONPATH": "."}
    }
  }
}
```

Set `USE_LLM=1` and `ANTHROPIC_API_KEY` only if you want Claude to rephrase an answer. The sentences still have to come from allowed chunks. Without a key, the assistant returns those sentences directly, which is what the tests check.

## Checks

```bash
PYTHONPATH=. pytest
PYTHONPATH=. python eval/run_eval.py
```

On this corpus the report is 35/35 answered with citations, 9/9 refusals, and 44/44 retrieval. Leave Policy answers use version 2 (24 days), not version 1 (20 days).

## Documents

`data/docs` is the official 12-file sample set. Each file has `title`, `doc_id`, `team`, `date`, and `version`. Leave Policy v1 and v2 share `hr-leave-policy`; only version 2 is searchable. Do not put the answer key in `data/docs`.

## Still yours to submit

- Push the repo and make it public.
- Record a 4–5 minute demo: `docker compose up`, one question each as general, HR, and finance, one refusal, a cross-team search, and the audit file with no API key in it.
