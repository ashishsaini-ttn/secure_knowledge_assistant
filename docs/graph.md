# Agent graph

The API key is resolved before the graph runs. Nothing inside the graph can change the team.

```mermaid
flowchart TD
  A[Question plus API key] --> B[Resolve team in server code]
  B --> C{Route}
  C -->|no content words| R[Refuse: I don't know]
  C -->|knowledge question| D[Retrieve]
  D --> E[Embed, BM25, rerank on allowed chunks only]
  E --> F{Grade each clause}
  F -->|every clause supported| G[Answer with citations]
  F -->|unknown word has a synonym, first try| H[Rewrite the query once]
  H --> D
  F -->|still unsupported| R
  G --> I[Audit: time, team, tool, query, outcome]
  R --> I
```

`search_knowledge`, `get_document_section`, and `list_sources` use the same permission check and do not go through the graph. A missing document and a document for another team return the same `I don't know`.
