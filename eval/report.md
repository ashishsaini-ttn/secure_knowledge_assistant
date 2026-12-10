# Evaluation report

Local hashed n-gram embeddings, BM25, and a second-stage rerank. Access control runs before scoring. The superseded Leave Policy is not in the index.

## Scores

| Check | Result |
| --- | --- |
| Retrieval accuracy (right section in the top 5, or a correct refusal) | 44/44 |
| Answer accuracy, questions 1-35, answer and citation | 35/35 |
| Refusal accuracy, questions 36-44 | 9/9 |

## Chunking experiment (questions 15-35)

| Mode | Hit@5 | Right subsection cited |
| --- | --- | --- |
| chapter | 21/21 | 0/21 |
| subsection | 21/21 | 20/21 |

Chapter mode finds the right chapter on every question and cites that chapter, not the subsection number. Subsection mode cites the numbered handbook rule on 20 of 21. The other hit is the Incident Runbook, which is a valid second source for the post-incident review. Questions 31 and 35 are the sharp cases: a nearby section uses the same count of days or minutes for a different rule.
