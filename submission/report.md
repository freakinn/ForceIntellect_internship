---
candidate_name: "Rahul Dhandore"
github_repo: "https://github.com/freakinn/ForceIntellect_internship.git"
llm_models: ["none"]
embedding_model: "none"
retrieval: "TF-IDF word and character n-grams with exact error-code matching"
storage: ["JSON files"]
extensions_built: []
avg_cost_usd_per_ticket: 0.0
p95_latency_seconds: 0.011719
---

# Report

## 1. Summary

1. The problem is automating repetitive ERP support tickets.
2. For implementation I used NLP and deterministic decision rules like tf-idf
3. Main strength is processing speed and zero API cost.

So, basically we have to make a retrieval-based AI support ticket assistant and i chose this approach because knowledge base is small


How it works:

when the ticket arrives, it understands its subject description and attachments, searches historical tickets for relevant information.Then it checks whether enough information is available and whether the ticket is suitable for AI assistance. Then it classifies an ERP module and determines whether a developer is required.

And finally, it generates a solution with citations and confidence score and records processing time and cost

## 2. How it decides
R1 – Checks whether the ticket is a support problem.
R2 – Checks whether enough details are available.
R4 – Checks error messages and previous developer fixes.
R5 – Only the assigned developer can view technical solutions.


## 3. Techniques and why

- TF-IDF: Helps find the most relevant past tickets.
- Character trigrams: Helps understand spelling mistakes.
- Error-code matching: Quickly identifies known problems.
- Access control: Keeps developer fixes private.


## 4. Limitations and next steps
Difficult wording may reduce retrieval accuracy.
Multiple problems in one ticket can be difficult to solve.
Future improvements could include semantic search and testing on more unseen tickets.
