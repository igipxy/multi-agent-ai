# Research roadmap

1. v0.5: verify one local teacher request path, one fact-grounded bilingual dataset, one bounded candidate, independent evaluation, and a conservative promote/reject decision.
2. v0.6: repair any pipeline weakness found in raw evidence. If v0.5 learns only answer priors, increase varied human-reviewed contexts and test object-attribute binding with distractor swaps. Freeze a new final confirmation set before training.
3. Compare task-only and task-plus-prose runs with equal processed-token and measured compute budgets. Report contextual accuracy and both prose losses.
4. Add manually reviewed teacher paraphrases after verifier coverage increases. Unsupported free-form text stays quarantined.
5. Scale duration or architecture only after short-cycle evidence justifies the cost. No unattended loop and no automatic desktop promotion.
