# Dataset and license controls

All six rule-data splits are generated and hashed before training. The training set, validation set and four final-test categories have different full fact scenarios and prompts. Object/color target pairs and entity pairs are reserved for compositional tests; test-only names and templates do not appear in training. This is controlled structural separation, not a claim that all examples are linguistically distant. A separate hash is stored for each split. Changed frozen files fail verification.

Python determines the answer from structured facts. Teacher proposals must have exactly the reviewed JSON fields, unchanged facts, the independently computed answer, and one reviewed wording variant. Any arbitrary paraphrase is quarantined for manual review. Accepted and rejected teacher outputs and their reasons are retained. The teacher is not shown test cases. This narrow acceptance rule intentionally limits teacher contribution in the first auditable pilot.

The Qwen3.5-2B upstream model and the local Unsloth GGUF distribution list Apache-2.0. Sources: [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-2B), [upstream license](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/LICENSE), [GGUF repository](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/main). Retain applicable license notices if distributing model-derived materials. The deterministic grammars are authored in this project. The optional general-text windows come from the existing v0.3 MIRACL/Wikipedia corpus; its provenance and attribution obligations remain in the TinyLM v0.3 manifest and report. Teacher-generated examples are labeled separately from human text and rule-only data.

No dataset download, external API, cloud inference, telemetry or upload occurs in this cycle.
