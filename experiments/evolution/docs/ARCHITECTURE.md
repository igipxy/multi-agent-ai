# Architecture

`src/teacher_client.py` connects only to a local llama.cpp server on `127.0.0.1`. It reuses the project's GGUF configuration, starts a server only when the configured port is free, checks the reported model identity, and stops only the process it owns. Proxy use is disabled. The GGUF remains an existing open-weight teacher; it is never modified.

`dataset_generator.py` authors structured facts with deterministic Python labels and English/Indonesian grammars. `dataset_verifier.py` validates split identity and treats teacher JSON as untrusted data. `dataset_registry.py` records provenance. `student_adapter.py` reuses the existing TinyLM architecture, tokenizer and v0.4 answer-only loss functions. It does not copy model code or change token IDs. `evaluator.py` performs greedy generation and independent rule-label scoring. `trainer_controller.py` persists a finite state machine and executes one bounded cycle. `model_registry.py` checks checkpoint hashes and lineage; `promotion.py` applies frozen gates.

The student is a 5,322,240-parameter decoder-only Transformer, originally trained from random weights. Its v0.3 checkpoint is the foundation for this candidate. Training may include a measured portion of previously prepared, licensed general text to limit prose forgetting. This is a continuation run, not training a new model from scratch.
