"""Render the measured v0.9 record without editing raw experiment outputs."""
from __future__ import annotations

import json

from .study import ROOT, settings


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render():
    raw, _, _ = settings()
    frozen = read(ROOT / "datasets" / "frozen.json")
    schedule = read(ROOT / "datasets" / "balanced_schedule.json")
    budget = read(ROOT / "benchmarks" / "budget.json")
    selected = read(ROOT / "evaluations" / "selection.json")
    names = ("5m", "20m", "50m")
    runs = {name: read(ROOT / "checkpoints" / f"{raw['id']}-balanced-{name}" / "summary.json")
            for name in names}
    evaluations = {name: read(ROOT / "evaluations" / name / "summary.json") for name in names}
    tests = {name: read(ROOT / "evaluations" / name / "prose_test.json") for name in names}
    lines = ["# Ultralocal Evolution v0.9 — controlled early scaling pilot", "",
             "## Decision", "",
             "**No new size is recommended or promoted.** At 99,840 unique training-token exposures, "
             "5M had the lowest English and Indonesian held-out loss; 20M and 50M did not improve "
             "free-generation contextual accuracy. This is an early learning-curve result, not a "
             "claim about converged 20M/50M models. The desktop default and research registry "
             "were not changed. Context confirmation stayed sealed.", "",
             "## Protocol and source identity", "",
             "The existing TinyLM decoder-only Transformer is unchanged: learned positions, causal "
             "SDPA, LayerNorm, GELU FFN, tied token/output weights, 8,192 BPE tokens, and context "
             "256. Every control started from random weights with seed 909, AdamW, FP32, full "
             "next-token cross-entropy, batch 2, 195 steps, and the same 390 nonoverlapping "
             "language-specific windows. CPU thread counts were chosen from pre-run probes "
             "(5M 16, 20M 8, 50M 16); this affects timing but not the data schedule.", "",
             f"Source manifest SHA-256 `{frozen['foundation_manifest_sha256']}`; train-only tokenizer "
             f"SHA-256 `{frozen['tokenizer_sha256']}`; frozen contextual-pair manifest "
             f"`{frozen['context_pair_manifest_sha256']}`; balanced schedule "
             f"SHA-256 `{__import__('hashlib').sha256((ROOT/'datasets'/'balanced_schedule.json').read_bytes()).hexdigest()}`. "
             f"The source holds {frozen['unique_train_tokens']:,} packed training tokens "
             f"across {frozen['source_documents']['train']} article documents. This pilot exposed "
             f"{schedule['input_tokens_per_language']:,} English and "
             f"{schedule['input_tokens_per_language']:,} Indonesian tokens once per model. "
             "Document splits and the tokenizer precede v0.9; validation and test texts did not "
             "enter tokenizer training. The new contextual validation has 200 question pairs; "
             "its separate 200-pair confirmation has not been opened.", "",
             "The local source is 2019 English/Indonesian Wikipedia material via MIRACL. "
             "Its underlying attribution/share-alike terms and page-level provenance are recorded "
             "in the v0.3 corpus manifest and report. It is human-edited historical text, but "
             "individual authorship cannot be guaranteed. No source was downloaded in v0.9, "
             "and no Qwen or other teacher output was used. This corpus is predominantly "
             "encyclopedic, so the requested broader modern narrative/dialogue corpus remains "
             "**pending**. Local DailyDialog archives were inspected but excluded: its dataset "
             "card identifies CC BY-NC-SA 4.0 and research-only use. Project Gutenberg books "
             "are also available locally but would add older literary style rather than the "
             "modern bilingual coverage needed for this study. Adding either source would "
             "require a new train-only tokenizer and a fresh, separate scaling comparison.", "",
             "## Architecture and CPU feasibility", "",
             "| Model | Layers / width / heads / FFN | Exact parameters | Warmed-up best median step | "
             "Probe peak RSS | 100K conservative estimate |", "|---|---|---:|---:|---:|---:|"]
    probes = read(ROOT / "benchmarks" / "probes.json")["probes"]
    for name in names:
        config = raw["models"][name]
        proposed = budget["equal_token_proposal"][name]
        best = min((p for p in probes if p["name"] == name), key=lambda p: p["median_step_seconds"])
        lines.append(f"| {name} | {config['n_layers']} / {config['d_model']} / "
                     f"{config['n_heads']} / {config['d_ff']} | "
                     f"{runs[name]['parameters']:,} | {best['median_step_seconds']:.3f} s "
                     f"({best['threads']} threads) | {best['peak_rss_bytes']/2**20:.0f} MiB | "
                     f"{proposed['equal_token_conservative_seconds']:.0f} s |")
    lines += ["", "Four, eight, twelve and sixteen CPU threads were probed independently for each "
              "size. Each probe used one warmup and three measured optimizer steps at batch 2, "
              "context 256, with a fixed 8-token inference check. Process RSS and available "
              "system RAM were monitored; thermal sensors were not queried, so thermal behavior "
              "remains unmeasured. All bounded pilots used an 8 GiB process cap, a 2 GiB "
              "minimum available-system-RAM guard, a 2 GiB free-disk guard, and an 850 s "
              "wall-clock cap. The available RAM at pilot start was about 4.2–4.5 GiB, "
              "so the system-memory guard matters more than installed RAM alone.", "",
              "## Measured equal-token result", "",
              "| Model | Training s | Tokens/s | Peak RSS MiB | Estimated training FLOPs | "
              "Checkpoint MiB | Validation EN / ID loss | Test EN / ID loss |", "|---|---:|---:|---:|---:|---:|---|---|"]
    for name in names:
        item = runs[name]
        val = evaluations[name]["validation_prose"]
        test = tests[name]["test_prose"]
        lines.append(f"| {name} | {item['training_seconds']:.1f} | "
                     f"{item['tokens_per_second']:.0f} | {item['peak_rss_bytes']/2**20:.0f} | "
                     f"{item['estimated_flops']/1e12:.2f} TFLOPs | "
                     f"{item['checkpoint_bytes']/2**20:.1f} | "
                     f"{val['en']['loss']:.3f} / {val['id']['loss']:.3f} | "
                     f"{test['en']['cross_entropy']:.3f} / {test['id']['cross_entropy']:.3f} |")
    lines += ["", "The FLOP estimate is `6 × parameters × tokens + 12 × layers × width × "
              "context × tokens`; it is an architecture-aware approximation, not measured "
              "hardware FLOPs. Each prose validation used 8,192 tokens per language; the "
              "one-time prose test used 2,048 tokens per language after validation selection "
              "was frozen. These small test samples leave uncertainty about broader text quality.", "",
              "Measured checkpoint loading times: " + "; ".join(
                  f"{name} {evaluations[name]['load_seconds']:.3f} s"
                  for name in names) + ". Test perplexity (EN / ID): " + "; ".join(
                      f"{name} {tests[name]['test_prose']['en']['perplexity']:.0f} / "
                      f"{tests[name]['test_prose']['id']['perplexity']:.0f}"
                      for name in names) + ".", "",
              "## Frozen contextual validation", "",
              "| Model | Normalized individual | Answerable | Both question-switch answers | "
              "Fact-swap pairs | Both answers ranked | Inference tokens/s median |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        row = evaluations[name]
        c = row["validation_context"]
        q = c["validation_question_pairs"]
        rank = row["validation_ranking"]["validation_all"]
        lines.append(f"| {name} | {c['validation']['correct']}/{c['validation']['n']} | "
                     f"{c['validation_answerable']['correct']}/{c['validation_answerable']['n']} | "
                     f"{q['both_correct']}/{q['n']} | "
                     f"{c['validation_fact_pairs']['both_correct']}/{c['validation_fact_pairs']['n']} | "
                     f"{rank['both_correct']}/{rank['pairs']} | "
                     f"{row['inference_tokens_per_second_median']:.1f} |")
    lines += ["", "All three scored 0/263 English and 0/263 Indonesian free-generation "
              "questions. Literal exact match was also 0/526 for each model. The 95% Wilson "
              "upper bound for 0/200 pair correctness is about "
              "1.9%. Ranking is forced-choice discrimination; it does not establish open-ended "
              "answering. The authored-grammar lexical heuristic is a strong task-specific "
              "baseline; answer priors, first/last attribute, and always-unknown controls are "
              "saved in each raw validation file. Raw predictions and samples were not edited.", ""]
    for name in names:
        free = read(ROOT / "evaluations" / name / "validation_free.json")
        first = free["rows"][0]
        lines.append(f"Raw example {name}: expected {first['expected']!r}; "
                     f"generated {first['raw_output']!r}; prompt {first['prompt']!r}.")
    lines += ["", "## Selection and matched-compute plan", "",
              f"The validation-first rule selected **{selected['validation_selection']}**; no larger "
              "model passed the bilingual-loss and contextual-gain requirements. The 20M and "
              f"50M training-time ratios versus 5M were "
              f"{selected['candidates']['20m']['training_time_ratio']:.2f}× and "
              f"{selected['candidates']['50m']['training_time_ratio']:.2f}×. "
              "The held-out prose test was opened only after this decision; context confirmation "
              "remains sealed. No research checkpoint was promoted or deployed.", "",
              "Recovery check: a separate 5M run stopped after two optimizer steps, saved "
              "a partial checkpoint, and resumed to step 195. Its final model tensors and "
              "scheduler state were exactly equal to the uninterrupted 5M control. The partial "
              "summary was archived. Final integrity evidence is in `benchmarks/final_integrity.json`. "
              "Regression results: v0.9 10/10, existing Evolution 34/34, TinyLM 27/27, "
              "desktop 20/20 (in its Qt environment).", "",
              "Matched-compute target: about 56.1 TFLOPs using the formula above. "
              "The pre-run proposal is 1,600,000 tokens (5M), 407,040 (20M), and 179,200 (50M), "
              "with conservative time estimates of 517, 351, and 315 seconds. The 5M arm would "
              "need nearly two passes over the current 826,806-token corpus while the others "
              "would not. **Matched-compute training is pending** until a larger, independently "
              "licensed bilingual corpus and its new train-only tokenizer are prepared; otherwise "
              "repeated exposure becomes an uncontrolled data variable. These times exclude "
              "evaluation and thermal drift.", "",
              "At the measured pilot rates, 1M / 5M / 10M processed tokens would take roughly " +
              "; ".join(f"{name}: {1_000_000/runs[name]['tokens_per_second']/60:.1f} / "
                            f"{5_000_000/runs[name]['tokens_per_second']/60:.1f} / "
                            f"{10_000_000/runs[name]['tokens_per_second']/60:.1f} min"
                            for name in names) + ". These are extrapolations, not measured runs, "
              "and require enough unique data; all three five-million-token runs would "
              "exceed the per-run 15-minute approval boundary.", "",
              "## Reproduce and limitations", "",
              "From the lab root in PowerShell, use the existing isolated TinyLM Python:", "",
              "```powershell", "$py = '..\\..\\work\\tinylm-venv314\\Scripts\\python.exe'",
              "& $py -m pytest experiments/evolution/scaling_v09/tests -q",
              "& $py -m experiments.evolution.scaling_v09.src.study count",
              "# See configs/study.yaml and benchmarks/budget.json before creating a NEW run ID.", "```", "",
              "The original `v09-scaling-20261015-a-5m` checkpoint is a preserved diagnostic: "
              "its first 100K packed tokens were English-dominated. The three `balanced-*` "
              "runs are the controlled comparison. Results are one seed, one early token "
              "budget, a mostly encyclopedic corpus, and a small held-out prose sample. "
              "They cannot identify the best converged architecture. The next useful step is "
              "to assemble a larger, properly licensed modern bilingual corpus, train a new "
              "tokenizer on its training split, then rerun the three sizes before matched-compute "
              "work. This changes the experiment version and must preserve the current tokenizer "
              "and checkpoints for comparison.", ""]
    target = ROOT / "reports" / f"{raw['id']}.md"
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


if __name__ == "__main__":
    print(render())
