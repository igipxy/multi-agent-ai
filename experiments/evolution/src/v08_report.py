"""Generate a human-readable report directly from immutable v0.8 evidence."""
from __future__ import annotations

import json

from .common import ROOT


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(value):
    return f"{value['correct']}/{value['n']} ({value['accuracy']*100:.1f}%)"


def pair(value):
    return f"{value['both_correct']}/{value['n']} ({value['accuracy']*100:.1f}%)"


def render(identifier: str, *, replace_existing: bool = False):
    folder = ROOT / "experiments" / identifier
    result = load(folder / "result.json")
    free = {name: load(folder / f"arm_{name}_free.json") for name in ("a", "b")}
    rank = {name: load(folder / f"arm_{name}_ranking.json") for name in ("a", "b")}
    baseline = load(folder / "baseline_free.json")
    baseline_rank = load(folder / "baseline_ranking.json")
    manifest = load(ROOT / "datasets" / "generated" / identifier / "manifest.json")
    language_audit = load(folder / "language_token_audit.json")
    output_audit = load(folder / "output_audit.json")
    audit = result["dataset"]
    lines = [f"# Ultralocal Evolution v0.8 — {identifier}", "", "## Decision", "",
             f"**{result['decision'].upper()}**. Validation selected "
             f"{result['selection']['selected'] or 'no eligible candidate'}; "
             f"confirmation was {'opened' if result['confirmation'] else 'kept sealed'}. "
             "Research registry status does not deploy a desktop model.", "",
             "## Frozen data, provenance and pair integrity", "",
             f"Row manifest SHA-256: `{audit['rows']['manifest_sha256']}`. "
             f"Pair manifest SHA-256: `{audit['pair_manifest_sha256']}`. "
             "The bilingual grammar is project-authored, labels come from structured facts, and "
             "general prose replay uses the existing licensed v0.3 corpus. No teacher-generated "
             "examples were used. Train seed 808; evaluation seed 1808.", "",
             "| Split | Rows | Question pairs | Row SHA-256 | Pair SHA-256 |", "|---|---:|---:|---|---|"]
    for name in audit["splits"]:
        lines.append(f"| {name} | {audit['rows']['splits'][name]['rows']} | "
                     f"{audit['splits'][name]['count']} | `{audit['rows']['splits'][name]['sha256']}` | "
                     f"`{audit['splits'][name]['sha256']}` |")
    lines += ["", f"Training rows: {manifest['splits']['train']['language_counts']}. "
              "Each 16-row optimizer batch contained six complete pairs (three per language) "
              "and four single-fact/missing-information controls. Prose replay was additive, "
              "so no pair member was removed. Verification checked label derivation, distinct "
              "answers, exact and fact-group split separation, held-out names/combinations/templates, "
              "frozen hashes, tokenizer and context bounds.", "",
              "## Objective and predeclared gates", "",
              "Candidate A used masked assistant-answer CE and 25% bilingual prose replay. "
              "Candidate B used exactly the same task rows, ordering, optimizer initialization "
              "and prose schedule, plus a 0.5-weight softplus ranking loss on the mean answer-token "
              "log-probability margin. The negative answer is the other fact's answer under the same "
              "prompt. The terminator is scored consistently. Candidate B performs an extra "
              "negative-answer forward pass; token matching is not compute matching.", "",
              "Predeclared validation gates: valid unmodified data/checkpoints, completed training, "
              "regressions passing, peak process RSS ≤2 GiB, English and Indonesian prose loss increases "
              "each ≤0.30, both-question free-generation correctness ≥30% with Wilson lower bound ≥24%, "
              "answerable strong distractors ≥65%, answerable validation ≥65%, both-question ranking ≥65%, "
              "mean ranking margin ≥+0.10, ≥5 points above first/last color heuristics, and "
              "answerable unknown predictions ≤15%. See `configs/v08_promotion.yaml`.", "",
              "## Pilot and training measurements", "",
              f"Five-step pilot durations: A {result['budget']['measured_smoke_seconds']['a']:.2f} s; "
              f"B {result['budget']['measured_smoke_seconds']['b']:.2f} s. Conservative per-arm "
              f"projections: A {result['budget']['conservative_estimated_seconds_per_arm']['a']:.1f} s; "
              f"B {result['budget']['conservative_estimated_seconds_per_arm']['b']:.1f} s, with a "
              "600 s hard cap. The model has 5,322,240 parameters and uses CPU FP32 with eight threads.", "",
              "| Arm | Steps | Task tokens | Prose tokens | Negative scoring tokens | Answer labels | Complete pairs | Time | Peak RSS MiB | Checkpoint MiB |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("a", "b"):
        t = result["arms"][name]["training"]
        lines.append(f"| {name.upper()} | {t['steps']} | {t['task_tokens']:,} | {t['prose_tokens']:,} | "
                     f"{t['negative_scoring_tokens']:,} | {t['supervised_answer_tokens']:,} | "
                     f"{t['complete_pairs']:,} ({t['pair_completeness']*100:.0f}%) | "
                     f"{t['duration_seconds']:.1f} s | {t['peak_rss_bytes']/1048576:.0f} | "
                     f"{t['checkpoint_bytes']/1048576:.1f} |")
    lines += ["", "Measured input-token language audit, identical for both arms: task English "
              f"{language_audit['task_input_tokens']['en']:,}, Indonesian "
              f"{language_audit['task_input_tokens']['id']:,}; prose English "
              f"{language_audit['replay_input_tokens_by_prefix_provenance']['en']:,}, Indonesian "
              f"{language_audit['replay_input_tokens_by_prefix_provenance']['id']:,}, "
              f"ambiguous {language_audit['replay_input_tokens_by_prefix_provenance']['ambiguous_or_boundary']:,}. "
              "Prose language is classified by exact 16-token prefix; this cannot establish the language "
              "of every token in a mixed or cross-document window. Supervised answer tokens were "
              f"English {language_audit['task_supervised_answer_tokens']['en']:,}, Indonesian "
              f"{language_audit['task_supervised_answer_tokens']['id']:,}.", "",
              "Final training and held-out answer loss: " + "; ".join(
                  f"{name.upper()} train {result['arms'][name]['training']['curve'][-1]['train_answer_loss']:.3f}, "
                  f"validation {result['arms'][name]['training']['curve'][-1]['validation_answer_loss']:.3f}"
                  for name in ("a", "b")) + ".", "",
              "Full training and held-out answer-loss curves are in each arm's `train.jsonl` "
              "and `summary.json`. Negative scoring tokens represent extra model work and are "
              "excluded from the matched task/prose processed-token budget. " +
              "; ".join(f"Arm {name.upper()} sampled {result['arms'][name]['training']['unique_pair_groups']} "
                        f"unique pair groups and repeated group selections "
                        f"{result['arms'][name]['training']['complete_pairs'] - result['arms'][name]['training']['unique_pair_groups']} times"
                        for name in ("a", "b")) + ". These repetitions are optimizer exposures, "
              "not additional unique training facts.", "",
              "## Independent validation and generalization", "",
              "| Model | Individual validation | Both questions | Fact swaps | Answerable validation | Strong distractor answerable | Ranking pairs | Mean ranking margin |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, ff, rr in (("v0.3", baseline, baseline_rank), ("A", free["a"], rank["a"]),
                         ("B", free["b"], rank["b"])):
        s = ff["summary"]
        r = rr["summary"]["validation_all"]
        strong = s.get("test_distractors_answerable")
        strong_text = score(strong) if strong else "not measured on test split"
        lines.append(f"| {name} | {score(s['validation'])} | {pair(s['validation_question_pairs'])} | "
                     f"{pair(s['validation_fact_pairs'])} | {score(s['validation_answerable'])} | "
                     f"{strong_text} | {r['both_correct']}/{r['pairs']} "
                     f"({r['pair_accuracy']*100:.1f}%) | {r['mean_margin']:+.3f} |")
    lines += ["", "Forced-choice ranking is distinct from free generation: a positive ranking margin "
              "does not by itself mean the model can produce the answer. The ranking files retain "
              "both raw margins and the wrong answer used for each prompt.", "",
              "| Model | EN pairs both correct | ID pairs both correct | EN rank pairs | ID rank pairs |", "|---|---:|---:|---:|---:|"]
    for label, name in (("v0.3", "baseline"), ("A", "a"), ("B", "b")):
        pairs_by_language = output_audit["models"][name]["validation_question_pairs_by_language"]
        ranking = baseline_rank if name == "baseline" else rank[name]
        lines.append(f"| {label} | {pairs_by_language['en']['both_correct']}/{pairs_by_language['en']['n']} | "
                     f"{pairs_by_language['id']['both_correct']}/{pairs_by_language['id']['n']} | "
                     f"{ranking['summary']['validation_en']['both_correct']}/{ranking['summary']['validation_en']['pairs']} | "
                     f"{ranking['summary']['validation_id']['both_correct']}/{ranking['summary']['validation_id']['pairs']} |")
    lines += ["", "Exact answer after removing only the generated `<|endofdoc|>` terminator "
              "(post-training descriptive audit, not used for selection): " + "; ".join(
                  f"{label} EN {output_audit['models'][name]['exact_by_split_language']['validation_en']['correct']}/"
                  f"{output_audit['models'][name]['exact_by_split_language']['validation_en']['n']}, "
                  f"ID {output_audit['models'][name]['exact_by_split_language']['validation_id']['correct']}/"
                  f"{output_audit['models'][name]['exact_by_split_language']['validation_id']['n']}"
                  for label, name in (("v0.3", "baseline"), ("A", "a"), ("B", "b"))) + ".", "",
              "| Frozen diagnostic split | A free generation | B free generation | A pair ranking | B pair ranking |", "|---|---:|---:|---:|---:|"]
    for split in ("test_id", "test_combinations", "test_names", "test_templates", "test_distractors"):
        ra = rank["a"]["summary"][f"{split}_all"]
        rb = rank["b"]["summary"][f"{split}_all"]
        lines.append(f"| {split} | {score(free['a']['summary'][split])} | "
                     f"{score(free['b']['summary'][split])} | "
                     f"{ra['both_correct']}/{ra['pairs']} | {rb['both_correct']}/{rb['pairs']} |")
    refs = baseline["summary"]["validation"]["references"]
    lines += ["", "Validation heuristic controls (individual answers): " + ", ".join(
        f"{key} {value}/{baseline['summary']['validation']['n']}" for key, value in refs.items()) + ". "
        "The lexical extractor uses the authored grammar and is a strong task-specific control; "
        "first/last-color and unknown are trivial shortcuts.", "",
        "Question-pair Wilson 95% intervals: " + ", ".join(
            f"{name.upper()} {free[name]['summary']['validation_question_pairs']['wilson_95'][0]:.3f}–"
            f"{free[name]['summary']['validation_question_pairs']['wilson_95'][1]:.3f}"
            for name in ("a", "b")) + ".", "",
        "## Bilingual prose retention and selection", "",
        "| Model | English loss / perplexity | Indonesian loss / perplexity | English Δ | Indonesian Δ |", "|---|---:|---:|---:|---:|"]
    for name, prose in (("v0.3", baseline["prose"]),
                        ("A", free["a"]["prose"]), ("B", free["b"]["prose"])):
        delta_en = prose["en"]["loss"] - baseline["prose"]["en"]["loss"]
        delta_id = prose["id"]["loss"] - baseline["prose"]["id"]["loss"]
        lines.append(f"| {name} | {prose['en']['loss']:.3f} / {prose['en']['perplexity']:.0f} | "
                     f"{prose['id']['loss']:.3f} / {prose['id']['perplexity']:.0f} | "
                     f"{delta_en:+.3f} | {delta_id:+.3f} |")
    for name in ("a", "b"):
        judgment = result["selection"]["judgments"][name]
        lines += ["", f"Arm {name.upper()}: {'eligible' if judgment['eligible'] else 'ineligible'}; "
                  f"first failed gate `{judgment['first_failure']}`; all failed gates: "
                  f"{', '.join(judgment['failures']) or 'none'}. "
                  f"Median short-answer inference: {free[name]['inference_tokens_per_second_median']:.1f} tokens/s. "
                  f"Checkpoint SHA-256: `{result['arms'][name]['training']['checkpoint_sha256']}`."]
    if result["confirmation"]:
        lines += ["", "The selected confirmation decision and raw evidence are in "
                  "`selected_confirmation_free.json` and `selected_confirmation_ranking.json`."]
    else:
        lines += ["", "No candidate met validation eligibility; the sealed confirmation questions "
                  "and answers were not used for model evaluation."]
    lines += ["", "## Raw outputs, tests and limitations", ""]
    for name in ("a", "b"):
        first = next(row for row in free[name]["rows"] if row["split"] == "validation" and row["target"] == 0)
        mate = next(row for row in free[name]["rows"] if row["question_pair_id"] == first["question_pair_id"]
                    and row["target"] == 1)
        lines += [f"Arm {name.upper()}, shared context: {first['prompt']!r} → expected "
                  f"{first['expected']!r}, raw {first['raw_output']!r}; second question "
                  f"{mate['prompt']!r} → expected {mate['expected']!r}, raw {mate['raw_output']!r}.", ""]
    for name, samples in (("v0.3", baseline["samples"]),
                          ("A", free["a"]["samples"]), ("B", free["b"]["samples"])):
        lines.append(f"Raw prose continuations, {name}: " + "; ".join(
            f"{sample['prompt']!r} → {sample['raw_output']!r}" for sample in samples))
    lines += ["", "Regression suites: " + ", ".join(
        f"{name} exit {item['exit_code']}" for name, item in result["regressions"].items()) + ". "
        "The original checkpoint hash and frozen dataset hashes were verified before registry updates. "
        "Earlier v0.3–v0.7 artifacts and the desktop default were not changed.", "",
        "This is a controlled authored-template task. Strong forced-choice ranking could coexist "
        "with weak generation. Some apparent gains may be template or color-position shortcuts; "
        "held-out templates, combinations and lexical baselines bound that interpretation. "
        "One run per arm cannot determine the variance across optimization seeds. "
        "The +0.30 prose gates remain mandatory even if contrastive ranking improves.", "",
        "## Reproduction and next experiment", "", "From `experiments/evolution`:", "", "```powershell",
        "$py = 'C:\\Users\\Administrator\\Documents\\Codex\\2026-10-11\\project-build-my-own-ultra-efficient\\work\\tinylm-venv314\\Scripts\\python.exe'",
        "& $py -m pytest tests -q", "& $py -m src.v08_run", "```", "",
        "The frozen configuration and gates are in `configs/v08_experiment.yaml` and "
        "`configs/v08_promotion.yaml`; rerunning requires a new versioned ID because the controller "
        "refuses to overwrite this run. The model still misses most changed-question pairs despite "
        "ranking gains, and B regressed relative to A on held-out object/attribute combinations and "
        "strong distractors. A useful next study would vary the *structure* of target questions and "
        "distractors in a newly frozen split, then repeat the controlled A/B comparison across "
        "multiple seeds with the same prose-retention gates. More copies of these templates alone "
        "would be weak evidence of transferable question understanding.", ""]
    target = ROOT / "reports" / f"{identifier}.md"
    if target.exists() and not replace_existing:
        raise FileExistsError(target)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


if __name__ == "__main__":
    import sys
    print(render(sys.argv[1]))
