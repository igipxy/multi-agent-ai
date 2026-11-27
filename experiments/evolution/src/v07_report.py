"""Render the saved machine-readable v0.7 evidence without altering outputs."""
from __future__ import annotations

import json
from pathlib import Path

from .common import ROOT


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _score(group: dict) -> str:
    return f"{group['correct']}/{group['n']} ({100 * group['accuracy']:.1f}%)"


def _pair(group: dict) -> str:
    return f"{group['both_correct']}/{group['n']} ({100 * group['accuracy']:.1f}%)"


def render(run_id: str) -> Path:
    run = ROOT / "experiments" / run_id
    result = _json(run / "result.json")
    manifest = _json(ROOT / "datasets" / "generated" / run_id / "manifest.json")
    baseline = _json(run / "baseline_validation.json")
    prior = {name: _json(run / f"v06_{name}_validation.json") for name in ("a", "b")}
    candidates = {name: _json(run / f"arm_{name}_validation_tests.json") for name in ("a", "b", "c")}
    literal = _json(run / "exact_answer_audit.json") if (run / "exact_answer_audit.json").exists() else None
    language_pairs = _json(run / "language_pair_audit.json") if (run / "language_pair_audit.json").exists() else None
    pair_coverage = _json(run / "pair_coverage_audit.json") if (run / "pair_coverage_audit.json").exists() else None
    data = result["dataset"]
    lines = [f"# Ultralocal Evolution v0.7 — {run_id}", "",
             "## Decision", "",
             f"**{result['decision'].upper()}.** Selection: {result['selection']['selected'] or 'none eligible'}. "
             f"Sealed confirmation: {'opened for the selected arm' if result['confirmation'] else 'never opened'}. "
             "Research registry status does not change the desktop model.", "",
             "## Frozen data and predeclared gates", "",
             f"The dataset manifest SHA-256 is `{data['manifest_sha256']}`. "
             "Training and evaluation seeds, generated rows, pair counts and per-split SHA-256 hashes:", "",
             "| Split | Rows | Question pairs | Fact-swap pairs | SHA-256 |", "|---|---:|---:|---:|---|"]
    for name, value in data["splits"].items():
        lines.append(f"| {name} | {value['rows']} | {value['question_pairs']} | {value['fact_pairs']} | `{value['sha256']}` |")
    lines += ["", "The authored bilingual templates and rule-derived labels are synthetic. Exact prompts and "
              "multi-fact entity/object groups do not cross splits. The teacher saw only training rows. "
              "Held-out names, templates and object/color combinations were verified before training. "
              "Success on these templates would be narrow controlled grounding, not broad comprehension.", "",
              f"Teacher requests: {result['teacher_requests']}; accepted: {result['teacher_accepted']}; "
              f"rejected/quarantined: {result['teacher_rejected']}. Raw requests and reasons are saved separately.", "",
              "Selection gates were frozen before training: prose-loss increase ≤0.30 in each language, "
              "validation question-pair accuracy ≥60% with Wilson lower bound ≥50%, strong distractors ≥65%, "
              "answerable accuracy ≥70%, ≥5 percentage points above first and last color heuristics, "
              "and answerable unknown rate ≤15%. Integrity, RAM, completed training and regression tests are mandatory. "
              "Retention is checked before task ranking. Details are in `configs/v07_promotion.yaml` "
              "and `docs/V07_PROTOCOL.md`.", "",
              "## Diagnostic before new training", "",
              "| Checkpoint | Validation | Same-context question pairs | Strong distractors | English loss | Indonesian loss |", "|---|---:|---:|---:|---:|---:|"]
    for name, value in (("v0.3 foundation", baseline), ("v0.6 A rejected", prior["a"]),
                        ("v0.6 B rejected", prior["b"])):
        s = value["summary"]
        lines.append(f"| {name} | {_score(s['validation'])} | {_pair(s['validation_question_pairs'])} | "
                     f"{_score(s['validation_distractor'])} | {value['prose']['en']['loss']:.3f} | "
                     f"{value['prose']['id']['loss']:.3f} |")
    old = prior["a"]
    switch = old["summary"]["validation_question_pairs"]
    first = old["summary"]["validation"]["references"]["first_attribute"]
    last = old["summary"]["validation"]["references"]["last_attribute"]
    lines += ["", f"The v0.6 A checkpoint changed its normalized answer on only "
              f"{switch['changed_output']}/{switch['n']} question-switch pairs, while first/last-attribute "
              f"heuristics obtained {first}/{old['summary']['validation']['n']} and "
              f"{last}/{old['summary']['validation']['n']} individual answers. "
              "The new split therefore supports a question-target failure. Raw output, first-answer-token "
              "probability, entropy and prompt-token counts are in `v06_a_validation.json`. The mask test "
              "confirms prompt labels are ignored and answer labels retained; these observations alone do not "
              "prove which internal attention pattern caused the error.", "",
              "## Bounded training and performance", "",
              f"The five-step smoke lasted {result['budget']['smoke_seconds']:.2f} s; its conservative "
              f"per-arm projection was {result['budget']['estimated_seconds_per_arm_conservative']:.1f} s "
              f"against a {result['budget']['hard_cap_seconds_per_arm']} s hard cap. "
              "The three arms used the same original v0.3 checkpoint, tokenizer, seed, ordered sampled rows, "
              "fresh AdamW state and 240-step schedule. The curriculum moved from ordinary two-fact questions "
              "to stronger distractors while retaining single-fact and missing-information controls.", "",
              "| Arm | Task tokens | Prose tokens | Total tokens | Time | Tokens/s | Peak RSS MiB | Checkpoint MiB | EN loss | ID loss |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("a", "b", "c"):
        arm = result["arms"][name]
        train = arm["training"]
        lines.append(f"| {name} | {train['task_tokens']:,} | {train['prose_tokens']:,} | "
                     f"{train['processed_tokens']:,} | {train['duration_seconds']:.1f} s | "
                     f"{train['tokens_per_second']:.0f} | {train['peak_rss_bytes']/1048576:.0f} | "
                     f"{train['checkpoint_bytes']/1048576:.1f} | {arm['prose']['en']['loss']:.3f} | "
                     f"{arm['prose']['id']['loss']:.3f} |")
    lines += ["", "Processed input tokens are matched; the arms differ in model-pass shapes and "
              "number of supervised answer tokens, so this is token-matched rather than compute-matched.", "",
              "| Arm | Validation answer loss, step 1 | Step 120 | Step 240 | Median generation tokens/s | Model load time |", "|---|---:|---:|---:|---:|---:|"]
    if pair_coverage:
        lines.insert(lines.index("| Arm | Validation answer loss, step 1 | Step 120 | Step 240 | Median generation tokens/s | Model load time |"),
                     "A post-run pair-coverage audit found that replacing the last shuffled rows with prose "
                     "sometimes removed one member of a question pair. Within-batch partner coverage: " +
                     ", ".join(f"{label.upper()} {pair_coverage[label]['rows_with_partner_in_same_batch']}/"
                     f"{pair_coverage[label]['selected_question_pair_rows']}"
                     for label in ("a", "b", "c")) + ". This confounds the prose-ratio comparison; "
                     "the lower paired accuracy of mixed arms cannot be attributed to prose alone.")
        lines.insert(lines.index("| Arm | Validation answer loss, step 1 | Step 120 | Step 240 | Median generation tokens/s | Model load time |"), "")
    for name in ("a", "b", "c"):
        curve = {item["step"]: item["validation_answer_loss"] for item in result["arms"][name]["training"]["curve"]}
        prediction = candidates[name]
        lines.append(f"| {name} | {curve[1]:.3f} | {curve[120]:.3f} | {curve[240]:.3f} | "
                     f"{prediction['inference_tokens_per_second_median']:.1f} | "
                     f"{prediction['load_seconds']:.3f} s |")
    lines += ["", "Inference rates are medians over short greedy answer generations in this run, "
              "not a controlled comparison to the Qwen desktop backend. Checkpoint SHA-256 values "
              "and full learning curves are in each arm's `summary.json` and `train.jsonl`.", "",
              "## Held-out evaluation", "",
              "| Model | Validation | Question pairs | Fact-swap pairs | Strong distractors | Answerable | EN / ID validation |", "|---|---:|---:|---:|---:|---:|---|"]
    for name, value in candidates.items():
        s = value["summary"]
        lines.append(f"| {name} | {_score(s['validation'])} | {_pair(s['validation_question_pairs'])} | "
                     f"{_pair(s['validation_fact_pairs'])} | {_score(s['test_distractors'])} | "
                     f"{_score(s['validation_answerable'])} | {_score(s['validation_en'])} / "
                     f"{_score(s['validation_id'])} |")
    lines += ["", "The JSON files preserve every raw generation, token IDs, uncertainty interval, split "
              "score, error count, and first/last/unknown/most-common/lexical heuristic score. "
              "The lexical reference uses authored grammar and may exceed the student; it is a diagnostic control.", "",
              "| Held-out category | A | B | C |", "|---|---:|---:|---:|"]
    for split in ("test_id", "test_combinations", "test_names", "test_templates",
                  "test_distractors", "test_distractors_answerable", "test_distractors_missing"):
        lines.append("| " + split + " | " + " | ".join(_score(candidates[name]["summary"][split])
                                                       for name in ("a", "b", "c")) + " |")
    lines += ["", "| Validation reference | Correct / 523 |", "|---|---:|"]
    reference = baseline["summary"]["validation"]["references"]
    for name in ("always_unknown", "most_common", "first_attribute", "last_attribute", "lexical_extraction"):
        lines.append(f"| {name} | {reference[name]}/523 |")
    lines += ["", "Question-switch pair Wilson 95% intervals: " + ", ".join(
        f"{name.upper()} {candidates[name]['summary']['validation_question_pairs']['wilson_95'][0]:.3f}–"
        f"{candidates[name]['summary']['validation_question_pairs']['wilson_95'][1]:.3f}"
        for name in ("a", "b", "c")) + ". These intervals describe sampling uncertainty within "
        "the authored template population, not general-world language ability.", ""]
    if language_pairs:
        lines += ["| Model | English pairs correct / changed | Indonesian pairs correct / changed |",
                  "|---|---:|---:|"]
        for label in ("v06_a", "v06_b", "arm_a", "arm_b", "arm_c"):
            langs = language_pairs[label]
            lines.append(f"| {label} | {langs['en']['both_correct']}/100 / "
                         f"{langs['en']['changed_answer']}/100 | "
                         f"{langs['id']['both_correct']}/100 / {langs['id']['changed_answer']}/100 |")
        lines += ["", "These are 100 pairs per language on the frozen validation split. "
                  "`language_pair_audit.json` includes Wilson intervals. An answer change alone "
                  "does not count as a correct pair.", ""]
    lines += ["", "## Retention-first selection", ""]
    if literal:
        lines.insert(lines.index("## Retention-first selection"),
                     "Terminator-stripped literal answer counts on validation: " + ", ".join(
                         f"{name.upper()} {literal['results'][f'arm_{name}_validation_tests.json']['validation']['correct']}/" +
                         str(literal['results'][f'arm_{name}_validation_tests.json']['validation']['n'])
                         for name in ("a", "b", "c")) + ". The core evaluator's raw-string exact field includes the "
                     "generated end-of-document token; the separate literal audit removes only that token.")
        lines.insert(lines.index("## Retention-first selection"), "")
    for name, judgment in result["selection"]["judgments"].items():
        lines.append(f"- Arm {name}: {'eligible' if judgment['eligible'] else 'ineligible'}; "
                     f"first failed gate: {judgment['first_failure'] or 'none'}; "
                     f"English/Indonesian prose deltas: {judgment['prose_loss_increase']['en']:+.3f} / "
                     f"{judgment['prose_loss_increase']['id']:+.3f}; "
                     f"all failures: {', '.join(judgment['failures']) or 'none'}.")
    if result["confirmation"]:
        final = result["confirmation"]["summary"]
        lines += ["", f"Selected confirmation: {_score(final['confirmation'])} individual, "
                  f"{_pair(final['confirmation_question_pairs'])} question pairs, "
                  f"{_score(final['confirmation_distractor'])} distractors."]
    else:
        lines += ["", "No candidate passed validation eligibility; the sealed confirmation set was not evaluated."]
    lines += ["", "## Raw examples and reproducibility", ""]
    for name in ("a", "b", "c"):
        sample = next(row for row in candidates[name]["rows"] if row["question_pair_id"] and row["target"] == 0)
        mate = next(row for row in candidates[name]["rows"] if row["question_pair_id"] == sample["question_pair_id"] and row["target"] == 1)
        lines += [f"Arm {name}, same context: `{sample['prompt']}` → expected `{sample['expected']}`, "
                  f"raw `{sample['raw_output']}`; alternate question `{mate['prompt']}` → "
                  f"expected `{mate['expected']}`, raw `{mate['raw_output']}`.", ""]
    suites = result["regressions"]
    lines += ["Regression tests: " + ", ".join(f"{name} exit {item['exit_code']}" for name, item in suites.items()) + ".",
              "", "The unchanged v0.3 foundation, v0.6 checkpoints, frozen older evaluations and desktop "
              "default remain intact. Each new checkpoint is stored under this run and registered separately.", "",
              "From `experiments/evolution` in PowerShell:", "", "```powershell",
              "$py = 'C:\\Users\\Administrator\\Documents\\Codex\\2026-10-11\\project-build-my-own-ultra-efficient\\work\\tinylm-venv314\\Scripts\\python.exe'",
              "& $py -m pytest tests -q", "& $py -m src.v07_run", "```", "",
              "The controller refuses to rerun an existing ID. A reproduction must use a new versioned ID. "
              "Teacher sampling can vary even with fixed seed; requests and hashes are recorded. "
              "The training corpus uses authored templates rather than natural text, so held-out template "
              "transfer remains limited. A better next experiment would test question-conditioned extraction "
              "with more natural verified paraphrases and a stronger prose-retention objective, after measuring "
              "whether any eligible gain occurred here.", ""]
    target = ROOT / "reports" / f"{run_id}.md"
    if target.exists():
        raise FileExistsError(target)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


if __name__ == "__main__":
    import sys
    print(render(sys.argv[1]))
