"""Add the completed learning-mode path to a preserved, explicit presentation copy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pptx import Presentation

from scripts.extend_presentation import notes_frame
from scripts.science_training_slides import replace_text


def update(source, output):
    summaries = [json.loads(Path(f"results/learning_role_{name}_v1/summary.json").read_text(encoding="utf-8"))
                 for name in ["educational", "classroom"]]
    if not all(s["study_complete"] and not s["cases_with_execution_error"] for s in summaries):
        raise ValueError("Finish both paired re-edits before updating their presentation.")
    deck = Presentation(source)
    if len(deck.slides) != 12:
        raise ValueError("Expected the preserved 12-slide deck.")
    flow, conclusion = deck.slides[1], deck.slides[11]
    material = next(s for s in flow.shapes if s.has_text_frame and s.text.startswith("Input: educational passage"))
    replace_text(material, "Input: educational passage + optional targets/objective\n"
                 "Output: question + answer + source evidence + review signals\n"
                 "Final app: Qwen plans → T5 drafts → Qwen edits → QA checks")
    outcome = next(s for s in conclusion.shapes if s.has_text_frame
                   and s.text.startswith(("Science adaptation improved reference-wording agreement.", "Native T5 drafts + Qwen refinement")))
    replace_text(outcome, "Native T5 drafts + Qwen refinement + independent QA.\n"
                 "Held-out tests expose wording and coverage errors.\n"
                 "Short-file demo: inspect evidence, then export.")
    for shape in conclusion.shapes:
        if shape.has_text_frame and shape.text.startswith("Demo: "):
            replace_text(shape, "Demo: upload a short passage → create one question\n"
                         "Inspect the source and QA flags → export a worksheet")
        if shape.has_text_frame and shape.text.startswith("Code, sources, measured predictions"):
            replace_text(shape, "Code, sources, measured predictions and reproduction commands are included.\n"
                         "Project 05 · Very Advanced · eligible for up to +5 bonus, based on demonstrated evidence.")
    facts = sum(s["fixed_planned_facts"] for s in summaries)
    returned = sum(s["methods"]["role_hybrid"]["returned_questions"] for s in summaries)
    note = ("\n\nAnswer-role extension: T5/mT5/AraT5 remains the course-aligned encoder-decoder. "
            "Qwen3-4B-Instruct-2507 is a separate, untrained-here decoder-only planner/editor; "
            "the independent QA checker always runs in the final app, and is not a correctness guarantee. "
            f"A development re-edit holds {facts} targets/drafts fixed over 18 synthetic language/passage cases, "
            f"returning {returned} questions. This is not a fresh test or human quality score. "
            "Read docs/LEARNING_FOCUS.md, docs/ANSWER_ROLE_PROTOCOL.md and the paired comparison pages. "
            "The teacher chooses which questions enter exports; benchmark records are unchanged. "
            "Long documents are automatically sectioned; model calls use selected sections with visible coverage. "
            "The final app has one fixed workflow, with native unadapted drafts and answer-role refinement. "
            "Research alternatives are not separate quiz modes. Live demonstration: demo/short_passage_en.txt, "
            "one question initially; time it before requesting two. Prepared outputs must be identified as saved output. "
            "Bonus source: instructor's NLP_29_Projects_Bonus_Grades.pdf, pp. 1–2. Project 05 is Very Advanced: "
            "0 to +5 added after the normal 100-point rubric; maximum raw 105, possibly capped for recording. "
            "The bonus is not automatic and CPU/free-computing scope still applies.")
    for slide in [flow, conclusion]:
        frame = notes_frame(slide)
        frame.text = frame.text.split("\n\nAnswer-role extension:")[0] + note
    audit = Path("results/generalization_v1/science_summary.json")
    if audit.exists():
        summary = json.loads(audit.read_text(encoding="utf-8"))
        original, adapted = (summary["methods"][name] for name in ["original_t5", "selected_t5"])
        frame = notes_frame(deck.slides[10])
        marker = "\n\nAdditional unused-data audit:"
        frame.text = frame.text.split(marker)[0] + (
            marker + f" 50 additional SciQ pairs: BLEU {original['bleu']:.2f} → {adapted['bleu']:.2f}; "
            f"QA answer F1 {original['answer_f1']:.2f} → {adapted['answer_f1']:.2f}. "
            f"Paired QA interval: {summary['paired_qa_answer_f1_difference_pp']['ci95']}. "
            "These are mixed results on a different sample, not established general question-quality gains. "
            "The final app retains native unadapted T5 drafts. See docs/GENERALIZATION_RESULTS.md.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    deck.save(output)
    outline = output.parent / "slide_notes.json"
    if outline.exists():
        rows = json.loads(outline.read_text(encoding="utf-8"))
        for row in rows:
            row["notes"] = notes_frame(deck.slides[row["slide"] - 1]).text
        outline.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Updated the final workflow, short demo and conditional bonus in the 12-slide copy:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    update(args.source, args.output)


if __name__ == "__main__":
    main()
