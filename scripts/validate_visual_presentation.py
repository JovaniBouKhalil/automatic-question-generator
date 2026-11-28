"""Check that presentation charts and numeric callouts match their saved evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pptx import Presentation
from pypdf import PdfReader


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    provenance = read("presentation/visuals/figure_data.json")
    for source, expected in provenance["source_sha256"].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == expected, source
    rows = read("results/benchmark_test/summary.json")
    for name, values in provenance["data"]["benchmark"].items():
        metric, method = name.split("/")
        expected = [next(r[metric] for r in rows if r["language"] == lang and r["method"] == method)
                    for lang in ["en", "fr", "ar"]]
        assert values == expected, name
    science = provenance["data"]["science"]
    assert science["selected_trial"] == read("results/science_training/selection.json")["selected_trial"]
    assert len(science["validation_trials"]) == 8
    for trial in science["validation_trials"]:
        original = read(f"results/science_training/{trial['trial']}.json")
        assert all(original[key] == value for key, value in trial.items())
    for delta, filename in zip(science["paired_test_differences"],
                              ["results/science_evaluation_test/summary.json", "results/generalization_v1/science_summary.json"]):
        assert delta == read(filename)["paired_qa_answer_f1_difference_pp"]
        assert delta["ci95"][0] <= 0 <= delta["ci95"][1], "The slide's interval interpretation needs updating."
    deck = Presentation("presentation/QuestionForge.pptx")
    assert len(deck.slides) == len(PdfReader("presentation/QuestionForge.pdf").pages) == 12
    texts = ["\n".join(s.text for s in slide.shapes if s.has_text_frame) for slide in deck.slides]
    for row in read("results/verifier_stress/summary.json"):
        if row["condition"] == "unsupported_qualifier":
            count = round(row["n"] * row["automatic_acceptance_pct"] / 100)
            assert f"{count} / {row['n']}" in texts[8]
    parameters = read("artifacts/english_lora/training_manifest.json")
    fraction = 100*parameters["trainable_parameters"]/parameters["total_parameters"]
    assert f"{fraction:.2f}%" in texts[5]
    demo = read("results/quality/short_demo.json")["questions"][0]
    assert demo["question"] in texts[0] and demo["question"] in texts[11]
    assert "SAVED EXAMPLE" in texts[11]
    receipt = {"presentation_slides": 12, "pdf_pages": 12,
               "chart_sources_verified": len(provenance["source_sha256"]),
               "benchmark_series_verified": len(provenance["data"]["benchmark"]),
               "validation_trials_verified": 8, "paired_test_intervals_verified": 2,
               "verifier_control_counts_and_lora_fraction_match_sources": True,
               "saved_demo_matches_recorded_output": True,
               "model_or_prediction_changes": False,
               "interpretation": "Visual and numeric consistency checked; illustrative diagrams are not measured attention maps or question-quality scores."}
    Path("results/quality/presentation_visuals.json").write_bytes((json.dumps(receipt, indent=2)+'\n').encode("utf-8"))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
