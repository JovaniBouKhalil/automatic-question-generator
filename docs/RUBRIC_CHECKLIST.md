# Rubric evidence checklist

This maps the supplied 100-point rubric to concrete artifacts. It is not a grade guarantee.

The instructor's `NLP_29_Projects_Bonus_Grades.pdf` classifies **05 — Automatic Question
Generation** as **Very Advanced**, eligible for **0 to +5 bonus points** after the normal
100-point assessment. The bonus depends on demonstrated technical completion and evidence;
it is not automatically earned by selecting the topic. The maximum raw score is 105/100,
subject to the university's recording cap. The same feasible CPU/free-computing scope remains.

| Criterion | Points | Evidence |
|---|---:|---|
| Dataset suitability, sources, exploration, splits | 15 | Sources/licenses and manifests; exact span checks; near-duplicate/title audit; article-isolated sensitivity; expanded SQuAD/NewsQuAD-fr/TyDiQA+ARCD splits; SciQ science curriculum with full raw held-out passage/question protection |
| Baseline and advanced models, justification, comments | 25 | Transparent baseline; native T5/mT5/AraT5; three larger-data LoRA adapters; native Arabic target-format audit; answer-preserving cropping; exact training-source snapshots; course-facing notebook |
| Configuration, variations, fair comparison, reproducibility | 20 | Baseline/greedy/beam; original LoRA, three seeds and article sensitivity; larger 600/256/512-update runs; 21 original generation experiments; eight equal-budget SciQ trials varying learning rate/rank/dropout; validation-only selection; snapshots/hashes, exposure counts and recorded limitations of resume |
| Suitable metrics, figures, failures, interpretation | 20 | chrF++, BLEU, Unicode ROUGE-L, QA F1/EM; intervals/seed dispersion; mixed outcomes preserved; SciQ reserved-test results; 18 fixed-target and nine additional-topic source inspections with regressions; original 54-item and 36-item blinded booklets (human ratings pending) |
| Project-specific advanced component | 10 | Independent QA/relevance and review rules; 720 two-verifier controls; source-ID planning and T5-draft/4B editing; 12-response role pilot and failed three-response Arabic probe; teacher wording revisions clear stale QA and retain provenance; no claim that exact spans or QA establish educational value |
| Slides, working demonstration, technical Q&A | 10 | 12-slide PPTX/PDF with science search and learning path; one final Qwen/T5/QA app with editable selected exports; adapter/decoding research comparisons; 11 executed code cells; defense guide; 126 regular and 16 real-model integration checks passed with no skips |

Before submission: annotate a representative sample as a human, personalize the slides, run the
demo in each language, and confirm you can explain every model/input/metric choice. The rubric
requires no standalone technical report. Multilingual support is an extension; experimental
rigor and your understanding remain essential.

The classroom follow-up adds generic layout/answer-scope repairs and a frozen audit
of 12 unused human-authored multilingual paragraphs plus 50 additional SciQ pairs.
The protocol, source/data hashes, all omissions and source-linked failure observations
are retained. [Findings](GENERALIZATION_RESULTS.md) show why improved overlap scores
alone do not demonstrate better questions; test results did not select new weights.

The final app exposes a single fixed Qwen/T5/QA workflow. Historical baselines,
adapters, verifiers and decoding variants remain reproducible research comparisons.
See [the final app configuration](FINAL_WORKFLOW.md); consolidation does not change
the trained weights or the recorded quality results.
