# Short demonstration files

Use `short_passage_en.txt` for the live demonstration. French and Arabic counterparts
are included for language coverage. These are synthetic demonstration passages, not
new training data or independent test evidence.

1. Start the final app and select the matching language.
2. Upload the text file and select **one question** initially.
3. Leave target answers blank. Optionally enter **Understand each component's function**
   as the learning objective.
4. Generate, inspect the wording/answer/source evidence and QA review flags, then export.

Use two questions only if rehearsal timing permits. The same Qwen/T5/QA workflow
remains active; a shorter passage reduces work but does not guarantee a particular
latency. Record your rehearsal time. Clearly identify any prepared output shown during
the presentation as saved output rather than live generation.

The recorded English run requested one question and took about **107 seconds**, including
model loading and answerability checking. It asked what a solar panel converts light into,
with the source answer **electrical energy**. Inspect `results/quality/short_demo.json`
for the actual generation metadata. The HTML files are saved outputs for this example.
