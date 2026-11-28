"""Build editable explanation diagrams and plots from the saved experiment records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from scripts.build_presentation import CREAM, GOLD, GRAY, GREEN, INK, color, ensure_destination_closed
from scripts.extend_presentation import notes_frame

ROOT = Path(__file__).resolve().parents[1]
PALE, WHITE, RED, ROSE, BLUE = "E9EEE6", "FFFFFF", "A64C42", "F3E7E2", "587386"
TITLES = ["From passage to practice.", "One workflow. Six visible steps.",
          "Three languages. Documented data.", "Keep paragraph groups together.",
          "Same fact. Different question writers.", "Inside T5: attention and LoRA.",
          "Change one setting. Keep inputs fixed.", "Better overlap. Mixed answer recovery.",
          "The checker can accept a bad premise.", "Separate model errors from judge errors.",
          "Validation selects. Test data checks.", "Show the question. Show the evidence."]
SUBTITLES = ["Automatic question generation with source evidence and independent checks.",
             "Qwen plans and refines; native T5 writes the inspectable first draft.",
             "Main human-annotated benchmarks; exact source and subset counts are documented.",
             "Learn with training data, choose with validation, evaluate on reserved test data.",
             "A saved benchmark example illustrates the controlled baseline comparison.",
             "The native encoder–decoder generates questions; adapters update only a small parameter subset.",
             "Baseline, greedy and beam-4 generation receive identical passages and target answers.",
             "Main public benchmark: 40 paragraphs per language, same examples for each method.",
             "Constructed unsupported-location probes diagnose the limits of QA agreement.",
             "Three source-inspected failures explain what an automatic score cannot tell us.",
             "Eight SciQ configurations; later unused-data results remain mixed.",
             "A short live example, transparent review and exportable classroom materials."]


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def text(slide, value, x, y, w, h, size=20, fill=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(.02)
    frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(str(value).split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text, p.alignment = line, align
        p.space_after, p.line_spacing = Pt(5), 1.12
        p.font.name, p.font.size, p.font.bold = "Arial", Pt(size), bold
        p.font.color.rgb = color(fill)
        if sum("\u0621" <= c <= "\u064a" for c in line) > len(line) / 3:
            p.alignment = PP_ALIGN.RIGHT
            p._p.get_or_add_pPr().set("rtl", "1")
    return box


def rect(slide, x, y, w, h, fill=PALE, edge=None, rounded=True):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = color(fill)
    if edge:
        box.line.color.rgb = color(edge)
        box.line.width = Pt(1)
    else:
        box.line.fill.background()
    if rounded:
        box.adjustments[0] = .08
    return box


def tag(slide, label, x, y, w, fill=GREEN, size=14):
    rect(slide, x, y, w, .37, fill)
    text(slide, label, x+.04, y+.06, w-.08, .27, size, WHITE, True, PP_ALIGN.CENTER)


def arrow(slide, x1, y1, x2, y2, fill=GOLD, width=2):
    shape = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    shape.line.color.rgb, shape.line.width = color(fill), Pt(width)
    end = OxmlElement("a:tailEnd")
    end.set("type", "triangle")
    shape.line._get_or_add_ln().append(end)


def page(slide, number):
    for shape in list(slide.shapes):
        slide.shapes._spTree.remove(shape._element)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(CREAM)
    slide.name = f"QuestionForge-visual-{number:02d}"
    text(slide, "QUESTIONFORGE  /  NLP PROJECT 05", .55, .25, 11, .3, 10, GRAY, True)
    text(slide, TITLES[number-1], .6, .85, 12.1, .9, 31, INK, True)
    text(slide, SUBTITLES[number-1], .65, 1.78, 12, .5, 15, GRAY)
    text(slide, f"English · Français · العربية     |     {number:02d}", .65, 7.12, 12, .25, 10, GRAY)


def benchmark_figure(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = read("results/benchmark_test/summary.json")
    methods, labels, colors = ["baseline", "greedy", "beam4"], ["Template", "T5 greedy", "T5 beam 4"], ["#8F9E93", "#B68943", "#205C4A"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.85), constrained_layout=True)
    fig.patch.set_facecolor("#" + CREAM)
    plotted = {}
    for ax, metric, title in zip(axes, ["rouge_l", "answer_f1"], ["Reference wording · ROUGE-L", "Answer recovery · QA token F1"]):
        ax.set_facecolor("#" + CREAM)
        for i, (method, label, shade) in enumerate(zip(methods, labels, colors)):
            chosen = [next(r for r in rows if r["language"] == lang and r["method"] == method) for lang in ["en", "fr", "ar"]]
            values = [r[metric] for r in chosen]
            plotted[f"{metric}/{method}"] = values
            errors = None
            if metric == "answer_f1":
                ci = [r["answer_f1_ci95"] for r in chosen]
                errors = np.array([[v-c[0] for v, c in zip(values, ci)], [c[1]-v for v, c in zip(values, ci)]])
            ax.bar(np.arange(3)+(i-1)*.25, values, .23, color=shade, label=label,
                   yerr=errors, error_kw={"elinewidth": 1, "capsize": 2, "alpha": .75})
        ax.set(title=title, ylim=(0, 103))
        ax.set_xticks(range(3), ["English", "French", "Arabic"])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(labelsize=12, length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D7DED4")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.title.set_fontsize(16)
    axes[0].legend(frameon=False, fontsize=11, loc="upper left")
    for extension in ["png", "pdf"]:
        fig.savefig(folder / f"benchmark_readable.{extension}", dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)
    return plotted


def science_figure(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "results/science_training").glob("lr*.json"))]
    selected = read("results/science_training/selection.json")["selected_trial"]
    fig = plt.figure(figsize=(12, 3.7), constrained_layout=True)
    fig.patch.set_facecolor("#" + CREAM)
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 2.1])
    low, high = min(t["best_dev_loss"] for t in trials), max(t["best_dev_loss"] for t in trials)
    for i, dropout in enumerate([.05, .15]):
        ax = fig.add_subplot(grid[i])
        group = [[next(t for t in trials if t["dropout"] == dropout and t["rank"] == rank and t["learning_rate"] == lr)
                  for lr in [1e-4, 3e-4]] for rank in [8, 16]]
        values = np.array([[t["best_dev_loss"] for t in row] for row in group])
        ax.imshow(values, cmap="YlGn_r", vmin=low, vmax=high)
        for y, row in enumerate(group):
            for x, trial in enumerate(row):
                suffix = "\nselected" if trial["trial"] == selected else ""
                ax.text(x, y, f"{trial['best_dev_loss']:.3f}{suffix}", ha="center", va="center", fontsize=12,
                        color="white" if trial["best_dev_loss"] < low+(high-low)*.4 else "#173C3B")
        ax.set_xticks([0, 1], ["1e−4", "3e−4"], fontsize=11)
        ax.set_yticks([0, 1], ["r=8", "r=16"], fontsize=11)
        ax.set(title=f"Dropout {dropout:.2f}", xlabel="Learning rate")
        ax.title.set_fontsize(14)
        ax.tick_params(length=0)
    ax = fig.add_subplot(grid[2])
    samples = [read("results/science_evaluation_test/summary.json"), read("results/generalization_v1/science_summary.json")]
    deltas = [s["paired_qa_answer_f1_difference_pp"] for s in samples]
    for y, d, shade in zip([1, 0], deltas, ["#205C4A", "#B68943"]):
        ax.errorbar(d["mean"], y, xerr=[[d["mean"]-d["ci95"][0]], [d["ci95"][1]-d["mean"]]],
                    fmt="o", markersize=8, capsize=5, color=shade, linewidth=2)
    ax.axvline(0, color="#83978A", linestyle="--", linewidth=1)
    ax.set_yticks([1, 0], ["200 reserved", "50 additional"], fontsize=12)
    ax.set(ylim=(-.6, 1.6), xlabel="QA recovery change · percentage points", title="Test: 95% paired intervals")
    ax.set_facecolor("#"+CREAM)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, labelsize=11)
    ax.title.set_fontsize(15)
    for extension in ["png", "pdf"]:
        fig.savefig(folder / f"validation_and_test.{extension}", dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {"validation_trials": [{k: t[k] for k in ["trial", "learning_rate", "rank", "dropout", "best_dev_loss"]} for t in trials],
            "selected_trial": selected, "paired_test_differences": deltas}


def slide_1(s, data):
    q = data["demo"]["questions"][0]
    text(s, "Read.\nQuestion.\nUnderstand.", .8, 2.55, 5.2, 2.65, 41, GREEN, True)
    for i, lang in enumerate(["English", "Français", "العربية"]):
        tag(s, lang, .85+i*1.62, 5.65, 1.4, GREEN if i != 1 else GOLD)
    text(s, "One local workflow · source evidence · editable exports", .85, 6.3, 11.6, .35, 16, GRAY)
    rect(s, 6.3, 2.6, 6.15, 1.6, WHITE, "D6DFD3")
    tag(s, "SOURCE", 6.55, 2.8, 1.2, BLUE, 12)
    box = text(s, q["evidence"], 6.55, 3.3, 5.6, .75, 21)
    paragraph = box.text_frame.paragraphs[0]
    paragraph.clear()
    start = q["evidence"].index(q["answer"])
    for part, emphasis in [(q["evidence"][:start], False), (q["answer"], True),
                           (q["evidence"][start+len(q["answer"]):], False)]:
        run = paragraph.add_run()
        run.text, run.font.bold = part, emphasis
        run.font.color.rgb = color(GREEN if emphasis else INK)
    arrow(s, 9.35, 4.26, 9.35, 4.65)
    rect(s, 6.3, 4.75, 6.15, 1.45, PALE)
    text(s, q["question"], 6.55, 4.94, 5.6, .75, 22, GREEN, True)
    text(s, "Saved example · inspect the answer and evidence", 6.55, 5.82, 5.65, .3, 13, GRAY)


def slide_2(s, data):
    positions = [(.7, 2.6), (4.9, 2.6), (9.1, 2.6), (9.1, 4.75), (4.9, 4.75), (.7, 4.75)]
    names = [("Read the passage", "Text / PDF + optional objective"), ("Select source facts", "Qwen 4B planner"),
             ("Generate drafts", "Native T5 / mT5 / AraT5"), ("Refine the wording", "The same Qwen 4B editor"),
             ("Check answer recovery", "Independent extractive QA"), ("Review and export", "Evidence, edits and worksheets")]
    for i, ((x, y), (name, detail)) in enumerate(zip(positions, names), 1):
        rect(s, x, y, 3.5, 1.35, GREEN if i in [2, 4] else PALE)
        shade = WHITE if i in [2, 4] else INK
        text(s, f"0{i}", x+.17, y+.13, .55, .4, 23, shade, True)
        text(s, name, x+.8, y+.18, 2.5, .6, 19, shade, True)
        text(s, detail, x+.18, y+.91, 3.13, .35, 13, shade)
    for a, b in [(0, 1), (1, 2)]:
        x, y = positions[a]
        arrow(s, x+3.6, y+.66, positions[b][0]-.12, y+.66)
    arrow(s, 10.85, 4.07, 10.85, 4.61)
    for a, b in [(3, 4), (4, 5)]:
        arrow(s, positions[a][0]-.1, 5.42, positions[b][0]+3.62, 5.42)
    text(s, "Every step is sequential. QA flags support review; they do not certify correctness.", .85, 6.45, 11.9, .35, 16, GRAY)


def slide_3(s, data):
    names = {"en": ("English", "SQuAD", "Wikipedia"), "fr": ("French", "NewsQuAD-fr", "News"), "ar": ("Arabic", "ARCD", "Wikipedia")}
    for i, lang in enumerate(["en", "fr", "ar"]):
        x, info = .7+i*4.2, data["manifest"]["datasets"][lang]
        name, dataset, domain = names[lang]
        counts = info["selected_counts"]
        rect(s, x, 2.6, 3.5, 3.45, WHITE, "D6DFD3")
        tag(s, lang.upper(), x+.18, 2.8, .7, GREEN, 13)
        text(s, name, x+1.05, 2.81, 2.2, .4, 21, INK, True)
        text(s, dataset, x+.2, 3.4, 3.0, .4, 23, GREEN, True)
        text(s, f"{domain} · human QA pairs", x+.2, 3.93, 3.0, .35, 13, GRAY)
        raw = info["raw_counts"]
        text(s, f"Source: {raw['train']:,} train / {raw['test']:,} eval", x+.2, 4.28, 3.05, .21, 10, GRAY)
        total, offset = sum(counts[k] for k in ["train", "dev", "test"]), x+.2
        for key, shade in [("train", GREEN), ("dev", GOLD), ("test", BLUE)]:
            width = 3.08*counts[key]/total
            rect(s, offset, 4.52, width, .28, shade, rounded=False)
            offset += width
        text(s, f"{counts['train']} / {counts['dev']} / {counts['test']}", x+.2, 4.99, 3.0, .45, 23, INK, True)
        text(s, "Train / validation / test", x+.2, 5.5, 3.0, .3, 13, GRAY)
    text(s, "Synthetic classroom supplement: 15 topics × 3 languages × 2 questions = 90", .85, 6.25, 11.9, .4, 18, GREEN, True)
    text(s, "Split bars show proportions within each language; domains and checkpoints differ.", .85, 6.72, 11.9, .25, 12, GRAY)


def slide_4(s, data):
    for i, (name, purpose, shade) in enumerate([("TRAIN", "Learn weights", GREEN), ("VALIDATION", "Choose settings", GOLD), ("TEST", "Final evaluation", BLUE)]):
        y = 2.55+i*1.32
        rect(s, .8, y, 4.6, .95, WHITE, "D6DFD3")
        text(s, f"Paragraph {chr(65+i)}", 1, y+.16, 2.15, .4, 20, INK, True)
        for j in range(3):
            tag(s, f"Q{j+1}", 3.14+j*.65, y+.29, .5, shade, 10)
        arrow(s, 5.6, y+.48, 7.05, y+.48)
        rect(s, 7.25, y, 4.85, .95, shade)
        text(s, name, 7.5, y+.15, 2.3, .32, 17, WHITE, True)
        text(s, purpose, 9.55, y+.31, 2.35, .4, 16, WHITE)
    text(s, "Illustration: questions from one paragraph stay in the same partition.", .85, 6.48, 11.9, .32, 17, GREEN, True)
    text(s, "Exact normalized paragraphs are protected; related articles and upstream checkpoint exposure remain limitations.", .85, 6.88, 11.9, .22, 10, GRAY)


def slide_5(s, data):
    row = data["example"]
    rect(s, .75, 2.5, 11.85, 1.18, PALE)
    text(s, "SOURCE FACT", .95, 2.65, 1.6, .3, 12, GRAY, True)
    text(s, row["evidence"], 2.7, 2.66, 9.5, .8, 18)
    tag(s, "TARGET", .95, 3.93, 1.1, GOLD, 12)
    text(s, row["answer"], 2.3, 3.93, 9.7, .4, 21, GREEN, True)
    for x, name, q, shade in [(.8, "TEMPLATE BASELINE", data["baseline_example"]["question"], GRAY),
                               (6.95, "NATIVE T5 · BEAM 4", row["question"], GREEN)]:
        rect(s, x, 4.55, 5.55, 1.86, WHITE, "D6DFD3")
        text(s, name, x+.2, 4.74, 5.1, .3, 13, shade, True)
        text(s, q, x+.2, 5.18, 5.1, 1.06, 18, shade)
    text(s, "Illustrative saved example; average performance comes from the complete test set.", .85, 6.55, 11.8, .35, 15, GRAY)


def slide_6(s, data):
    tag(s, "Passage + target", .8, 2.5, 2.5, BLUE)
    arrow(s, 3.5, 2.7, 4.3, 2.7)
    for x, name, labels in [(4.5, "ENCODER", ["Self-attention", "Feed-forward"]),
                            (9.15, "DECODER", ["Causal self-attention", "Cross-attention", "Feed-forward"])]:
        rect(s, x, 2.5, 3.3, 2.25, PALE)
        text(s, name, x+.2, 2.68, 2.9, .32, 16, GREEN, True)
        for j, label in enumerate(labels):
            rect(s, x+.2, 3.2+j*.45, 2.9, .36, WHITE)
            text(s, label, x+.26, 3.26+j*.45, 2.75, .26, 12)
    arrow(s, 7.88, 3.83, 9.02, 3.83)
    text(s, "Encoder states", 7.83, 3.08, 1.2, .55, 12, GRAY, align=PP_ALIGN.CENTER)
    arrow(s, 10.78, 4.83, 10.78, 5.25)
    for i, token in enumerate(["What", "does", "…", "?"]):
        tag(s, token, 9.1+i*.87, 5.4, .72, GREEN, 12)
    rect(s, .8, 4.2, 2.5, 1.68, WHITE, "D6DFD3")
    text(s, "LoRA branch", 1, 4.36, 2.1, .3, 17, GREEN, True)
    text(s, "W + (α/r)·B·A", 1, 4.72, 2.1, .3, 13, GRAY)
    tag(s, "A", 1.05, 5.03, .7, GOLD)
    arrow(s, 1.85, 5.22, 2.1, 5.22)
    tag(s, "B", 2.2, 5.03, .7, GOLD)
    params = data["training"]
    fraction = 100*params["trainable_parameters"]/params["total_parameters"]
    text(s, f"{fraction:.2f}%", 4.5, 5.2, 3.1, .65, 34, GREEN, True)
    text(s, "parameters trained in the original English LoRA control", 4.5, 5.95, 7.8, .4, 17, GRAY)
    text(s, f"{params['trainable_parameters']:,} / {params['total_parameters']:,} · backbone frozen · rank 8", .85, 6.6, 11.8, .3, 15, GRAY)


def slide_7(s, data):
    tag(s, "SAME PASSAGE + SAME TARGET ANSWER", 2.25, 2.48, 8.7, BLUE, 17)
    for i, (name, line1, line2, shade) in enumerate([("Template", "WH source rewrite", "No learned parameters", GRAY),
                                                   ("T5 greedy", "1 decoding beam", "Sampling off", GOLD),
                                                   ("T5 beam search", "4 decoding beams", "Same checkpoint", GREEN)]):
        x = .8+i*4.2
        arrow(s, 6.6, 3.03, x+1.75, 3.47, shade)
        rect(s, x, 3.6, 3.5, 1.55, WHITE, "D6DFD3")
        text(s, name, x+.2, 3.8, 3.1, .4, 23, shade, True)
        text(s, line1+"\n"+line2, x+.2, 4.39, 3.1, .65, 16)
    text(s, "Compare: BLEU · chrF++ · ROUGE-L · independent QA F1/EM", .9, 5.73, 11.7, .5, 22, GREEN, True)
    text(s, "384 input / 64 output tokens · CPU float32 · seed 42 · 1,000 paragraph bootstrap resamples", .9, 6.45, 11.7, .45, 15, GRAY)


def slide_8(s, data):
    s.shapes.add_picture(str(data["folder"] / "benchmark_readable.png"), Inches(.7), Inches(2.5), width=Inches(11.95))
    text(s, "QA error bars: 95% paragraph-bootstrap intervals. QA recovery is not question correctness.", .85, 6.64, 11.9, .3, 13, GRAY)


def slide_9(s, data):
    rows = {r["language"]: r for r in data["stress"] if r["condition"] == "unsupported_qualifier"}
    for i, language in enumerate(["en", "fr", "ar"]):
        row, x = rows[language], .8+i*4.2
        accepted = round(row["n"]*row["automatic_acceptance_pct"]/100)
        rect(s, x, 2.57, 3.5, 3.35, WHITE, "D6DFD3")
        text(s, LANG_NAMES[language], x+.22, 2.83, 3.1, .4, 24, INK, True)
        for cell in range(row["n"]):
            rect(s, x+.27+(cell % 8)*.36, 3.55+(cell//8)*.36, .27, .27,
                 RED if cell < accepted else "DCE4D8", rounded=False)
        text(s, f"{accepted} / {row['n']}", x+.23, 4.87, 3.0, .52, 30, RED, True)
        text(s, "unsupported questions passed", x+.23, 5.47, 3.1, .3, 13, GRAY)
    rect(s, .86, 6.28, .18, .18, RED, rounded=False)
    text(s, "Red = passed despite an unsupported 'on Mars' qualifier. This is a constructed probe, not a real-world error rate.", 1.18, 6.21, 11.3, .57, 15, GRAY)


def slide_10(s, data):
    ids = ["en:572a07c11d046914007796d8", "fr:2739", "ar:550131195698"]
    explanations = [("GENERATOR", "WHY → HOW", "Purpose confused with method"),
                    ("GENERATOR", "ROLE CHANGED", "Helper confused with attacked party"),
                    ("QA CHECKER", "WRONG ENTITY", "Exact reference question, wrong recovered answer")]
    for i, (identifier, (kind, flag, meaning)) in enumerate(zip(ids, explanations)):
        row = next(r for r in data["predictions"] if r["id"] == identifier and r["method"] == "beam4")
        y = 2.48+i*1.38
        rect(s, .75, y, 11.9, 1.2, WHITE, "D6DFD3")
        tag(s, row["language"].upper(), .93, y+.13, .56, GREEN, 11)
        text(s, kind, 1.64, y+.16, 1.3, .3, 11, GRAY, True)
        text(s, row["question"], 3.02, y+.13, 6.9, .49, 17, INK, True)
        target = f"Target: {row['answer']}  |  QA: {row.get('qa_answer', '')}"
        text(s, target, 3.02, y+.72, 7.02, .32, 12, GRAY)
        tag(s, flag, 10.35, y+.16, 2.04, RED, 11)
        text(s, meaning, .96, y+.66, 1.8, .44, 11, GRAY)


def slide_11(s, data):
    tag(s, "VALIDATION LOSS · LOWER IS BETTER", .9, 2.45, 5.6, BLUE, 13)
    tag(s, "TEST QA CHANGE · INTERVALS INCLUDE ZERO", 7.05, 2.45, 5.4, GREEN, 12)
    s.shapes.add_picture(str(data["folder"] / "validation_and_test.png"), Inches(.75), Inches(3.0), width=Inches(11.9))
    text(s, "The loss-selected adapter does not establish a general question-quality improvement.", .85, 6.72, 11.9, .3, 16, GREEN, True)


def slide_12(s, data):
    q = data["demo"]["questions"][0]
    for i, (name, detail) in enumerate([("GENERATE", "One short file · one question"),
                                       ("INSPECT", "Read the source and QA flags"),
                                       ("EXPORT", "Worksheet and answer key")]):
        x = .8+i*4.2
        rect(s, x, 2.55, 3.5, 1.15, GREEN if i == 0 else PALE)
        shade = WHITE if i == 0 else GREEN
        text(s, name, x+.2, 2.75, 3.1, .35, 22, shade, True)
        text(s, detail, x+.2, 3.28, 3.1, .28, 13, shade)
    rect(s, .85, 4.17, 11.6, 1.45, WHITE, "D6DFD3")
    tag(s, "SAVED EXAMPLE", 1.05, 4.36, 1.85, BLUE, 11)
    text(s, q["question"], 3.2, 4.35, 8.7, .5, 24, GREEN, True)
    text(s, "Answer: " + q["answer"], 3.2, 5.02, 8.7, .35, 18)
    text(s, "One local workflow · English / French / Arabic · human quality ratings pending", .95, 5.99, 11.7, .4, 18, GRAY)
    text(s, f"Recorded one-question demo: {data['demo']['application_generation_and_check_seconds']:.0f} s, including loading and QA. Rehearse on the presentation computer.", .95, 6.58, 11.7, .33, 13, GRAY)


LANG_NAMES = {"en": "English", "fr": "French", "ar": "Arabic"}


def update(source, output):
    folder = ROOT / "presentation/visuals"
    folder.mkdir(parents=True, exist_ok=True)
    predictions = [json.loads(line) for line in (ROOT / "results/benchmark_test/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    data = {"folder": folder, "manifest": read("results/data/manifest.json"), "predictions": predictions,
            "training": read("artifacts/english_lora/training_manifest.json"),
            "demo": read("results/quality/short_demo.json"), "stress": read("results/verifier_stress/summary.json")}
    for method, name in [("beam4", "example"), ("baseline", "baseline_example")]:
        data[name] = next(r for r in predictions if r["id"] == "en:57114667a58dae1900cd6d80" and r["method"] == method)
    chart_data = {"benchmark": benchmark_figure(folder), "science": science_figure(folder)}
    sources = ["results/benchmark_test/summary.json", "results/benchmark_test/predictions.jsonl",
               "results/data/manifest.json", "results/verifier_stress/summary.json", "results/science_training/selection.json",
               "artifacts/english_lora/training_manifest.json", "results/quality/short_demo.json",
               "results/science_evaluation_test/summary.json", "results/generalization_v1/science_summary.json"]
    sources += [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted((ROOT / "results/science_training").glob("lr*.json"))]
    provenance = {"scope": "Visual representations of saved results; no new experiments or model changes.",
                  "data": chart_data, "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}}
    (folder / "figure_data.json").write_bytes((json.dumps(provenance, indent=2)+'\n').encode("utf-8"))
    deck = Presentation(source)
    assert len(deck.slides) == 12
    renderers = [slide_1, slide_2, slide_3, slide_4, slide_5, slide_6, slide_7, slide_8, slide_9, slide_10, slide_11, slide_12]
    for i, (slide, renderer) in enumerate(zip(deck.slides, renderers), 1):
        page(slide, i)
        renderer(slide, data)
        frame = notes_frame(slide)
        marker = "\n\nVisual presentation:"
        frame.text = frame.text.split(marker)[0] + marker + (
            " Diagrams are editable explanatory illustrations, not measured attention weights. "
            "Charts read saved experiment records; figure_data.json records values and source hashes. "
            "The saved solar-panel example is a synthetic development/demo case, not held-out quality evidence. "
            "The project remains Topic 05, eligible for 0 to +5 under the instructor's conditional bonus policy. "
            "The same 100-point rubric and technical demonstration requirements apply.")
    deck.save(output)
    outline = [{"slide": i, "title": TITLES[i-1], "subtitle": SUBTITLES[i-1], "notes": notes_frame(slide).text}
               for i, slide in enumerate(deck.slides, 1)]
    Path(output).with_name("slide_notes.json").write_text(json.dumps(outline, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Built 12 visual slides with native diagrams, saved examples and measured charts:", output)


def contact_sheet():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    directory = ROOT / "presentation/preview"
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), facecolor="#"+CREAM)
    for i, ax in enumerate(axes.flat, 1):
        ax.imshow(mpimg.imread(directory / f"Slide{i}.PNG"))
        ax.axis("off")
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01, wspace=.035, hspace=.035)
    fig.savefig(directory / "contact-sheet.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Refreshed the 12-slide contact sheet.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contact-sheet", action="store_true")
    args = parser.parse_args()
    if args.contact_sheet:
        contact_sheet()
    else:
        ensure_destination_closed()
        path = ROOT / "presentation/QuestionForge.pptx"
        update(path, path)


if __name__ == "__main__":
    main()
