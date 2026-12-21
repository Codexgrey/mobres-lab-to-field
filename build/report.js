// builds the cmpe545 term project report (.docx) from results.json and the notebook figures
// usage: node report.js <results.json> <figdir> <out.docx>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, PageBreak, ExternalHyperlink, Footer, PageNumber, TableOfContents,
  LevelFormat,
} = require("docx");

const [, , resPath, figDir, outPath] = process.argv;
const R = JSON.parse(fs.readFileSync(resPath, "utf8"));
const M = R.models;
const FONT = "Calibri";
const TEXT = fs.existsSync(path.join(__dirname, "text.json")) ? JSON.parse(fs.readFileSync(path.join(__dirname, "text.json"), "utf8")) : {};
// placeholder tokens (e.g. RESULT_SENTENCE_GAP) are replaced by the final prose in text.json
const fill = (t) => t.replace(/[A-Z][A-Z0-9_]{6,}/g, (k) => (TEXT[k] !== undefined ? TEXT[k] : k));
const pct = (x, d = 1) => (x === undefined || x === null ? "n/a" : (100 * x).toFixed(d) + "%");
const ci = (c) => `${pct(c[0])} to ${pct(c[1])}`;
const has = (n) => M[n] !== undefined;
const FT = R.finetune_summary || {};
// python writes 1.0 as "1.0", javascript as "1"
const fkey = (base, frac) => `${base}|${Number.isInteger(frac) ? frac.toFixed(1) : frac}`;
const ftv = (base, frac, k = "pd_test") => (FT[fkey(base, frac)] ? FT[fkey(base, frac)][k] : null);
const fmtFt = (v) => (v ? `${pct(v[0])} ± ${pct(v[1])}` : "n/a");

// ---------- building blocks ----------
// spacing: body line height 1.5 (line 360); sections (h2) open with ~2 blank lines (before 660 + previous after 140),
// subsections (h3) with ~1 blank line (before 260 + 140). a blank line at 11pt and 1.5 spacing is about 400 twips
// keywords and abbreviations are bolded, dataset and model names italicised, wherever they appear in body text
const KEY_BOLD = ["Grad-CAM", "tf.data", "TensorFlow", "Keras", "tf_keras", "CNN", "GPU", "T4", "ReLU", "CI", "CIs", "FT", "B0", "V1a", "V1b", "V2", "RQ1", "RQ2", "RQ3", "RQ4", "macro-F1", "top-5", "Top-5", "Adam",
  "mixed-precision", "mixed precision", "domain randomisation", "domain randomization", "domain shift", "shortcut learning", "shortcuts", "shortcut", "background swap", "background swapping", "background-swap",
  "bootstrap", "paired bootstrap", "fine-tuning", "fine-tuned", "augmentation", "leaf mask", "leaf masks", "ablation", "multitask", "batch normalisation", "residual", "transfer learning", "checkpoint", "Colab"];
const KEY_ITAL = ["PlantVillage", "PlantDoc", "Mob-Res", "MobileNetV2", "ImageNet"];
const esc = (t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const keyRe = (list, fl = "g") => new RegExp("(?<![\\w-])(" + [...list].sort((a, b) => b.length - a.length).map(esc).join("|") + ")(?![\\w])", fl);
const RE_B = keyRe(KEY_BOLD, "gi"), RE_I = keyRe(KEY_ITAL);
function highlight(text) {
  return text.split(/(\*\*[^*]+\*\*)/).map((seg) => seg.startsWith("**") ? seg
    : seg.replace(RE_B, "**$1**").split(/(\*\*[^*]+\*\*)/).map((t) => t.startsWith("**") ? t : t.replace(RE_I, "__$1__")).join("")).join("");
}
function runs(text, opts = {}) {
  // **bold** and __italic__ spans inside text
  return text.split(/(\*\*[^*]+\*\*|__[^_]+__)/).filter(Boolean).map((s) =>
    s.startsWith("**") ? new TextRun({ text: s.slice(2, -2), bold: true, font: FONT, size: 22, ...opts })
    : s.startsWith("__") ? new TextRun({ text: s.slice(2, -2), italics: true, font: FONT, size: 22, ...opts })
                       : new TextRun({ text: s, font: FONT, size: 22, ...opts }));
}
const P = (text, o = {}) => new Paragraph({ children: runs(highlight(fill(text))), spacing: { after: 140, line: 360 }, alignment: AlignmentType.JUSTIFIED, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t.toUpperCase(), font: FONT })], pageBreakBefore: true });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const B = (text) => new Paragraph({ children: runs(highlight(fill(text))), numbering: { reference: "bul", level: 0 }, spacing: { after: 80, line: 360 } });
const N = (text) => new Paragraph({ children: runs(highlight(fill(text))), numbering: { reference: "num", level: 0 }, spacing: { after: 80, line: 360 } });
const C = (t, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: t, font: FONT, ...o })] });
const caption = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 240 }, children: [new TextRun({ text: t, font: FONT, size: 20, italics: true })] });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}
let figNo = 0;
function figure(name, text, widthIn = 6.3) {
  const f = path.join(figDir, name);
  if (!fs.existsSync(f)) { console.error(`skipped missing figure ${name}`); return []; }
  const { w, h, data } = pngSize(f);
  const W = Math.round(widthIn * 96), H = Math.round((W * h) / w);
  figNo += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [new ImageRun({ type: "png", data, transformation: { width: W, height: H } })] }),
    caption(`Figure ${figNo}: ${text}`),
  ];
}
let tabNo = 0;
const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
function table(head, rows, widths, title) {
  tabNo += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, hdr) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    borders: { top: border, bottom: border, left: border, right: border },
    shading: hdr ? { type: ShadingType.CLEAR, color: "auto", fill: "D9E2F3" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(t), font: FONT, size: 19, bold: !!hdr })] })],
  });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 80 }, children: [new TextRun({ text: `Table ${tabNo}: ${title}`, font: FONT, size: 20, bold: true })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
      rows: [new TableRow({ tableHeader: true, children: head.map((t, i) => cell(t, i, true)) }),
             ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false)) }))] }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

// ---------- numbers used in the text ----------
const rel = M.released, b0 = M.B0_paper, v1b = M.V1b_aug_bg, v1a = M.V1a_aug, v2 = M.V2_heads;
const label = { released: "Released checkpoint (authors)", B0_paper: "B0: paper recipe, PlantVillage only", V1a_aug: "V1a: + standard augmentation",
  V1b_aug_bg: "V1b: + augmentation and background swap", V2_heads: "V2: V1b + crop and disease heads" };
const order = ["released", "B0_paper", "V1a_aug", "V1b_aug_bg", "V2_heads"].filter(has);
const pair = (n, s) => (R.paired_vs_B0 || {})[`${n}|${s}`];

// ---------- cover ----------
const cover = [
  C("CYPRUS INTERNATIONAL UNIVERSITY", { bold: true, size: 32 }),
  C("FACULTY OF ENGINEERING", { bold: true, size: 26 }),
  C("CMPE545, INTRODUCTION TO ARTIFICIAL INTELLIGENCE, ANN AND DEEP LEARNING", { bold: true, size: 24 }),
  new Paragraph({ spacing: { after: 600 }, children: [] }),
  C("PROJECT REPORT", { bold: true, size: 36 }),
  C("TERM PROJECT", { bold: true, size: 26 }),
  new Paragraph({ spacing: { after: 200 }, children: [] }),
  C("MOB-RES FROM LAB TO FIELD: REPRODUCING AND IMPROVING A LIGHTWEIGHT PLANT DISEASE CLASSIFIER", { bold: true, size: 30 }),
  new Paragraph({ spacing: { after: 500 }, children: [] }),
  C("SUBMITTED BY", { bold: true, size: 24 }),
  ...(() => { tabNo -= 0; const t = table(["STUDENT NO.", "NAME", "DEPARTMENT"], [["22605291", "COLLINS OVUAKPORAYE", "COMPUTER ENGINEERING (MSc)"]], [1900, 4200, 3260], ""); tabNo -= 1; return [t[1], t[2]]; })(),
  new Paragraph({ spacing: { after: 300 }, children: [] }),
  C("COURSE INSTRUCTOR", { bold: true, size: 24 }),
  C("Dr. Fuat Uyguroğlu", { size: 24 }),
  new Paragraph({ spacing: { after: 200 }, children: [] }),
  C("SEMESTER", { bold: true, size: 24 }),
  C("FALL 2026-2027", { size: 24 }),
];

// ---------- body ----------
const body = [];
const add = (...xs) => xs.flat().forEach((x) => body.push(x));

add(H1("1. Introduction"));
add(H2("1.1 Purpose of the Report"));
add(P("This report documents the CMPE545 term project. The brief was to take a recent (2023 or later) journal paper that publishes its data and code, reproduce its main result, and then add something new to it. The chosen paper is Pal, Karmakar, Mukherjee and Chakrabarti, \"A lightweight and explainable CNN model for empowering plant disease diagnosis\", Scientific Reports 15 (2025) [1], which proposes the Mob-Res network. The report follows route B of the project guidelines: reproduce, then improve."));
add(P("The improvement is not an attempt to beat the paper's headline accuracy. Instead, the project asks a question the paper does not answer: does a model that is 99% accurate on laboratory photos of leaves still work on photos taken in real fields, and if not, why not and what helps?"));
add(H2("1.2 Project Description"));
add(P("Mob-Res classifies a photo of a single leaf into one of 38 crop-disease classes (for example Tomato Late Blight or Apple Healthy). It combines two feature extractors: a pretrained MobileNetV2 [5] and a small stack of residual blocks [6]. With 3.51 million parameters it is small enough for a phone. The authors train and test it on PlantVillage [2], a public set of 54,305 leaf photos taken on plain backgrounds under controlled light, and report 99.47% accuracy."));
add(P("This project (i) rebuilds the paper's exact data split and retrains Mob-Res with the authors' code, (ii) measures how the model performs on PlantDoc [3], a public set of leaf photos taken in real fields, (iii) tests whether the model depends on the plain laboratory background, and (iv) tries three changes to the training recipe that target that weakness, without changing the network."));
add(H2("1.3 Justification for the Proposed Extension"));
add(H3("1.3.1 Limitations of the Original Study"));
add(B("**Single-domain testing.** All reported accuracies come from laboratory-style datasets. The paper's cross-domain check (CDVR) moves between two such datasets, not to field photos."));
add(B("**A known background shortcut.** PlantVillage photos of each class were taken in sessions with their own background and lighting. Earlier work showed that a classifier can reach far above chance on PlantVillage using only a few background pixels [11]. A model can therefore score highly without looking at the disease."));
add(B("**Released code is partial.** The repository defines and compiles the model and ships a trained checkpoint, but no training pipeline. The checkpoint was trained on PlantVillage plus a second dataset that may overlap it, so it cannot serve as a clean baseline."));
add(H3("1.3.2 Advantages of the Proposed Extension"));
add(B("It tests the claim that matters to the intended user: a farmer photographing a leaf in the field."));
add(B("It uses only public data (PlantVillage, its segmented version, and PlantDoc) and the authors' own architecture code, so the results can be repeated."));
add(B("Each proposed fix is a change to the data or the training targets, so any gain can be attributed to it rather than to a bigger network."));
add(H2("1.4 Research Questions"));
add(N("**RQ1.** How large is the lab-to-field gap for Mob-Res trained only on PlantVillage, overall and per crop?"));
add(N("**RQ2.** Does the model rely on the laboratory background? Measured by swapping the background behind validation leaves and by Grad-CAM [7]."));
add(N("**RQ3.** Which training change closes more of the gap: generic augmentation, or augmentation plus background swapping? And how much do a few labelled field photos add (fine-tuning)?"));
add(N("**RQ4.** Do separate crop and disease output heads keep useful partial answers when the full 38-class answer is wrong?"));

add(H1("2. The Original Study and Related Work"));
add(H2("2.1 Deep Learning for Plant Disease Recognition"));
add(P("Convolutional neural networks became the standard tool for leaf disease recognition after Mohanty et al. [4] reached 99.35% on PlantVillage with AlexNet and GoogLeNet. They also observed that accuracy fell to about 31% on images collected from other sources, an early warning that PlantVillage accuracy does not transfer. Lightweight networks such as MobileNetV2 [5] use depthwise separable convolutions and inverted residuals to run on phones, and are a natural choice for field use."));
add(H2("2.2 The Mob-Res Architecture"));
add(P("Mob-Res has two parallel paths over the same 128×128×3 input. Path 1 is three residual blocks with 64, 128 and 256 filters; each block is two 3×3 convolutions with batch normalisation and a ReLU, plus a shortcut. All three blocks keep the full 128×128 resolution. Path 2 is MobileNetV2 with ImageNet weights, producing a 4×4×1280 map. Each path is globally average-pooled, the two vectors (256 + 1280) are concatenated, and a softmax layer gives the 38 class probabilities. The paper trains with Adam (learning rate 0.001), batch size 16 and up to 40 epochs with early stopping."));
add(P("One detail matters for reproduction: the paper says inputs are scaled to [0, 1], but the released code feeds raw 0 to 255 pixel values (no rescaling layer). This project follows the released code."));
add(H2("2.3 Datasets"));
add(B("**PlantVillage** [2]: 54,305 photos of single leaves, 38 classes over 14 crops, plain backgrounds. A segmented copy (leaf on black) is published with it."));
add(B("**PlantDoc** [3]: 2,598 photos of leaves in real field and garden scenes, gathered from the web, with clutter, shadows, several leaves per photo and varied lighting. Its 27 classification classes (plus one extra class in its training split) all correspond to PlantVillage classes, so a PlantVillage model can be scored on it directly."));
add(...figure("fig_samples.png", "Top: PlantVillage validation images (laboratory). Bottom: PlantDoc test photos (field), with their mapped PlantVillage class."));
add(H2("2.4 Domain Shift and Shortcut Learning"));
add(P("When training and test images come from different distributions, accuracy usually drops; this is domain shift. A related failure is shortcut learning [8]: a network finds an easy cue that happens to predict the label in the training data (here, the background or lighting of each photo session) instead of the cue humans use (the lesions). Two remedies relevant here are data augmentation and domain randomisation [9], which randomises nuisance factors such as backgrounds so the only stable cue left is the object itself. Multi-task learning [12] adds related targets (here crop and disease) that share one feature extractor."));

add(H1("3. Methodology"));
add(H2("3.1 Reproduction Setup"));
add(P(`The repository ships the 10,861 PlantVillage validation images used by the authors. Every one of them was found in the public PlantVillage colour folder, so the training set was rebuilt as all PlantVillage images minus the validation images: ${R.data.pv_train.toLocaleString()} training and ${R.data.pv_val.toLocaleString()} validation images, exactly the paper's 43,444 / 10,861 split.`));
add(P(`The network is the authors' create_model code, copied unchanged; it has ${R.params.toLocaleString()} parameters, matching the paper's 3.51M. Two practical changes were needed to fit the free compute: mixed-precision (float16) arithmetic with a float32 output layer [13], and batch size 32 instead of 16. Because one epoch takes 10 to 13 minutes on the available GPU, the paper's 40-epoch budget was replaced by a shorter schedule: up to 6 epochs at learning rate 0.001 with early stopping on validation loss (patience 2, best weights kept), followed by 2 epochs at 0.0001. The first baseline run without the learning-rate drop stopped at 91.2% validation accuracy, with validation accuracy jumping between 59% and 91% from epoch to epoch; the drop removed that noise. Every model in this report uses the same schedule. These deviations are listed again in Section 5.2.`));
add(H2("3.2 Improvement Variants"));
add(P("All variants keep the architecture, optimiser, learning rate, seed and input size of the baseline. Only the training images or the training targets change."));
add(...table(["Model", "What changes", "Purpose"], [
  ["B0", "Nothing: paper recipe, no augmentation", "Clean PlantVillage-only baseline"],
  ["V1a", "Standard augmentation: flips, crops and zoom, brightness, contrast, saturation, colour cast, blur, noise", "Is generic augmentation enough?"],
  ["V1b", "V1a + background swap: the leaf is cut out with the segmented-PlantVillage mask and pasted onto random textures or clutter made of other leaves; zoom-out makes it smaller in the frame", "Removes the background shortcut (domain randomisation)"],
  ["V2", "V1b + two extra softmax heads (14 crops, 20 disease types), loss weights 1 : 0.5 : 0.5", "Partial answers when the full label is wrong"],
  ["FT", "B0 or V1b fine-tuned on 25% or 100% of the PlantDoc training split (Adam 1e-4, 8 epochs, 3 seeds)", "Value of a few labelled field photos"],
], [900, 5300, 3160], "Training variants"));
add(...figure("fig_aug.png", "Top: PlantVillage training images. Bottom: the same images after augmentation and background swap (V1b)."));
add(H2("3.3 Evaluation Protocol"));
add(B("**PlantVillage validation** (in-domain): the paper's 10,861 images."));
add(B("**Background test**: a fixed sample of 3,000 validation leaves shown four ways: on the original laboratory background, on black, on a random texture, and among other leaves. Only the background changes, so any accuracy drop means the model uses the background."));
add(B(`**PlantDoc test** (field): the official ${R.data.pd_test}-image test split, never used for training or model selection. **PlantDoc all**: test plus the de-duplicated training split (${(R.data.pd_test + R.data.pd_train).toLocaleString()} photos) for models that never saw PlantDoc; ${R.data.pd_train_dups_removed} training photos that were near-duplicates of test photos (perceptual hash) were removed first.`));
add(B("**Metrics**: 38-class accuracy and macro-F1; crop accuracy, disease accuracy and healthy-vs-diseased accuracy (obtained by summing the class probabilities per crop or per disease); top-5 accuracy. 95% confidence intervals by bootstrap (2,000 resamples), and paired bootstrap intervals for differences between models on the same photos."));
add(B("**Grad-CAM leaf share**: Grad-CAM maps from both paths are averaged; the share of the map's mass that lies on the leaf mask is computed over 500 validation leaves."));
add(H2("3.4 Compute Environment"));
add(P("All training and evaluation ran in Google Colab on one NVIDIA T4 GPU, using TensorFlow 2.22 with the legacy Keras 2 API (needed to load the authors' checkpoint). Images were decoded once to 128×128, cached in memory as 8-bit arrays, and fed through tf.data. The full notebook is in the project repository (Appendix C): github.com/Codexgrey/mobres-lab-to-field."));

// ---------- results ----------
add(H1("4. Results"));
add(H2("4.1 Reproduction"));
add(P(`The authors' released checkpoint scores ${pct(rel.pv_val.acc, 2)} on the PlantVillage validation set in my pipeline (the authors' own notebook reports 99.92%; the small gap comes from a different image-resizing routine). The paper reports 99.47%. The checkpoint was trained on PlantVillage plus Plant Disease Expert, which probably contains PlantVillage images, so it is reported only for reference.`));
add(P(`The clean baseline B0, retrained on PlantVillage only with the paper's architecture and optimiser, reaches **${pct(b0.pv_val.acc, 2)}** validation accuracy (macro-F1 ${pct(b0.pv_val.macro_f1, 2)}) after ${R.train.B0_paper.epochs_run} epochs at 0.001 and 2 at 0.0001. RESULT_SENTENCE_REPRO`));
add(H2("4.2 The Lab-to-Field Gap (RQ1)"));
add(...table(["Model", "PlantVillage val", "PlantDoc test (95% CI)", "PlantDoc all", "Crop correct", "Healthy vs diseased"],
  order.map((n) => [label[n], pct(M[n].pv_val.acc), `${pct(M[n].pd_test.acc)} (${ci(M[n].pd_test.acc_ci)})`, pct(M[n].pd_all.acc), pct(M[n].pd_all.crop_acc), pct(M[n].pd_all.healthy_acc)]),
  [3000, 1150, 1950, 1050, 1050, 1160], "Laboratory vs field accuracy (38 classes; chance is 2.6%)"));
add(P(`Every model loses most of its accuracy on field photos. The baseline falls from ${pct(b0.pv_val.acc)} on PlantVillage to ${pct(b0.pd_all.acc)} on all PlantDoc photos. RESULT_SENTENCE_GAP`));
add(...figure("fig_plantdoc.png", "Accuracy on all PlantDoc field photos: full 38-class answer, crop only, disease only, healthy vs diseased, and the right class among the top five."));
add(P("PER_CROP_SENTENCE"));
add(H2("4.3 Does the Model Use the Background? (RQ2)"));
add(...table(["Model", "Lab background", "Black", "Random texture", "Leaf clutter", "Grad-CAM leaf share"],
  order.map((n) => [label[n], pct(M[n].bg_test["lab background"]), pct(M[n].bg_test.black), pct(M[n].bg_test["random texture"]), pct(M[n].bg_test["leaf clutter"]),
    R.gradcam && R.gradcam[n] !== undefined ? pct(R.gradcam[n]) : "n/a"]),
  [3000, 1270, 1000, 1270, 1150, 1670], `Accuracy on the same 3,000 validation leaves with only the background changed (leaf covers ${R.gradcam ? pct(R.gradcam.leaf_area) : "n/a"} of each image on average)`));
add(...figure("fig_bgtest.png", "One validation leaf in the four background conditions.", 5.2));
add(P(`The released checkpoint and the baseline are near-perfect on their own laboratory background but collapse when only the background changes: the baseline drops from ${pct(b0.bg_test["lab background"])} to ${pct(b0.bg_test.black)} on black and ${pct(b0.bg_test["random texture"])} on a random texture. RESULT_SENTENCE_BG`));
add(...figure("fig_gradcam.png", "Grad-CAM (both paths averaged). Red marks the regions that most raised the predicted class score."));
add(H2("4.4 Which Training Change Helps? (RQ3)"));
add(P("RESULT_SENTENCE_RQ3"));
if (R.paired_vs_B0) {
  const rows = [];
  for (const n of order) for (const s of ["pd_test", "pd_all"]) { const p = pair(n, s); if (p) rows.push([label[n], s === "pd_test" ? "PlantDoc test" : "PlantDoc all", (p.diff >= 0 ? "+" : "") + pct(p.diff), `${(p.ci[0] >= 0 ? "+" : "") + pct(p.ci[0])} to ${(p.ci[1] >= 0 ? "+" : "") + pct(p.ci[1])}`]); }
  add(...table(["Model vs B0", "Test set", "Accuracy difference", "95% paired bootstrap CI"], rows, [3800, 1700, 1800, 2060], "Field accuracy gain over the baseline, on the same photos"));
}
add(H3("4.4.1 Fine-tuning on Field Photos"));
add(...table(["Start from", "PlantDoc train used", "PlantDoc test acc. (mean ± sd, 3 seeds)", "Crop correct", "PlantVillage val after"],
  ["B0_paper", "V1b_aug_bg"].flatMap((b) => [0.25, 1.0].map((f) => [label[b].split(":")[0], `${f * 100}% (${Math.floor(f * R.data.pd_train).toLocaleString("en-US")} photos)`, fmtFt(ftv(b, f)), fmtFt(ftv(b, f, "pd_test_crop")), fmtFt(ftv(b, f, "pv_val"))])),
  [1500, 2000, 2560, 1500, 1800], "Fine-tuning on the PlantDoc training split"));
add(...figure("fig_finetune.png", "PlantDoc test accuracy before and after fine-tuning on field photos, starting from the baseline or from the background-swap model (mean of three seeds)."));
add(P("RESULT_SENTENCE_FT"));
add(H2("4.5 Crop and Disease Heads (RQ4)"));
add(P("RESULT_SENTENCE_RQ4"));

add(H1("5. Discussion"));
add(H2("5.1 Interpretation"));
add(P("DISCUSSION_1"));
add(H2("5.2 Limitations and Threats to Validity"));
add(B("**Shorter training.** At most 8 epochs (6 at 0.001 plus 2 at 0.0001) instead of up to 40 at 0.001, and batch 32 instead of 16, because of the compute budget. The baseline still matched the paper's PlantVillage accuracy, so the shorter schedule does not appear to cost in-domain accuracy."));
add(B("**One training seed** for the four main models (fine-tuning used three). Differences on PlantDoc are reported with paired bootstrap intervals, which capture test-set noise but not training-seed noise."));
add(B("**PlantDoc is small and noisy.** 236 test photos; labels were gathered from the web and some photos show several leaves or several crops. Results on the larger \"PlantDoc all\" set are more stable."));
add(B("**Label space mismatch.** The model can predict any of 38 classes while PlantDoc covers 28, which penalises all models equally."));
add(B("**Masks are automatic.** Leaf masks come from thresholding the segmented PlantVillage images; about 5% failed the quality check and kept their original background."));

add(H1("6. Realistic Constraints"));
add(H2("6.1 Design Constraints"));
add(P("The project had to use the paper's architecture unchanged, public data only, and free cloud compute (a single T4 GPU with session time limits). The residual path of Mob-Res runs at full 128×128 resolution, which makes each training epoch slow (about 13 minutes) and limited the number of epochs and seeds."));
add(H2("6.2 Engineering Standards and Lifelong Learning"));
add(H3("6.2.1 Reproducibility Standards"));
add(P("The work follows common machine-learning reproducibility practice: fixed seeds, a published notebook that downloads every dataset from its public source, a test set that is never used for model selection, near-duplicate removal between training and test photos, and confidence intervals for every headline number."));
add(H3("6.2.2 Lifelong Learning"));
add(P("The project required learning tools beyond the course material: mixed-precision training, tf.data pipelines, Grad-CAM, bootstrap statistics and domain randomisation. It also showed the value of reading released code, not only the paper, since the two disagree on input scaling."));
add(H2("6.3 Ethical Issues"));
add(P("A plant disease app that reports 99% accuracy but is far less accurate in the field could lead farmers to spray the wrong pesticide or miss a spreading disease. Reporting field accuracy, and partial answers with their own accuracy, is part of using such a model responsibly."));
add(H2("6.4 Health and Safety Problems"));
add(P("Misdiagnosis can lead to unnecessary pesticide use, which carries risks for the farmer's health and for food safety. The model should support, not replace, an agronomist's judgement."));
add(H2("6.5 Social and Political Issues"));
add(P("Smallholder farmers are the intended users and are the most exposed to crop losses. Datasets collected in a few regions may not represent crops, varieties or diseases elsewhere, which can make tools less reliable for the farmers who need them most."));
add(H2("6.6 Environmental Impact"));
add(P("Training used roughly a few GPU-hours on a shared cloud GPU; the small model keeps both training and on-phone inference energy low. Better field accuracy can also reduce unnecessary chemical spraying."));
add(H2("6.7 Legal Consequences"));
add(P("PlantVillage, PlantDoc and the Mob-Res code are publicly released by their authors under open licences for research use; each is cited, and redistribution of the images should follow those licences. No personal data were used."));

add(H1("7. Conclusions"));
add(P("CONCLUSION_1"));

add(H1("References"));
[
  "C. Pal, S. Karmakar, I. Mukherjee and P. P. Chakrabarti, \"A lightweight and explainable CNN model for empowering plant disease diagnosis,\" Scientific Reports, vol. 15, art. 30720, 2025. doi:10.1038/s41598-025-94083-1. Code: github.com/Chiranjit369/Mob-Res.",
  "D. P. Hughes and M. Salathé, \"An open access repository of images on plant health to enable the development of mobile disease diagnostics,\" arXiv:1511.08060, 2015.",
  "D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat and N. Batra, \"PlantDoc: A dataset for visual plant disease detection,\" in Proc. ACM IKDD CoDS and COMAD, 2020, pp. 249–253.",
  "S. P. Mohanty, D. P. Hughes and M. Salathé, \"Using deep learning for image-based plant disease detection,\" Frontiers in Plant Science, vol. 7, art. 1419, 2016.",
  "M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, \"MobileNetV2: Inverted residuals and linear bottlenecks,\" in Proc. IEEE CVPR, 2018, pp. 4510–4520.",
  "K. He, X. Zhang, S. Ren and J. Sun, \"Deep residual learning for image recognition,\" in Proc. IEEE CVPR, 2016, pp. 770–778.",
  "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra, \"Grad-CAM: Visual explanations from deep networks via gradient-based localization,\" in Proc. IEEE ICCV, 2017, pp. 618–626.",
  "R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge and F. A. Wichmann, \"Shortcut learning in deep neural networks,\" Nature Machine Intelligence, vol. 2, pp. 665–673, 2020.",
  "J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba and P. Abbeel, \"Domain randomization for transferring deep neural networks from simulation to the real world,\" in Proc. IEEE/RSJ IROS, 2017, pp. 23–30.",
  "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York: Chapman & Hall, 1993.",
  "M. A. Noyan, \"Uncovering bias in the PlantVillage dataset,\" arXiv:2206.04374, 2022.",
  "R. Caruana, \"Multitask learning,\" Machine Learning, vol. 28, pp. 41–75, 1997.",
  "P. Micikevicius et al., \"Mixed precision training,\" in Proc. ICLR, 2018.",
].forEach((r, i) => body.push(new Paragraph({ spacing: { after: 100, line: 360 }, indent: { left: 540, hanging: 540 }, children: [new TextRun({ text: `[${i + 1}]\t${r}`, font: FONT, size: 21 })] })));


// appendices: glossary of abbreviations, key terms, project repository
function gtable(head, rows, widths, title) {
  tabNo += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, hdr) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    borders: { top: border, bottom: border, left: border, right: border },
    shading: hdr ? { type: ShadingType.CLEAR, color: "auto", fill: "D9E2F3" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: [new Paragraph({ alignment: AlignmentType.LEFT,
      children: [new TextRun({ text: String(t), font: FONT, size: 19, bold: !!hdr || i === 0 })] })],
  });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 80 }, children: [new TextRun({ text: `Table ${tabNo}: ${title}`, font: FONT, size: 20, bold: true })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
      rows: [new TableRow({ tableHeader: true, children: head.map((t, i) => cell(t, i, true)) }),
        ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false)) }))] }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

add(H1("Appendix A: Abbreviations"));
add(P("Every abbreviation and short form used in this report and in the slide deck, with its full meaning."));
add(...gtable(["Abbreviation", "Full meaning"], [
  ["Mob-Res", "The model studied here: a MobileNetV2 path and a Residual-block path run side by side and joined before the classifier (Pal et al., 2025)."],
  ["B0", "Baseline 0: Mob-Res trained with the paper's own recipe, the reference every other model is compared against."],
  ["V1a", "Variant 1a: the baseline plus plain augmentation (flips, zoom, brightness, contrast, blur)."],
  ["V1b", "Variant 1b: V1a plus the background swap, where the leaf is cut out and pasted on a new random background."],
  ["V2", "Variant 2: V1b plus two extra output heads, one for the crop and one for the disease."],
  ["FT", "Fine-Tuning: continuing to train an already trained model on a small number of new (here PlantDoc) photos."],
  ["FT-25%, FT-100%", "Fine-tuning on 25% or on all of the PlantDoc training split."],
  ["PV", "PlantVillage: the lab dataset of 54,305 single-leaf photos on plain boards, 38 classes."],
  ["PD", "PlantDoc: the field dataset of leaves photographed on real plants with cluttered backgrounds."],
  ["RQ1 to RQ4", "Research Questions 1 to 4 of this project (Section 1.4)."],
  ["CDVR", "Cross-Domain Validation Rate: the paper's measure of accuracy when a model trained on one dataset is tested on another."],
  ["AlexNet, GoogLeNet", "Two early CNNs for image classification (2012 and 2014), used in earlier plant-disease work."],
  ["API", "Application Programming Interface: the set of functions a library offers to programs that use it."],
  ["NVIDIA", "The company that makes the T4 GPU (a name, not an abbreviation)."],
  ["CNN", "Convolutional Neural Network: the standard type of neural network for images."],
  ["MobileNetV2", "MobileNet version 2: a small, fast CNN from Google designed to run on phones (Sandler et al., 2018)."],
  ["ResNet", "Residual Network: a CNN built from residual blocks, where each block adds its input back to its output (He et al., 2016)."],
  ["ReLU", "Rectified Linear Unit: the activation function max(0, x)."],
  ["ImageNet", "A general dataset of about 1.2 million everyday photos in 1,000 classes, used to pre-train MobileNetV2."],
  ["Grad-CAM", "Gradient-weighted Class Activation Mapping: a heat map of the image regions that drove a prediction (Selvaraju et al., 2017)."],
  ["CI", "Confidence Interval: the range the true accuracy very likely lies in. A 95% CI of 7.6 to 15.7 means 95% confidence the true value is in that range."],
  ["Top-1, Top-5", "Top-1 accuracy: the model's first guess is right. Top-5: the right answer is among its five most likely guesses."],
  ["Macro-F1", "The F1 score (harmonic mean of precision and recall) computed per class, then averaged so every class counts equally."],
  ["1e-3, 1e-4", "Scientific notation for 0.001 and 0.0001, the learning rates used (the size of each training step)."],
  ["3.5 M", "3.5 million: the number of trainable parameters (3,508,774) in Mob-Res."],
  ["GPU", "Graphics Processing Unit: the processor used to train neural networks quickly."],
  ["T4", "The NVIDIA Tesla T4, the GPU provided by Google Colab."],
  ["Colab", "Google Colaboratory: Google's hosted Jupyter notebook service with free GPUs."],
  ["TF", "TensorFlow: Google's deep learning library (version 2.22 here)."],
  ["Keras, tf_keras", "Keras is TensorFlow's high-level model API; tf_keras is the legacy Keras 2 package, needed to load the authors' checkpoint."],
  ["tf.data", "TensorFlow's input pipeline API for loading, augmenting and batching data."],
  ["Adam", "Adaptive Moment Estimation: the optimiser used to update the weights during training."],
  ["JSON", "JavaScript Object Notation: the text format the run results were saved in."],
  ["ipynb", "IPython Notebook: the file format of a Jupyter or Colab notebook."],
  ["CMPE545", "This course: Introduction to Artificial Intelligence, Artificial Neural Networks and Deep Learning."],
  ["CIU", "Cyprus International University."],
  ["MSc", "Master of Science."],
  ["Sci Rep", "Scientific Reports, the Nature Portfolio journal that published Mob-Res."],
  ["doi", "Digital Object Identifier: a permanent link to a published paper."],
  ["arXiv", "An open repository of research preprints."],
  ["IEEE", "Institute of Electrical and Electronics Engineers."],
  ["CVPR, ICCV", "IEEE Conference on Computer Vision and Pattern Recognition; IEEE International Conference on Computer Vision."],
  ["IROS", "IEEE/RSJ International Conference on Intelligent Robots and Systems (RSJ: Robotics Society of Japan)."],
  ["ICLR", "International Conference on Learning Representations."],
  ["ACM IKDD CoDS, COMAD", "ACM India Knowledge Discovery and Data Mining: Conference on Data Science; Conference on Management of Data (ACM: Association for Computing Machinery)."],
], [2300, 7060], "Abbreviations and their full meanings"));

add(H1("Appendix B: Key Terms"));
add(P("Plain-language definitions of the ideas this report depends on."));
add(...gtable(["Term", "Meaning"], [
  ["Lab photos", "PlantVillage images: one detached leaf on a plain board under even light."],
  ["Field photos", "PlantDoc images: leaves on real plants with soil, hands, sky and other leaves behind them."],
  ["Class", "One crop-and-disease label, for example \"Tomato, early blight\". PlantVillage has 38."],
  ["Lab-to-field gap", "How much accuracy falls when a model trained on lab photos is tested on field photos."],
  ["Domain shift", "A change in the kind of data between training and use, such as lab photos to field photos."],
  ["Shortcut", "A cue that predicts the label in the training data but not in the real world, such as the board or lighting behind the leaf (Geirhos et al., 2020)."],
  ["Leaf mask", "An outline marking exactly which pixels belong to the leaf, so the leaf can be cut out."],
  ["Augmentation", "Random changes to training photos (flip, zoom, brightness, blur) so the model sees more variety."],
  ["Background swap", "The main fix tested here: cut the leaf out using its mask and paste it on a new random background each time it is seen."],
  ["Domain randomisation", "Training on many randomly varied versions of the input so the model ignores the parts that vary (Tobin et al., 2017)."],
  ["Background test", "Evaluating a model on the same 3,000 validation leaves with only the background changed (lab, black, random texture, leaf clutter), to measure how much it relies on the background."],
  ["Batch normalisation", "A layer that rescales each batch of activations to a steady range, which makes training faster and more stable."],
  ["Leaf share", "The fraction of the Grad-CAM heat that falls on the leaf rather than the background."],
  ["Epoch", "One full pass of training over every training photo."],
  ["Learning rate", "How big a step the optimiser takes on each update of the weights."],
  ["Checkpoint", "A saved copy of a trained model's weights."],
  ["Pre-training", "Training a model first on a large general dataset (ImageNet) before training it on the real task."],
  ["Transfer learning", "Reusing what a pre-trained model has learned for a new task."],
  ["Output head", "A final layer that gives one kind of answer. V2 adds a crop head and a disease head next to the 38-class head."],
  ["Multitask learning", "Training one model to give several related answers at once (Caruana, 1997)."],
  ["Softmax", "The function that turns a model's raw scores into probabilities that sum to 1."],
  ["Mixed precision", "Training with 16-bit numbers where safe and 32-bit where needed, to run faster on the GPU (Micikevicius et al., 2018)."],
  ["Ablation", "Adding or removing one ingredient at a time to see which one causes a change."],
  ["Seed", "The starting number for training's randomness; a different seed gives a slightly different run."],
  ["Bootstrap", "Resampling the test set many times with replacement to estimate a confidence interval (Efron and Tibshirani, 1993)."],
  ["Paired bootstrap", "Resampling the same test photos for two models at once, to test whether one is really better than the other."],
  ["Reproduction", "Re-running a published method independently to check that its reported results hold."],
], [2300, 7060], "Key terms in plain words"));

add(H1("Appendix C: Project Repository"));
add(P("All code, notebooks, results and documents for this project are in a public GitHub repository:"));
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 200 }, children: [new ExternalHyperlink({ link: "https://github.com/Codexgrey/mobres-lab-to-field", children: [new TextRun({ text: "https://github.com/Codexgrey/mobres-lab-to-field", font: FONT, size: 22, style: "Hyperlink", color: "0563C1", underline: {} })] })] }));
add(...gtable(["Folder or file", "Contents"], [
  ["notebooks/", "The Colab notebook in two forms: code only, and the full run with every output."],
  ["docs/", "This report, the slide deck as PDF, the study guide and the project proposal."],
  ["paper/", "The original Mob-Res paper (Pal et al., Scientific Reports, 2025)."],
  ["results/", "results.json, the numbers behind every table and chart in this report."],
  ["figures/", "The charts and example images used in the report and the slides."],
  ["build/", "The scripts that generated the notebook, charts, report and study guide."],
  ["README.md", "How the project is organised and how to re-run it in Google Colab."],
], [2300, 7060], "Repository layout"));

module.exports = { body, cover, R };

if (require.main === module) {
  const doc = new Document({
    creator: "Collins Ovuakporaye", title: "Mob-Res from Lab to Field",
    styles: {
      default: { document: { run: { font: FONT, size: 22 } } },
      paragraphStyles: [
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 120, after: 200 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 660, after: 120 }, keepNext: true, outlineLevel: 1 } },
        { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true, italics: false, color: "2F5496" }, paragraph: { spacing: { before: 260, after: 100 }, indent: { left: 720 }, keepNext: true, outlineLevel: 2 } },
      ],
    },
    numbering: { config: [
      { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
      { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    ] },
    features: { updateFields: true },
    sections: [
      { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1417, bottom: 1440, left: 1440, right: 1440 } } }, children: cover },
      { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1417, bottom: 1440, left: 1440, right: 1440 }, pageNumbers: { start: 1 } } },
        footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [
          new TextRun({ text: "CMPE545 Project Report · Fall 26'27 · page ", font: FONT, size: 18, color: "666666" }),
          new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: "666666" })] })] }) },
        children: [
          new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 200 }, children: [new TextRun({ text: "TABLE OF CONTENTS", bold: true, font: FONT, size: 30, color: "1F3864" })] }),
          new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-3" }),
          ...body,
        ] },
    ],
  });
  Packer.toBuffer(doc).then((b) => { fs.writeFileSync(outPath, b); console.log("wrote", outPath); });
}
