# builds the study guide pdf (house style) from results.json and text.json
# usage: python3 make_guide.py results.json text.json out.html
import json, sys, html

R = json.load(open(sys.argv[1]))
T = json.load(open(sys.argv[2]))
M = R["models"]
pct = lambda x, d=1: "n/a" if x is None else f"{100 * x:.{d}f}%"
ci = lambda c: f"{pct(c[0])} to {pct(c[1])}"
has = lambda n: n in M
FT = R.get("finetune_summary", {})
def ft(b, f, k="pd_test"):
    v = FT.get(f"{b}|{f}")
    return f"{pct(v[k][0])} ± {pct(v[k][1])}" if v else "n/a"
NAMES = {"released": "Released checkpoint", "B0_paper": "B0 baseline", "V1a_aug": "V1a augmentation",
         "V1b_aug_bg": "V1b augmentation + background swap", "V2_heads": "V2 crop and disease heads"}
order = [n for n in ["released", "B0_paper", "V1a_aug", "V1b_aug_bg", "V2_heads"] if has(n)]
b0 = M["B0_paper"]; rel = M["released"]

def t(k):
    return T.get(k, f"[{k}]")

rows_main = "".join(
    f"<tr><td>{NAMES[n]}</td><td>{pct(M[n]['pv_val']['acc'])}</td><td>{pct(M[n]['bg_test']['black'])}</td>"
    f"<td>{pct(M[n]['bg_test']['random texture'])}</td><td>{pct(M[n]['pd_all']['acc'])}</td><td>{pct(M[n]['pd_all']['crop_acc'])}</td>"
    f"<td>{pct(M[n]['pd_all']['healthy_acc'])}</td></tr>" for n in order)
rows_ft = "".join(
    f"<tr><td>{NAMES[b]}</td><td>{int(f*100)}% ({int(f*R['data']['pd_train'])} photos)</td><td>{ft(b, f)}</td><td>{ft(b, f, 'pv_val')}</td></tr>"
    for b in ["B0_paper", "V1b_aug_bg"] for f in [0.25, 1.0])
qa = "".join(f"<h2 class='subsection'>{html.escape(q)}</h2><p>{a}</p>" for q, a in T.get("QA", []))

doc = f"""
<div class="doc-title">Mob-Res From Lab To Field</div>
<div class="doc-subtitle">Study guide for the CMPE545 term project: what was done, what was found, and how to present it honestly</div>
<div class="doc-meta">Collins Ovuakporaye · MSc Computer Engineering · CMPE545 · December 2026</div>
<hr class="doc-rule">

<h1 class="section">The project in one minute</h1>
<p>{t("PITCH")}</p>
<ul>
<li><b>Paper:</b> Pal, Karmakar, Mukherjee and Chakrabarti, "A lightweight and explainable CNN model for empowering plant disease diagnosis", Scientific Reports 15 (2025). Their model, Mob-Res, scores 99.47% on PlantVillage.</li>
<li><b>Reproduced:</b> the exact data split (43,444 train, 10,861 validation), the exact model (3,508,774 parameters), and the released checkpoint ({pct(rel['pv_val']['acc'], 2)} on validation).</li>
<li><b>Added:</b> a field test on PlantDoc photos, a background test, Grad-CAM measurements, three training changes aimed at the field gap, and fine-tuning with a few field photos.</li>
<li><b>Headline:</b> {t("HEADLINE")}</li>
</ul>

<h1 class="section">Background you need</h1>
<h2 class="subsection">The two datasets</h2>
<ul>
<li><b>PlantVillage (the lab):</b> 54,305 photos of one leaf each, picked and photographed on a plain grey or coloured board under steady light. 38 classes, each a crop plus a disease or "healthy" (for example Tomato Late Blight). Photos of one class were usually taken in the same session, so each class tends to have its own background and lighting.</li>
<li><b>PlantDoc (the field):</b> about 2,600 photos collected from the internet of leaves in gardens and fields: several leaves, soil, hands, shadows, sky. Its 28 classes (27 of them in the test split) all exist in PlantVillage, so a PlantVillage model can be tested on it without changing anything.</li>
</ul>
<h2 class="subsection">How Mob-Res works</h2>
<p>The 128×128 photo goes down two paths at once. <b>Path 1</b> is three residual blocks (64, 128 and 256 filters). Each block is two 3×3 convolutions with batch normalisation and ReLU, plus a shortcut that adds the block's input to its output, which makes deep networks easier to train. These blocks never shrink the image, so they see fine texture but are slow. <b>Path 2</b> is MobileNetV2, a small network already trained on ImageNet (transfer learning); it shrinks the image to a 4×4 grid of 1,280 features. Each path is averaged over space into one vector (256 and 1,280 numbers), the two are joined (1,536 numbers), and one softmax layer turns them into 38 probabilities.</p>
<p>One detail worth knowing: the paper says pixels are scaled to 0–1, but the authors' code feeds raw 0–255 values. The project follows the code, because that is what produced their checkpoint.</p>
<h2 class="subsection">Why the background matters (shortcut learning)</h2>
<p>A network learns whatever cue predicts the label most easily. If every Tomato Late Blight photo was taken on the same board in the same light, the board and light predict the label as well as the lesions do, and they are easier to learn. That is a shortcut: it gives near-perfect lab scores and fails as soon as the background changes. A 2022 study showed that a model given only a handful of background pixels from PlantVillage photos, with no leaf at all, still scored far above chance.</p>

<h1 class="section">What was done, step by step</h1>
<ol>
<li><b>Rebuilt the split:</b> the authors ship their 10,861 validation photos. All were found in public PlantVillage, so training = everything else = 43,444, exactly the paper's numbers.</li>
<li><b>Released checkpoint:</b> evaluated as given. It was trained on PlantVillage plus a second dataset (Plant Disease Expert) that probably contains PlantVillage photos, so it is only a reference point.</li>
<li><b>B0 baseline:</b> the authors' model code, trained on PlantVillage only with their settings (Adam, learning rate 0.001, no augmentation).</li>
<li><b>V1a:</b> same, plus standard augmentation: random flips, crops and zoom, brightness, contrast, saturation, colour cast, blur and noise.</li>
<li><b>V1b:</b> V1a plus background swap. PlantVillage publishes a segmented copy of every photo with the background blacked out. That gives a leaf mask, so during training the leaf is cut out and pasted onto a random texture or onto clutter made of other leaves, and sometimes shrunk so it fills less of the frame. The label can no longer be read off the background. This idea is called domain randomisation.</li>
<li><b>V2:</b> V1b plus two extra outputs, one for the crop (14 options) and one for the disease type (20 options). The idea is that a model unsure of "Tomato Early Blight" might still be right about "tomato" or "early blight".</li>
<li><b>Fine-tuning:</b> B0 and V1b were each trained a little further on 25% or 100% of PlantDoc's own training photos (with near-duplicates of test photos removed), three times with different seeds.</li>
</ol>
<p><b>Settings that differ from the paper:</b> up to 6 epochs at learning rate 0.001 with early stopping, then 2 epochs at 0.0001, instead of up to 40 epochs (one epoch takes 10 to 13 minutes on Colab's T4 GPU); batch size 32 instead of 16; mixed precision for speed. Without the learning-rate drop the first baseline run stopped at 91.2% with validation accuracy jumping between epochs; with it the baseline matched the paper. All models share these settings, so comparisons between them are fair.</p>

<h1 class="section">How each test works and how to read it</h1>
<ul>
<li><b>PlantVillage validation:</b> the paper's own test. High here means the model learned PlantVillage, not that it works in the field.</li>
<li><b>Background test:</b> 3,000 validation leaves shown four ways: their own background, black, a random texture, and among other leaves. The leaf pixels are identical in all four. If accuracy drops, the model was using the background.</li>
<li><b>PlantDoc test and PlantDoc all:</b> the field. "Test" is PlantDoc's official 236 photos, never used to train or choose a model. "All" adds PlantDoc's training photos (about 2,560 in total) for models that never saw PlantDoc, which gives tighter numbers.</li>
<li><b>Crop correct, disease correct, healthy vs diseased:</b> softer scores. The 38 probabilities are summed per crop (or per disease) and the biggest sum is the answer. Chance for 38 classes is 2.6%; for healthy vs diseased it is about 50%.</li>
<li><b>Macro-F1:</b> the F1 score of each class, averaged with equal weight, so rare classes count as much as common ones.</li>
<li><b>95% confidence interval (bootstrap):</b> the test photos are resampled with replacement 2,000 times and the accuracy recomputed each time; the middle 95% of those values is the interval. With 236 photos, intervals are roughly ±5 points, so small differences on PlantDoc test alone mean little.</li>
<li><b>Paired bootstrap difference:</b> the same resampling, applied to two models on the same photos, gives an interval for the difference. If it excludes zero, the gain is unlikely to be luck in which photos were tested.</li>
<li><b>Grad-CAM leaf share:</b> Grad-CAM colours the regions that most increased the predicted class's score. The leaf share is the fraction of that colour falling on the leaf. Compare it with the leaf's area: a model that ignores position would score about the leaf's area fraction.</li>
</ul>

<h1 class="section">Results</h1>
<table>
<thead><tr><th>Model</th><th>Lab (PV val)</th><th>Lab leaf on black</th><th>Lab leaf on texture</th><th>Field (PlantDoc all)</th><th>Field crop</th><th>Field healthy vs diseased</th></tr></thead>
<tbody>{rows_main}</tbody>
</table>
<p>{t("RESULTS_READ")}</p>
<h2 class="subsection">Fine-tuning on field photos (PlantDoc test, mean ± sd of 3 seeds)</h2>
<table>
<thead><tr><th>Start from</th><th>Field photos used</th><th>PlantDoc test accuracy</th><th>Lab accuracy afterwards</th></tr></thead>
<tbody>{rows_ft}</tbody>
</table>
<p>{t("FT_READ")}</p>

<h1 class="section">What you can and cannot claim</h1>
<table>
<thead><tr><th>Safe to say</th><th>Do not say</th></tr></thead>
<tbody>{"".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in T.get("CLAIMS", []))}</tbody>
</table>

<h1 class="section">Questions you may be asked</h1>
{qa}

<h1 class="section">Glossary</h1>
<ul>
<li><b>Domain shift:</b> test data that look different from training data (lab photos vs field photos).</li>
<li><b>Shortcut learning:</b> a model using an easy cue that happens to predict the label in training (background) instead of the real one (lesions).</li>
<li><b>Domain randomisation:</b> randomising nuisance factors (here the background) during training so the model cannot rely on them.</li>
<li><b>Transfer learning:</b> starting from weights learned on another task (MobileNetV2 on ImageNet).</li>
<li><b>Fine-tuning:</b> continuing to train a trained model on a small amount of new data, usually with a smaller learning rate.</li>
<li><b>Early stopping:</b> stopping training when validation loss stops improving and keeping the best weights.</li>
<li><b>Mixed precision:</b> doing most arithmetic in 16-bit floats for speed, keeping sensitive parts in 32-bit.</li>
<li><b>Grad-CAM:</b> a heat map built from the gradients of the class score with respect to a convolutional layer's feature maps.</li>
<li><b>Bootstrap:</b> estimating uncertainty by resampling the test set with replacement.</li>
</ul>

<div class="doc-footnote">All numbers come from one Colab run of the project notebook (MobRes_project.ipynb), one training seed per main model and three per fine-tuning setting. Where this guide and the report differ, the report is the reference.</div>
"""

tpl = open("guide/report_template.html").read()
head = tpl.split("<body>")[0].replace("<title>Document Title</title>", "<title>Mob-Res From Lab To Field - Study Guide</title>")
extra = "<style>td,th{font-size:9pt} h2.subsection{page-break-after:avoid} tr{page-break-inside:avoid}</style>"
out = head.replace("</head>", extra + "</head>") + "<body>" + doc + "</body></html>"
assert "—" not in out, "em dash found"
open(sys.argv[3], "w").write(out)
print("wrote", sys.argv[3])
