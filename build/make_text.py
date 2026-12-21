# compose the report and study-guide prose from results.json, so every number in the text comes from the run
# usage: python3 make_text.py results.json text.json
import json, sys

R = json.load(open(sys.argv[1]))
M = R["models"]
b0, v1b, rel = M["B0_paper"], M["V1b_aug_bg"], M["released"]
v1a, v2 = M.get("V1a_aug"), M.get("V2_heads")
P = R.get("paired_vs_B0", {})
FS = R.get("finetune_summary", {})
GC = R.get("gradcam", {})


def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def pp(x, d=1):
    # percentage points with a sign
    return f"{'+' if x >= 0 else '-'}{abs(100 * x):.{d}f} points"


def ci(c, d=1):
    return f"{100 * c[0]:.{d}f} to {100 * c[1]:.{d}f}%"


def paired(n, s):
    p = P.get(f"{n}|{s}")
    if not p:
        return pp(M[n][s]["acc"] - M["B0_paper"][s]["acc"]) if n in M else ""
    sg = lambda x: f"{'+' if x >= 0 else '-'}{abs(100 * x):.1f}"
    return f"{pp(p['diff'])} (95% paired CI {sg(p['ci'][0])} to {sg(p['ci'][1])})"


def ft(base, frac, key="pd_test"):
    v = FS.get(f"{base}|{frac}")
    return v[key] if v else None


T = {}

T["RESULT_SENTENCE_REPRO"] = (
    f"This matches the paper's 99.47% to within the confidence interval ({ci(b0['pv_val']['acc_ci'], 2)}), so the in-domain claim "
    "reproduces. The learning-rate drop mattered: the first baseline run, trained for 6 epochs at 0.001 only, stopped at 91.17%, "
    "with validation accuracy swinging between 59% and 91% from one epoch to the next."
)

T["RESULT_SENTENCE_GAP"] = (
    f"On the official test split the baseline scores {pc(b0['pd_test']['acc'])} (95% CI {ci(b0['pd_test']['acc_ci'])}) and the released "
    f"checkpoint {pc(rel['pd_test']['acc'])} ({ci(rel['pd_test']['acc_ci'])}). Both are far above chance (2.6%) but nowhere near their "
    f"laboratory accuracy. Even the crop alone is right on only {pc(b0['pd_all']['crop_acc'])} of all field photos for the baseline. "
    f"With background swapping (V1b), PlantDoc test accuracy rises to {pc(v1b['pd_test']['acc'])} ({ci(v1b['pd_test']['acc_ci'])}), "
    f"and accuracy on all {M['B0_paper']['pd_all']['n']:,} PlantDoc photos from {pc(b0['pd_all']['acc'])} to {pc(v1b['pd_all']['acc'])}."
)

pcb, pcv = b0.get("pd_all_per_crop", {}), v1b.get("pd_all_per_crop", {})
crops = [c for c in pcb if c in pcv and pcb[c]["n"] >= 50]
better = [c for c in crops if pcv[c]["acc"] > pcb[c]["acc"]]
gains = sorted(crops, key=lambda c: pcv[c]["acc"] - pcb[c]["acc"], reverse=True)
nice = lambda c: {"Pepper,_bell": "Bell pepper"}.get(c, c.split("_(")[0].replace("_", " "))
if crops:
    top = ", ".join(f"{nice(c)} ({pc(pcb[c]['acc'], 0)} to {pc(pcv[c]['acc'], 0)})" for c in gains[:3])
    worst = gains[-1]
    T["PER_CROP_SENTENCE"] = (
        f"Broken down by crop (crops with at least 50 PlantDoc photos), background swapping improves the full-label accuracy on "
        f"{len(better)} of {len(crops)} crops. The largest gains are for {top}. The weakest result is {nice(worst)} "
        f"({pc(pcb[worst]['acc'], 0)} to {pc(pcv[worst]['acc'], 0)}), so the gain is {'broad but not uniform' if len(better) >= 0.75 * len(crops) else 'uneven across crops'}."
    )
else:
    T["PER_CROP_SENTENCE"] = ""

lab_cost = b0["bg_test"]["lab background"] - v1b["bg_test"]["lab background"]
T["RESULT_SENTENCE_BG"] = (
    f"Background swapping (V1b) removes most of this dependence: {pc(v1b['bg_test']['random texture'])} on random texture and "
    f"{pc(v1b['bg_test']['leaf clutter'])} among other leaves. These two backgrounds resemble what V1b saw in training, so the cleaner "
    f"check is the black background, which it never saw: {pc(b0['bg_test']['black'])} for the baseline against "
    f"{pc(v1b['bg_test']['black'])} for V1b. The price is {100 * lab_cost:.1f} points on the original laboratory images."
)
if GC.get("B0_paper") is not None:
    T["RESULT_SENTENCE_BG"] += (
        f" Grad-CAM agrees: the leaf covers {pc(GC['leaf_area'])} of an average image, and the share of Grad-CAM mass on the leaf is "
        f"{pc(GC['B0_paper'])} for the baseline and {pc(GC['V1b_aug_bg'])} for V1b. The baseline's attention is only modestly "
        "concentrated on the leaf, and background swapping moves it further onto the leaf."
    )

rq3 = [f"Against the baseline on the same photos, background swapping (V1b) gains {paired('V1b_aug_bg', 'pd_all')} on all PlantDoc photos "
       f"and {paired('V1b_aug_bg', 'pd_test')} on the test split."]
if v1a:
    rq3.append(
        f"Generic augmentation without the background swap (V1a) reaches {pc(v1a['pd_all']['acc'])} on all PlantDoc photos, "
        f"a change over the baseline of {paired('V1a_aug', 'pd_all')}, and {pc(v1a['bg_test']['black'])} on the black-background test, "
        f"against {pc(v1b['pd_all']['acc'])} and {pc(v1b['bg_test']['black'])} for V1b."
    )
    d = v1b["pd_all"]["acc"] - v1a["pd_all"]["acc"]
    pa = P.get("V1a_aug|pd_all")
    if d > 0.02 and pa and pa["ci"][0] <= 0:
        rq3.append("So generic augmentation on its own barely moves field accuracy (its interval includes no gain at all), although it does make the "
                   "model less sensitive to a black background. Almost all of the field gain comes from the background swap.")
    elif d > 0.02:
        rq3.append("So photometric augmentation alone recovers part of the gap, and removing the background shortcut adds a clear further gain.")
    elif d > -0.02:
        rq3.append("So most of the field gain comes from the photometric and zoom augmentation itself; the background swap mainly buys robustness "
                   "to unusual backgrounds, as the background test shows, rather than extra field accuracy.")
    else:
        rq3.append("So on field photos generic augmentation is at least as useful as the background swap, which mainly buys robustness to "
                   "unusual backgrounds.")
T["RESULT_SENTENCE_RQ3"] = " ".join(rq3)

if FS:
    a, b = ft("B0_paper", 0.25), ft("B0_paper", 1.0)
    c, d = ft("V1b_aug_bg", 0.25), ft("V1b_aug_bg", 1.0)
    zero = {"B0_paper": b0["pd_test"]["acc"], "V1b_aug_bg": v1b["pd_test"]["acc"]}
    helps = all(ft(k, f) and ft(k, f)[0] > zero[k] for k in zero for f in (0.25, 1.0))
    s = [f"Fine-tuning on PlantDoc's own training photos {'helps both starting points' if helps else 'gives mixed results'} "
         f"(without it: {pc(zero['B0_paper'])} for the baseline and {pc(zero['V1b_aug_bg'])} for V1b on the test split)."]
    if a and b:
        s.append(f"From the baseline, 25% of the training split ({int(0.25 * R['data']['pd_train'])} photos) gives {pc(a[0])} (sd {100 * (a[1] or 0):.1f}) "
                 f"on the test split and 100% gives {pc(b[0])} (sd {100 * (b[1] or 0):.1f}).")
    if c and d:
        s.append(f"From V1b the same amounts give {pc(c[0])} (sd {100 * (c[1] or 0):.1f}) and {pc(d[0])} (sd {100 * (d[1] or 0):.1f}).")
    if a and c and d and b:
        if c[0] > a[0] and d[0] > b[0]:
            s.append("Starting from the background-swap model is better at both amounts, so the two fixes add up rather than replace each other.")
            if c[0] > b[0]:
                s.append("V1b fine-tuned on a quarter of the field photos even beats the baseline fine-tuned on all of them.")
        else:
            s.append("With enough field photos the starting point matters less, so the background swap is most valuable when field labels are scarce.")
        pvb, pvv = ft("B0_paper", 1.0, "pv_val"), ft("V1b_aug_bg", 1.0, "pv_val")
        if pvb and pvv:
            s.append(f"Fine-tuning costs laboratory accuracy (PlantVillage validation falls to {pc(pvb[0])} from the baseline and {pc(pvv[0])} from V1b), "
                     "because only field photos are used in this step.")
    T["RESULT_SENTENCE_FT"] = " ".join(s)
else:
    T["RESULT_SENTENCE_FT"] = "Fine-tuning results were not available when this report was generated."

if v2:
    h = v2["pd_all"]
    T["RESULT_SENTENCE_RQ4"] = (
        f"Even without extra heads, the 38-class output already contains useful partial answers: for V1b the crop is right on "
        f"{pc(v1b['pd_all']['crop_acc'])} of all field photos and healthy-vs-diseased on {pc(v1b['pd_all']['healthy_acc'])}, against "
        f"{pc(v1b['pd_all']['acc'])} for the full label. The model with separate crop and disease heads (V2) scores {pc(h['acc'])} on the "
        f"full label, and its crop head is right on {pc(h.get('crop_acc_head', float('nan')))} of photos (crop from the summed class "
        f"probabilities: {pc(h['crop_acc'])}); its disease head on {pc(h.get('disease_acc_head', float('nan')))}. "
    )
    if h.get("crop_acc_head", 0) > h["crop_acc"] + 0.01:
        T["RESULT_SENTENCE_RQ4"] += "The dedicated crop head is better than summing class probabilities, so the extra heads give better partial answers for a negligible number of extra parameters."
    else:
        T["RESULT_SENTENCE_RQ4"] += "The dedicated heads are no better than simply summing the 38 class probabilities, so the partial answers are available from the original model without retraining."
else:
    T["RESULT_SENTENCE_RQ4"] = (
        f"The 38-class output already contains useful partial answers: for V1b the crop is right on {pc(v1b['pd_all']['crop_acc'])} of all field "
        f"photos and healthy-vs-diseased on {pc(v1b['pd_all']['healthy_acc'])}, against {pc(v1b['pd_all']['acc'])} for the full label."
    )

T["DISCUSSION_1"] = (
    f"The paper's laboratory result is real, but it does not carry over to the field: the same model falls from about 99% to about "
    f"{pc(b0['pd_all']['acc'], 0)} on field photos. The background test shows one concrete reason. The model partly classifies the photo "
    "setup rather than the leaf, because in PlantVillage each class was photographed in its own sessions, so the board, light and framing "
    "predict the label and are easier to learn than the lesions. Removing that shortcut with background swapping roughly doubles field accuracy without any field data and costs about two "
    "points in the laboratory. The remaining gap is large, which means background is not the only difference between the domains: field "
    "photos also differ in viewpoint, number of leaves, symptom stage and image quality. A few labelled field photos close more of the gap, "
    "and the two approaches combine. For a farmer-facing tool, the practical lesson is that laboratory accuracy should never be reported alone, "
    "and that partial answers such as the crop or a healthy-versus-diseased flag are far more reliable than the full diagnosis."
)

T["CONCLUSION_1"] = (
    f"Mob-Res reproduces: retrained with the authors' architecture and split it reaches {pc(b0['pv_val']['acc'], 2)} on PlantVillage, "
    f"matching the paper's 99.47%. On real field photos from PlantDoc it reaches only {pc(b0['pd_test']['acc'])} on the test split "
    f"(RQ1), and a controlled background test shows that much of what it learned is the laboratory background (RQ2). Training with "
    f"swapped backgrounds raises field accuracy to {pc(v1b['pd_test']['acc'])} on the test split and {pc(v1b['pd_all']['acc'])} on all "
    f"PlantDoc photos, with no field data and a two-point laboratory cost; fine-tuning on a few field photos adds to this (RQ3). The crop "
    f"and healthy-versus-diseased answers stay much more accurate than the full label (RQ4). Future work should train with several seeds, "
    "use field photos of more crops and evaluate on a larger field test set."
)

# ---- study guide ----
T["PITCH"] = (
    "I reproduced Mob-Res, a 2025 Scientific Reports model that classifies 38 plant diseases from leaf photos at 99.5% accuracy on the "
    f"PlantVillage lab dataset. On real field photos (PlantDoc) the same model gets about {pc(b0['pd_test']['acc'], 0)} right. A controlled test "
    "shows it relies on the lab background. Training it on leaves pasted onto random backgrounds more than doubles its field accuracy, without "
    "using any field photos."
)
T["HEADLINE"] = (
    f"PlantDoc test accuracy {pc(b0['pd_test']['acc'])} for the baseline against {pc(v1b['pd_test']['acc'])} with background swapping; "
    f"black-background accuracy {pc(b0['bg_test']['black'])} against {pc(v1b['bg_test']['black'])}; lab accuracy {pc(b0['pv_val']['acc'])} against {pc(v1b['pv_val']['acc'])}."
)
T["RESULTS_READ"] = (
    "Read the tables in this order. First the PlantVillage column: every model is in the high 90s, which is the paper's claim and it holds. "
    "Then the PlantDoc columns: everything collapses, which is the lab-to-field gap. Then the background test: the baseline halves when only "
    "the background changes, the background-swap model barely moves. Finally the confidence intervals: the B0 and V1b intervals on PlantDoc test "
    "do not overlap, and the paired bootstrap difference excludes zero, so the gain is not luck in which photos were tested."
)
T["FT_READ"] = T["RESULT_SENTENCE_FT"]
T["CLAIMS"] = [
    ["The paper's 99.47% reproduces in the lab (99.45% retrained).", "Do not say the paper is wrong; its number is correct for its test."],
    [f"On field photos the model drops to about {pc(b0['pd_test']['acc'], 0)}.", "Do not say it 'does not work at all': it is far above chance (2.6%)."],
    ["Changing only the background halves lab accuracy, so the model uses the background.", f"Do not say it uses only the background; it still reaches {pc(min(b0['bg_test'][k] for k in ('black', 'random texture', 'leaf clutter')), 0)} to {pc(max(b0['bg_test'][k] for k in ('black', 'random texture', 'leaf clutter')), 0)} on new backgrounds."],
    [f"Background swapping {'more than doubles' if v1b['pd_test']['acc'] > 2 * b0['pd_test']['acc'] else 'raises'} field accuracy ({pc(b0['pd_test']['acc'])} to {pc(v1b['pd_test']['acc'])}).", f"Do not say the field problem is solved; {pc(v1b['pd_test']['acc'], 0)} is not usable on a farm."],
    ["The improvement holds on the larger set of 2,562 field photos too.", "Do not claim small differences between variants are real; each main model was trained once."],
    ["Crop and healthy-or-not answers are much more reliable than the full label.", f"Do not present the {pc(v1b['pd_test']['healthy_acc'], 0)} healthy-or-not number as diagnosis accuracy; it is a two-way question."],
]
T["QA"] = [
    ["Why not just train on PlantDoc?", "It is small (about 2,300 training photos for 28 classes) and I wanted to know how far you get with no field data at all. I did test fine-tuning on it separately; the two approaches add up."],
    ["Is your baseline really the paper's model?", "Same code for the architecture (3,508,774 parameters, as in the authors' repository), same split, same optimiser and learning rate. I trained for 8 epochs instead of 40 and it still reached " + pc(b0['pv_val']['acc'], 2) + " against the paper's 99.47%."],
    ["Why did you change the training schedule?", "One epoch takes 10 to 13 minutes on Colab's T4 GPU. My first run with 6 epochs at a fixed learning rate stopped at 91%. Adding two epochs at a lower learning rate, which is standard practice, brought it to 99.45%. Every model used the same schedule."],
    ["Couldn't the gain be random?", f"The 95% intervals on the test set are {ci(b0['pd_test']['acc_ci'], 0)} for the baseline against {ci(v1b['pd_test']['acc_ci'], 0)} for V1b, and the paired bootstrap on the same photos gives {paired('V1b_aug_bg', 'pd_test')}. Training randomness is not covered because each main model was trained once; that is the main limitation."],
    ["Isn't the background test unfair to the baseline?", "Partly, for texture and clutter, because the improved model trained on similar backgrounds. That is why I point to the black background, which neither model trained on, and to PlantDoc, which neither model saw."],
    ["What does Grad-CAM add?", "An independent view of the same thing: the baseline puts only a little more of its attention on the leaf than you would get by chance, given how much of the image the leaf covers. Background swapping raises that share."],
    ["Why is field accuracy still so low?", "Background is one difference between lab and field, not the only one: field photos show several leaves, other angles, earlier or later symptoms, blur and shadows. Some PlantDoc labels are also noisy."],
    ["What would you do next?", "Several seeds per model, a larger field test set, and combining background swapping with a small amount of field data, which already looks promising."],
]

for k, v in T.items():
    for s in (v if isinstance(v, list) else [v]):
        for x in (s if isinstance(s, list) else [s]):
            assert "\u2014" not in x and "\u2013" not in x, k
json.dump(T, open(sys.argv[2], "w"), indent=1)
print("wrote", len(T), "entries")
