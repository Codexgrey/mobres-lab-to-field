# write the data-driven deck slides (ablation, heads) from results.json
# usage: python3 make_slides.py results.json deck/project/slides
import json, sys, pathlib
R = json.load(open(sys.argv[1])); out = pathlib.Path(sys.argv[2]); M = R["models"]
pc = lambda v: f"{100 * v:.1f}%"
FILL = {"B0_paper": "lab", "V1a_aug": "grey", "V1b_aug_bg": "fix", "V2_heads": "field"}
NAME = {"B0_paper": "B0 baseline", "V1a_aug": "V1a augmentation", "V1b_aug_bg": "V1b + background swap", "V2_heads": "V2 + crop and disease heads"}


def group(label, vals):
    # one labelled block with a bar per model
    bars = "".join(f'<div class="bar"><div class="track"><div class="fill-{FILL[n]}" style="width: {100 * v:.1f}%;"></div></div>'
                   f'<p class="bar-val {"fix" if FILL[n] == "fix" else "muted" if FILL[n] == "grey" else FILL[n]}">{pc(v)}</p></div>' for n, v in vals)
    return f'<div class="bar"><p class="bar-label">{label}</p><div class="pair" style="flex: 1;">{bars}</div></div>'


order = [n for n in ["B0_paper", "V1a_aug", "V1b_aug_bg", "V2_heads"] if n in M]
legend = "".join(f'<p class="chip chip-{FILL[n]}">{NAME[n]}</p>' for n in order)
v1a, v1b, b0 = M.get("V1a_aug"), M["V1b_aug_bg"], M["B0_paper"]
if v1a:
    gain_a = v1a["pd_all"]["acc"] - b0["pd_all"]["acc"]; gain_b = v1b["pd_all"]["acc"] - b0["pd_all"]["acc"]
    share = gain_a / gain_b if gain_b > 0 else 0
    verdict = ("Generic augmentation gives part of the gain; the background swap adds the rest." if 0.15 < share < 0.85 else
               "Generic augmentation alone gives most of the gain; the background swap adds little on top." if share >= 0.85 else
               "Generic augmentation alone barely helps; the gain comes from the background swap.")
    (out / "ablation.html").write_text(f'''<section id="ablation" style="gap: 28px;">
  <h2>RQ3: which ingredient does the work?</h2>
  <div class="legend">{legend}</div>
  <div class="chart" style="flex: 1; justify-content: center; gap: 26px;">
    {group("PlantDoc, all 2,562 field photos", [(n, M[n]["pd_all"]["acc"]) for n in order])}
    {group("Lab leaf on black", [(n, M[n]["bg_test"]["black"]) for n in order])}
    {group("PlantVillage (lab)", [(n, M[n]["pv_val"]["acc"]) for n in order])}
  </div>
  <p style="font-size: 28px;">{verdict} On all field photos: B0 {pc(b0["pd_all"]["acc"])}, V1a {pc(v1a["pd_all"]["acc"])}, V1b {pc(v1b["pd_all"]["acc"])}.</p>
  <aside>This is the ablation: the same model and recipe, changing one ingredient at a time. V1a adds ordinary augmentation (flips, crops, colour changes) but keeps the lab background. V1b adds the background swap on top. V2 adds the two extra output heads on top of V1b. {verdict} Each model was trained once, so a difference of one or two points between neighbours should not be over-read.</aside>
</section>
''')
    print("wrote ablation")

v2 = M.get("V2_heads")
if v2:
    h = v2["pd_all"]
    rows = [("Crop, from 38 classes", h["crop_acc"], "lab"), ("Crop, own head", h.get("crop_acc_head"), "fix"),
            ("Disease, from 38 classes", h["disease_acc"], "lab"), ("Disease, own head", h.get("disease_acc_head"), "fix"),
            ("Full 38-class label", h["acc"], "grey")]
    bars = "".join(f'<div class="bar"><p class="bar-label">{l}</p><div class="track"><div class="fill-{c}" style="width: {100 * v:.1f}%;"></div></div>'
                   f'<p class="bar-val {"muted" if c == "grey" else c}">{pc(v)}</p></div>' for l, v, c in rows if v is not None)
    better = h.get("crop_acc_head", 0) > h["crop_acc"] + 0.01
    msg = ("The dedicated crop head beats summing the 38 class probabilities." if better else
           "The extra heads are no better than summing the 38 class probabilities: the partial answers were already there.")
    (out / "heads.html").write_text(f'''<section id="heads" style="gap: 30px;">
  <h2>RQ4: partial answers are much more reliable</h2>
  <p class="note">V2 on all {h["n"]:,} PlantDoc field photos. Healthy vs diseased: {pc(h["healthy_acc"])} (a two-way question, chance 50%).</p>
  <div class="chart" style="flex: 1; justify-content: center; gap: 24px;">{bars}</div>
  <p style="font-size: 28px;">{msg} "This is a tomato with some disease" is right far more often than the exact class.</p>
  <aside>V2 adds two small extra outputs to V1b: one names the crop (14 options), one names the disease type (20 options). The question is whether a model unsure of the exact class can still give a useful partial answer. The crop is right {pc(max(h["crop_acc"], h.get("crop_acc_head") or 0))} of the time against {pc(h["acc"])} for the full label. {msg} Healthy versus diseased is {pc(h["healthy_acc"])}, but remember that is a yes-or-no question, so chance is 50%.</aside>
</section>
''')
    print("wrote heads")
