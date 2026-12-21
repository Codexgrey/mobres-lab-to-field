# draw the report's bar charts from results.json as svg, render to png with headless chrome
# usage: python3 make_charts.py results.json outdir
import json, sys, subprocess, pathlib

R = json.load(open(sys.argv[1]))
out = pathlib.Path(sys.argv[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
M = R["models"]
LABEL = {"released": "Released", "B0_paper": "B0", "V1a_aug": "V1a", "V1b_aug_bg": "V1b", "V2_heads": "V2"}
ORDER = [n for n in ["released", "B0_paper", "V1a_aug", "V1b_aug_bg", "V2_heads"] if n in M]
COLOUR = {"released": "#9AA39D", "B0_paper": "#4F6A8F", "V1a_aug": "#C9A227", "V1b_aug_bg": "#2E7D4F", "V2_heads": "#7B5EA7"}
FONT = "Lato, Helvetica, Arial, sans-serif"


def grouped(series, groups, title, ylabel, fname, ymax=1.0):
    # series: list of (name, colour); groups: list of (label, [values per series])
    W, H, L, B, T = 1200, 520, 90, 70, 70
    pw, ph = W - L - 30, H - B - T
    gw = pw / len(groups); bw = min(46, gw * 0.8 / len(series))
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{L}" y="32" font-size="22" font-weight="700" fill="#1a1a1a">{title}</text>']
    steps = round(ymax * 10)
    for i in range(steps + 1):
        y = T + ph - ph * i / steps
        s.append(f'<line x1="{L}" x2="{W - 30}" y1="{y}" y2="{y}" stroke="#e5e5e5"/>')
        s.append(f'<text x="{L - 10}" y="{y + 5}" font-size="15" text-anchor="end" fill="#6a6a6a">{10 * i}%</text>')
    s.append(f'<text x="22" y="{T + ph / 2}" font-size="15" fill="#6a6a6a" transform="rotate(-90 22 {T + ph / 2})" text-anchor="middle">{ylabel}</text>')
    for gi, (gl, vals) in enumerate(groups):
        x0 = L + gi * gw + (gw - bw * len(series)) / 2
        for si, v in enumerate(vals):
            if v is None:
                continue
            h = ph * v / ymax; x = x0 + si * bw; y = T + ph - h
            s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 4:.1f}" height="{h:.1f}" fill="{series[si][1]}" rx="2"/>')
            s.append(f'<text x="{x + (bw - 4) / 2:.1f}" y="{y - 6:.1f}" font-size="13" text-anchor="middle" fill="#2c2c2c">{100 * v:.0f}</text>')
        s.append(f'<text x="{L + gi * gw + gw / 2:.1f}" y="{T + ph + 26}" font-size="16" text-anchor="middle" fill="#1a1a1a">{gl}</text>')
    lx = L
    for name, col in series:
        s.append(f'<rect x="{lx}" y="{H - 24}" width="16" height="16" fill="{col}"/><text x="{lx + 22}" y="{H - 11}" font-size="15" fill="#2c2c2c">{name}</text>')
        lx += 30 + 9 * len(name)
    s.append("</svg>")
    svg = out / f"{fname}.svg"; svg.write_text("\n".join(s))
    html = out / f"{fname}.html"
    html.write_text(f'<!doctype html><html><body style="margin:0">{svg.read_text()}</body></html>')
    subprocess.run(["google-chrome", "--headless=new", "--hide-scrollbars", f"--window-size={W},{H}", "--force-device-scale-factor=2",
                    f"--user-data-dir={out}/prof", f"--screenshot={out}/{fname}.png", f"file://{html}"], capture_output=True)
    print("wrote", out / f"{fname}.png")


# field accuracy by measure, one bar per model
measures = [("acc", "38-class"), ("crop_acc", "Crop"), ("disease_acc", "Disease"), ("healthy_acc", "Healthy vs diseased"), ("top5", "Top-5")]
grouped([(LABEL[n], COLOUR[n]) for n in ORDER],
        [(lab, [M[n]["pd_all"][k] for n in ORDER]) for k, lab in measures],
        f"Accuracy on all {M['B0_paper']['pd_all']['n']:,} PlantDoc field photos", "accuracy", "fig_plantdoc")

# background test
bgs = ["lab background", "black", "random texture", "leaf clutter"]
grouped([(LABEL[n], COLOUR[n]) for n in ORDER],
        [(b.capitalize(), [M[n]["bg_test"][b] for n in ORDER]) for b in bgs],
        "Same 3,000 leaves, only the background changed", "accuracy", "fig_bgchart")

# fine-tuning
FS = R.get("finetune_summary", {})
if FS:
    g = lambda b, f: FS.get(f"{b}|{f}", [None])["pd_test"][0] if f"{b}|{f}" in FS else None
    grouped([("Start from B0", "#4F6A8F"), ("Start from V1b", "#2E7D4F")],
            [("No field photos", [M["B0_paper"]["pd_test"]["acc"], M["V1b_aug_bg"]["pd_test"]["acc"]]),
             (f"+ {int(0.25 * R['data']['pd_train'])} field photos", [g("B0_paper", 0.25), g("V1b_aug_bg", 0.25)]),
             (f"+ {R['data']['pd_train']:,} field photos", [g("B0_paper", 1.0), g("V1b_aug_bg", 1.0)])],
            "PlantDoc test accuracy after fine-tuning (mean of 3 seeds)", "accuracy", "fig_finetune", ymax=0.6)
