# builds MobRes_project.ipynb (run with: python3 make_project_nb.py)
import json

cells = []
def md(s): cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n")))
def code(s): cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n")))

md("""
# Mob-Res from lab to field: reproduction and improvement
Collins Ovuakporaye · MSc Computer Engineering · CMPE545 Introduction to AI, ANN & DL

Paper: Pal et al., *Scientific Reports* 15 (2025), doi:10.1038/s41598-025-94083-1. Code: github.com/Chiranjit369/Mob-Res

**Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. The first **Run all** is a quick smoke check on tiny subsets (about 30 minutes, mostly downloads); run all again for the full run. Results are cached in `/content/out`, so a rerun skips finished work.
""")

code(r'''
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"   # keras 2, needed for the released checkpoint
!nvidia-smi -L
import json, time, numpy as np, tensorflow as tf, tf_keras as keras
from pathlib import Path
from tf_keras import layers as L
import matplotlib.pyplot as plt
print("TF", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))

BATCH, IMG = 32, 128
OUT = Path("/content/out"); OUT.mkdir(exist_ok=True)
SMOKE = not (OUT / "smoke_ok").exists()   # first "run all" is a quick check on tiny subsets; the second is the full run
EPOCHS = 1 if SMOKE else 6
print("SMOKE RUN" if SMOKE else "FULL RUN")
RES = OUT / ("results_smoke.json" if SMOKE else "results.json")
R = json.load(open(RES)) if RES.exists() else {}
PRED = {}
def save():
    json.dump(R, open(RES, "w"), indent=1, default=float)
keras.mixed_precision.set_global_policy("mixed_float16")   # speed on the T4; output layers stay float32
''')

md("## 1. Data: authors' repo and checkpoint, PlantVillage (colour + segmented), PlantDoc (field photos)")
code(r'''
%cd /content
!test -d Mob-Res || git clone -q --depth 1 https://github.com/Chiranjit369/Mob-Res.git
!test -d PlantDoc-Dataset || git clone -q --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git
!test -d PlantVillage-Dataset || (git clone -q --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git && cd PlantVillage-Dataset && git sparse-checkout set raw/color raw/segmented)
!du -sh /content/PlantVillage-Dataset/raw/* /content/PlantDoc-Dataset
''')

code(r'''
REPO = Path("/content/Mob-Res"); VAL = REPO / "PlantVillage Validation"
PVC = Path("/content/PlantVillage-Dataset/raw/color"); PVS = Path("/content/PlantVillage-Dataset/raw/segmented")
PD = Path("/content/PlantDoc-Dataset")
classes = sorted(os.listdir(VAL)); assert len(classes) == 38
CROPS = sorted({c.split("___")[0] for c in classes})
def disease_of(c):
    d = c.split("___")[1].lower()
    for key, name in [("healthy", "healthy"), ("scab", "scab"), ("black_rot", "black_rot"), ("rust", "rust"),
                      ("powdery", "powdery_mildew"), ("gray_leaf", "gray_leaf_spot"), ("northern", "northern_leaf_blight"),
                      ("isariopsis", "isariopsis_leaf_spot"), ("esca", "esca"), ("greening", "citrus_greening"),
                      ("bacterial", "bacterial_spot"), ("early", "early_blight"), ("late", "late_blight"),
                      ("scorch", "leaf_scorch"), ("mold", "leaf_mold"), ("septoria", "septoria_leaf_spot"),
                      ("spider", "spider_mites"), ("target", "target_spot"), ("curl", "yellow_leaf_curl_virus"),
                      ("mosaic", "mosaic_virus")]:
        if key in d: return name
    raise ValueError(c)
DISEASES = sorted({disease_of(c) for c in classes})
CROP_IDX = np.array([CROPS.index(c.split("___")[0]) for c in classes])
DIS_IDX = np.array([DISEASES.index(disease_of(c)) for c in classes])
HEALTHY = DISEASES.index("healthy")
print(len(CROPS), "crops:", CROPS); print(len(DISEASES), "diseases:", DISEASES)
''')

code(r'''
# load every PlantVillage image at 128x128 plus a leaf mask from the segmented copy; cache as .npy
from multiprocessing import Pool
from PIL import Image
from scipy import ndimage as ndi
CACHE = Path("/content/cache"); CACHE.mkdir(exist_ok=True)

def load_pair(args):
    cp, sp = args
    try:
        im = Image.open(cp); im.draft("RGB", (256, 256))
        x = np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), np.uint8)
    except Exception:
        return None, None, False
    ok = False; m = np.full((IMG, IMG), 255, np.uint8)
    if sp is not None:
        try:
            a = np.asarray(Image.open(sp).convert("RGB"), np.uint8)
            b = a.max(-1) > 25
            b = ndi.binary_opening(b, iterations=2); b = ndi.binary_fill_holes(b)
            lab, n = ndi.label(b)
            if n > 1:
                b = lab == (1 + np.argmax(ndi.sum(b, lab, range(1, n + 1))))
            frac = b.mean()
            if 0.05 < frac < 0.95:
                m = np.asarray(Image.fromarray((b * 255).astype(np.uint8)).resize((IMG, IMG), Image.BILINEAR), np.uint8); ok = True
        except Exception:
            pass
    return x, m, ok

if not (CACHE / "pv_x.npy").exists():
    val_names = {(c, f.name) for c in classes for f in (VAL / c).iterdir()}
    items = []
    for ci, c in enumerate(classes):
        seg = {f.stem.replace("_final_masked", "").lower(): f for f in (PVS / c).iterdir()} if (PVS / c).exists() else {}
        for f in sorted((PVC / c).iterdir()):
            items.append((f, seg.get(f.stem.lower()), ci, (c, f.name) in val_names))
    t = time.time()
    X = np.zeros((len(items), IMG, IMG, 3), np.uint8); M = np.zeros((len(items), IMG, IMG), np.uint8)
    ok = np.zeros(len(items), bool); good = np.zeros(len(items), bool)
    with Pool(os.cpu_count()) as pool:
        for i, (x, m, k) in enumerate(pool.imap(load_pair, [(a, b) for a, b, _, _ in items], chunksize=64)):
            if x is not None:
                X[i], M[i], ok[i], good[i] = x, m, k, True
    y = np.array([ci for _, _, ci, _ in items]); isval = np.array([v for _, _, _, v in items])
    X, M, ok, y, isval = X[good], M[good], ok[good], y[good], isval[good]
    for k, v in dict(pv_x=X, pv_m=M, pv_ok=ok, pv_y=y, pv_val=isval).items(): np.save(CACHE / f"{k}.npy", v)
    print(f"loaded {len(X):,} images in {time.time()-t:.0f}s")
X, M, ok, y, isval = (np.load(CACHE / f"{k}.npy", mmap_mode="r") for k in ["pv_x", "pv_m", "pv_ok", "pv_y", "pv_val"])
X_tr, y_tr, M_tr = X[~isval], y[~isval], M[~isval]
X_va, y_va, M_va, ok_va = X[isval], y[isval], M[isval], ok[isval]
del X, M
print(f"PlantVillage train {len(X_tr):,} (paper 43,444) | val {len(X_va):,} (paper 10,861) | usable leaf masks {ok.mean():.1%}")
R["data"] = dict(pv_train=len(X_tr), pv_val=len(X_va), mask_ok=float(ok.mean()))
if SMOKE:
    r = np.random.default_rng(0); i = r.choice(len(X_tr), 1500, replace=False); X_tr, y_tr, M_tr = X_tr[i], y_tr[i], M_tr[i]
    i = r.choice(len(X_va), 600, replace=False); X_va, y_va, M_va, ok_va = X_va[i], y_va[i], M_va[i], ok_va[i]
''')

code(r'''
# PlantDoc field photos: map its 27 (+1 train-only) classes onto PlantVillage, drop train images that duplicate test images
MAP = {
 "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy", "Apple rust leaf": "Apple___Cedar_apple_rust",
 "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot", "Bell_pepper leaf": "Pepper,_bell___healthy",
 "Blueberry leaf": "Blueberry___healthy", "Cherry leaf": "Cherry_(including_sour)___healthy",
 "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
 "Corn rust leaf": "Corn_(maize)___Common_rust_", "Peach leaf": "Peach___healthy",
 "Potato leaf early blight": "Potato___Early_blight", "Potato leaf late blight": "Potato___Late_blight",
 "Raspberry leaf": "Raspberry___healthy", "Soyabean leaf": "Soybean___healthy", "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
 "Strawberry leaf": "Strawberry___healthy", "Tomato Early blight leaf": "Tomato___Early_blight",
 "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot", "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
 "Tomato leaf late blight": "Tomato___Late_blight", "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
 "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato leaf": "Tomato___healthy",
 "Tomato mold leaf": "Tomato___Leaf_Mold", "grape leaf black rot": "Grape___Black_rot", "grape leaf": "Grape___healthy",
 "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}
def load_any(p):
    try:
        im = Image.open(p); im.draft("RGB", (512, 512))
        return np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), np.uint8)
    except Exception:
        return None
def load_pd(split):
    xs, ys = [], []
    for d in sorted(os.listdir(PD / split)):
        if d.strip() not in MAP: print("unmapped folder:", split, d); continue
        for f in sorted((PD / split / d).iterdir()):
            a = load_any(f)
            if a is not None: xs.append(a); ys.append(classes.index(MAP[d.strip()]))
    return np.stack(xs), np.array(ys)
def dhash(a):
    g = np.asarray(Image.fromarray(a).convert("L").resize((9, 8), Image.BILINEAR), np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()
Xd_te, yd_te = load_pd("test"); Xd_tr, yd_tr = load_pd("train")
ht = np.stack([dhash(a) for a in Xd_te]); hr = np.stack([dhash(a) for a in Xd_tr])
dup = ((hr[:, None, :] != ht[None, :, :]).sum(-1) <= 4).any(1)
Xd_tr, yd_tr = Xd_tr[~dup], yd_tr[~dup]
Xd_all, yd_all = np.concatenate([Xd_tr, Xd_te]), np.concatenate([yd_tr, yd_te])
PD_CLASSES = np.unique(yd_all)
print(f"PlantDoc test {len(Xd_te)} | train {len(Xd_tr)} after removing {dup.sum()} near-duplicates of test images | {len(PD_CLASSES)} classes")
R["data"].update(pd_test=len(Xd_te), pd_train=len(Xd_tr), pd_train_dups_removed=int(dup.sum()), pd_classes=len(PD_CLASSES))
save()
''')

code(r'''
fig, ax = plt.subplots(2, 6, figsize=(15, 5.6))
r = np.random.default_rng(3)
for j, i in enumerate(r.choice(len(X_va), 6, replace=False)):
    ax[0, j].imshow(X_va[i]); ax[0, j].set_title(classes[y_va[i]].replace("___", "\n"), fontsize=8)
for j, i in enumerate(r.choice(len(Xd_te), 6, replace=False)):
    ax[1, j].imshow(Xd_te[i]); ax[1, j].set_title(classes[yd_te[i]].replace("___", "\n"), fontsize=8)
for a in ax.flat: a.axis("off")
ax[0, 0].text(-20, 64, "PlantVillage\n(lab)", ha="right", va="center", fontsize=11)
ax[1, 0].text(-20, 64, "PlantDoc\n(field)", ha="right", va="center", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "fig_samples.png", dpi=110); plt.show()
''')

md("""
## 2. Model and input pipelines
The model is the authors' code from `Mob-Res_Code.ipynb`, unchanged, except that the softmax layer runs in float32 for mixed precision and the variant V2 has two extra output heads. Like the authors, images go in as raw 0–255 pixels.

Improvement pipelines (training only):
* **aug**: random flips, random crops/zoom, brightness, contrast, saturation and colour casts, blur and sensor noise.
* **aug + background swap**: the same, plus the leaf (cut out with the PlantVillage segmented masks) is pasted onto random backgrounds: smooth colour textures, or clutter made of other leaves. Zoom-out makes the leaf smaller in the frame, like a field photo.
""")

code(r'''
def residual_block(x, filters, kernel_size=3, stride=1):
    shortcut = x
    x = L.Conv2D(filters, kernel_size=kernel_size, strides=stride, padding="same")(x)
    x = L.BatchNormalization()(x); x = L.ReLU()(x)
    x = L.Conv2D(filters, kernel_size=kernel_size, strides=stride, padding="same")(x)
    x = L.BatchNormalization()(x)
    if x.shape[-1] != shortcut.shape[-1]:
        shortcut = L.Conv2D(filters, (1, 1), padding="same")(shortcut); shortcut = L.BatchNormalization()(shortcut)
    x = L.Add()([x, shortcut]); x = L.ReLU()(x)
    return x

def build(heads=False):
    inp = L.Input((IMG, IMG, 3))
    f1 = residual_block(residual_block(residual_block(inp, 64), 128), 256)          # path 1 (residual branch)
    f2 = keras.applications.MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG, IMG, 3))(inp)  # path 2
    g = L.Concatenate()([L.GlobalAveragePooling2D()(f1), L.GlobalAveragePooling2D()(f2)])
    out = L.Dense(38, activation="softmax", dtype="float32", name="cls")(g)
    outs = [out]
    if heads:
        outs += [L.Dense(len(CROPS), activation="softmax", dtype="float32", name="crop")(g),
                 L.Dense(len(DISEASES), activation="softmax", dtype="float32", name="dis")(g)]
    m = keras.Model(inp, outs if heads else out)
    gm = keras.Model(inp, [f1, f2, out])     # same weights, used for grad-cam
    return m, gm

m, _ = build(); print(f"params {m.count_params():,} (paper 3.51M, authors' code 3,508,774)"); R["params"] = int(m.count_params()); del m
''')

code(r'''
def noise_bg(B, uni):
    n1 = tf.image.resize(uni([B, 4, 4, 3], 0., 255.), [IMG, IMG], "bicubic")
    n2 = tf.image.resize(uni([B, 16, 16, 3], -60., 60.), [IMG, IMG], "bilinear")
    t = tf.clip_by_value(n1 + n2 + uni([B, IMG, IMG, 3], -15., 15.), 0., 255.); g = tf.reduce_mean(t, -1, keepdims=True); return g + (t - g) * uni([B, 1, 1, 1], 0.15, 0.8)

def swap_bg(x, m, uni, shift):
    # x: [B,H,W,3] 0-255, m: [B,H,W,1] 0-1 leaf mask
    B = tf.shape(x)[0]
    noise = noise_bg(B, uni)
    ox = tf.roll(tf.roll(x, 1, 0), shift, 2); om = tf.roll(tf.roll(m, 1, 0), shift, 2)
    clutter = om * ox + (1 - om) * noise
    bg = tf.where(uni([B, 1, 1, 1], 0., 1.) < 0.5, noise, clutter)
    return m * x + (1 - m) * bg

GK = np.exp(-((np.arange(5) - 2) ** 2) / (2 * 1.2 ** 2)); GK = np.outer(GK, GK); GK /= GK.sum()
GK = tf.constant(np.tile(GK[:, :, None, None], (1, 1, 3, 1)), tf.float32)
uni = lambda s, a, b: tf.random.uniform(s, a, b)

def augment(x, m, bg):
    B = tf.shape(x)[0]
    xm = tf.concat([x, m], -1)
    xm = tf.where(uni([B, 1, 1, 1], 0., 1.) < 0.5, tf.reverse(xm, [2]), xm)
    xm = tf.where(uni([B, 1, 1, 1], 0., 1.) < 0.5, tf.reverse(xm, [1]), xm)
    s = uni([B], 0.6, 1.5) if bg else uni([B], 0.6, 1.0)        # s > 1 zooms out (leaf smaller, more background)
    y0 = uni([B], 0., 1.) * (1 - s); x0 = uni([B], 0., 1.) * (1 - s)
    xm = tf.image.crop_and_resize(xm, tf.stack([y0, x0, y0 + s, x0 + s], 1), tf.range(B), [IMG, IMG], extrapolation_value=0.)
    x, m = xm[..., :3], xm[..., 3:]
    if bg:
        sw = swap_bg(x, m, uni, tf.random.uniform([], -IMG // 2, IMG // 2, tf.int32))
        keep = (uni([B, 1, 1, 1], 0., 1.) < 0.15) & (tf.reshape(s, [B, 1, 1, 1]) <= 1.0)   # sometimes keep the lab background
        x = tf.where(keep, x, sw)
    x = x / 255.
    x = x + uni([B, 1, 1, 1], -0.15, 0.15)
    mu = tf.reduce_mean(x, [1, 2, 3], keepdims=True); x = (x - mu) * uni([B, 1, 1, 1], 0.7, 1.3) + mu
    gr = tf.reduce_mean(x, -1, keepdims=True); x = gr + (x - gr) * uni([B, 1, 1, 1], 0.6, 1.4)
    x = x * uni([B, 1, 1, 3], 0.9, 1.1)
    x = tf.where(uni([B, 1, 1, 1], 0., 1.) < 0.3, tf.nn.depthwise_conv2d(x, GK, [1, 1, 1, 1], "SAME"), x)
    x = x + tf.random.normal(tf.shape(x)) * uni([B, 1, 1, 1], 0., 0.04)
    return tf.clip_by_value(x, 0., 1.) * 255.

def targets(yb, heads):
    if not heads: return yb
    return {"cls": yb, "crop": tf.gather(CROP_IDX, yb), "dis": tf.gather(DIS_IDX, yb)}

def ds_train(X, Y, M, seed, aug=None, heads=False, bs=BATCH):
    rng = np.random.default_rng(seed)
    def g():
        p = rng.permutation(len(X))
        for i in range(0, len(p) - bs + 1, bs):
            j = np.sort(p[i:i + bs]); yield X[j], M[j], Y[j]
    sig = (tf.TensorSpec([None, IMG, IMG, 3], tf.uint8), tf.TensorSpec([None, IMG, IMG], tf.uint8), tf.TensorSpec([None], tf.int64))
    def f(x, m, yb):
        x = tf.cast(x, tf.float32); m = tf.cast(m, tf.float32)[..., None] / 255.
        if aug is not None: x = augment(x, m, bg=(aug == "bg"))
        return x, targets(yb, heads)
    return tf.data.Dataset.from_generator(g, output_signature=sig).map(f, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

def ds_eval(X, Y=None, heads=False, bs=128):
    def g():
        for i in range(0, len(X), bs):
            yield (X[i:i + bs], Y[i:i + bs]) if Y is not None else X[i:i + bs]
    if Y is None:
        return tf.data.Dataset.from_generator(g, output_signature=tf.TensorSpec([None, IMG, IMG, 3], tf.uint8)).map(lambda x: tf.cast(x, tf.float32)).prefetch(2)
    sig = (tf.TensorSpec([None, IMG, IMG, 3], tf.uint8), tf.TensorSpec([None], tf.int64))
    return tf.data.Dataset.from_generator(g, output_signature=sig).map(lambda x, yb: (tf.cast(x, tf.float32), targets(yb, heads))).prefetch(2)

# show what the improved pipeline feeds the network
ai = np.random.default_rng(5).choice(len(X_tr), 8, replace=False)
xb = augment(tf.constant(X_tr[ai], tf.float32), tf.constant(M_tr[ai], tf.float32)[..., None] / 255., bg=True)
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
for j in range(8):
    ax[0, j].imshow(X_tr[ai[j]]); ax[1, j].imshow(xb[j].numpy().astype(np.uint8))
for a in ax.flat: a.axis("off")
ax[0, 0].set_title("original (lab)", loc="left"); ax[1, 0].set_title("aug + background swap", loc="left")
plt.tight_layout(); plt.savefig(OUT / "fig_aug.png", dpi=110); plt.show()
''')

md("""
## 3. Evaluation
* **PlantVillage validation** (in-domain, the paper's split).
* **Background test**: a fixed set of 3,000 validation leaves shown on their lab background, a black background, a random texture, and other-leaf clutter. If accuracy falls when only the background changes, the model is using the background.
* **PlantDoc test** (236 field photos, never used for training or model selection) and **PlantDoc all** (test + de-duplicated train, about 2,500 photos) for zero-shot models. Crop, disease and healthy-vs-diseased answers come from summing the 38 class probabilities per crop or per disease.
* 95% confidence intervals by bootstrap; differences between models by paired bootstrap.
""")

code(r'''
from sklearn.metrics import f1_score
C_ONE = np.eye(len(CROPS))[CROP_IDX]; D_ONE = np.eye(len(DISEASES))[DIS_IDX]

def boot_ci(c, n=2000, seed=0):
    r = np.random.default_rng(seed); i = r.integers(0, len(c), (n, len(c))); b = c[i].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def summarize(p, yy, heads_out=None):
    pred = p.argmax(1); c = pred == yy
    d = dict(n=int(len(yy)), acc=float(c.mean()), acc_ci=boot_ci(c),
             macro_f1=float(f1_score(yy, pred, labels=np.unique(yy), average="macro", zero_division=0)),
             top5=float((np.argsort(-p, 1)[:, :5] == yy[:, None]).any(1).mean()),
             crop_acc=float(((p @ C_ONE).argmax(1) == CROP_IDX[yy]).mean()),
             disease_acc=float(((p @ D_ONE).argmax(1) == DIS_IDX[yy]).mean()),
             healthy_acc=float((((p @ D_ONE)[:, HEALTHY] > 0.5) == (DIS_IDX[yy] == HEALTHY)).mean()))
    pr = PD_CLASSES[p[:, PD_CLASSES].argmax(1)]
    d["acc_restricted_to_plantdoc_classes"] = float((pr == yy).mean())
    if heads_out is not None:
        pc, pdz = heads_out
        d["crop_acc_head"] = float((pc.argmax(1) == CROP_IDX[yy]).mean())
        d["disease_acc_head"] = float((pdz.argmax(1) == DIS_IDX[yy]).mean())
        d["healthy_acc_head"] = float(((pdz.argmax(1) == HEALTHY) == (DIS_IDX[yy] == HEALTHY)).mean())
    return d

def per_crop(p, yy):
    pred = p.argmax(1); out = {}
    for ci, cn in enumerate(CROPS):
        s = CROP_IDX[yy] == ci
        if s.sum(): out[cn] = dict(n=int(s.sum()), acc=float((pred[s] == yy[s]).mean()), crop_acc=float(((p[s] @ C_ONE).argmax(1) == ci).mean()))
    return out

def predict(m, X):
    o = m.predict(ds_eval(X), verbose=0)
    return (o[0], (o[1], o[2])) if isinstance(o, list) else (o, None)

# fixed background test set
r = np.random.default_rng(0)
bi = r.choice(np.where(ok_va)[0], min(3000, ok_va.sum()), replace=False)
gen = tf.random.Generator.from_seed(0)
guni = lambda s, a, b: gen.uniform(s, a, b)
BGT = {"lab background": X_va[bi], "black": (X_va[bi] * (M_va[bi][..., None] / 255.)).astype(np.uint8)}
for kind in ["random texture", "leaf clutter"]:
    parts = []
    for i in range(0, len(bi), 256):
        x = tf.constant(X_va[bi[i:i+256]], tf.float32); mm = tf.constant(M_va[bi[i:i+256]], tf.float32)[..., None] / 255.
        if kind == "random texture":
            o = mm * x + (1 - mm) * noise_bg(tf.shape(x)[0], guni)
        else:
            o = mm * x + (1 - mm) * tf.roll(tf.roll(x, 7, 0), IMG // 3, 2)   # other lab leaves, shifted
        parts.append(tf.cast(tf.clip_by_value(o, 0, 255), tf.uint8).numpy())
    BGT[kind] = np.concatenate(parts)
y_bg = y_va[bi]
fig, ax = plt.subplots(1, 4, figsize=(10, 2.9))
for a, (k, v) in zip(ax, BGT.items()): a.imshow(v[5]); a.set_title(k); a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "fig_bgtest.png", dpi=110); plt.show()

def evaluate(name, m, zero_shot=True):
    t = time.time(); d = {}
    p, h = predict(m, X_va); d["pv_val"] = summarize(p, y_va, h)
    d["bg_test"] = {k: float((predict(m, v)[0].argmax(1) == y_bg).mean()) for k, v in BGT.items()}
    p, h = predict(m, Xd_te); d["pd_test"] = summarize(p, yd_te, h); PRED[(name, "pd_test")] = p.argmax(1) == yd_te
    if zero_shot:
        p, h = predict(m, Xd_all); d["pd_all"] = summarize(p, yd_all, h); d["pd_all_per_crop"] = per_crop(p, yd_all)
        PRED[(name, "pd_all")] = p.argmax(1) == yd_all
    R.setdefault("models", {})[name] = d; save()
    print(f"{name}: PV val {d['pv_val']['acc']:.4f} | bg test {d['bg_test']} | PlantDoc test {d['pd_test']['acc']:.3f} {d['pd_test']['acc_ci']}"
          + (f" | PlantDoc all {d['pd_all']['acc']:.3f} crop {d['pd_all']['crop_acc']:.3f} healthy {d['pd_all']['healthy_acc']:.3f}" if zero_shot else "")
          + f"  ({time.time()-t:.0f}s)")
    return d
''')

md("## 4. Released checkpoint (trained by the authors on PlantVillage + Plant Disease Expert)")
code(r'''
if True:   # always re-evaluate (cheap), so paired comparisons have predictions
    rel = keras.models.load_model(str(REPO / "Mob-Res_(A+B)Bf_config.keras"))
    evaluate("released", rel); del rel
''')

md("""
## 5. Training runs
| name | what changes | why |
|---|---|---|
| B0_paper | nothing: paper recipe (Adam 1e-3, no augmentation) on PlantVillage only | honest baseline |
| V1a_aug | + standard augmentation | is generic augmentation enough? |
| V1b_aug_bg | + augmentation + background swap | does removing the background shortcut help? |
| V2_heads | V1b + separate crop and disease heads | useful partial answers |

All runs: same seed, batch 32, up to 6 epochs at learning rate 1e-3 with early stopping on PlantVillage validation loss (patience 2, best weights kept), then 2 epochs at 1e-4. PlantDoc is never used for model selection.
""")

code(r'''
class EpochTime(keras.callbacks.Callback):
    def on_epoch_begin(self, e, logs=None): self.t = time.time()
    def on_epoch_end(self, e, logs=None): print(f"  epoch {e+1}: {time.time()-self.t:.0f}s")

def train_run(name, aug=None, heads=False, seed=42, epochs=EPOCHS):
    w = OUT / f"{name}{'_smoke' if SMOKE else ''}.weights.h5"
    keras.utils.set_random_seed(seed)
    m, gm = build(heads=heads)
    if w.exists():
        m.load_weights(str(w)); print("loaded", w.name); return m, gm
    loss = "sparse_categorical_crossentropy"
    if heads:
        m.compile(keras.optimizers.Adam(1e-3), loss={"cls": loss, "crop": loss, "dis": loss},
                  loss_weights={"cls": 1.0, "crop": 0.5, "dis": 0.5}, metrics={"cls": "accuracy"})
    else:
        m.compile(keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    t = time.time()
    h = m.fit(ds_train(X_tr, y_tr, M_tr, seed, aug=aug, heads=heads), validation_data=ds_eval(X_va, y_va, heads=heads),
              epochs=epochs, verbose=2, callbacks=[EpochTime(), keras.callbacks.EarlyStopping("val_loss", patience=2, restore_best_weights=True)])
    m.save_weights(str(w))
    R.setdefault("train", {})[name] = dict(history={k: [float(v) for v in vs] for k, vs in h.history.items()},
                                           epochs_run=len(h.history["loss"]), minutes=(time.time() - t) / 60, seed=seed, aug=aug, heads=heads)
    save(); return m, gm

def polish(name, m, aug, heads, seed=42, epochs=2):
    # learning-rate drop: 2 more epochs at 1e-4 after the 1e-3 phase, same for every model
    w = OUT / f"{name}{'_smoke' if SMOKE else ''}_p.weights.h5"
    if w.exists():
        m.load_weights(str(w)); print("loaded", w.name); return m
    keras.utils.set_random_seed(seed + 1)
    loss = "sparse_categorical_crossentropy"
    if heads:
        m.compile(keras.optimizers.Adam(1e-4), loss={"cls": loss, "crop": loss, "dis": loss},
                  loss_weights={"cls": 1.0, "crop": 0.5, "dis": 0.5}, metrics={"cls": "accuracy"})
    else:
        m.compile(keras.optimizers.Adam(1e-4), loss=loss, metrics=["accuracy"])
    t = time.time()
    h = m.fit(ds_train(X_tr, y_tr, M_tr, seed + 1, aug=aug, heads=heads), validation_data=ds_eval(X_va, y_va, heads=heads),
              epochs=1 if SMOKE else epochs, verbose=2, callbacks=[EpochTime()])
    m.save_weights(str(w))
    R["train"][name]["polish"] = dict(history={k: [float(v) for v in vs] for k, vs in h.history.items()}, epochs=epochs,
                                      minutes=(time.time() - t) / 60, lr=1e-4)
    save(); return m

RUNS = [("B0_paper", None, False), ("V1b_aug_bg", "bg", False), ("V1a_aug", "plain", False), ("V2_heads", "bg", True)]
MODELS = {}
for name, aug, heads in RUNS:
    print("=" * 20, name)
    m, gm = train_run(name, aug, heads)
    m = polish(name, m, aug, heads)
    evaluate(name, m)
    MODELS[name] = (m, gm)
''')

md("""
## 6. Does the model look at the leaf? (Grad-CAM)
Grad-CAM from both branches (the residual branch and MobileNetV2), averaged. **Leaf share** = fraction of the attention that falls on the leaf mask, on 500 validation leaves. The leaf covers `leaf area` of the image, so a model that ignores location would score about that.
""")

code(r'''
def gradcam(gm, x, cls_idx):
    x = tf.constant(x, tf.float32)
    with tf.GradientTape() as t:
        a1, a2, p = gm(x, training=False)
        score = tf.gather(p, cls_idx, batch_dims=1)
    g1, g2 = t.gradient(score, [a1, a2])
    cams = []
    for a, g in [(a1, g1), (a2, g2)]:
        a = tf.cast(a, tf.float32); g = tf.cast(g, tf.float32)
        c = tf.nn.relu(tf.reduce_sum(a * tf.reduce_mean(g, [1, 2], keepdims=True), -1))[..., None]
        c = tf.image.resize(c, [IMG, IMG], "bilinear")[..., 0]
        cams.append(c / (tf.reduce_max(c, [1, 2], keepdims=True) + 1e-8))
    return (0.5 * (cams[0] + cams[1])).numpy()

ci_ = np.random.default_rng(1).choice(np.where(ok_va)[0], min(500, ok_va.sum()), replace=False)
mask = M_va[ci_] / 255.
R["gradcam"] = {"leaf_area": float(mask.mean())}
CAMS = {}
for name, (m, gm) in MODELS.items():
    cam = np.concatenate([gradcam(gm, X_va[ci_[i:i+50]], y_va[ci_[i:i+50]]) for i in range(0, len(ci_), 50)])
    R["gradcam"][name] = float((cam * mask).sum() / cam.sum())
    CAMS[name] = (gradcam(gm, X_va[ci_[:4]], y_va[ci_[:4]]), gradcam(gm, Xd_te[::59][:4], yd_te[::59][:4]))
save(); print(R["gradcam"])

show = [n for n in ["B0_paper", "V1b_aug_bg"] if n in CAMS]
fig, ax = plt.subplots(1 + len(show), 8, figsize=(16, 2.2 * (1 + len(show))))
imgs = np.concatenate([X_va[ci_[:4]], Xd_te[::59][:4]])
for j in range(8):
    ax[0, j].imshow(imgs[j]); ax[0, j].set_title("PlantVillage" if j < 4 else "PlantDoc", fontsize=9)
    for k, n in enumerate(show):
        c = np.concatenate(CAMS[n])[j]
        ax[k + 1, j].imshow(imgs[j]); ax[k + 1, j].imshow(c, cmap="jet", alpha=0.45)
for k, n in enumerate(show): ax[k + 1, 0].text(-10, 64, n, ha="right", va="center", fontsize=10)
for a in ax.flat: a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "fig_gradcam.png", dpi=110); plt.show()
''')

md("""
## 7. Fine-tuning on a few field photos
Start from B0 or V1b; train on 25% or 100% of the de-duplicated PlantDoc train split (Adam 1e-4, 8 epochs, augmentation without background swap). Three seeds each. Tested on PlantDoc test and on PlantVillage validation (to see how much lab accuracy is lost).
""")

code(r'''
def finetune(base, frac, seed, epochs=1 if SMOKE else 8):
    key = f"FT_{base}_{int(frac*100)}_s{seed}"
    if key in R.get("finetune", {}) and not SMOKE: return
    keras.utils.set_random_seed(seed)
    m, _ = build(); m.load_weights(str(OUT / f"{base}{'_smoke' if SMOKE else ''}_p.weights.h5"))
    r = np.random.default_rng(seed); idx = r.permutation(len(Xd_tr))[:max(32, int(frac * len(Xd_tr)))]
    m.compile(keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    Mones = np.full((len(idx), IMG, IMG), 255, np.uint8)
    m.fit(ds_train(Xd_tr[idx], yd_tr[idx], Mones, seed, aug="plain"), epochs=epochs, verbose=0)
    p, _ = predict(m, Xd_te); pv, _ = predict(m, X_va)
    R.setdefault("finetune", {})[key] = dict(base=base, frac=frac, seed=seed, n_train=len(idx),
        pd_test=summarize(p, yd_te), pv_val_acc=float((pv.argmax(1) == y_va).mean()))
    save(); print(key, f"PlantDoc test {R['finetune'][key]['pd_test']['acc']:.3f} | PV val {R['finetune'][key]['pv_val_acc']:.4f}")

for base in ["B0_paper", "V1b_aug_bg"]:
    for frac in [0.25, 1.0]:
        for seed in ([0] if SMOKE else [0, 1, 2]):
            finetune(base, frac, seed)
''')

md("## 8. Summary tables, paired comparisons and charts")
code(r'''
import pandas as pd
rows = []
for n, d in R["models"].items():
    rows.append(dict(model=n, pv_val=d["pv_val"]["acc"], bg_black=d["bg_test"]["black"], bg_texture=d["bg_test"]["random texture"],
                     bg_clutter=d["bg_test"]["leaf clutter"], pd_test=d["pd_test"]["acc"], pd_test_ci=d["pd_test"]["acc_ci"],
                     pd_all=d["pd_all"]["acc"], pd_all_ci=d["pd_all"]["acc_ci"], pd_all_f1=d["pd_all"]["macro_f1"],
                     pd_all_crop=d["pd_all"]["crop_acc"], pd_all_disease=d["pd_all"]["disease_acc"], pd_all_healthy=d["pd_all"]["healthy_acc"],
                     pd_all_top5=d["pd_all"]["top5"], gradcam_leaf=R.get("gradcam", {}).get(n)))
T = pd.DataFrame(rows).set_index("model"); pd.set_option("display.width", 250); print(T.round(3).to_string())

# paired bootstrap against the baseline, on the same photos
R["paired_vs_B0"] = {}
for n in R["models"]:
    if n == "B0_paper" or (n, "pd_all") not in PRED: continue
    for split in ["pd_test", "pd_all"]:
        a, b = PRED[("B0_paper", split)].astype(float), PRED[(n, split)].astype(float)
        i = np.random.default_rng(0).integers(0, len(a), (2000, len(a))); dlt = b[i].mean(1) - a[i].mean(1)
        R["paired_vs_B0"][f"{n}|{split}"] = dict(diff=float(b.mean() - a.mean()), ci=[float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))],
                                                 p_not_better=float((dlt <= 0).mean()))
print(json.dumps(R["paired_vs_B0"], indent=1))

if "finetune" in R:
    F = pd.DataFrame([dict(base=v["base"], frac=v["frac"], seed=v["seed"], pd_test=v["pd_test"]["acc"], pd_test_crop=v["pd_test"]["crop_acc"],
                           pd_test_f1=v["pd_test"]["macro_f1"], pv_val=v["pv_val_acc"]) for v in R["finetune"].values()])
    FS = F.groupby(["base", "frac"]).agg(["mean", "std"]).drop(columns="seed"); print(FS.round(3).to_string())
    R["finetune_summary"] = {f"{b}|{f}": {c: [float(FS.loc[(b, f)][(c, "mean")]), float(FS.loc[(b, f)][(c, "std")])] for c in ["pd_test", "pd_test_crop", "pd_test_f1", "pv_val"]} for b, f in FS.index}
save()

names = list(R["models"])
fig, ax = plt.subplots(figsize=(10, 4))
w = 0.2; xs = np.arange(len(names))
for k, (col, lab) in enumerate([("pd_all", "38-class accuracy"), ("pd_all_crop", "crop correct"), ("pd_all_disease", "disease correct"), ("pd_all_healthy", "healthy vs diseased")]):
    ax.bar(xs + (k - 1.5) * w, T.loc[names, col], w, label=lab)
ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylim(0, 1); ax.set_ylabel("PlantDoc (all field photos)"); ax.legend(ncol=4, fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig(OUT / "fig_plantdoc.png", dpi=110); plt.show()
''')

code(r'''
# per-crop field accuracy, baseline vs the background-swap model
pc = {n: R["models"][n]["pd_all_per_crop"] for n in ["B0_paper", "V1b_aug_bg"] if n in R["models"]}
print(pd.DataFrame({f"{n}_{k}": {c: v[k] for c, v in d.items()} for n, d in pc.items() for k in ["acc", "crop_acc"]}).assign(
      n=pd.Series({c: v["n"] for c, v in next(iter(pc.values())).items()})).round(3).to_string())
''')

md("## 9. Everything (copy this output back to Claude)")
code(r'''
print(json.dumps(R, default=float)); from IPython.display import Image as _I, display; [display(_I(filename=str(p))) for p in sorted(OUT.glob("fig_*.png"))]
if SMOKE:
    (OUT / "smoke_ok").touch(); print("SMOKE RUN FINISHED: run all again for the full run")
else:
    print("FULL RUN FINISHED")
''')

nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"),
                        accelerator="GPU", colab=dict(provenance=[], gpuType="T4")))
json.dump(nb, open("MobRes_project.ipynb", "w"), indent=1)
print("wrote MobRes_project.ipynb with", len(cells), "cells")
