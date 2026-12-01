"""Performance charts. Run in the folder with the feature CSVs and speaker_model.joblib."""
import re, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support

BLUE, ORANGE, INK, MUTED, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "font.size": 10})
out = Path("charts"); out.mkdir(exist_ok=True)
def save(fig, name):
    fig.savefig(out / name, dpi=180, bbox_inches="tight"); plt.close(fig)

model = joblib.load("speaker_model.joblib")
def load(s):
    d = pd.read_csv(f"features_{s}.csv"); return d.drop(columns="speaker"), d.speaker
Xv, yv = load("val"); X, y = load("test")
P = model.predict_proba(X); pred = model.classes_[P.argmax(1)]
num = lambda s: int(re.search(r"\d+$", s)[0])
labels = sorted(model.classes_, key=num); short = [str(num(s)) for s in labels]

# 1. model comparison (validation), best setting per family
r = pd.read_csv("val_results.csv")
r["family"] = r.model.str.replace(r" (C|k|a)=.*| \(.*", "", regex=True)
r = r.sort_values(["val_macro_f1", "val_acc"], ascending=False).drop_duplicates("family")
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hlines(r.family, .955, r.val_macro_f1, color="#d9d8d4", lw=1)
ax.plot(r.val_macro_f1, r.family, "o", ms=9, color=BLUE)
for f, v in zip(r.family, r.val_macro_f1): ax.annotate(f"{v:.3f}", (v, f), xytext=(8, 0), textcoords="offset points", va="center")
ax.set_xlim(.955, 1.004); ax.invert_yaxis(); ax.set_xlabel("Validation macro F1 (axis starts at 0.955)")
ax.set_title("Model comparison, best setting per model"); save(fig, "1_model_comparison.png")

# 2. confusion matrix (test), row-normalized, counts written on errors
cm = confusion_matrix(y, pred, labels=labels); norm = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(13, 11.5))
im = ax.imshow(norm, cmap=LinearSegmentedColormap.from_list("b", [BG, "#9ec5f4", BLUE, "#0d366b"]), vmin=0, vmax=1)
for i, j in zip(*np.nonzero(cm)):
    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5, color="white" if norm[i, j] > .45 else INK,
            fontweight="bold" if i != j else "normal")
ax.set_xticks(range(50), short, rotation=90, fontsize=7); ax.set_yticks(range(50), short, fontsize=7)
ax.set_xlabel("Predicted speaker number"); ax.set_ylabel("True speaker number")
ax.set_title(f"Test confusion matrix ({(pred != y).sum()} errors in {len(y)})")
fig.colorbar(im, ax=ax, shrink=.7, label="Share of the true speaker's clips"); save(fig, "2_confusion_matrix.png")

# 3. per-speaker F1
_, _, f1, n = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
order = np.argsort(f1, kind="stable")
fig, ax = plt.subplots(figsize=(8, 12))
names = [f"Speaker {short[i]}  (n={n[i]})" for i in order]
ax.barh(names, f1[order], color=BLUE, height=.7); ax.invert_yaxis(); ax.set_xlim(0, 1.09); ax.margins(y=.005)
for k, i in enumerate(order):
    if f1[i] < 1: ax.text(f1[i] + .008, k, f"{f1[i]:.2f}", va="center", fontsize=8)
ax.tick_params(axis="y", labelsize=8); ax.set_xlabel("F1 score (n = test clips)")
ax.set_title("Test F1 per speaker, weakest first"); save(fig, "3_per_speaker_f1.png")

# 4. confidence of correct vs wrong predictions
conf, ok = P.max(1), pred == y.values
fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
for ax, mask, c, t in [(axes[0], ok, BLUE, "Correct"), (axes[1], ~ok, ORANGE, "Wrong")]:
    ax.hist(conf[mask], bins=np.linspace(0, 1, 21), color=c, edgecolor=BG, linewidth=1.5)
    ax.set_title(f"{t} predictions ({mask.sum()})"); ax.set_ylabel("Clips")
    ax.yaxis.get_major_locator().set_params(integer=True)
    for bar in ax.patches:
        if bar.get_height(): ax.annotate(int(bar.get_height()), (bar.get_x() + bar.get_width()/2, bar.get_height()), ha="center", va="bottom", fontsize=8)
    ax.margins(y=.18)
axes[1].set_xlabel("Top model score"); fig.tight_layout(); save(fig, "4_confidence.png")

# 5. feature importance
fn = [f"MFCC{i} mean" for i in range(13)] + [f"MFCC{i} std" for i in range(13)] + \
     [f"ΔMFCC{i} mean" for i in range(13)] + [f"ΔMFCC{i} std" for i in range(13)] + \
     [f"{a} {b}" for a in ["Zero-crossing rate", "RMS", "Spectral centroid", "Spectral rolloff"] for b in ["mean", "std"]]
imp = model[-1].feature_importances_
ind = model[0].indicator_.features_
fn += [f"{fn[i]}: missing flag" for i in ind]
top = np.argsort(imp)[::-1][:20]
fig, ax = plt.subplots(figsize=(8, 6)); ax.barh([fn[i] for i in top], imp[top], color=BLUE, height=.7); ax.invert_yaxis()
ax.set_xlabel("Random Forest impurity-based importance"); ax.set_title("Top 20 features"); save(fig, "5_feature_importance.png")

print("val ", accuracy_score(yv, model.predict(Xv)), f1_score(yv, model.predict(Xv), average="macro"))
print("test", accuracy_score(y, pred), f1_score(y, pred, average="macro"))
for t in [.2, .3, .4, .5]:
    for name, XX, yy in [("val", Xv, yv), ("test", X, y)]:
        Q = model.predict_proba(XX); c = Q.max(1); k = c >= t
        print(t, name, "kept", k.sum(), "/", len(k), "wrong kept", (model.classes_[Q.argmax(1)][k] != yy.values[k]).sum())
print("median conf correct/wrong", np.median(conf[ok]), np.median(conf[~ok]), "min correct", conf[ok].min(), "max wrong", conf[~ok].max())
print("flag importances", {fn[i]: (round(float(imp[i]),4), int((np.argsort(imp)[::-1]==i).argmax())+1) for i in range(60, len(imp))})
