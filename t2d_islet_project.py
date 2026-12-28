# Which genes change most in pancreatic islets in type 2 diabetes? (GEO: GSE25724)
# Run in Google Colab: paste into one cell and press Run.
import gzip, io, os, textwrap, urllib.request
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/"
FILES = {"matrix.gz": BASE + "series/GSE25nnn/GSE25724/matrix/GSE25724_series_matrix.txt.gz",
         "annot.gz": BASE + "platforms/GPLnnn/GPL96/annot/GPL96.annot.gz"}
for name, url in FILES.items():
    if not os.path.exists(name):
        urllib.request.urlretrieve(url, name)

def read(name):
    with gzip.open(name, "rt", errors="replace") as f:
        return f.read().splitlines()

def table(lines, tag):
    a = next(i for i, l in enumerate(lines) if l.startswith(f"!{tag}_table_begin"))
    b = next(i for i, l in enumerate(lines) if l.startswith(f"!{tag}_table_end"))
    return pd.read_csv(io.StringIO("\n".join(lines[a+1:b])), sep="\t", index_col=0)

# 1. Load and label samples
m = read("matrix.gz")
expr = table(m, "series_matrix").apply(pd.to_numeric, errors="coerce").dropna()
info = [""] * expr.shape[1]
for l in m:
    if l.startswith(("!Sample_title", "!Sample_source_name", "!Sample_characteristics")):
        vals = [v.strip('"').lower() for v in l.split("\t")[1:]]
        info = [a + " " + b for a, b in zip(info, vals)]
ctrl, t2d = [], []
for sample, text in zip(expr.columns, info):
    healthy = any(k in text for k in ("non-diabetic", "non diabetic", "nondiabetic"))
    (ctrl if healthy else t2d).append(sample)
print(f"Non-diabetic: {len(ctrl)}, type 2 diabetic: {len(t2d)}")
assert len(ctrl) == 7 and len(t2d) == 6, "Sample labels look wrong: check the titles"

# 2. Clean: log2 if needed, map probes to genes, keep the strongest probe per gene
if expr.max().max() > 100:
    expr = np.log2(expr.clip(lower=1))
ann = table(read("annot.gz"), "platform")
expr["gene"] = ann["Gene symbol"].reindex(expr.index)
expr = expr[expr["gene"].notna() & ~expr["gene"].astype(str).str.contains("///")]
expr["avg"] = expr[ctrl + t2d].mean(axis=1)
expr = expr.sort_values("avg", ascending=False).drop_duplicates("gene").set_index("gene")

# 3. Compare: fold change, Welch t-test, Benjamini-Hochberg correction
res = pd.DataFrame({"log2FC": expr[t2d].mean(axis=1) - expr[ctrl].mean(axis=1)})
res["p"] = stats.ttest_ind(expr[t2d], expr[ctrl], axis=1, equal_var=False).pvalue
res = res.dropna()
res["FDR"] = stats.false_discovery_control(res["p"])
res = res.sort_values("p")
res.to_csv("all_genes.csv")
sig = res[(res.FDR < 0.05) & (res.log2FC.abs() >= 1)]
up, down = sig[sig.log2FC > 0], sig[sig.log2FC < 0]

# 4. Volcano plot
def volcano(ax):
    ax.scatter(res.log2FC, -np.log10(res.p), s=4, c="lightgrey")
    ax.scatter(up.log2FC, -np.log10(up.p), s=6, c="firebrick", label=f"Up ({len(up)})")
    ax.scatter(down.log2FC, -np.log10(down.p), s=6, c="navy", label=f"Down ({len(down)})")
    for g, r in sig.head(10).iterrows():
        ax.annotate(g, (r.log2FC, -np.log10(r.p)), fontsize=7)
    ax.set_xlabel("log2 fold change (T2D vs non-diabetic)")
    ax.set_ylabel("-log10 p-value")
    ax.legend()

# 5. One-page summary
def top(d):
    return ", ".join(f"{g} ({r.log2FC:+.2f})" for g, r in d.head(8).iterrows()) or "none"

text = [
    "Question: Which genes change most between islets from type 2 diabetic and non-diabetic donors?",
    f"Data: NCBI GEO GSE25724 (Affymetrix U133A), {len(t2d)} diabetic and {len(ctrl)} non-diabetic donors.",
    "Method: log2 expression, one probe per gene, Welch t-test, Benjamini-Hochberg FDR < 0.05 and at least 2-fold change.",
    f"Result: {len(up)} genes higher and {len(down)} genes lower in diabetes, out of {len(res)} tested.",
    f"Top higher (log2FC): {top(up)}.",
    f"Top lower (log2FC): {top(down)}.",
    "Limitations: small sample, cultured islets, one dataset, no lab validation. Differences show association, not cause.",
]
with PdfPages("summary.pdf") as pdf:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, "Gene expression in type 2 diabetic human islets", fontsize=14, weight="bold")
    fig.text(0.08, 0.92, "\n\n".join(textwrap.fill(t, 88) for t in text), fontsize=10, va="top")
    volcano(fig.add_axes([0.11, 0.07, 0.8, 0.40]))
    pdf.savefig(fig)
    fig.savefig("preview.png", dpi=150)
plt.show()
print("\n\n".join(text))

try:
    from google.colab import files
    for f in ("summary.pdf", "all_genes.csv"):
        files.download(f)
except ImportError:
    pass
