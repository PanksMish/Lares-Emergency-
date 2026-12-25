"""COMET (Unbabel/wmt22-comet-da) for every system in results/sys/*.json, on the full test set.
Needs the 'unbabel-comet' package and internet access for the first model download (~2.3 GB).
Best run in a separate Python environment (see EXT_INSTRUCTIONS.md) so that installing COMET cannot change the
PyTorch used for training. Note: the data are lower-cased, so COMET scores lower-cased text.
    python scripts/comet_score.py
"""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
try:
    from comet import download_model, load_from_checkpoint
except ImportError:
    print("COMET not installed - skipped. See EXT_INSTRUCTIONS.md, section 'COMET'."); sys.exit(0)
import torch
from sacremoses import MosesDetokenizer
md = MosesDetokenizer(lang="de")
out = json.load(open("results/comet.json", encoding="utf8")) if os.path.exists("results/comet.json") else {}
model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
for f in sorted(glob.glob("results/sys/*.json")):
    name = os.path.basename(f)[:-5]
    if name in out:
        continue
    r = json.load(open(f, encoding="utf8"))
    pos = {i: j for j, i in enumerate(r["ids"])}
    j = [pos[i] for i in r["main"]]
    data = [{"src": md.detokenize(r["src"][i].split(), unescape=True), "mt": r["hyp"][i], "ref": r["ref"][i]} for i in j]
    pred = model.predict(data, batch_size=64, gpus=1 if torch.cuda.is_available() else 0, progress_bar=False)
    out[name] = {"COMET": float(pred.system_score), "n": len(data)}
    print(name, round(pred.system_score, 4), flush=True)
    json.dump(out, open("results/comet.json", "w", encoding="utf8"), indent=1)
print("wrote results/comet.json")
