"""Training entry point for the extra baselines. It reuses scripts/train.py unchanged and adds
  * the "compact" preset (2+2 layers, d=256) for the mobile-size re-translation baseline, and
  * --waitk-multi : multipath wait-k (Elbayad et al., 2020) - the lag k is sampled anew for every batch.
All other arguments are those of scripts/train.py."""
import os, sys, random, runpy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import lares.model as M

M.PRESETS["compact"] = dict(d=256, ff=512, heads=4, enc_layers=2, dec_layers=2, dropout=0.1)
if "--waitk-multi" in sys.argv:
    sys.argv.remove("--waitk-multi")
    if "--waitk" not in sys.argv:
        sys.argv += ["--waitk", "3"]                 # k used for validation and stored as the default
    _fwd = M.LARES.forward

    def forward(self, src, tgt_in):
        if not self.training:
            return _fwd(self, src, tgt_in)
        k0, self.waitk = self.waitk, random.randint(1, max(1, src.shape[1]))
        try:
            return _fwd(self, src, tgt_in)
        finally:
            self.waitk = k0
    M.LARES.forward = forward
runpy.run_path(os.path.join(ROOT, "scripts", "train.py"), run_name="__main__")
