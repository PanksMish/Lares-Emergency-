"""Train an extra baseline with the unchanged scripts/train.py.
Adds presets "stacl", "mobilenmt", "edgeformer" and the flag --prefix-full (DiG-SST style prefix-to-full data,
used together with --alpha). All other arguments are those of scripts/train.py."""
import os, sys, runpy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lares import ext_models

pf = "--prefix-full" in sys.argv
if pf:
    sys.argv.remove("--prefix-full")
ext_models.install(prefix_full=pf)
runpy.run_path(os.path.join(ROOT, "scripts", "train.py"), run_name="__main__")
