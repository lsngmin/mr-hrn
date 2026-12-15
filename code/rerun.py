"""Retrain the paper's experiments into a separate folder.

`run_revision.py` is the script that produced the paper's results. It writes to
`../results/` and skips every prediction file that already exists, so running it
directly inside this repository does nothing. This wrapper redirects its output
to another folder (default `../results_rerun/`) and leaves `run_revision.py`,
`models/` and `pipeline/` untouched.

    python rerun.py --only mrhrn                 # one method, 3 seeds, 4 splits
    python rerun.py --group 0                    # first half of the methods
    python rerun.py --group 1                    # second half
    python rerun.py                              # all 16 methods
    python rerun.py --out ../results_x --only softmax uniform_mean

Method ids are listed in `METHODS` of `run_revision.py`.
The processed dataset is read from `../data/` unless `MRHAN_DATA` is set.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MRHAN_DATA", str(HERE.parent / "data"))

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--out", default=str(HERE.parent / "results_rerun"))
args, rest = ap.parse_known_args()

import run_revision  # noqa: E402  (after MRHAN_DATA is set)

out = Path(args.out).resolve()
shipped = HERE.parent / "results" / "protocol.json"
if out == shipped.parent:
    sys.exit("--out must differ from the included results/ folder")

if shipped.exists():
    frozen = json.loads(shipped.read_text(encoding="utf-8"))
    current = run_revision.protocol()
    same = all(frozen[k] == current[k] for k in frozen if k != "runner_sha256")
    print("protocol (settings, dataset and model/pipeline hashes) "
          + ("matches" if same else "DIFFERS from") + " the included results",
          flush=True)

run_revision.OUT = out
sys.argv = [sys.argv[0]] + rest
run_revision.main()
