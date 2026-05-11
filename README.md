# LWCal Artifact

This repository contains an anonymous review artifact for the LWCal paper.
It includes the paper PDF, source LaTeX, cached result tables, figures, and a
single deterministic reproduction script.

## Contents

- `papers/trimcal/paper.pdf`: submitted paper PDF.
- `papers/trimcal/paper.tex`: LaTeX source.
- `scripts/trimcal_eval.py`: experiment, figure, table, and packaging script.
- `data/`: cached CSV outputs used by the paper.
- `figures/`: cached figures used by the paper.
- `artifact_manifest.json`: file manifest and reproduction notes.
- `environment.json`: environment captured during artifact generation.

## Quick Smoke Test

The quick run checks that the pipeline executes on a reduced setting.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python3 scripts/trimcal_eval.py --quick --skip-compile
```

Expected runtime is roughly 10 seconds on a laptop-class machine. The script
updates CSVs and figures in place.

## Full Reproduction

The full experimental run recomputes all tables and figures. It does not
require external datasets; the script uses local scikit-learn datasets and
synthetic corruptions.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python3 scripts/trimcal_eval.py --skip-compile
```

Expected runtime is about 7 minutes on the machine used to prepare the
artifact. Results are deterministic at the rounded table level; exact CSV bytes
may differ slightly across library or platform versions due to floating-point
differences.

To also rebuild the PDF, install a LaTeX distribution with `latexmk` and run:

```bash
python3 scripts/trimcal_eval.py
```

## Notes For Review

The artifact is self-contained. It does not use private repositories, external
tabular benchmark downloads, Terminal-Bench, Terminal-Wrench, or BenchGuard
data.
