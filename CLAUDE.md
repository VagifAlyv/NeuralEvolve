# CLAUDE.md

Semestral project for NIE-MVI (Computational Intelligence Methods, FIT CTU). Project name: NeuralEvolve.
Goal: a result strong and clear enough to be noticed by Apple. Restarted from scratch on 2026-12-11.

## Project
NSGA-II evolves small MobileNetV2-style classifiers (resolution, per-stage depth/width/kernel/expansion,
palettization bits) on Imagenette. Each candidate is trained 3 epochs on the Mac GPU (MPS), converted
to Core ML, palettized, and its accuracy/latency/size are measured on the Neural Engine.
Course requirements: notebook (technical), docs/report.md (documentation), docs/blog.md (presentation),
and 10+ experimental setups (the `CHANGES` dict in experiments.py).

## Files
data.py, model.py, measure.py, search.py, experiments.py, plots.py, notebook.ipynb, docs/.
Outputs: results/ (csv) and figures/.

## Style (the user asked for this)
Simple, short, readable by everyone. Full variable names, no one-letter names, no lambdas, no `**`
dict tricks, no clever one-liners, few comments. Few files, easy to find things.

## Environment
macOS, Apple Silicon (M4, 16 GB), Python 3.12 venv in `.venv`. Run long jobs with `caffeinate -i`
while plugged in: the Mac sleeping on battery made evaluations 100x slower.
