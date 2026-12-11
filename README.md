# NeuralEvolve

Evolving small image classifiers for the **Apple Neural Engine** with NSGA-II.

A genetic algorithm searches for networks that are accurate, fast on the Neural Engine and small,
all at once. Every candidate is trained, converted to Core ML, compressed (palettized), and then
measured **on the Mac's Neural Engine**. No simulators and no FLOP counts are used as stand-ins.

Semestral project for NIE-MVI (Computational Intelligence Methods), FIT CTU.

## Where things are

| I want to see... | Look at |
|---|---|
| the dataset loading | `data.py` |
| the genome, mutation, crossover, the network | `model.py` |
| training and Neural Engine measurement | `measure.py` |
| NSGA-II, random search, hypervolume | `search.py` |
| the list of experiments (all 12 setups) | `experiments.py` |
| the figures | `plots.py` → `figures/` |
| the raw numbers | `results/` |
| the notebook (technical part) | `notebook.ipynb` |
| the documentation | `docs/report.md` |
| the blog post (presentation) | `docs/blog.md` |

## The genome

`r128-b6-2x24k3e6-3x40k5e3-2x80k3e6-1x128k5e1` means: input 128×128, weights stored with 6 bits,
then 4 stages, each written as `depth x width k kernel e expansion` of MobileNetV2-style blocks.
There are about 100 million possible networks.

Objectives (all minimized): validation error, Neural Engine latency, Core ML file size.

## How to run

Python 3.12 (coremltools does not support newer versions):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put `imagenette2-160` into `data/` ([download](https://github.com/fastai/imagenette)).
Keep the Mac plugged in; `caffeinate -i` stops it from sleeping (sleep ruins the timings).

```bash
caffeinate -i .venv/bin/python experiments.py search     # all 12 setups, ~12 hours, resumable
caffeinate -i .venv/bin/python experiments.py fidelity   # short vs long training, ~1 hour
caffeinate -i .venv/bin/python experiments.py final      # retrain the best networks + MobileNetV2, ~2 hours
.venv/bin/python plots.py                                 # figures and results/summary.csv
```

Run one setup only: `python experiments.py search nsga2_default`.
Every evaluation is saved in `results/evaluations.csv`, so a stopped run continues where it stopped.
