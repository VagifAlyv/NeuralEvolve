# NeuralEvolve

**Evolving neural networks for the Apple Neural Engine, measured on the chip itself.**

NeuralEvolve uses a genetic algorithm (NSGA-II) to design small image classifiers that are
**accurate**, **fast on the Neural Engine** and **small to ship**, all at the same time.
Every candidate network is trained, converted to Core ML, compressed, and run on the Neural Engine
of an Apple Silicon Mac. Accuracy, latency and size come from that real model. No simulators, and
no FLOP counts standing in for speed.

<p align="center"><img src="figures/front_nsga2_default.png" width="90%"></p>

> Semestral project for NIE-MVI (Computational Intelligence Methods), FIT CTU in Prague.

---

## Contents

- [Why](#why)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Experiments](#experiments)
- [Project layout](#project-layout)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)

---

## Why

Every iPhone, iPad and Apple Silicon Mac has a Neural Engine: a chip built only to run neural
networks. Apps use it for photos, text recognition, camera effects and more.

Most small networks, such as MobileNet, were designed using **FLOPs** (number of operations) as a
stand-in for speed. But the Neural Engine has its own preferences. A network with fewer operations
can run slower than a bigger one. Phone apps also care about **download size**, and Apple's Core ML
can compress weights down to 4 bits, which changes accuracy in ways that are hard to predict.

So there is no single best network. There is a set of best trade-offs between accuracy, speed and
size, called the **Pareto front**. NeuralEvolve searches for that front directly on the hardware.

## How it works

```
             ┌─────────────────────────── NSGA-II ───────────────────────────┐
             │                                                               │
  genome ──► build network ──► train 3 epochs ──► Core ML + palettize ──► Neural Engine
             (PyTorch)          (Mac GPU)          (4/6/8/16-bit weights)    │
                                                                             ▼
                                              error · latency (ms) · size (KB)
                                                                             │
             ◄──────────── select, crossover, mutate ◄───────────────────────┘
```

**1. The genome describes a network.** Example:

```
r128-b6-2x24k3e6-3x40k5e3-2x80k3e6-1x128k5e1
```

| part | meaning | choices |
|---|---|---|
| `r128` | input image is 128×128 | 96, 128, 160 |
| `b6` | weights compressed to 6 bits | 4, 6, 8, 16 |
| `2x24k3e6` | stage: 2 blocks, 24 channels, 3×3 kernel, expansion 6 | depth 1–3, 3 widths per stage, kernel 3/5, expansion 1/3/6 |

Four stages of MobileNetV2-style blocks give about **100 million** possible networks.

**2. Every candidate is measured for real.** Each network is trained for 3 epochs (about 30 seconds
on an M4), converted to Core ML in float16, palettized with k-means to its bit count, and then:

- **error**: Core ML predictions on 1000 held-out images, using the Neural Engine
- **latency**: median of 300 single-image predictions on the Neural Engine
- **size**: bytes of the saved `.mlpackage`

**3. NSGA-II evolves the population.** Each generation keeps the networks that no other network
beats on all three goals at once, and breeds new ones from them with crossover and mutation.
NSGA-II is written from scratch in [`search.py`](search.py) (about 150 lines).

## Results

> Results will be added once the experiments finish. Every number will come from files in
> [`results/`](results/) and every figure from [`plots.py`](plots.py).

The questions the experiments answer:

1. Does evolution beat random search with the same budget?
2. Which NSGA-II settings work best (population size, mutation rate, crossover)?
3. Do FLOPs and parameter counts predict real Neural Engine latency and Core ML size?
4. Is 3 epochs of training enough to rank networks correctly?
5. After full training, do the evolved networks beat MobileNetV2 on the Neural Engine?

## Quick start

**Requirements:** a Mac with Apple Silicon and Python 3.12 (coremltools does not support newer
Python versions yet).

```bash
git clone <this repo>
cd intelligencemethods
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download [Imagenette (160 px)](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz)
and unpack it into `data/`, so that the folder `data/imagenette2-160/train` exists.

Then run the experiments:

```bash
caffeinate -i .venv/bin/python experiments.py search     # 12 search setups, ~12 hours
caffeinate -i .venv/bin/python experiments.py fidelity   # short vs long training, ~1 hour
caffeinate -i .venv/bin/python experiments.py final      # retrain the best networks + MobileNetV2, ~2 hours
.venv/bin/python plots.py                                 # figures/ and results/summary.csv
```

**What is `caffeinate`?** A command built into macOS that stops the Mac from sleeping while the
command after it runs. Without it, the Mac can fall asleep during a long run and the latency
measurements become meaningless. Keep the Mac plugged in too.

**Stopping and resuming:** every measured network is saved in `results/evaluations.csv` as soon as
it is done. If a run stops, start the same command again and it continues where it stopped.

**Running a single setup:**

```bash
caffeinate -i .venv/bin/python experiments.py search nsga2_default
```

**Trying one network** (in Python or the notebook):

```python
from data import load_imagenette
from model import text_to_genome
from measure import evaluate

dataset = load_imagenette()
evaluate(text_to_genome("r128-b6-2x24k3e6-3x40k5e3-2x80k3e6-1x128k5e1"), dataset, epochs=3)
```

## Experiments

Every search setup gets the same budget: **96 networks**. The default is a population of 16,
mutation rate 0.15, crossover rate 0.9, 3 training epochs, and the objectives error, latency and size.
Each setup changes one thing:

| setup | change | question |
|---|---|---|
| `nsga2_default` | none | the reference |
| `nsga2_seed1` | another random seed | how much does luck matter? |
| `random_search`, `random_search_seed1` | no evolution | does evolution help at all? |
| `population_8`, `population_32` | population size | more generations or more variety? |
| `mutation_0.05`, `mutation_0.30` | mutation rate | exploring vs refining |
| `no_crossover` | crossover rate 0 | does mixing parents help? |
| `flops_instead_of_latency` | optimize FLOPs, not measured latency | is measuring the chip necessary? |
| `parameters_instead_of_size` | optimize parameter count, not file size | does that miss compression? |
| `one_epoch_training` | 1 epoch per network | can the search be 3× cheaper? |

Setups are compared by **hypervolume**: the volume of objective space that the final Pareto
front dominates (higher is better). Setups that optimize a stand-in (FLOPs, parameters, 1 epoch)
have their front re-scored with the real objectives, so every setup is judged the same way.

Two more experiments:

- **fidelity**: 20 random networks trained for 1, 3 and 10 epochs. Do short runs rank them the same
  way as long runs?
- **final**: 8 networks from the best front are retrained for 40 epochs and tested on the official
  Imagenette validation set, next to MobileNetV2 (128 and 160 px, 16- and 8-bit) trained the same way.

## Project layout

```
├── data.py            loads Imagenette, caches it as tensors
├── model.py           genome, mutation, crossover, the network
├── measure.py         training, Core ML conversion, Neural Engine measurement
├── search.py          NSGA-II, random search, hypervolume
├── experiments.py     the 12 setups and the fidelity / final experiments
├── plots.py           all figures and the summary table
├── notebook.ipynb     walk-through of the code and results
├── docs/
│   ├── report.md      technical report
│   └── blog.md        blog post
├── results/           raw numbers (csv), written by experiments.py
└── figures/           plots, written by plots.py
```

| I want to... | open |
|---|---|
| change the search space | `model.py` (the lists at the top) |
| change how a network is trained or measured | `measure.py` |
| change the genetic algorithm | `search.py` |
| add or change an experiment | `experiments.py` (the `CHANGES` dictionary) |

## Design decisions

- **Measure, don't predict.** Latency comes from the Neural Engine and size from the Core ML file.
  This is slower than a lookup table, but nothing has to be trusted.
- **Compression is part of the genome.** Weight bits are evolved together with the architecture,
  because the best bit count depends on the network.
- **Short training as a proxy.** 3 epochs is enough to compare networks, not to finish them. The
  fidelity experiment checks this, and the final experiment trains the winners properly.
- **Every network is evaluated at most once.** Results are cached by genome, which also makes runs
  resumable.
- **Data split.** 8469 training images, 1000 held out to guide the search, and the official 3925
  validation images used only for the final test, so the search never sees the test set.
- **Simple code.** Plain Python, full variable names, no frameworks around the algorithm. The whole
  project is about 800 lines.

## Limitations

- One device (M4). Neural Engines differ between chip generations.
- Latency is measured through Python, which adds a roughly constant overhead to every call.
- Each network is trained with one seed for 3 epochs, so the error objective is noisy.
- Imagenette has 10 classes. Results on full ImageNet may differ.

## Acknowledgements

[Imagenette](https://github.com/fastai/imagenette) by fast.ai ·
[Core ML Tools](https://github.com/apple/coremltools) by Apple ·
NSGA-II by Deb et al. (2002) · MobileNetV2 by Sandler et al. (2018)
