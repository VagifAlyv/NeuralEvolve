# NeuralEvolve — technical report

NIE-MVI semestral project, FIT CTU.

## 1. Problem

Phone and Mac apps run image models on the Apple Neural Engine (ANE). A good on-device model has to
be accurate, fast **on that chip** and small to download. These goals conflict, so there is no single
best network: we want the whole set of best trade-offs (the Pareto front).

Hand-designed networks such as MobileNetV2 were tuned with FLOP counts as a stand-in for speed.
This project asks whether a genetic algorithm that measures the real chip finds better trade-offs.

## 2. Method

**Search space** (`model.py`). A stem convolution, 4 stages of MobileNetV2 inverted-residual blocks,
a 1×1 convolution to 256 channels, pooling and a linear classifier. Genes:

| gene | values |
|---|---|
| input resolution | 96, 128, 160 |
| palettization bits (whole model) | 4, 6, 8, 16 |
| per stage: depth | 1, 2, 3 |
| per stage: width | 3 choices per stage (16–160 channels) |
| per stage: kernel | 3, 5 |
| per stage: expansion | 1, 3, 6 |

About 1.0 × 10^8 networks.

**Measuring one network** (`measure.py`).
1. Train 3 epochs with SGD (Nesterov, OneCycle LR 0.2, batch 128, label smoothing 0.1, random
   shift + flip) on the Mac GPU.
2. Convert to Core ML (float16), then palettize weights with k-means to the gene's bit count.
3. Accuracy: run the Core ML model on the 1000 held-out images on `CPU_AND_NE`.
4. Latency: median of 300 batch-1 predictions after 30 warm-up calls.
5. Size: bytes of the saved `.mlpackage`.

**NSGA-II** (`search.py`, written by hand): non-dominated sorting, crowding distance, binary
tournament on (rank, crowding), uniform crossover per stage, per-gene mutation, elitist (μ+λ)
replacement. Each genome is evaluated at most once (results are cached).

**Comparing setups.** Hypervolume of the run's Pareto front in (error, latency, size), normalized by
the reference point (error 0.5, latency 0.3 ms, size 1200 KB). Runs that optimize a stand-in
(FLOPs, parameters) or train only 1 epoch have their front re-scored with the real objectives and
3-epoch training, so every setup is judged the same way.

**Data.** Imagenette (160 px version): 8469 train / 1000 search validation (seed 0) / 3925 test
(the official validation split, used only in the final experiment).

## 3. Experiments

All setups use a budget of 96 evaluated networks. The default: population 16, mutation rate 0.15,
crossover rate 0.9, 3 training epochs, objectives error / latency / size.

| setup | what changes | question |
|---|---|---|
| nsga2_default, nsga2_seed1 | — | baseline, and how much the seed matters |
| random_search, random_search_seed1 | no evolution | does evolution help at all? |
| population_8, population_32 | population size | many generations or many individuals? |
| mutation_0.05, mutation_0.30 | mutation rate | exploration vs exploitation |
| no_crossover | crossover rate 0 | does crossover help? |
| flops_instead_of_latency | optimize MFLOPs | is measuring the chip necessary? |
| parameters_instead_of_size | optimize parameter count | does the size stand-in ignore compression? |
| one_epoch_training | 1 epoch per network | can evaluation be 3× cheaper? |

Extra experiments: **fidelity** (20 random networks trained for 1, 3 and 10 epochs; Spearman rank
correlation) and **final** (8 networks from the overall front retrained 40 epochs, tested on the
test split, next to MobileNetV2 at 128/160 px and 16/8 bits trained the same way).

## 4. Results

*To be filled after the runs (`results/summary.csv`, `figures/`).*

## 5. Conclusions

*To be filled after the runs.*

## 6. Limitations

- One training seed per network; short training adds noise to the error objective.
- Latency is measured from Python, which adds a constant ~0.08 ms per call.
- One device (M4). Neural Engines differ between chips.
