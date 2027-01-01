# NeuralEvolve: evolving small image classifiers with NSGA-II

Semestral project for NIE-MVI, FIT CTU. Author: Vagif Aliyev.
Code: [`VagifAliyev_semestralproject.ipynb`](../VagifAliyev_semestralproject.ipynb)

## 1. Problem

A phone has limited memory and battery, so an image classifier for a phone should be accurate and also small. These goals conflict. A bigger network is often more accurate, but it stores more weights and does more work for every photo.

This project searches for convolutional networks (CNNs) that balance three values, all of them to be minimised:

- **error**: the share of validation photos classified wrongly,
- **parameters**: the number of weights the network stores,
- **FLOPs**: the number of calculations for one photo. One multiplication with one addition counts as one, and the final linear layer is ignored.

No single network is best in all three, so the result is a set of trade-offs called the Pareto front. A network belongs to it if no other network is at least as good in every value and better in one.

## 2. Data

Imagenette is a part of ImageNet with 10 classes, for example church, golf ball and French horn. I use the 160 px version, cropped to 160 × 160 pixels.

| Part | Photos | Used for |
|---|---|---|
| Training | 8,469 | learning the weights |
| Validation | 1,000 | comparing networks during the search |
| Test | 3,925 | the final comparison only |

## 3. Method

### Genome

A genome has three stages, and each stage has three genes.

| Gene | Values |
|---|---|
| kernel (filter size) | 3, 5 |
| width (number of filters) | 16, 32, 64 |
| depth (number of layers) | 1, 2, 3 |

One stage has 2 × 3 × 3 = 18 options, so there are 18³ = 5,832 possible networks. Every layer is a convolution followed by batch normalisation and ReLU. The first layer of each stage halves the image size. Average pooling and a linear layer with 10 outputs finish the network.

Evolution changes only the architecture. The weights are trained from zero for every network.

### NSGA-II

1. Create a random population and evaluate it.
2. Make as many children as there are parents. Crossover takes each stage from one of two random parents, and mutation replaces one stage with a random one.
3. Put parents and children together and sort them into fronts.
4. Keep the best fronts. If a front does not fit completely, keep the networks with the largest crowding distance, which are the ones least similar to their neighbours in the three scores.
5. Repeat from step 2.

Standard NSGA-II chooses parents with a tournament. My version chooses them at random, so the only selection pressure comes from step 4.

### Training

Each network is trained for 3 epochs with Adam and batches of 64 photos. The learning rate starts at 0.003 and falls linearly almost to zero.

The falling learning rate was added after a first series of experiments with a constant one. In that series the same design could get very different errors. I trained the design `[[3, 16, 1], [5, 16, 2], [5, 32, 2]]` five times in each way to check it:

| Learning rate | Errors | Average | Highest minus lowest |
|---|---|---|---|
| constant | 0.519, 0.561, 0.598, 0.543, 0.438 | 0.532 | 0.160 |
| falling | 0.426, 0.426, 0.458, 0.429, 0.426 | 0.433 | 0.032 |

After this test I ran the ten experiments again with the falling learning rate. All results below come from the new runs. The old ones are kept in `results_old_training/`.

### Comparing experiments

Every experiment gets one score, the covered area. It is the part of the error and FLOPs map that the networks of the experiment dominate, with FLOPs on a logarithmic scale. A higher value is better.

The score needs an upper limit for the error. I use 0.6, slightly above the worst error found (0.586), and I also report the score for a limit of 1.0, because the choice changes the ranking.

## 4. Experiments

Each experiment trains 96 networks. This took between 31 and 68 minutes on a MacBook with an M4 chip. At that speed, training all 5,832 designs would take about 54 hours.

| Experiment | Population | Generations | Crossover | Mutations per child | Seed |
|---|---|---|---|---|---|
| `evolution_1` | 16 | 5 | yes | 1 | 1 |
| `evolution_2` | 16 | 5 | yes | 1 | 2 |
| `random_1` | random search | | | | 1 |
| `random_2` | random search | | | | 2 |
| `population_4` | 4 | 23 | yes | 1 | 1 |
| `population_4_seed_2` | 4 | 23 | yes | 1 | 2 |
| `population_8` | 8 | 11 | yes | 1 | 1 |
| `population_32` | 32 | 2 | yes | 1 | 1 |
| `no_crossover` | 16 | 5 | no | 1 | 1 |
| `mutations_2` | 16 | 5 | yes | 2 | 1 |
| `mutations_3` | 16 | 5 | yes | 3 | 1 |

## 5. Results

### The search

![All networks, best ones in red](../figures/best_networks.png)

The figure shows all 1,056 trained networks. The 22 red ones have the best trade-off between error and FLOPs. In 21 of them the first stage has only 16 filters, and in 20 of them it has only one layer. The first stage works on the largest image, so extra filters are expensive there.

| Experiment | Lowest error | Covered area (limit 0.6) | Covered area (limit 1.0) |
|---|---|---|---|
| `population_4` | 0.324 | **0.381** | **0.612** |
| `evolution_2` | 0.324 | 0.366 | 0.585 |
| `population_4_seed_2` | 0.334 | 0.349 | 0.564 |
| `mutations_3` | 0.346 | 0.346 | 0.599 |
| `evolution_1` | **0.312** | 0.344 | 0.525 |
| `random_1` | 0.318 | 0.337 | 0.526 |
| `population_8` | 0.339 | 0.337 | 0.545 |
| `random_2` | 0.344 | 0.333 | 0.600 |
| `population_32` | 0.339 | 0.329 | 0.518 |
| `mutations_2` | 0.352 | 0.325 | 0.543 |
| `no_crossover` | 0.347 | 0.310 | 0.509 |

### Evolution and random search

![Evolution against random search](../figures/evolution_against_random.png)

With the limit 0.6, evolution with a population of 16 or 4 beats random search for both seeds. With the limit 1.0 it wins only one of these four comparisons, `population_4` with seed 1. The higher limit gives more credit to very cheap networks with a high error, and random search also finds those.

A population of 4 passed the final score of random search after 31 networks with seed 1 and after 85 with seed 2. A population of 16 needed 72 and 33. Two seeds are too few to say which population size is better.

### Other settings

The run without crossover has the lowest covered area for both limits. Two and three mutations per child gave mixed results. Each of these settings was run with one seed, so the differences may be luck.

### Final networks

I chose three networks from the front and trained them for 20 epochs. MobileNetV2 was trained in the same way, also from zero. The test photos were used once, after all choices were made.

| Network | Genome | Parameters | FLOPs | Validation error | Test accuracy |
|---|---|---|---|---|---|
| Small | `[[3, 16, 1], [3, 16, 2], [3, 32, 3]]` | 28,842 | 19 million | 0.240 | 74.9% |
| Medium | `[[3, 16, 1], [3, 16, 2], [3, 64, 3]]` | 89,354 | 43 million | 0.209 | 77.7% |
| Large | `[[3, 16, 1], [3, 64, 2], [5, 64, 2]]` | 252,778 | 158 million | 0.178 | **80.4%** |
| MobileNetV2 | | 2,236,682 | 153 million | 0.230 | 76.5% |

![Our networks against MobileNetV2](../figures/final_comparison.png)

Large is 3.9 percentage points more accurate than MobileNetV2 with almost 9 times fewer parameters and about the same FLOPs. Medium has 25 times fewer parameters and a similar accuracy.

This holds for training from zero on 8,469 photos for 20 epochs. The training loss of MobileNetV2 was very low at the end, which suggests that it was memorising the training photos. With more photos and longer training the result could be different.

## 6. Limitations

- The comparison of evolution and random search uses two seeds and depends on the error limit in the score.
- The other settings, and the final networks, were trained with one seed.
- The networks are ranked after 3 epochs. I did not test how well this predicts the ranking of all networks after longer training.
- The search space is small, which helps random search.
- Parameters and FLOPs only estimate the cost on a real device. Speed, memory and battery use were not measured.

## 7. Conclusion

NSGA-II found small networks that did well against MobileNetV2 on Imagenette, the best one with 80.4% test accuracy and 252,778 parameters. The advantage over random search was small and depended on how it was scored. The falling learning rate had a clear effect: it reduced the spread of repeated trainings from 0.160 to 0.032 for the tested design.

The next step is to run the final networks on an iPhone and measure their real speed.

## References

- K. Deb et al.: A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II. IEEE Transactions on Evolutionary Computation, 2002.
- M. Sandler et al.: MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 2018.
- fast.ai: [Imagenette](https://github.com/fastai/imagenette).
