# NeuralEvolve: Evolving Small Neural Networks on a MacBook

*How a genetic algorithm found an image classifier with almost 9 times fewer weights than MobileNetV2*

MobileNetV2 is a neural network that Google designed for phones. The version I trained has 2.2 million weights. My MacBook spent a night and a day evolving smaller networks, and the best of them has 253 thousand. Both learned from the same 8,469 photos, and both saw every photo 20 times.

Then I tested them on 3,925 photos that neither had seen before:

| Network | Weights | Correct on new photos |
|---|---|---|
| Large (evolved) | 252,778 | 80.4% |
| Medium (evolved) | 89,354 | 77.7% |
| MobileNetV2 | 2,236,682 | 76.5% |
| Small (evolved) | 28,842 | 74.9% |

![Our networks against MobileNetV2](../figures/final_comparison.png)

 The whole thing is one Python notebook. This post explains how it works, where it went wrong the first time, and what the numbers do and don't show.

## Why small networks matter

A phone has limited memory and a battery. Every weight in a network has to be stored, and every photo costs calculations. Two numbers describe this cost.

**Parameters** are the weights the network stores. They decide how much space it takes.

**FLOPs** are the calculations it does for one photo. I count one multiplication together with one addition as one.

The two can be far apart. My Large network and MobileNetV2 do almost the same amount of work, 158 and 153 million calculations per photo, although MobileNetV2 stores almost 9 times more weights. A small filter slides over the whole image, so its weights are stored once and used thousands of times.

Accuracy pulls in the other direction, because bigger networks can learn more. I wanted the best compromises between the three.

## Describing a network with nine numbers

The photos come from Imagenette, a set with 10 classes such as churches, golf balls and French horns. A network looks at a photo and has to say which of the 10 it is.

To evolve networks, I needed a short description that a program can change. The medium-sized one from the table looks like this:

```
[[3, 16, 1], [3, 16, 2], [3, 64, 3]]
```

There are three stages with three numbers each: the size of the filters, the number of filters, and the number of layers. The last stage here has 64 filters of 3 × 3 pixels in each of its three layers.

Filters can be 3 or 5 pixels wide, a stage can have 16, 32 or 64 of them, and it can be one, two or three layers deep. That makes 18 options per stage and 18 × 18 × 18 = 5,832 possible networks.

Training one of them for a short time takes about half a minute on my laptop. All 5,832 would take around 54 hours. I gave each experiment 96 networks, which is less than 2% of them, so the program has to choose well.

## Parents, children and survivors

The program begins with random networks. It trains each one and writes down its error, its parameters and its FLOPs. Then it makes children. For every stage, a child copies one of its two parents, and afterwards one stage is replaced with a random one. The children are trained too, and parents and children compete for a place in the next generation.

With one score, choosing the winners would be easy. With three, it is less obvious. Take two networks from the search:

- Small has an error of 0.420 and needs 19 million calculations.
- Large has an error of 0.312 and needs 158 million.

Neither beats the other. One is cheaper and the other makes fewer mistakes, so both deserve to stay.

Now take the biggest network in the search space, with 826 thousand weights and nearly 2 billion calculations per photo. It was trained twice and got errors of 0.441 and 0.454. Small beats it on everything, with 29 thousand weights. After such a short training, the extra size only made it more expensive.

The algorithm I used, NSGA-II, is built on this comparison. It was published by Kalyanmoy Deb and his colleagues in 2002. NSGA-II keeps the networks that no other network beats. If there are too many of them, it prefers the ones that differ most from their neighbours, so that the survivors don't all end up looking alike. I wrote it in plain Python, without an optimisation library.

![All networks, best ones in red](../figures/best_networks.png)

Each dot is one training, 1,056 in total. Lower means fewer mistakes, and further left means less work. The red dots are the best compromises between the two.

Of the 22 red ones, 21 have only 16 filters in their first stage. The first stage works on the largest image, so filters are expensive there. With 16 filters of size 3, the first layer needs about 2.8 million calculations. With 64 it needs 11 million. The good networks save there and add more filters later, when the image has already shrunk.

## The night I had to repeat

The first ten experiments ran overnight. In the morning, evolution looked no better than picking networks at random.

Before blaming the algorithm, I looked at the scores it was working with. I took one design and trained it five times. The only differences were the random starting weights and the order of the photos. The error went from 0.438 to 0.598.

With differences like that, a weak network can survive because of one lucky training, and a good one can be thrown away after an unlucky one. Evolution was choosing its parents from numbers that were partly chance.

The cause was the size of the learning steps. During training, a network changes its weights a little after every group of photos. My steps stayed equally large until the last moment, so the result depended on where the network happened to be when the training stopped. I made the steps shrink towards zero, which took two lines:

```python
progress = (epoch + start / len(labels)) / epochs
optimizer.param_groups[0]["lr"] = 0.003 * (1 - progress)
```

Then I trained the same design five more times.

![The same network trained five times](../figures/training_fix.png)

Now the errors stayed between 0.426 and 0.458. The average also improved, from 0.532 to 0.433, with the same network and the same number of training rounds. I ran all ten experiments again.

## Evolution against luck

A genetic algorithm sounds clever, so it needs a simple opponent. Mine was random search: 96 networks picked blindly, trained in the same way.

![Evolution against random search](../figures/evolution_against_random.png)

The lines show how good the collection of networks is after each training. Red is evolution with 4 parents, blue is evolution with 16, and grey is random search. Full and dashed lines are two separate runs with different random numbers.

Evolution finished higher in all four comparisons. With 4 parents it passed the final result of random search after 31 networks in the first run, but only after 85 in the second.

The lead is small, and it depends on how I score it. The score needs an upper limit for the error, and I set it just above the worst network I found. When I set the limit to 1.0, random search won three of the four comparisons. Two runs are also too few for a firm conclusion. With only 5,832 networks to choose from, random search finds good ones too.

I tried other settings as well, such as bigger populations and more mutations. The run without crossover, where children have only one parent, scored lowest of all. I ran it once, so I wouldn't build a theory on it.

## The final test

During the search, each network saw the photos only 3 times. That is enough to compare them roughly, but not to finish them. I picked three of the red dots, a small, a medium and a large one, and trained them for 20 rounds.

Large went from 69% to 82% on the photos I used for choosing. For the final result I used the 3,925 test photos, once, after every decision was made. If I had looked at them earlier, I could have picked whatever happened to suit those photos, and the score would have been too good.

Large got 80.4% and MobileNetV2 got 76.5%. Medium was about one point ahead of MobileNetV2 with 25 times fewer weights. I trained each of them once, so I would call that a tie.

## What this doesn't show

MobileNetV2 was built for a much bigger task, with over a million photos and 1,000 classes. I gave it 8,469 photos and 20 rounds from a random start. Near the end, its training error score was close to zero on some groups of photos, which suggests that it was memorising them. With more photos and longer training it could win.

I also counted calculations and did not measure speed. Two networks with the same count can run at different speeds on a real phone, because the chip matters too. The next test is to put these networks on an iPhone and time them.

The notebook, the trained networks and the results of every experiment are in the [NeuralEvolve repository](https://github.com/VagifAlyv/NeuralEvolve). The [report](report.md) has the full tables.
