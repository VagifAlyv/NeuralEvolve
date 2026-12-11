# Letting evolution design a neural network for the Apple Neural Engine

*Draft. The numbers come in after the experiments finish.*

Every iPhone and Mac has a chip built only for neural networks: the Neural Engine. It is fast,
but it has its own taste. A network that looks cheap on paper can be slow on it, and the other way
round.

So instead of designing a network by hand, I let a genetic algorithm design one, and judged every
candidate on the chip itself.

## The idea in one picture

*(figure: figures/front_nsga2_default.png)*

## How it works

1. **A genome describes a network**: how big the input image is, how many layers each part has,
   how wide they are, and how many bits each weight gets after compression.
2. **Every candidate is built, trained for a few minutes, compressed and run on the Neural Engine.**
   Accuracy, speed and file size all come from the real Core ML model.
3. **NSGA-II keeps the best trade-offs**: networks that no other network beats on all three
   goals at once. They become the parents of the next generation.

## What I found

*(to be filled: NSGA-II vs random search, FLOPs vs real latency, the final comparison with MobileNetV2)*

## Try it

The code is short and on GitHub. One command runs the whole search on any Apple Silicon Mac.
