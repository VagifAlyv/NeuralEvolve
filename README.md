# NeuralEvolve

A genetic algorithm (NSGA-II) that designs small image classifiers. It looks for networks with a low error, few parameters and few calculations (FLOPs), trained on [Imagenette](https://github.com/fastai/imagenette) with PyTorch on a Mac.

The best evolved network reaches **80.4% test accuracy with 252,778 parameters**. MobileNetV2, trained the same way, reaches 76.5% with 2,236,682.

![Our networks against MobileNetV2](figures/final_comparison.png)

Semestral project for NIE-MVI (Computational Intelligence Methods), FIT CTU in Prague.

## Results

| Network | Parameters | FLOPs | Test accuracy |
|---|---|---|---|
| Large (evolved) | 252,778 | 158 million | **80.4%** |
| Medium (evolved) | 89,354 | 43 million | 77.7% |
| MobileNetV2 | 2,236,682 | 153 million | 76.5% |
| Small (evolved) | 28,842 | 19 million | 74.9% |

All four were trained from zero for 20 epochs on 8,469 photos, with one seed each. With more data or longer training, MobileNetV2 could do better.

The search trained 1,056 networks in 11 experiments. The red ones have the best trade-off between error and FLOPs:

![All networks, best ones in red](figures/best_networks.png)

Evolution finished slightly ahead of random search for both seeds, but the order changes with the error limit used in the score. The [report](docs/report.md) has the full comparison.

## How it works

A network is a list of three stages, each with a filter size, a number of filters and a number of layers:

```
[[3, 16, 1], [3, 64, 2], [5, 64, 2]]
```

1. Start with random networks, train each for 3 epochs and measure its error, parameters and FLOPs.
2. Make children by mixing the stages of two parents and replacing one stage at random.
3. Keep the networks that no other network beats, and prefer ones that differ from each other.
4. Repeat until 96 networks are trained.

NSGA-II is written in plain Python in the notebook, without an optimisation library.

## Run it

You need a Mac with Apple Silicon and Python 3.12.

```bash
git clone https://github.com/VagifAlyv/NeuralEvolve.git
cd NeuralEvolve
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download [Imagenette 160 px](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz) and unpack it, so that `data/imagenette2-160/train` exists. Then run this once in Python, from the project folder, to create `data/imagenette160.pt`:

<details>
<summary>Data preparation code</summary>

```python
import os
import torch
import torchvision
from PIL import Image

def load_folder(folder):
    images = []
    labels = []
    class_names = sorted(os.listdir(folder))
    class_names = [name for name in class_names if not name.startswith(".")]
    for label, class_name in enumerate(class_names):
        class_folder = folder + "/" + class_name
        for file_name in sorted(os.listdir(class_folder)):
            image = Image.open(class_folder + "/" + file_name).convert("RGB")
            scale = 160 / min(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BILINEAR)
            left = (image.width - 160) // 2
            top = (image.height - 160) // 2
            image = image.crop((left, top, left + 160, top + 160))
            images.append(torchvision.transforms.functional.pil_to_tensor(image))
            labels.append(label)
    return torch.stack(images), torch.tensor(labels)

images, labels = load_folder("data/imagenette2-160/train")
test_images, test_labels = load_folder("data/imagenette2-160/val")
order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0))
validation = order[:1000]
train = order[1000:]
torch.save({
    "train_images": images[train], "train_labels": labels[train],
    "validation_images": images[validation], "validation_labels": labels[validation],
    "test_images": test_images, "test_labels": test_labels,
}, "data/imagenette160.pt")
```

</details>

Open `VagifAliyev_semestralproject.ipynb` in VS Code or Jupyter and run the cells from top to bottom.

- An experiment is skipped if its file in `results/` already exists. To train again, move `results/` somewhere else first.
- Ten experiments take about 9 hours on an M4. Keep the Mac plugged in, and run `caffeinate -i` in a terminal so that it does not sleep.
- Two small test cells write `results/test.csv` and `results/small_test.csv`. Delete both files before running the plots, or they will be counted as experiments.
- One cell is marked "do not run again". It holds a measurement from before a change in the training code.

## Files

| Path | Content |
|---|---|
| `VagifAliyev_semestralproject.ipynb` | all the code, with outputs |
| `docs/report.md` | method, experiments and results |
| `docs/blog.md` | a shorter version for general readers |
| `results/` | every trained network, one CSV per experiment |
| `results_old_training/` | the first series, before the learning rate was changed |
| `models/` | weights of the four final networks |
| `figures/` | the plots |

## References

- NSGA-II: Deb et al., 2002
- MobileNetV2: Sandler et al., 2018
- Imagenette: fast.ai
