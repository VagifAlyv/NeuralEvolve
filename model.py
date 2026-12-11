import random
import torch
from torch import nn

RESOLUTIONS = [96, 128, 160]
DEPTHS = [1, 2, 3]
WIDTHS = [[16, 24, 32], [24, 40, 56], [48, 80, 112], [96, 128, 160]]
KERNELS = [3, 5]
EXPANSIONS = [1, 3, 6]
BITS = [4, 6, 8, 16]
STRIDES = [2, 2, 2, 1]
NUMBER_OF_STAGES = 4
NUMBER_OF_CLASSES = 10

# A genome is a dictionary:
# {"resolution": 112, "bits": 8, "stages": [{"depth": 2, "width": 24, "kernel": 3, "expansion": 6}, ...]}


def random_genome():
    stages = []
    for stage in range(NUMBER_OF_STAGES):
        stages.append({
            "depth": random.choice(DEPTHS),
            "width": random.choice(WIDTHS[stage]),
            "kernel": random.choice(KERNELS),
            "expansion": random.choice(EXPANSIONS),
        })
    return {"resolution": random.choice(RESOLUTIONS), "bits": random.choice(BITS), "stages": stages}


def copy_genome(genome):
    stages = []
    for stage in genome["stages"]:
        stages.append(dict(stage))
    return {"resolution": genome["resolution"], "bits": genome["bits"], "stages": stages}


def mutate(genome, mutation_rate):
    child = copy_genome(genome)
    if random.random() < mutation_rate:
        child["resolution"] = random.choice(RESOLUTIONS)
    if random.random() < mutation_rate:
        child["bits"] = random.choice(BITS)
    for stage_index, stage in enumerate(child["stages"]):
        if random.random() < mutation_rate:
            stage["depth"] = random.choice(DEPTHS)
        if random.random() < mutation_rate:
            stage["width"] = random.choice(WIDTHS[stage_index])
        if random.random() < mutation_rate:
            stage["kernel"] = random.choice(KERNELS)
        if random.random() < mutation_rate:
            stage["expansion"] = random.choice(EXPANSIONS)
    return child


def crossover(mother, father):
    child = copy_genome(mother)
    if random.random() < 0.5:
        child["resolution"] = father["resolution"]
    if random.random() < 0.5:
        child["bits"] = father["bits"]
    for stage_index in range(NUMBER_OF_STAGES):
        if random.random() < 0.5:
            child["stages"][stage_index] = dict(father["stages"][stage_index])
    return child


def genome_to_text(genome):
    text = "r" + str(genome["resolution"]) + "-b" + str(genome["bits"])
    for stage in genome["stages"]:
        text += "-" + str(stage["depth"]) + "x" + str(stage["width"])
        text += "k" + str(stage["kernel"]) + "e" + str(stage["expansion"])
    return text


def text_to_genome(text):
    parts = text.split("-")
    stages = []
    for part in parts[2:]:
        depth, rest = part.split("x")
        width, rest = rest.split("k")
        kernel, expansion = rest.split("e")
        stages.append({"depth": int(depth), "width": int(width), "kernel": int(kernel), "expansion": int(expansion)})
    return {"resolution": int(parts[0][1:]), "bits": int(parts[1][1:]), "stages": stages}


def convolution(input_channels, output_channels, kernel, stride, groups=1, activation=True):
    layers = [
        nn.Conv2d(input_channels, output_channels, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(output_channels),
    ]
    if activation:
        layers.append(nn.ReLU6())
    return nn.Sequential(*layers)


class Block(nn.Module):
    def __init__(self, input_channels, output_channels, kernel, expansion, stride):
        super().__init__()
        hidden_channels = input_channels * expansion
        layers = []
        if expansion > 1:
            layers.append(convolution(input_channels, hidden_channels, 1, 1))
        layers.append(convolution(hidden_channels, hidden_channels, kernel, stride, groups=hidden_channels))
        layers.append(convolution(hidden_channels, output_channels, 1, 1, activation=False))
        self.layers = nn.Sequential(*layers)
        self.residual = stride == 1 and input_channels == output_channels

    def forward(self, inputs):
        if self.residual:
            return inputs + self.layers(inputs)
        return self.layers(inputs)


class Network(nn.Module):
    def __init__(self, genome):
        super().__init__()
        layers = [convolution(3, 16, 3, 2)]
        channels = 16
        for stage_index, stage in enumerate(genome["stages"]):
            for block_index in range(stage["depth"]):
                stride = STRIDES[stage_index] if block_index == 0 else 1
                layers.append(Block(channels, stage["width"], stage["kernel"], stage["expansion"], stride))
                channels = stage["width"]
        layers.append(convolution(channels, 256, 1, 1))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, NUMBER_OF_CLASSES)

    def forward(self, images):
        features = self.pool(self.features(images))
        return self.classifier(torch.flatten(features, 1))


def count_parameters(network):
    total = 0
    for parameter in network.parameters():
        total += parameter.numel()
    return total


def remember_flops(layer, inputs, output):
    kernel_size = layer.kernel_size[0] * layer.kernel_size[1]
    layer.flops = output.numel() * kernel_size * layer.in_channels // layer.groups


def count_flops(network, resolution):
    hooks = []
    for layer in network.modules():
        if isinstance(layer, nn.Conv2d):
            hooks.append(layer.register_forward_hook(remember_flops))
    network.eval()
    with torch.no_grad():
        network(torch.zeros(1, 3, resolution, resolution))
    total = 0
    for layer in network.modules():
        if isinstance(layer, nn.Conv2d):
            total += layer.flops
    for hook in hooks:
        hook.remove()
    return total
