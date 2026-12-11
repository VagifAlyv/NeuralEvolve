import os
import shutil
import time
import warnings
import numpy as np
import torch
import torch.nn.functional as F
import coremltools as ct
import coremltools.optimize as cto
from model import Network, count_parameters, count_flops

warnings.filterwarnings("ignore")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
TEMPORARY_FOLDER = "/tmp/neuralevolve"


def prepare(images, resolution, augment):
    images = images.float()
    if augment:
        padded = F.pad(images, (8, 8, 8, 8), mode="reflect")
        left, top = np.random.randint(0, 17, size=2)
        size = images.shape[-1]
        images = padded[:, :, top:top + size, left:left + size]
        flip = torch.rand(len(images), device=images.device) < 0.5
        images = torch.where(flip.view(-1, 1, 1, 1), images.flip(3), images)
    if resolution != images.shape[-1]:
        images = F.interpolate(images, size=resolution, mode="bilinear", antialias=True, align_corners=False)
    return (images - MEAN.to(images.device)) / STD.to(images.device)


def train(network, resolution, dataset, epochs, seed=0, batch_size=128, learning_rate=0.2):
    torch.manual_seed(seed)
    np.random.seed(seed)
    network = network.to(DEVICE)
    images = dataset["train_images"].to(DEVICE)
    labels = dataset["train_labels"].to(DEVICE)
    steps_per_epoch = len(labels) // batch_size
    optimizer = torch.optim.SGD(network.parameters(), lr=learning_rate, momentum=0.9, nesterov=True, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rate, total_steps=epochs * steps_per_epoch)
    network.train()
    for epoch in range(epochs):
        order = torch.randperm(len(labels), device=DEVICE)
        for step in range(steps_per_epoch):
            batch = order[step * batch_size:(step + 1) * batch_size]
            inputs = prepare(images[batch], resolution, augment=True)
            loss = F.cross_entropy(network(inputs), labels[batch], label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
    return network.cpu().eval()


def to_coreml(network, resolution, bits):
    example = torch.zeros(1, 3, resolution, resolution)
    traced = torch.jit.trace(network, example)
    coreml_model = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=example.shape)],
        outputs=[ct.TensorType(name="logits")],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
    )
    if bits < 16:
        palettizer = cto.coreml.OpPalettizerConfig(nbits=bits, mode="kmeans")
        config = cto.coreml.OptimizationConfig(global_config=palettizer)
        coreml_model = cto.coreml.palettize_weights(coreml_model, config)
    return coreml_model


def model_size_in_kilobytes(coreml_model):
    os.makedirs(TEMPORARY_FOLDER, exist_ok=True)
    path = os.path.join(TEMPORARY_FOLDER, "model.mlpackage")
    shutil.rmtree(path, ignore_errors=True)
    coreml_model.save(path)
    total = 0
    for folder, subfolders, files in os.walk(path):
        for file_name in files:
            total += os.path.getsize(os.path.join(folder, file_name))
    return total / 1024


def coreml_accuracy(coreml_model, images, labels, resolution):
    inputs = prepare(images, resolution, augment=False).numpy().astype(np.float32)
    correct = 0
    for index in range(len(labels)):
        output = coreml_model.predict({"image": inputs[index:index + 1]})
        if int(np.argmax(output["logits"])) == int(labels[index]):
            correct += 1
    return correct / len(labels)


def coreml_latency_in_milliseconds(coreml_model, resolution, repeats=300):
    example = {"image": np.random.rand(1, 3, resolution, resolution).astype(np.float32)}
    for warmup in range(30):
        coreml_model.predict(example)
    timings = []
    for repeat in range(repeats):
        start = time.perf_counter()
        coreml_model.predict(example)
        timings.append(time.perf_counter() - start)
    return float(np.median(timings)) * 1000


def evaluate_network(network, resolution, bits, dataset, epochs, split="validation", seed=0):
    start = time.time()
    network = train(network, resolution, dataset, epochs, seed)
    training_seconds = time.time() - start
    coreml_model = to_coreml(network, resolution, bits)
    images = dataset[split + "_images"]
    labels = dataset[split + "_labels"]
    accuracy = coreml_accuracy(coreml_model, images, labels, resolution)
    return {
        "error": 1 - accuracy,
        "latency_ms": coreml_latency_in_milliseconds(coreml_model, resolution),
        "size_kb": model_size_in_kilobytes(coreml_model),
        "flops_m": count_flops(network, resolution) / 1e6,
        "parameters_k": count_parameters(network) / 1e3,
        "training_seconds": training_seconds,
        "total_seconds": time.time() - start,
    }


def evaluate(genome, dataset, epochs, split="validation", seed=0):
    return evaluate_network(Network(genome), genome["resolution"], genome["bits"], dataset, epochs, split, seed)
