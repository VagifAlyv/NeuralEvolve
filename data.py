import os
import torch
from PIL import Image

FOLDER = "data/imagenette2-160"
CACHE = "data/imagenette160.pt"
IMAGE_SIZE = 160
SEARCH_VALIDATION_SIZE = 1000


def load_folder(split):
    images = []
    labels = []
    class_names = sorted(os.listdir(os.path.join(FOLDER, split)))
    class_names = [name for name in class_names if not name.startswith(".")]
    for label, class_name in enumerate(class_names):
        class_folder = os.path.join(FOLDER, split, class_name)
        for file_name in sorted(os.listdir(class_folder)):
            image = Image.open(os.path.join(class_folder, file_name)).convert("RGB")
            width, height = image.size
            scale = IMAGE_SIZE / min(width, height)
            image = image.resize((round(width * scale), round(height * scale)), Image.BILINEAR)
            left = (image.width - IMAGE_SIZE) // 2
            top = (image.height - IMAGE_SIZE) // 2
            image = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
            pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            images.append(pixels.view(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1))
            labels.append(label)
    return torch.stack(images), torch.tensor(labels)


def load_imagenette():
    if not os.path.exists(CACHE):
        train_images, train_labels = load_folder("train")
        test_images, test_labels = load_folder("val")
        generator = torch.Generator().manual_seed(0)
        order = torch.randperm(len(train_labels), generator=generator)
        validation_part = order[:SEARCH_VALIDATION_SIZE]
        train_part = order[SEARCH_VALIDATION_SIZE:]
        dataset = {
            "train_images": train_images[train_part],
            "train_labels": train_labels[train_part],
            "validation_images": train_images[validation_part],
            "validation_labels": train_labels[validation_part],
            "test_images": test_images,
            "test_labels": test_labels,
        }
        torch.save(dataset, CACHE)
    return torch.load(CACHE)
