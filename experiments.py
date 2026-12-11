import csv
import os
import random
import sys
from torchvision.models import mobilenet_v2
from data import load_imagenette
from model import text_to_genome, genome_to_text, random_genome, Network
from measure import evaluate_network
from search import nsga2, random_search, read_cache, cached_evaluate, save_history, read_history, pareto_front, objective_values, COLUMNS

DEFAULT = {
    "algorithm": "nsga2",
    "population": 16,
    "budget": 96,
    "epochs": 3,
    "mutation_rate": 0.15,
    "crossover_rate": 0.9,
    "objectives": ["error", "latency_ms", "size_kb"],
    "seed": 0,
}

CHANGES = {
    "nsga2_default": {},
    "nsga2_seed1": {"seed": 1},
    "random_search": {"algorithm": "random"},
    "random_search_seed1": {"algorithm": "random", "seed": 1},
    "population_8": {"population": 8},
    "population_32": {"population": 32},
    "mutation_0.05": {"mutation_rate": 0.05},
    "mutation_0.30": {"mutation_rate": 0.30},
    "no_crossover": {"crossover_rate": 0.0},
    "flops_instead_of_latency": {"objectives": ["error", "flops_m", "size_kb"]},
    "parameters_instead_of_size": {"objectives": ["error", "latency_ms", "parameters_k"]},
    "one_epoch_training": {"epochs": 1},
}

FIDELITY_NETWORKS = 20
FIDELITY_EPOCHS = [1, 3, 10]
FINAL_NETWORKS = 8
FINAL_EPOCHS = 40


def settings_for(name):
    settings = dict(DEFAULT)
    for key in CHANGES[name]:
        settings[key] = CHANGES[name][key]
    return settings


def run_searches(names):
    dataset = load_imagenette()
    cache = read_cache()
    for name in names:
        path = "results/runs/" + name + ".csv"
        if os.path.exists(path):
            print("already done:", name)
            continue
        print("running:", name, flush=True)
        settings = settings_for(name)
        if settings["algorithm"] == "random":
            history = random_search(dataset, settings, cache)
        else:
            history = nsga2(dataset, settings, cache)
        os.makedirs("results/runs", exist_ok=True)
        save_history(history, cache, settings["epochs"], path)


def front_of_run(name):
    settings = settings_for(name)
    rows = read_history("results/runs/" + name + ".csv")
    points = []
    for row in rows:
        points.append(objective_values(row, settings["objectives"]))
    front = []
    for index in pareto_front(points):
        front.append(rows[index])
    return front


def rescore_fronts():
    dataset = load_imagenette()
    cache = read_cache()
    for name in CHANGES:
        if not os.path.exists("results/runs/" + name + ".csv"):
            continue
        for row in front_of_run(name):
            cached_evaluate(text_to_genome(row["genome"]), dataset, DEFAULT["epochs"], cache)


def run_fidelity():
    dataset = load_imagenette()
    cache = read_cache()
    random.seed(100)
    genomes = []
    for index in range(FIDELITY_NETWORKS):
        genomes.append(random_genome())
    for genome in genomes:
        for epochs in FIDELITY_EPOCHS:
            cached_evaluate(genome, dataset, epochs, cache)
    with open("results/fidelity.csv", "w") as file:
        file.write("genome\n")
        for genome in genomes:
            file.write(genome_to_text(genome) + "\n")


def final_candidates():
    cache = read_cache()
    genomes = []
    points = []
    for key in cache:
        genome_text, epochs = key.split("/")
        if int(epochs) == DEFAULT["epochs"]:
            genomes.append(genome_text)
            points.append(objective_values(cache[key], DEFAULT["objectives"]))
    front = []
    for index in pareto_front(points):
        front.append((points[index][1], genomes[index]))
    front.sort()
    chosen = []
    for position in range(FINAL_NETWORKS):
        index = round(position * (len(front) - 1) / (FINAL_NETWORKS - 1))
        if front[index][1] not in chosen:
            chosen.append(front[index][1])
    return chosen


def run_final():
    dataset = load_imagenette()
    path = "results/final.csv"
    done = set()
    if os.path.exists(path):
        with open(path) as file:
            for row in csv.DictReader(file):
                done.add(row["name"])
    else:
        with open(path, "w") as file:
            csv.writer(file).writerow(["name"] + COLUMNS)
    jobs = []
    for genome_text in final_candidates():
        genome = text_to_genome(genome_text)
        jobs.append((genome_text, Network(genome), genome["resolution"], genome["bits"]))
    for resolution in [128, 160]:
        for bits in [16, 8]:
            name = "mobilenet_v2-r" + str(resolution) + "-b" + str(bits)
            jobs.append((name, mobilenet_v2(num_classes=10), resolution, bits))
    for name, network, resolution, bits in jobs:
        if name in done:
            continue
        print("final:", name, flush=True)
        result = evaluate_network(network, resolution, bits, dataset, FINAL_EPOCHS, split="test")
        row = [name, name, FINAL_EPOCHS]
        for column in COLUMNS[2:]:
            row.append(result[column])
        with open(path, "a") as file:
            csv.writer(file).writerow(row)
        print(name, result, flush=True)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "help"
    if command == "search":
        names = sys.argv[2:] if len(sys.argv) > 2 else list(CHANGES)
        run_searches(names)
        rescore_fronts()
    elif command == "fidelity":
        run_fidelity()
    elif command == "final":
        run_final()
    else:
        print("usage: python experiments.py search [setup names] | fidelity | final")
        print("setups:", ", ".join(CHANGES))
