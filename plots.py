import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from search import read_cache, read_history, normalized_hypervolume, pareto_front, objective_values
from experiments import CHANGES, DEFAULT, FIDELITY_EPOCHS, front_of_run, settings_for

BITS_COLORS = {4: "tab:red", 6: "tab:orange", 8: "tab:green", 16: "tab:blue"}


def run_exists(name):
    return os.path.exists("results/runs/" + name + ".csv")


def bits_of(genome_text):
    return int(genome_text.split("-")[1][1:])


def spearman(first, second):
    first_ranks = np.argsort(np.argsort(first))
    second_ranks = np.argsort(np.argsort(second))
    return float(np.corrcoef(first_ranks, second_ranks)[0, 1])


def rescored_hypervolume(name, cache):
    results = []
    for row in front_of_run(name):
        key = row["genome"] + "/" + str(DEFAULT["epochs"])
        if key in cache:
            results.append(cache[key])
    return normalized_hypervolume(results)


def summary_table():
    cache = read_cache()
    rows = []
    for name in CHANGES:
        if not run_exists(name):
            continue
        history = read_history("results/runs/" + name + ".csv")
        front = front_of_run(name)
        best_error = 1.0
        for row in history:
            best_error = min(best_error, row["error"])
        rows.append({
            "setup": name,
            "evaluations": len(history),
            "front_size": len(front),
            "best_error": round(best_error, 3),
            "hypervolume": round(rescored_hypervolume(name, cache), 4),
        })
    with open("results/summary.csv", "w") as file:
        writer = csv.DictWriter(file, fieldnames=["setup", "evaluations", "front_size", "best_error", "hypervolume"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_hypervolume(rows):
    names = []
    values = []
    for row in rows:
        names.append(row["setup"])
        values.append(row["hypervolume"])
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh(names, values, color="tab:blue")
    axis.invert_yaxis()
    axis.set_xlabel("hypervolume of the final front (higher is better)")
    axis.set_title("Which search setup works best?")
    figure.tight_layout()
    figure.savefig("figures/hypervolume.png", dpi=150)


def plot_convergence():
    figure, axis = plt.subplots(figsize=(6, 4))
    for name in ["nsga2_default", "nsga2_seed1", "random_search", "random_search_seed1"]:
        if not run_exists(name):
            continue
        history = read_history("results/runs/" + name + ".csv")
        counts = []
        values = []
        for count in range(8, len(history) + 1, 4):
            counts.append(count)
            values.append(normalized_hypervolume(history[:count]))
        style = "-" if name.startswith("nsga2") else "--"
        axis.plot(counts, values, style, label=name)
    axis.set_xlabel("networks evaluated")
    axis.set_ylabel("hypervolume")
    axis.set_title("NSGA-II vs random search")
    axis.legend()
    figure.tight_layout()
    figure.savefig("figures/convergence.png", dpi=150)


def plot_front(name):
    history = read_history("results/runs/" + name + ".csv")
    points = []
    for row in history:
        points.append(objective_values(row, ["error", "latency_ms", "size_kb"]))
    front = pareto_front(points)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for row_index, row in enumerate(history):
        color = BITS_COLORS[bits_of(row["genome"])]
        size = 60 if row_index in front else 15
        edge = "black" if row_index in front else "none"
        axes[0].scatter(row["latency_ms"], 100 * (1 - row["error"]), s=size, color=color, edgecolors=edge)
        axes[1].scatter(row["size_kb"], 100 * (1 - row["error"]), s=size, color=color, edgecolors=edge)
    axes[0].set_xlabel("Neural Engine latency (ms)")
    axes[1].set_xlabel("Core ML model size (KB)")
    axes[1].set_xscale("log")
    for axis in axes:
        axis.set_ylabel("validation accuracy (%)")
    for bits in BITS_COLORS:
        axes[1].scatter([], [], color=BITS_COLORS[bits], label=str(bits) + " bits")
    axes[1].legend(title="weights")
    figure.suptitle("Every network evaluated by " + name + " (big dots: Pareto front)")
    figure.tight_layout()
    figure.savefig("figures/front_" + name + ".png", dpi=150)


def plot_proxies():
    cache = read_cache()
    flops = []
    latency = []
    parameters = []
    size = []
    for key in cache:
        flops.append(cache[key]["flops_m"])
        latency.append(cache[key]["latency_ms"])
        parameters.append(cache[key]["parameters_k"])
        size.append(cache[key]["size_kb"])
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(flops, latency, s=10)
    axes[0].set_xlabel("MFLOPs")
    axes[0].set_ylabel("measured Neural Engine latency (ms)")
    axes[0].set_title("FLOPs vs latency, Spearman %.2f" % spearman(flops, latency))
    axes[1].scatter(parameters, size, s=10)
    axes[1].set_xlabel("parameters (thousands)")
    axes[1].set_ylabel("Core ML size (KB)")
    axes[1].set_title("parameters vs size, Spearman %.2f" % spearman(parameters, size))
    figure.tight_layout()
    figure.savefig("figures/proxies.png", dpi=150)


def plot_fidelity():
    if not os.path.exists("results/fidelity.csv"):
        return
    cache = read_cache()
    genomes = []
    with open("results/fidelity.csv") as file:
        for row in csv.DictReader(file):
            genomes.append(row["genome"])
    errors = {}
    for epochs in FIDELITY_EPOCHS:
        errors[epochs] = []
        for genome in genomes:
            errors[epochs].append(cache[genome + "/" + str(epochs)]["error"])
    longest = FIDELITY_EPOCHS[-1]
    figure, axis = plt.subplots(figsize=(6, 4.5))
    for epochs in FIDELITY_EPOCHS[:-1]:
        correlation = spearman(errors[epochs], errors[longest])
        axis.scatter(errors[longest], errors[epochs], label=str(epochs) + " epochs, Spearman %.2f" % correlation)
    axis.set_xlabel("error after " + str(longest) + " epochs")
    axis.set_ylabel("error after short training")
    axis.set_title("Does short training rank networks correctly?")
    axis.legend()
    figure.tight_layout()
    figure.savefig("figures/fidelity.png", dpi=150)


def plot_final():
    if not os.path.exists("results/final.csv"):
        return
    figure, axis = plt.subplots(figsize=(7, 4.5))
    with open("results/final.csv") as file:
        for row in csv.DictReader(file):
            accuracy = 100 * (1 - float(row["error"]))
            latency = float(row["latency_ms"])
            if row["name"].startswith("mobilenet"):
                axis.scatter(latency, accuracy, marker="s", s=60, color="gray")
                axis.annotate(row["name"].replace("mobilenet_v2-", "MNv2 "), (latency, accuracy), fontsize=7)
            else:
                axis.scatter(latency, accuracy, s=60, color=BITS_COLORS[bits_of(row["name"])])
                axis.annotate("%.0f KB" % float(row["size_kb"]), (latency, accuracy), fontsize=7)
    axis.set_xlabel("Neural Engine latency (ms)")
    axis.set_ylabel("test accuracy (%)")
    axis.set_title("Evolved networks (colored) vs MobileNetV2 (gray)")
    figure.tight_layout()
    figure.savefig("figures/final.png", dpi=150)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    rows = summary_table()
    for row in rows:
        print(row)
    plot_hypervolume(rows)
    plot_convergence()
    for name in ["nsga2_default", "random_search"]:
        if run_exists(name):
            plot_front(name)
    plot_proxies()
    plot_fidelity()
    plot_final()
