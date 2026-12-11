import csv
import os
import random
from model import random_genome, mutate, crossover, genome_to_text, text_to_genome
from measure import evaluate

CACHE_FILE = "results/evaluations.csv"
COLUMNS = ["genome", "epochs", "error", "latency_ms", "size_kb", "flops_m", "parameters_k", "training_seconds", "total_seconds"]
REFERENCE_POINT = {"error": 0.5, "latency_ms": 0.3, "size_kb": 1200, "flops_m": 200}


def read_cache():
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as file:
            for row in csv.DictReader(file):
                result = {}
                for column in COLUMNS[2:]:
                    result[column] = float(row[column])
                cache[row["genome"] + "/" + row["epochs"]] = result
    return cache


def cached_evaluate(genome, dataset, epochs, cache):
    key = genome_to_text(genome) + "/" + str(epochs)
    if key not in cache:
        result = evaluate(genome, dataset, epochs)
        cache[key] = result
        os.makedirs("results", exist_ok=True)
        new_file = not os.path.exists(CACHE_FILE)
        with open(CACHE_FILE, "a") as file:
            writer = csv.writer(file)
            if new_file:
                writer.writerow(COLUMNS)
            row = [genome_to_text(genome), epochs]
            for column in COLUMNS[2:]:
                row.append(result[column])
            writer.writerow(row)
        print(len(cache), key, "error %.3f latency %.3f ms size %.0f KB" % (result["error"], result["latency_ms"], result["size_kb"]), flush=True)
    return cache[key]


def dominates(first, second):
    better_somewhere = False
    for index in range(len(first)):
        if first[index] > second[index]:
            return False
        if first[index] < second[index]:
            better_somewhere = True
    return better_somewhere


def non_dominated_sort(points):
    fronts = [[]]
    dominated_by_me = []
    number_dominating_me = []
    for index in range(len(points)):
        dominated_by_me.append([])
        number_dominating_me.append(0)
        for other in range(len(points)):
            if dominates(points[index], points[other]):
                dominated_by_me[index].append(other)
            elif dominates(points[other], points[index]):
                number_dominating_me[index] += 1
        if number_dominating_me[index] == 0:
            fronts[0].append(index)
    while fronts[-1]:
        next_front = []
        for index in fronts[-1]:
            for other in dominated_by_me[index]:
                number_dominating_me[other] -= 1
                if number_dominating_me[other] == 0:
                    next_front.append(other)
        fronts.append(next_front)
    return fronts[:-1]


def crowding_distance(points, front):
    distance = {}
    for index in front:
        distance[index] = 0.0
    for objective in range(len(points[0])):
        pairs = []
        for index in front:
            pairs.append((points[index][objective], index))
        pairs.sort()
        ordered = []
        for value, index in pairs:
            ordered.append(index)
        lowest = points[ordered[0]][objective]
        highest = points[ordered[-1]][objective]
        distance[ordered[0]] = float("inf")
        distance[ordered[-1]] = float("inf")
        if highest == lowest:
            continue
        for position in range(1, len(ordered) - 1):
            gap = points[ordered[position + 1]][objective] - points[ordered[position - 1]][objective]
            distance[ordered[position]] += gap / (highest - lowest)
    return distance


def rank_and_crowding(points):
    rank = {}
    crowding = {}
    for front_number, front in enumerate(non_dominated_sort(points)):
        distances = crowding_distance(points, front)
        for index in front:
            rank[index] = front_number
            crowding[index] = distances[index]
    return rank, crowding


def tournament(rank, crowding):
    first = random.randrange(len(rank))
    second = random.randrange(len(rank))
    if rank[first] != rank[second]:
        return first if rank[first] < rank[second] else second
    return first if crowding[first] >= crowding[second] else second


def objective_values(result, objectives):
    values = []
    for objective in objectives:
        values.append(result[objective])
    return values


def make_child(population, rank, crowding, settings):
    mother = population[tournament(rank, crowding)]
    child = mother
    if random.random() < settings["crossover_rate"]:
        father = population[tournament(rank, crowding)]
        child = crossover(mother, father)
    return mutate(child, settings["mutation_rate"])


def nsga2(dataset, settings, cache):
    random.seed(settings["seed"])
    population = []
    seen = set()
    history = []
    while len(population) < settings["population"]:
        genome = random_genome()
        if genome_to_text(genome) not in seen:
            seen.add(genome_to_text(genome))
            population.append(genome)
    results = []
    for genome in population:
        results.append(cached_evaluate(genome, dataset, settings["epochs"], cache))
        history.append((0, genome))
    generation = 0
    while len(history) < settings["budget"]:
        generation += 1
        points = []
        for result in results:
            points.append(objective_values(result, settings["objectives"]))
        rank, crowding = rank_and_crowding(points)

        children = []
        child_results = []
        number_of_children = min(settings["population"], settings["budget"] - len(history))
        for index in range(number_of_children):
            for attempt in range(1000):
                child = make_child(population, rank, crowding, settings)
                if genome_to_text(child) not in seen:
                    break
            seen.add(genome_to_text(child))
            children.append(child)
            child_results.append(cached_evaluate(child, dataset, settings["epochs"], cache))
            history.append((generation, child))

        everyone = population + children
        everyone_results = results + child_results
        points = []
        for result in everyone_results:
            points.append(objective_values(result, settings["objectives"]))
        population = []
        results = []
        for front in non_dominated_sort(points):
            if len(population) + len(front) <= settings["population"]:
                chosen = front
            else:
                distances = crowding_distance(points, front)
                pairs = []
                for index in front:
                    pairs.append((-distances[index], index))
                pairs.sort()
                chosen = []
                for negative_distance, index in pairs[:settings["population"] - len(population)]:
                    chosen.append(index)
            for index in chosen:
                population.append(everyone[index])
                results.append(everyone_results[index])
            if len(population) == settings["population"]:
                break
    return history


def random_search(dataset, settings, cache):
    random.seed(settings["seed"])
    seen = set()
    history = []
    while len(history) < settings["budget"]:
        genome = random_genome()
        if genome_to_text(genome) in seen:
            continue
        seen.add(genome_to_text(genome))
        cached_evaluate(genome, dataset, settings["epochs"], cache)
        history.append((0, genome))
    return history


def pareto_front(points):
    front = []
    for index, point in enumerate(points):
        dominated = False
        for other in points:
            if dominates(other, point):
                dominated = True
                break
        if not dominated:
            front.append(index)
    return front


def last_value(point):
    return point[-1]


def hypervolume(points, reference):
    inside = []
    for point in points:
        is_inside = True
        for index in range(len(reference)):
            if point[index] >= reference[index]:
                is_inside = False
        if is_inside:
            inside.append(point)
    if len(inside) == 0:
        return 0.0
    if len(reference) == 1:
        lowest = inside[0][0]
        for point in inside:
            lowest = min(lowest, point[0])
        return reference[0] - lowest
    inside.sort(key=last_value)
    volume = 0.0
    for index, point in enumerate(inside):
        next_level = inside[index + 1][-1] if index + 1 < len(inside) else reference[-1]
        lower_points = []
        for other in inside[:index + 1]:
            lower_points.append(other[:-1])
        volume += hypervolume(lower_points, reference[:-1]) * (next_level - point[-1])
    return volume


def normalized_hypervolume(results):
    objectives = ["error", "latency_ms", "size_kb"]
    points = []
    for result in results:
        point = []
        for objective in objectives:
            point.append(result[objective] / REFERENCE_POINT[objective])
        points.append(point)
    return hypervolume(points, [1.0, 1.0, 1.0])


def save_history(history, cache, epochs, path):
    os.makedirs("results", exist_ok=True)
    with open(path, "w") as file:
        writer = csv.writer(file)
        writer.writerow(["generation"] + COLUMNS)
        for generation, genome in history:
            result = cache[genome_to_text(genome) + "/" + str(epochs)]
            row = [generation, genome_to_text(genome), epochs]
            for column in COLUMNS[2:]:
                row.append(result[column])
            writer.writerow(row)


def read_history(path):
    rows = []
    with open(path) as file:
        for row in csv.DictReader(file):
            result = {"generation": int(row["generation"]), "genome": row["genome"]}
            for column in COLUMNS[2:]:
                result[column] = float(row[column])
            rows.append(result)
    return rows
