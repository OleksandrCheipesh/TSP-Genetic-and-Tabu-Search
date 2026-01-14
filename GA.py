import numpy as np
import math
import random
import matplotlib.pyplot as plt

cities_coordinates = np.array([(60, 200), (180, 200), (100, 180), (140, 180), (20, 160), (80, 160), (200, 160), (140, 140), (40, 120), (120, 120), (180, 100), (60, 80), (100, 80), (180, 60), (20, 40), (100, 40), (200, 40), (20, 20), (60, 20), (160, 20)])
num_cities = 20
POPULATION_SIZE = 100
cities = list(range(num_cities))
population = []
routes_length = []
routes_fitness = []
parents = []
new_generation = []
best_fitness_over_generations = []

# Function to calculate the distance between two cities
def distance(city1, city2):
    x1, y1 = city1
    x2, y2 = city2
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)

# Function to calculate the total length of a given route
def route_length(route, cities_coords):
    total = 0
    for i in range(len(route)):
        city_a = cities_coords[route[i]]
        city_b = cities_coords[route[(i + 1) % len(route)]]  # Cyclical route
        total += distance(city_a, city_b)
    return total

# Function to calculate the route lengths for all individuals in the population
def all_routes_length(population, cities_coordinates):
    routes_length = []
    for i in range(len(population)):
        length = route_length(population[i], cities_coordinates)
        routes_length.append(length)
    return routes_length

# Function to generate a random population of routes
def generate_population(POPULATION_SIZE):
    for i in range(POPULATION_SIZE):
        route = list(range(num_cities))
        random.shuffle(route)
        population.append(route)
    return population

# Function to calculate the fitness of a route
def route_fitness(length):
    return 1.0 / (1.0 + length)

# Function to calculate the fitness for all routes in the population
def all_routes_fitness(routes_length):
    routes_fitness = []
    for length in routes_length:
        fitness = route_fitness(length)
        routes_fitness.append(fitness)
    return routes_fitness


def print_generation_info(population, routes_length, routes_fitness, generation_num):
    best_idx = np.argmax(routes_fitness)
    best_route = population[best_idx]
    best_length = routes_length[best_idx]
    best_fitness = routes_fitness[best_idx]

    best_fitness_over_generations.append(best_fitness)

    print(f"Generation {generation_num}:")
    print(f"Best route: {best_route}")
    print(f"Route length: {best_length}")
    print(f"Route fitness: {best_fitness}")
    print("-" * 50)

# Tournament selection
def tournament_selection(population, routes_fitness, k=3):
    participants = random.sample(range(len(population)), k)
    best = participants[0]
    for i in range(1, k):
        if routes_fitness[participants[i]] > routes_fitness[best]:
            best = participants[i]
    return population[best]

# Roulette wheel selection
def roulette_wheel_selection(population, fitness_scores):
    total_fitness = sum(fitness_scores)
    pick = random.uniform(0, total_fitness)
    current_sum = 0
    for i, fitness in enumerate(fitness_scores):
        current_sum += fitness
        if current_sum > pick:
            return population[i]

# Function to select parents using either tournament or roulette wheel selection
def selection(population, routes_fitness):
    parents = []
    type = random.random()
    if type >= 0.5:
        for i in range(math.ceil(len(population) / 2)):
            parents.append(tournament_selection(population, routes_fitness))
        return parents
    else:
        for i in range(math.ceil(len(population) / 2)):
            parents.append(roulette_wheel_selection(population, routes_fitness))
        return parents

# Function to perform crossover
def crossover(parent1, parent2):
    point1 = random.randint(0, len(parent1) - 1)
    point2 = random.randint(0, len(parent1) - 1)
    if point1 == point2:
        point2 = (point2 + 1) % len(parent1)
    if point1 > point2:
        point1, point2 = point2, point1
    child = [-1] * len(parent1)

    for i in range(point1, point2+1):
        child[i] = parent1[i]
    current_idx = 0
    for i in range(len(parent2)):
        if child[i] == -1:
            for j in range(len(parent2)):
                if parent2[current_idx] not in child:
                    child[i] = parent2[current_idx]
                current_idx += 1
                if current_idx >= len(parent1):
                    current_idx = 0

    return child

# Function to create a new generation of children from selected parents
def new_gen_creating(parents):
    new_generation = []
    if len(parents) % 2 != 0:
        parents.append(parents[0])
    random.shuffle(parents)
    for i in range(0, len(parents), 2):
        child = crossover(parents[i], parents[i+1])
        new_generation.append(child)
    return new_generation

# Function to retain the best individuals from the current population
def best_from_old(population, routes_fitness):
    combined = list(zip(population, routes_fitness))
    combined.sort(key=lambda x: x[1], reverse=True)
    sorted_population, sorted_fitness = zip(*combined)
    return list(sorted_population[:int(len(sorted_population) * 0.1)])

# Function to perform mutation
def mutation(route, mutation_rate=0.05):
    if random.random() < mutation_rate:
        idx = random.randint(0, len(route) - 2)
        route[idx], route[idx + 1] = route[idx + 1], route[idx]

    if random.random() < mutation_rate:
        idx1, idx2 = random.sample(range(len(route)), 2)
        route[idx1], route[idx2] = route[idx2], route[idx1]

    if random.random() < mutation_rate:
        idx1, idx2 = sorted(random.sample(range(len(route)), 2))
        route[idx1:idx2+1] = route[idx1:idx2+1][::-1]

    if random.random() < mutation_rate:
        idx1, idx2 = sorted(random.sample(range(len(route)), 2))
        segment = route[idx1:idx2+1]
        insert_idx = random.randint(0, len(route) - len(segment))
        route = route[:idx1] + route[idx2+1:]
        route = route[:insert_idx] + segment + route[insert_idx:]
    return route

# Function to plot the best route
def plot_best_route(best_route, route_length, cities_coordinates):
    route_coordinates = cities_coordinates[best_route]
    route_coordinates = np.vstack([route_coordinates, route_coordinates[0]])

    plt.figure(figsize=(10, 6))
    plt.plot(route_coordinates[:, 0], route_coordinates[:, 1], marker='o', linestyle='-', color='b')

    for i, city in enumerate(best_route):
        plt.text(route_coordinates[i, 0], route_coordinates[i, 1], str(city), fontsize=9, ha='right')

    plt.title('Best routes length:' + str(route_length))
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.show()


def plot_best_fitness(best_fitness_over_generations):
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(best_fitness_over_generations)), best_fitness_over_generations, marker='o', linestyle='-', color='b')
    plt.title('Best Fitness Over Generations')
    plt.xlabel('Generations')
    plt.ylabel('Best Fitness')
    plt.grid(True)
    plt.show()

def main():
    global population, routes_length, routes_fitness, parents, new_generation, best_fitness_over_generations
    population = generate_population(POPULATION_SIZE)
    j = 0
    while j < 500:
        routes_length = all_routes_length(population, cities_coordinates)
        routes_fitness = all_routes_fitness(routes_length)

        best = best_from_old(population, routes_fitness)
        old = random.sample(population, k=int(len(population) * 0.05))

        parents = selection(population, routes_fitness)
        new_generation = new_gen_creating(parents)
        for i in range(len(new_generation)):
            new_generation[i] = mutation(new_generation[i])

        population = new_generation + best + old

        if len(population) < POPULATION_SIZE:
            new_individuals = generate_population(POPULATION_SIZE - len(population))
            population.extend(new_individuals)

        print_generation_info(population, routes_length, routes_fitness, j + 1)

        j += 1
    best_idx = np.argmax(routes_fitness)
    best_route = population[best_idx]
    best_length = routes_length[best_idx]
    plot_best_route(best_route, best_length, cities_coordinates)
    plot_best_fitness(best_fitness_over_generations)

main()
