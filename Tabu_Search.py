import numpy as np
import math
import random
import matplotlib.pyplot as plt

cities_coordinates = np.array([(60, 200), (180, 200), (100, 180), (140, 180), (20, 160), (80, 160), (200, 160), (140, 140), (40, 120), (120, 120), (180, 100), (60, 80), (100, 80), (180, 60), (20, 40), (100, 40), (200, 40), (20, 20), (60, 20), (160, 20)])
num_cities = len(cities_coordinates)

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
        city_b = cities_coords[route[(i + 1) % len(route)]]
        total += distance(city_a, city_b)
    return total

# Function to initialize a random route
def initialize_route():
    route = list(range(num_cities))
    random.shuffle(route)
    return route

# Function to generate a neighbor
def generate_neighbor(route):
    idx1, idx2 = random.sample(range(len(route)), 2)
    neighbor = route.copy()
    neighbor[idx1], neighbor[idx2] = neighbor[idx2], neighbor[idx1]
    return neighbor

# Tabu Search algorithm
def tabu_search(initial_route, cities_coordinates, max_iterations=1500, tabu_size=10):
    current_route = initial_route
    current_length = route_length(current_route, cities_coordinates)
    best_route = current_route
    best_length = current_length

    tabu_list = []
    best_fitness_over_generations = []

    for iteration in range(max_iterations):
        neighbors = []
        for _ in range(10):
            neighbor = generate_neighbor(current_route)
            neighbors.append((neighbor, route_length(neighbor, cities_coordinates)))

        neighbors.sort(key=lambda x: x[1])

        # Select the first non-tabu neighbor
        for neighbor, length in neighbors:
            if neighbor not in tabu_list:
                current_route = neighbor
                current_length = length
                break

        if current_length < best_length:
            best_route = current_route
            best_length = current_length

        tabu_list.append(current_route)
        if len(tabu_list) > tabu_size:
            tabu_list.pop(0)

        best_fitness_over_generations.append(1.0 / (1.0 + best_length))

        print(f"Iteration {iteration + 1}: Best length = {best_length}")

    return best_route, best_length, best_fitness_over_generations

#Plot the best route
def plot_best_route(best_route, best_length, cities_coordinates):
    route_coordinates = cities_coordinates[best_route]

    route_coordinates = np.vstack([route_coordinates, route_coordinates[0]])

    plt.figure(figsize=(10, 6))
    plt.plot(route_coordinates[:, 0], route_coordinates[:, 1], marker='o', linestyle='-', color='b')

    for i, city in enumerate(best_route):
        plt.text(route_coordinates[i, 0], route_coordinates[i, 1], str(city), fontsize=9, ha='right')

    plt.title('Best route length: ' + str(best_length))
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
    initial_route = initialize_route()
    initial_route_length = route_length(initial_route, cities_coordinates)
    best_route, best_length, best_fitness_over_generations  = tabu_search(initial_route, cities_coordinates)
    plot_best_route(best_route, best_length, cities_coordinates)
    plot_best_fitness(best_fitness_over_generations)


main()
