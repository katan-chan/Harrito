import math
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from setting import *
import matplotlib.pyplot as plt

# Function to read positions from a file and extract positions and num_people for houses
def load_positions_from_file(file_path, has_num_people=False):
    positions = []
    num_people_list = []
    try:
        with open(file_path, 'r') as file:
            for line in file:
                data = list(map(float, line.strip().split(' ')))
                if has_num_people:
                    positions.append((data[0], data[1]))  # (pos_x, pos_y)
                    num_people_list.append(int(data[2]))  # num_people
                else:
                    positions.append((data[0], data[1]))  # Only (pos_x, pos_y) for cars
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
    except ValueError:
        print(f"Error: Incorrect data format in {file_path}.")
    
    return (positions, num_people_list) if has_num_people else (positions, None)

# Function to read data from house.txt and cars.txt
def input_data():
    house_positions, num_people = load_positions_from_file('house.txt', has_num_people=True)
    car_positions, _ = load_positions_from_file('cars.txt', has_num_people=False)
    
    return house_positions, num_people, car_positions

# Function to calculate the Euclidean distance between two points
def calculate_distance(point1, point2):
    return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

# Function to create a distance matrix from cars and house positions
def create_distance_matrix(cars, houses):
    distance_matrix = []
    
    for car in cars:
        distances = []
        for house in houses:
            distances.append(calculate_distance(car, house))
        distance_matrix.append(distances)
    
    return np.array(distance_matrix)

def get_num_people_to_car(house_id, car_id, num_people, distance_CH):
    distance = distance_CH[car_id, house_id]
    n_people = num_people[house_id]
    all_radius = RADIUS / 10
    small_radius = RADIUS - all_radius
    if distance < small_radius:
        return n_people
    percent = (RADIUS - distance) / small_radius
    return math.floor(max(percent * n_people, 0))

# Existing functions...

def visualize_solution(car_positions, house_positions, num_people, people_from_house_to_cars):
    plt.figure(figsize=(12, 12))
    
    # Plot houses with the number of people represented
    for i, (x, y) in enumerate(house_positions):
        plt.scatter(x, y, c='blue', label='House' if i == 0 else "", s=50)
        plt.text(x, y, f'{num_people[i]}\n{i}', color='blue', fontsize=9, ha='right')
    
    # Plot cars and connect them to houses they serve with people served displayed
    for car in range(len(car_positions)):
        printed_car = False
        for house in range(len(house_positions)):
            x, y = car_positions[car]
            # Connect car to each house within the range it serves
            people_served = people_from_house_to_cars[house, car]
            if people_served > 0:
                plt.scatter(x, y, c='red', label='Car' if i == 0 else "", s=80, marker='s')
                hx, hy = house_positions[house]
                # Draw line and display number of people served
                plt.plot([x, hx], [y, hy], 'gray', linestyle='--')
                mid_x, mid_y = (x + hx) / 2, (y + hy) / 2
                plt.text(mid_x, mid_y, f'{people_served}', color='green', fontsize=9)
                printed_car = True
        if not printed_car:
            plt.scatter(x, y, c='black', label='Car' if i == 0 else "", s=80, marker='s')
    
    # Add legend and labels
    plt.legend()
    plt.title("Visualization of Car Allocation, Served Houses, and People Flow")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.grid(True)
    plt.show()

def save_solution_to_file(filename, is_cars):
    with open(filename, 'w') as file:
        for i in range(len(is_cars)):
            if is_cars[i] > 0.5:  # Check if the car should be placed
                file.write(f"{i} ")

def optimize_allocation(debug=False):
    house_positions, num_people, car_positions = input_data()
    distance_matrix = create_distance_matrix(car_positions, house_positions)
    n_cars = len(car_positions)
    n_houses = len(house_positions)

    # Initialize Gurobi model
    model = gp.Model("CarAllocation")

    # Decision variables: is_cars[c] = 1 if car c is placed, else 0
    is_cars = model.addVars(n_cars, vtype=GRB.BINARY, name="is_cars")
    # can_serve[h, c] = 1 if car c can go to house h
    can_serve = model.addVars(n_houses, n_cars, vtype=GRB.BINARY, name="can_serve")

    M = 1e6  # Big number for constraint purposes

    # Constraint: Each house can be served by at most one car
    for h in range(n_houses):
        model.addConstr(gp.quicksum(can_serve[h, c] for c in range(n_cars)) <= 1, name=f"house_{h}_constraint")

    # Constraint: If a car is placed, it can only serve up to M houses
    for c in range(n_cars):
        model.addConstr(gp.quicksum(can_serve[h, c] for h in range(n_houses)) <= is_cars[c] * M, name=f"car_{c}_constraint")

    # Calculate the number of people served from house to car
    people_from_house_to_cars = np.zeros((n_houses, n_cars), np.int64)
    for h in range(n_houses):
        for c in range(n_cars):
            people_from_house_to_cars[h, c] = get_num_people_to_car(h, c, num_people, distance_matrix)

    # model.addConstr(gp.quicksum(is_cars[c] for c in range(n_cars)) == 1)
    
    # Objective function: maximize the total number of people served minus the total car cost
    profit = gp.quicksum(can_serve[h, c] * people_from_house_to_cars[h, c] * PROFIT_EACH_PEOPLE for h in range(n_houses) for c in range(n_cars))
    cost = gp.quicksum(CAR_COST * is_cars[c] for c in range(n_cars))
    model.setObjective(profit - cost, GRB.MAXIMIZE)

    # Optimize the model
    model.optimize()

    result_is_cars = np.zeros(n_cars, np.int_)
    result_can_serve = np.zeros((n_houses, n_cars), np.int_)

    # Print the results and visualize the solution
    if model.status == GRB.OPTIMAL:
        print("\nOptimal Solution Found:")
        for c in range(n_cars):
            if is_cars[c].x > 0.5:
                result_is_cars[c] = 1
                print(f"Place car at car_id={c}")
        
        for h in range(n_houses):
            for c in range(n_cars):
                if can_serve[h, c].x > 0.5:
                    result_can_serve[h, c] = 1
                    print(f"Car {c} serves house {h}")

        
        save_solution_to_file("solution.txt", result_is_cars)
        print(f"Maximum profit: {model.objVal}")
        if debug:
            result_people_from_house_to_car = compute_people_from_house_to_car(house_positions, num_people, car_positions, result_is_cars, distance_matrix)
            print('result_people_from_house_to_car', np.sum(result_people_from_house_to_car[:, 1]), np.sum(result_people_from_house_to_car[:, 1] * PROFIT_EACH_PEOPLE))
            print('result_is_cars', result_is_cars, np.sum(result_is_cars) * CAR_COST)
            print('result_can_serve', result_can_serve[:, 1])
            check_solution_constraints(house_positions, num_people, result_people_from_house_to_car)
            visualize_solution(car_positions, house_positions, num_people, result_people_from_house_to_car)
    else:
        print("No optimal solution found.")

    

def compute_people_from_house_to_car(house_positions, num_people, car_positions, is_cars, distance_matrix):
    # Initialize people_from_house_to_car as a dictionary
    people_from_house_to_car = np.zeros((len(house_positions), len(car_positions)), np.int64)
    # Iterate over each house and car to compute the number of people served
    for i in range(len(house_positions)):
        car_list = np.argsort(distance_matrix[:, i])
        for j in car_list:
            if is_cars[j] > 0.5:  # Check if car j is active
                people_from_house_to_car[i, j] = get_num_people_to_car(i, j, num_people, distance_matrix)
                break

    return people_from_house_to_car

def check_solution_constraints(house_positions, num_people, people_from_house_to_car):
    # Compute people_from_house_to_car based on is_cars
    # people_from_house_to_car = compute_people_from_house_to_car(house_positions, num_people, car_positions, is_cars, distance_matrix)
    
    # Create a dictionary to sum people served from each house
    people_served_per_house = np.zeros(len(house_positions), np.int64)
    
    # Sum people served from each house to all cars
    for house in range(len(house_positions)):
        people_served_per_house[house] += np.sum(people_from_house_to_car[house])
    
    # Check the constraint for each house
    all_constraints_satisfied = True
    for i in range(len(house_positions)):
        if people_served_per_house[i] > num_people[i]:
            print(f"Constraint violation: House {i} serves {people_served_per_house[i]} people, which exceeds its capacity of {num_people[i]}.")
            all_constraints_satisfied = False
        else:
            print(f"House {i} constraint satisfied: {people_served_per_house[i]} <= {num_people[i]}")
    
    if all_constraints_satisfied:
        print("All constraints are satisfied.")
    else:
        print("There are constraint violations.")
    
    return all_constraints_satisfied

# Call the function to run the optimization and visualize the result
optimize_allocation(debug=False)
