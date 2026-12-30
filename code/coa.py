import numpy as np

def rajabioun_coa(
    cost_func,
    dim: int,
    bounds: tuple,
    num_cuckoos: int = 15,
    min_eggs: int = 2,
    max_eggs: int = 5,
    max_cuckoos: int = 30,
    max_iter: int = 100,
    var_alpha: float = 1.0,
    motion_factor: float = 0.5
):
    """
    Rajabioun's Cuckoo Optimization Algorithm (COA, 2011).
    
    Parameters:
    - cost_func: Function to minimize.
    - dim: Parameter vector dimension.
    - bounds: Tuple (var_min, var_max).
    - num_cuckoos: Initial number of cuckoos.
    - min_eggs, max_eggs: Range of eggs laid per cuckoo.
    - max_cuckoos: Maximum allowable population limit (N_max).
    - max_iter: Maximum iterations.
    - var_alpha: Scaling factor for Egg Laying Radius (ELR).
    - motion_factor: Migration step scale toward target habitat.
    """
    var_min, var_max = bounds
    var_range = var_max - var_min

    cuckoos = np.random.uniform(var_min, var_max, size=(num_cuckoos, dim))
    costs = np.array([cost_func(c) for c in cuckoos])

    best_idx = np.argmin(costs)
    global_best = cuckoos[best_idx].copy()
    global_best_cost = costs[best_idx]

    for iteration in range(max_iter):
    
        egg_counts = np.random.randint(min_eggs, max_eggs + 1, size=len(cuckoos))
        total_eggs = np.sum(egg_counts)

        hatched_eggs = []
        hatched_costs = []


        for i, cuckoo in enumerate(cuckoos):
            # Calculate Egg Laying Radius
            elr = var_alpha * (egg_counts[i] / total_eggs) * var_range

            for _ in range(egg_counts[i]):
                # Uniform random sample within ELR hyper-sphere
                rand_direction = np.random.randn(dim)
                rand_direction /= (np.linalg.norm(rand_direction) + 1e-12)
                offset = rand_direction * np.random.uniform(0, elr)
                
                egg = np.clip(cuckoo + offset, var_min, var_max)
                egg_cost = cost_func(egg)

                hatched_eggs.append(egg)
                hatched_costs.append(egg_cost)

        # Append newly hatched cuckoos to population
        cuckoos = np.vstack([cuckoos, np.array(hatched_eggs)])
        costs = np.concatenate([costs, np.array(hatched_costs)])

        # Update target best habitat
        current_best_idx = np.argmin(costs)
        if costs[current_best_idx] < global_best_cost:
            global_best_cost = costs[current_best_idx]
            global_best = cuckoos[current_best_idx].copy()

        # --- Step 2: Cuckoo Migration toward Best Habitat ---
        target_habitat = global_best.copy()
        migrated_cuckoos = []
        migrated_costs = []

        for cuckoo in cuckoos:
            # Compute migration direction with perturbation noise
            delta = target_habitat - cuckoo
            step = motion_factor * np.random.rand() * delta
            noise = np.random.normal(0, 0.02 * var_range, size=dim)
            
            new_position = np.clip(cuckoo + step + noise, var_min, var_max)
            new_cost = cost_func(new_position)

            migrated_cuckoos.append(new_position)
            migrated_costs.append(new_cost)

        cuckoos = np.array(migrated_cuckoos)
        costs = np.array(migrated_costs)

        # --- Step 3: Population Management (Elimination of Worst Cuckoos) ---
        if len(cuckoos) > max_cuckoos:
            sorted_indices = np.argsort(costs)
            cuckoos = cuckoos[sorted_indices[:max_cuckoos]]
            costs = costs[sorted_indices[:max_cuckoos]]

    return global_best, global_best_cost


# --- Validation on Sphere Loss ---
if __name__ == "__main__":
    def loss_func(x):
        return np.sum(x ** 2)

    best_pos, min_val = rajabioun_coa(
        cost_func=loss_func,
        dim=5,
        bounds=(-10.0, 10.0),
        num_cuckoos=10,
        max_cuckoos=20,
        max_iter=50
    )

    print(f"Optimal Loss: {min_val:.6f}")
    print(f"Optimal Position: {best_pos}")