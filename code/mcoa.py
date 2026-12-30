import numpy as np

def modified_rajabioun_coa(
    cost_func,
    dim: int,
    bounds: tuple,
    num_cuckoos: int = 15,
    min_eggs: int = 2,
    max_eggs: int = 5,
    max_cuckoos: int = 30,
    max_iter: int = 100,
    var_alpha: float = 1.0,
    motion_factor: float = 0.5,
    p_kill: float = 0.1,         
    clustering_k: int = 3        
):
    """
    Modified Cuckoo Optimization Algorithm (MCOA) incorporating Kahramanli variants.
    """
    var_min, var_max = bounds
    var_range = var_max - var_min

    cuckoos = np.random.uniform(var_min, var_max, size=(num_cuckoos, dim))
    costs = np.array([cost_func(c) for c in cuckoos])

    best_idx = np.argmin(costs)
    global_best = cuckoos[best_idx].copy()
    global_best_cost = costs[best_idx]

    for iteration in range(max_iter):
        # 1. Dynamic Alpha Decay (Kahramanli Mod: reduce ELR dynamically over iterations)
        current_alpha = var_alpha * (1.0 - (iteration / max_iter))
        
        egg_counts = np.random.randint(min_eggs, max_eggs + 1, size=len(cuckoos))
        total_eggs = np.sum(egg_counts)

        hatched_eggs = []
        hatched_costs = []

        # --- Step 1: Egg Laying with Host Detection (p_kill) ---
        for i, cuckoo in enumerate(cuckoos):
            elr = current_alpha * (egg_counts[i] / total_eggs) * var_range

            for _ in range(egg_counts[i]):
                # Host bird detection check
                if np.random.rand() < p_kill:
                    continue  # Egg identified and destroyed by host bird

                rand_direction = np.random.randn(dim)
                norm_val = np.linalg.norm(rand_direction)
                if norm_val > 0:
                    rand_direction /= norm_val
                
                offset = rand_direction * np.random.uniform(0, elr)
                egg = np.clip(cuckoo + offset, var_min, var_max)
                egg_cost = cost_func(egg)

                hatched_eggs.append(egg)
                hatched_costs.append(egg_cost)

        # Merge surviving eggs with parent population
        if len(hatched_eggs) > 0:
            cuckoos = np.vstack([cuckoos, np.array(hatched_eggs)])
            costs = np.concatenate([costs, np.array(hatched_costs)])

        # Update global best habitat
        current_best_idx = np.argmin(costs)
        if costs[current_best_idx] < global_best_cost:
            global_best_cost = costs[current_best_idx]
            global_best = cuckoos[current_best_idx].copy()

        top_k_indices = np.argsort(costs)[:min(clustering_k, len(costs))]
        elite_habitats = cuckoos[top_k_indices]

        migrated_cuckoos = []
        migrated_costs = []

        for cuckoo in cuckoos:
            # Select target habitat randomly among top elite habitats
            target_habitat = elite_habitats[np.random.choice(len(elite_habitats))]
            
            delta = target_habitat - cuckoo
            # Adaptive Levy flight style or decaying random step
            step = motion_factor * np.random.rand() * delta
            
            # Decay search noise proportional to convergence stage
            noise_scale = 0.02 * var_range * (1.0 - (iteration / max_iter))
            noise = np.random.normal(0, max(noise_scale, 1e-6), size=dim)
            
            new_position = np.clip(cuckoo + step + noise, var_min, var_max)
            new_cost = cost_func(new_position)

            migrated_cuckoos.append(new_position)
            migrated_costs.append(new_cost)

        cuckoos = np.array(migrated_cuckoos)
        costs = np.array(migrated_costs)

        # --- Step 3: Population Management ---
        if len(cuckoos) > max_cuckoos:
            sorted_indices = np.argsort(costs)
            cuckoos = cuckoos[sorted_indices[:max_cuckoos]]
            costs = costs[sorted_indices[:max_cuckoos]]

    return global_best, global_best_cost


# --- Validation on Sphere Loss ---
if __name__ == "__main__":
    def loss_func(x):
        return np.sum(x ** 2)

    best_pos, min_val = modified_rajabioun_coa(
        cost_func=loss_func,
        dim=5,
        bounds=(-10.0, 10.0),
        num_cuckoos=10,
        max_cuckoos=20,
        max_iter=50,
        p_kill=0.15,
        clustering_k=3
    )

    print(f"Optimal Loss: {min_val:.6e}")
    print(f"Optimal Position: {best_pos}")