def random_walker(
    G,
    start_nodes,
    steps_per_walk,
    seed=None,
    count_initial=True,
    return_array=False,
    verbose=False
):
    import numpy as np
    from collections import Counter
    import warnings
    
    rng = np.random.default_rng(seed)
    node_list = list(G.nodes())

    # Filter start nodes
    valid_starts = [s for s in start_nodes if s in G]
    missing_starts = [s for s in start_nodes if s not in G]

    if verbose and missing_starts:
        warnings.warn(f"Missing start nodes: {missing_starts}")

    # Init counts
    counts = Counter({node: 0 for node in node_list})

    # If no valid starts: return all zeros
    if len(valid_starts) == 0:
        normalized = {node: 0.0 for node in node_list}
        meta = {"missing_starts": missing_starts,
                "used_starts": valid_starts,
                "raw_counts": dict(counts),
                "node_list": node_list}
        if return_array:
            return normalized, meta, np.zeros(len(node_list))
        return normalized, meta

    # Random walks
    for s in valid_starts:
        current = s
        if count_initial:
            counts[current] += 1
        for _ in range(steps_per_walk):
            neighbors = list(G.neighbors(current))
            if not neighbors:
                counts[current] += 1
                continue
            current = rng.choice(neighbors)
            counts[current] += 1

    # Normalize
    raw_vals = np.array([counts[n] for n in node_list], dtype=float)
    max_val = raw_vals.max() if raw_vals.max() > 0 else 1.0
    norm_vals = raw_vals / max_val

    # Force seeds = 1.0
    for s in valid_starts:
        idx = node_list.index(s)
        norm_vals[idx] = 1.0

    scores = {node_list[i]: float(norm_vals[i]) for i in range(len(node_list))}

    meta = {
        "missing_starts": missing_starts,
        "used_starts": valid_starts,
        "raw_counts": {node_list[i]: int(raw_vals[i]) for i in range(len(node_list))},
        "node_list": node_list
    }

    if return_array:
        return scores, meta, norm_vals

    return scores, meta
