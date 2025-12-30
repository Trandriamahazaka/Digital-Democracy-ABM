import numpy as np
from scipy.spatial import procrustes, distance_matrix
from reddwarf.utils.matrix import generate_raw_matrix
from reddwarf.utils.reducer.pca import run_pca
from reddwarf.utils.stats import priority_metric, calculate_extremity

# Persistent globals
benchmark_pca_model = None
benchmark_projections = None # New: Store this for alignment
d_12d = None
votes = []

def get_vote(strength,valence,stance):
    if strength == 0:
        return 0
    elif abs(stance - valence) <= 3 - strength:
        return 1
    else:
        return -1

def get_full_benchmark_analysis(raw_strength,raw_valence, p_ids, policy_ids, timestamp):
    global benchmark_pca_model, benchmark_projections, d_12d
    
    mat_strength = np.array(raw_strength)
    mat_valence = np.array(raw_valence)
    
    votes_list = []
    for i, p_id in enumerate(p_ids):
        for j, policy_id in enumerate(policy_ids):
            for k in range(-3,4):
                votes_list.append({
                    "participant_id": p_id,
                    "statement_id": f"{policy_id}, {k}",
                    "vote": get_vote(mat_strength[i,j],mat_valence[i,j],k),
                    "modified": timestamp
                })
            
    # Run PCA for Benchmark
    opinion_matrix = generate_raw_matrix(votes_list)
    projections, _, pca_model = run_pca(opinion_matrix, n_components=2)
    
    # Store for later use in Procrustes
    benchmark_pca_model = pca_model
    benchmark_projections = projections 
    d_12d = distance_matrix(opinion_matrix,opinion_matrix)
    
    stress_val = calculate_stress(d_12d, distance_matrix(projections, projections))
    coords_dict = {str(pid): xy.tolist() for pid, xy in zip(opinion_matrix.index, projections)}
    
    return {"stress": float(stress_val), "coords": coords_dict}

def update_map(new_votes, current_timestamp):
    global votes, d_12d, benchmark_projections
    
    for vote in new_votes:
        votes.append({
            "participant_id": vote[0],
            "statement_id": vote[1],
            "vote": int(vote[2]),
            "modified": int(current_timestamp)
        })
        
    vote_matrix = generate_raw_matrix(votes)
    projections, projections_statements, _ = run_pca(vote_matrix, n_components=2)

    # --- PROCRUSTES ALIGNMENT STEP ---
    # 1. Ensure we are comparing the same participants in both matrices
    # benchmark_projections was built using all p_ids from setup.
    # projections is built from whoever has voted so far.
    
    # Simple case: if participant counts match, align them.
    # In a real Polis, you'd align based on matching indices.
    reference, target, disparity = procrustes(benchmark_projections, projections)
    
    # 'target' now contains the projections transformed to match 'reference'
    # Note: Procrustes normalizes scale. We use 'target' for the new coords
    # ---------------------------------

    mag_scale = np.linalg.norm(benchmark_projections) 
    stable_projections = target * mag_scale

    d_2d = distance_matrix(stable_projections, stable_projections)
    stress_val = calculate_stress(d_12d, d_2d)

    extremities = calculate_extremity(projections_statements.T)

    # Use Pandas to get counts efficiently from the matrix
    n_agree = (vote_matrix == 1).sum(axis=0).values
    n_disagree = (vote_matrix == -1).sum(axis=0).values
    n_total = vote_matrix.notna().sum(axis=0).values

    # Calculate priorities 
    # Assuming no 'is_meta' statements for now
    priorities = priority_metric(
        is_meta=np.zeros(len(n_total), dtype=bool),
        n_agree=n_agree,
        n_disagree=n_disagree,
        n_total=n_total,
        extremity=extremities
    )
    
    coords_dict = {str(pid): xy.tolist() for pid, xy in zip(vote_matrix.index, stable_projections)}
    priority_dict = {str(sid): float(p) for sid, p in zip(vote_matrix.columns, priorities)}

    return {"stress": float(stress_val), "coords": coords_dict, "disparity": float(disparity), "priorities": priority_dict}

def calculate_stress(d_ideal, d_experimental):
    numerator = np.sum((d_ideal - d_experimental)**2)
    denominator = np.sum(d_ideal**2)
    return np.sqrt(numerator / denominator)




