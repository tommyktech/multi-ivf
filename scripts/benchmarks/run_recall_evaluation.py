import os, argparse, json, faiss
from pathlib import Path
from threadpoolctl import threadpool_limits

import numpy as np

##########################################
# Helper functions
##########################################
def resolve_file_path(path: str, should_exist: bool = None) -> str:
    p = Path(path).expanduser().resolve(strict=False)
    if should_exist is None:
        return str(p)
    
    exists = p.exists()
    if should_exist and not exists:
        raise FileNotFoundError(f"File does not exist: {p}")
    if not should_exist and exists:
        raise FileExistsError(f"File already exists: {p}")
    return str(p)

def str2bool(v):
    v = str(v).lower()
    if v in ("1", "true", "y", "yes"):
        return True
    if v in ("0", "false", "n", "no"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {v!r}")


print(f"""
####################################################################################
# Parse arguments
####################################################################################""")
ap = argparse.ArgumentParser()
# Dataset parameters
ap.add_argument("--input",      required=True,  metavar="INPUT_FILE_PATH", help="Path to the input .npy or .npz file.")
ap.add_argument("--train_size", required=True, type=int, default=None, metavar="TRAIN_SIZE", help="Number of records to use for training the ANN model.")
ap.add_argument("--query_size", required=False, type=int, default=1000, metavar="QUERY_SIZE", help="Number of records to use to evaluate/benchmark the ANN model.")

# Evaluation parameters
ap.add_argument("--n_ensembles", required=False, type=int, default=1, metavar="NUMBER_OF_ENSEMBLES", help="Number of ensembles.")
ap.add_argument("--n_clusters",  required=False, type=int, default=1, metavar="NUMBER_OF_CLUSTERS", help="Number of clusters (k) for ANN model (k-means centroid) computation.")
ap.add_argument("--assign_margin", required=False, type=float, default=0.1, metavar="ASSIGN_MARGIN", help="Float Value of margin used for assigning clusters when indexing a vector.")
ap.add_argument("--n_assignments", required=False, type=int, default=100, metavar="NUMBER_OF_ASSIGNMENTS", help="Number of assigning clusters when indexing a vector.")
ap.add_argument("--ensemble_selection_method", required=False, type=str, default=None, metavar="ENSEMBLE_SELECTION_METHOD", choices=["partition","global"], help="Selection method within the ensemble")
ap.add_argument("--measure_knn_time", required=False, metavar="MEASURE_KNN_TIME", type=str2bool, default=False, help="Whether to measure KNN search time.")

# Value for `recall_evaluator.evaluate`
ap.add_argument("--n_probe",         required=False, type=int, default=5, metavar="NUMBER_OF_PROBE", help="Number of clusters to probe during a search query.")

# Values for `recall_evaluator.find_optimal_n_probe`
ap.add_argument("--target_recall",   required=False, type=float, default=None, metavar="TARGET_RECALL", help="Target recall value to search for via optimal n_probe search. If set, min_probe and max_probe must also be set, and n_probe is ignored.")
ap.add_argument("--recall_ks",       required=False, type=int,   nargs="+",    default=[1, 10, 100], metavar="K", help="List of k values at which to compute recall (e.g. recall@1, recall@10, recall@100).")
ap.add_argument("--eval_recall_k", required=False, type=int,   default=10,   metavar="K", help="The k value (must be included in recall_ks) used to evaluate target_recall during optimal n_probe search.")
ap.add_argument("--min_probe",       required=False, type=int,   default=None, metavar="MIN_PROBE", help="Lower bound of n_probe value to search when finding the optimal n_probe for target_recall.")
ap.add_argument("--max_probe",       required=False, type=int,   default=None, metavar="MAX_PROBE", help="Upper bound of n_probe value to search when finding the optimal n_probe for target_recall.")
ap.add_argument("--init_probe",      required=False, type=int,   default=None, metavar="INIT_PROBE", help="Initial n_probe value to search when finding the optimal n_probe for target_recall.")

# Early stopping parameters
ap.add_argument("--use_early_stopping", required=False, metavar="USE_EARLY_STOPPING", type=str2bool, default=False, help="Whether to use early stopping.")
ap.add_argument("--early_stopping_warmup_iters", required=False, type=int, default=300, help="")
ap.add_argument("--early_stopping_rounds", required=False, type=int, default=50, help="")
ap.add_argument("--early_stopping_delta", required=False, type=float, default=0.01, help="")

# Environment parameters
ap.add_argument("--gpu_id",          required=False, type=int, default=None, metavar="GPU_ID", help="GPU parameter for faiss.")
ap.add_argument("--n_threads",       required=False, type=int, default=None, metavar="N_THREADS", help="Number of threads used for BLAS.")
ap.add_argument("--use_local_lib", required=False, metavar="USE_LOCAL_LIB", type=str2bool, default=False, help="Whether to import MultiIVF from the local src directory instead of the installed package.")


args = ap.parse_args()
# Common args
input_path = args.input
train_size, query_size = args.train_size, args.query_size
n_ensembles, n_clusters = args.n_ensembles, args.n_clusters
n_assignments, assign_margin = args.n_assignments, args.assign_margin
ensemble_selection_method = args.ensemble_selection_method
measure_knn_time = args.measure_knn_time
use_early_stopping = args.use_early_stopping
early_stopping_warmup_iters = args.early_stopping_warmup_iters
early_stopping_rounds = args.early_stopping_rounds
early_stopping_delta = args.early_stopping_delta

# Values for `recall_evaluator.find_optimal_n_probe`
n_probe = args.n_probe

# Values for `recall_evaluator.find_optimal_n_probe`
target_recall   = args.target_recall
recall_ks       = args.recall_ks
eval_recall_k = args.eval_recall_k
min_probe, max_probe, init_probe = args.min_probe, args.max_probe, args.init_probe

gpu_id = args.gpu_id
use_local_lib = args.use_local_lib
n_threads = args.n_threads
if n_threads is None:
    n_threads = os.cpu_count()
else:
    n_threads = min(n_threads, os.cpu_count())

# hardcoded, adjust if needed
test_size = 0
max_iter = 20
random_state = 112
flat_search_batch_size = 10000
max_points_per_centroid = 100
n_init = 2

# check args conditions
if query_size <= 0:
    raise Exception("query_size must be larger than 0. ")

if gpu_id is not None and faiss.get_num_gpus() == 0:
    raise ValueError("GPU is not available.")

if target_recall is not None:
    if eval_recall_k not in recall_ks:
        raise ValueError(f"`eval_recall_k` ({eval_recall_k}) should be in `recall_ks` ({recall_ks}).")
    if min_probe is None or max_probe is None:
        raise ValueError(f"`min_probe` and `max_probe` should be set if `target_recall` is set.")
    if min_probe >= max_probe:
        raise ValueError(f"`max_probe` should be larger than `min_probe`.")

print("Input Arguments:")
print(f"input={input_path}")
print(f"train_size={train_size}")
print(f"query_size={query_size}")
print(f"n_ensembles={n_ensembles}")
print(f"n_clusters={n_clusters}")
print(f"assign_margin={assign_margin}")
print(f"n_assignments={n_assignments}")
print(f"ensemble_selection_method={ensemble_selection_method}")
print(f"use_local_lib={use_local_lib}")
print(f"gpu_id={gpu_id}")
print(f"n_threads={n_threads}")

print(f"n_probe={n_probe}")
print(f"target_recall={target_recall}")
print(f"recall_ks={recall_ks}")
print(f"eval_recall_k={eval_recall_k}")
print(f"min_probe={min_probe}")
print(f"max_probe={max_probe}")
print(f"init_probe={init_probe}")

print("")


input_path = resolve_file_path(input_path, should_exist=True)
print("input_path:", input_path)

print(f"""
####################################################################################
# Prepare data
####################################################################################""")
from recall_evaluator import DatasetLoader
print("Loading dataset...")
dataLoader = DatasetLoader(train_size=train_size, test_size=test_size, query_size=query_size, use_memmap=True, chunk_size=100000, normalize_l2=True, random_state=random_state)
X_train, _, X_query = dataLoader.load(input_path)

print("X_train.shape:", X_train.shape)
print("X_query.shape:", X_query.shape)

print(f"""
####################################################################################
# Prepare Multi IVF instance
####################################################################################
""")
if use_local_lib:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent / "../../src"))
    from multi_ivf.multi_ivf import MultiIVF
else:
    from multi_ivf import MultiIVF

mivf_params = {
    "n_clusters": n_clusters,
    "n_ensembles": n_ensembles,
    "max_iter": max_iter,
    "max_points_per_centroid": max_points_per_centroid,
    "flat_search_batch_size": flat_search_batch_size,
    "n_init": n_init,
    "gpu_id": gpu_id,
    "random_state": random_state,
    "tqdm_disable": False,
}

# Build model
print(f"""Calculating ANN model. Training params:
- n_clusters={n_clusters}
- n_ensembles={n_ensembles}
- max_iter={max_iter}
- random_state={random_state}
- flat_search_batch_size={flat_search_batch_size}
""")
mivf = MultiIVF(**mivf_params)
mivf.train(X_train)
    
# Calculate recall values
from recall_evaluator import RecallEvaluator

recall_eval = RecallEvaluator(
    X_train, 
    X_query, 
    mivf, 
    assign_margin=assign_margin, 
    n_assignments=n_assignments, 
    eval_recall_k=eval_recall_k,
    recall_ks=recall_ks, 
    gpu_id=gpu_id)

if target_recall is not None:
    print(f"""
####################################################################################
# Finding optimal n_probe for targer_recall
# 
# Parameters: 
# - n_assignments:{n_assignments}
# - assign_margin={assign_margin}
# - target_recall={target_recall}
# - recall_ks={recall_ks}
# - min_probe={min_probe}
# - max_probe={max_probe}
# - init_probe={init_probe}
# - ensemble_selection_method={ensemble_selection_method}
# - measure_knn_time={measure_knn_time}
# - early_stopping_warmup_iters={early_stopping_warmup_iters}
# - early_stopping_rounds={early_stopping_rounds}
# - early_stopping_delta={early_stopping_delta}
####################################################################################""")
    with threadpool_limits(limits=n_threads, user_api="blas"):
        best_upper_result, best_lower_result, _ = recall_eval.find_optimal_n_probe(
                target_recall,
                min_probe,
                max_probe,
                init_probe,
                ensemble_selection_method,
                use_early_stopping = use_early_stopping,
                early_stopping_target = target_recall,
                early_stopping_warmup_iters = early_stopping_warmup_iters,
                early_stopping_rounds = early_stopping_rounds,
                early_stopping_delta = early_stopping_delta,
            )
        
        best_upper_n_probe = best_upper_result["n_probe"]
        best_lower_n_probe = best_lower_result["n_probe"]
        achieved_upper_recall = best_upper_result["recall_at_k_mean"]
        achieved_lower_recall = best_lower_result["recall_at_k_mean"]

        if achieved_upper_recall > target_recall + 0.02 or achieved_upper_recall < target_recall - 0.02:
            raise ValueError(f"achieved_recall is not near {target_recall}: {achieved_upper_recall}")
        if best_upper_n_probe in [min_probe, max_probe] or best_lower_n_probe in [min_probe, max_probe]:
            raise ValueError(f"Failed to find best n_probe: {best_upper_n_probe} {best_lower_n_probe}")

        if measure_knn_time:
            best_upper_result, best_lower_result, _ = recall_eval.find_optimal_n_probe(
                target_recall, 
                best_upper_n_probe-1, 
                best_upper_n_probe,
                best_upper_n_probe-1,
                ensemble_selection_method,
                measure_knn_time=measure_knn_time)
        
    final_result = dict(
        eval_recall_k = eval_recall_k,
        n_ensembles   = n_ensembles,
        n_clusters    = n_clusters,
        n_assignments = n_assignments,
        assign_margin = assign_margin,
        ensemble_selection_method = ensemble_selection_method,
        best_upper_n_probe        = best_upper_result["n_probe"], 
        best_lower_n_probe        = best_lower_result["n_probe"], 
        achieved_upper_recall     = best_upper_result["recall_at_k_mean"], 
        achieved_lower_recall     = best_lower_result["recall_at_k_mean"], 
        upper_candidate_size_mean = best_upper_result["candidate_size_mean"], 
        lower_candidate_size_mean = best_lower_result["candidate_size_mean"], 
        upper_candidate_size_p95  = best_upper_result["candidate_size_p95"],
        lower_candidate_size_p95  = best_lower_result["candidate_size_p95"],
        upper_ann_time_mean       = best_upper_result["ann_time_mean"], 
        lower_ann_time_mean       = best_lower_result["ann_time_mean"], 
        upper_gather_time_mean    = best_upper_result["gather_time_mean"], 
        lower_gather_time_mean    = best_lower_result["gather_time_mean"], 
        upper_knn_time_mean       = best_upper_result["knn_time_mean"],
        lower_knn_time_mean       = best_lower_result["knn_time_mean"],
    )
    print("Final evaluation results: ", {k: f"{v:.8f}" if isinstance(v, float) else v for k, v in final_result.items()})

else: 
    print(f"""
########################################################f############################
# Calculating recall
# 
# Parameters: 
# - n_assignments:{n_assignments}
# - assign_margin={assign_margin}
# - n_probe={n_probe}
# - measure_knn_time={measure_knn_time}
# - early_stopping_warmup_iters={early_stopping_warmup_iters}
# - early_stopping_rounds={early_stopping_rounds}
# - early_stopping_delta={early_stopping_delta}
####################################################################################""")
    with threadpool_limits(limits=n_threads, user_api="blas"):
        recalls, candidate_sizes, ann_times, gather_times, knn_times = recall_eval.evaluate(
            n_probe, 
            ensemble_selection_method=ensemble_selection_method, 
            measure_knn_time=measure_knn_time,
            use_early_stopping = use_early_stopping,
            early_stopping_target = target_recall,
            early_stopping_warmup_iters = early_stopping_warmup_iters,
            early_stopping_rounds = early_stopping_rounds,
            early_stopping_delta = early_stopping_delta,
        )
    
    eval_result = {
        "train_size": train_size,
        "query_size": query_size,
        "n_ensembles": n_ensembles,
        "n_clusters": n_clusters,
        "assign_margin": assign_margin,
        "n_assignments": n_assignments,
        "n_probe": n_probe
    }

    mean_recall = np.mean(recalls, axis=0)
    eval_recall_index = recall_ks.index(eval_recall_k)
    eval_recall_at_k = mean_recall[eval_recall_index]

    knn_time_mean, knn_time_std = 0, 0
    if len(knn_times) > 0:
        knn_time_mean = np.mean(knn_times)
        knn_time_std = np.std(knn_times)

    eval_result = dict(
        n_ensembles   = n_ensembles,
        n_clusters    = n_clusters,
        ensemble_selection_method = ensemble_selection_method,
        n_probe             = n_probe, 
        recall_at_k_mean    = eval_recall_at_k, 
        candidate_size_mean = np.mean(candidate_sizes), 
        candidate_size_std  = np.std(candidate_sizes), 
        candidate_size_p95  = np.percentile(candidate_sizes, 95), 
        ann_time_mean       = np.mean(ann_times), 
        ann_time_std        = np.std(ann_times), 
        gather_time_mean    = np.mean(gather_times),
        gather_time_std     = np.std(gather_times),
        knn_time_mean       = knn_time_mean,
        knn_time_std        = knn_time_std)

    print("="*100)
    for k, v in eval_result.items():
        print(f"{k:<22}: {v}")

    print(json.dumps(eval_result, ensure_ascii=False))