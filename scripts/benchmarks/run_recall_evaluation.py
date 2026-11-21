import os, argparse, json
from pathlib import Path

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
ap.add_argument("--warmup_iterations", required=False, type=int, default=50, metavar="WARMUP_ITERATIONS", help="Number of initial queries excluded from latency measurement.")



# Value for `recall_evaluator.evaluate`
ap.add_argument("--n_probe",         required=False, type=int, default=5, metavar="NUMBER_OF_PROBE", help="Number of clusters to probe during a search query.")

# Values for `recall_evaluator.find_optimal_n_probe`
ap.add_argument("--target_recall",   required=False, type=float, default=None, metavar="TARGET_RECALL", help="Target recall value to search for via optimal n_probe search. If set, min_probe and max_probe must also be set, and n_probe is ignored.")
ap.add_argument("--target_recall_margin",   required=False, type=float, default=0.02, metavar="TARGET_RECALL_MARGIN", help="Maximum allowed difference between achieved recall and target recall.")
ap.add_argument("--recall_ks",       required=False, type=int,   nargs="+",    default=[1, 10, 100], metavar="K", help="List of k values at which to compute recall (e.g. recall@1, recall@10, recall@100).")
ap.add_argument("--eval_recall_ks",  required=False, type=int,   nargs="+",    default=[10, 100],    metavar="eval_K", help="List of k values used to evaluate target recall during optimal n_probe search.")
ap.add_argument("--min_probe",       required=False, type=int,   default=None, metavar="MIN_PROBE", help="Lower bound of n_probe value to search when finding the optimal n_probe for target_recall.")
ap.add_argument("--max_probe",       required=False, type=int,   default=None, metavar="MAX_PROBE", help="Upper bound of n_probe value to search when finding the optimal n_probe for target_recall.")
ap.add_argument("--init_probe",      required=False, type=int,   default=None, metavar="INIT_PROBE", help="Initial n_probe value to search when finding the optimal n_probe for target_recall.")

# Early stopping parameters
ap.add_argument("--use_early_stopping", required=False, metavar="USE_EARLY_STOPPING", type=str2bool, default=False, help="Whether to use early stopping.")
ap.add_argument("--early_stopping_warmup_iters", required=False, type=int, default=300, help="Number of queries evaluated before starting early stopping.")
ap.add_argument("--early_stopping_rounds", required=False, type=int, default=50, help="Number of consecutive queries outside the target recall range tolerated before stopping.")
ap.add_argument("--early_stopping_delta", required=False, type=float, default=0.01, help="Allowed deviation from the early stopping target recall.")

# Environment parameters
ap.add_argument("--gpu_id",          required=False, type=int, default=None, metavar="GPU_ID", help="GPU parameter for faiss.")
ap.add_argument("--n_threads",       required=False, type=int, default=None, metavar="N_THREADS", help="Number of threads used by numerical computing libraries (BLAS, OpenMP, Numba).")
ap.add_argument("--n_eval_workers", required=False, type=int, default=1, metavar="N_EVAL_WORKERS", help="Maximum number of worker threads used for parallel query evaluation.")
ap.add_argument("--use_local_lib", required=False, metavar="USE_LOCAL_LIB", type=str2bool, default=False, help="Whether to import MultiIVF from the local src directory instead of the installed package.")


args = ap.parse_args()
# Common args
input_path = args.input
train_size, query_size = args.train_size, args.query_size
n_ensembles, n_clusters = args.n_ensembles, args.n_clusters
n_assignments, assign_margin = args.n_assignments, args.assign_margin
ensemble_selection_method = args.ensemble_selection_method
measure_knn_time = args.measure_knn_time
warmup_iterations = args.warmup_iterations
use_early_stopping = args.use_early_stopping
early_stopping_warmup_iters = args.early_stopping_warmup_iters
early_stopping_rounds = args.early_stopping_rounds
early_stopping_delta = args.early_stopping_delta

# Values for `recall_evaluator.find_optimal_n_probe`
n_probe = args.n_probe

# Values for `recall_evaluator.find_optimal_n_probe`
target_recall   = args.target_recall
target_recall_margin = args.target_recall_margin
recall_ks       = args.recall_ks
eval_recall_ks = args.eval_recall_ks
min_probe, max_probe, init_probe = args.min_probe, args.max_probe, args.init_probe

# Values for Environment parameters
gpu_id = args.gpu_id
use_local_lib = args.use_local_lib
n_threads = args.n_threads
n_eval_workers = min(args.n_eval_workers, os.cpu_count() or 1)

if n_threads is not None and n_threads >= 1:
    cpu_count = os.cpu_count() or 1
    n_threads = min(n_threads, cpu_count)

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = str(n_threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

# hardcoded, adjust if needed
test_size = 0
max_iter = 20
random_state = 112
flat_search_batch_size = 10000
max_points_per_centroid = 100
n_init = 2

import numpy as np
import faiss

# check args conditions
if query_size <= 0:
    raise Exception("query_size must be larger than 0. ")

if gpu_id is not None and faiss.get_num_gpus() == 0:
    raise ValueError("GPU is not available.")

if target_recall is not None:
    # if eval_recall_ks not in recall_ks:
    if not set(eval_recall_ks).issubset(set(recall_ks)):
        raise ValueError(f"`eval_recall_ks` ({eval_recall_ks}) should be in `recall_ks` ({recall_ks}).")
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
print(f"n_eval_workers={n_eval_workers}")

print(f"n_probe={n_probe}")
print(f"target_recall={target_recall}")
print(f"target_recall_margin={target_recall_margin}")
print(f"recall_ks={recall_ks}")
print(f"eval_recall_ks={eval_recall_ks}")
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
dataLoader = DatasetLoader(train_size=train_size, test_size=test_size, query_size=query_size, use_memmap=False, chunk_size=100000, normalize_l2=True, random_state=random_state)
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

# assign data
print("Assign data to clusters...")
from collections import defaultdict
assignments = mivf.assign(X_train, n_assignments=n_assignments, assign_margin=assign_margin)

print("Restructuring cluster_assignments data...")
labels_to_idxs_dict_ = defaultdict(lambda: defaultdict(list))
assignment_counts = [] # List of cluster label count per data
for i, assignment in enumerate(assignments):
    for ensemble_label, cluster_labels in assignment.items():
        sub_dict = labels_to_idxs_dict_[ensemble_label]
        for label in cluster_labels:
            sub_dict[label].append(i)
        assignment_counts.append(len(cluster_labels))

# convert to numpy array
assigned_data_counts = [] # List of data count per cluster label
for ensemble_label, cluster_labels in labels_to_idxs_dict_.items():
    for c in cluster_labels:
        cluster_labels[c] = np.asarray(cluster_labels[c], dtype=np.int64)
        assigned_data_counts.append(len(cluster_labels[c]))

# Calculate recall values
from recall_evaluator import RecallEvaluator

for eval_recall_k in eval_recall_ks:
    recall_eval = RecallEvaluator(
        X_train, 
        X_query, 
        mivf, 
        labels_to_idxs_dict=labels_to_idxs_dict_,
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
    # - warmup_iterations={warmup_iterations}
    # - early_stopping_warmup_iters={early_stopping_warmup_iters}
    # - early_stopping_rounds={early_stopping_rounds}
    # - early_stopping_delta={early_stopping_delta}
    ####################################################################################""")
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
                warmup_iterations = warmup_iterations,
                n_eval_workers = n_eval_workers,
            )
        if best_upper_result is None or best_lower_result is None:
            raise ValueError(f"Failed to find n_probe values above and below target_recall={target_recall}.")

        best_upper_n_probe, best_lower_n_probe = best_upper_result["n_probe"], best_lower_result["n_probe"]
        achieved_upper_recall, achieved_lower_recall = best_upper_result["recall_at_k_mean"], best_lower_result["recall_at_k_mean"]

        if abs(achieved_upper_recall - target_recall) > target_recall_margin:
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
                measure_knn_time=measure_knn_time,
                warmup_iterations = warmup_iterations,
                n_eval_workers = n_eval_workers,
                )

        final_result = dict(
            eval_recall_k = eval_recall_k,
            n_ensembles   = n_ensembles,
            n_clusters    = n_clusters,
            n_assignments = n_assignments,
            assign_margin = assign_margin,
            ensemble_selection_method = ensemble_selection_method,
        )

        for field, upper_key, lower_key in (
            ("n_probe", "best_upper_n_probe", "best_lower_n_probe"),
            ("recall_at_k_mean", "achieved_upper_recall", "achieved_lower_recall"),
        ):
            final_result[upper_key] = best_upper_result[field]
            final_result[lower_key] = best_lower_result[field]

        for metric in ("candidate_size", "ann_time", "gather_time", "knn_time", "total_time"):
            for stat in ("mean", "p50", "p95"):
                key = f"{metric}_{stat}"
                final_result[f"upper_{key}"] = best_upper_result[key]
                final_result[f"lower_{key}"] = best_lower_result[key]

        if len(assignment_counts) > 0:
            final_result["assignment_count_mean"] = np.mean(assignment_counts)
            final_result["assignment_count_std"]  = np.std(assignment_counts)
            final_result["assignment_count_p50"]  = np.percentile(assignment_counts, 50)
            final_result["assignment_count_p95"]  = np.percentile(assignment_counts, 95)

        if len(assigned_data_counts) > 0:
            final_result["assigned_data_count_mean"] = np.mean(assigned_data_counts)
            final_result["assigned_data_count_std"]  = np.std(assigned_data_counts)
            final_result["assigned_data_count_p50"]  = np.percentile(assigned_data_counts, 50)
            final_result["assigned_data_count_p95"]  = np.percentile(assigned_data_counts, 95)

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

        mean_recall = np.mean(recalls, axis=0)
        eval_recall_index = recall_ks.index(eval_recall_k)
        eval_recall_at_k = mean_recall[eval_recall_index]

        knn_time_mean, knn_time_std = 0, 0
        if len(knn_times) > 0:
            knn_time_mean = np.mean(knn_times)
            knn_time_std = np.std(knn_times)

        eval_result = dict(
            train_size = train_size,
            query_size = query_size,
            assign_margin = assign_margin,
            n_assignments = n_assignments,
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