import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "../src"))
from multi_ivf.multi_ivf import MultiIVF
# from multi_ivf import MultiIVF
import faiss
from tqdm import tqdm

#############################
# Load sample dataset
#############################
import pandas as pd
import numpy as np
df = pd.read_parquet("./examples/data/wiki40b_en_embeddings_30000.parquet")
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

#############################
# Split dataset
#############################
train_end = len(df) - 100

df_train  = df.iloc[:train_end]
df_query  = df.iloc[train_end:]

X_train  = np.stack(df_train.embedding.values)
X_query  = np.stack(df_query.embedding.values)
faiss.normalize_L2(X_train)
faiss.normalize_L2(X_query)

#############################
# Build ground truth
#############################

# Prepare index for ground truth
def build_ground_truth(X_train, X_query, top_k):
    dim = X_train.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(X_train)

    all_gt_idxs = []
    for query in X_query:
        _, gt_idxs = index.search(query.reshape(1, -1), k=top_k)
        all_gt_idxs.append(gt_idxs)

    return all_gt_idxs

top_k = 10
all_gt_idxs = build_ground_truth(X_train, X_query, top_k=top_k)

#############################
# Train multi ivf model
#############################
# train mIVF
def build_mivf(X_train, n_ensembles, n_clusters, init_centroids_list:list=None, gpu_id=None):
    mivf = MultiIVF(
        n_clusters=n_clusters, 
        n_ensembles=n_ensembles, 
        tqdm_disable=True,
        gpu_id=gpu_id,
    )

    mivf.train(X_train, init_centroids_list=init_centroids_list)
    return mivf


def search(mivf, assignments, n_probe, all_gt_idxs, ensemble_selection_method):
    D = X_query.shape[1]
    recalls = []
    candidate_sizes = []

    pbar = tqdm(X_query, total=len(X_query), bar_format="{n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}")
    for i, query in enumerate(pbar):
        pbar.set_description(f"n_probe={n_probe}")

        gt_idxs = all_gt_idxs[i]

        # ANN search
        candidate_ids = set()
        results = mivf.search(query, n_probe=n_probe, ensemble_selection_method=ensemble_selection_method)
        if ensemble_selection_method != "global":
            results = [results]

        for q_seed, q_labels in results:
            for j, assignment in enumerate(assignments):
                c_labels = assignment.get(q_seed)
                if len(set(q_labels) & set(c_labels)) > 0:
                    candidate_ids.add(j)

        # Evaluate recall
        recall = len(candidate_ids & set(gt_idxs[0])) / top_k
        recalls.append(recall)
        candidate_sizes.append(len(candidate_ids))

        # update progress
        pbar.set_postfix(Recall=np.mean(recalls))

    return np.mean(recalls), np.std(recalls), np.mean(candidate_sizes), np.std(candidate_sizes)


N = X_train.shape[0]
n_clusters = int(N**0.5)
centroids = np.load("./scripts/data/sample_cluster_centers_for_verification.npy")

test_conditions = [
    # GPU / CPU test
    {   
        "params": {
            "gpu_id": [0, None],
        },
        "n_ensembles": 1,
        "n_assignments": 1,
        "assign_margin": 1.0,
        "ensemble_selection_method": "partition",
        "n_probe": 10,
        "expects": [(0.936, 1840),(0.936, 1840)],
    },
    # Tests for n_ensembles, n_assignments, assign_margin, ensemble_selection_methods
    {
        "params": {
            "n_ensembles": [1, 2],
            "n_assignments": [1, 2],
            "ensemble_selection_method": ["partition", "global"],
        },
        "gpu_id": 0,
        "assign_margin": 1.0,
        "n_probe": 10,
        "expects": [
            (0.936, 1840),(0.936, 1840),(0.978, 3106),(0.978, 3106),
            (0.944, 1762),(0.919, 1287),(0.983, 2983),(0.972, 2207),
        ],
    },
    # assign margin test
    {
        "params": {
            "n_ensembles": [1, 2],
            "ensemble_selection_method": ["partition", "global"],
        },
        "gpu_id": 0,
        "n_assignments": 100,
        "assign_margin": .01,
        "n_probe": 10,
        "expects": [(0.968, 2522),(0.968, 2522),(0.968, 2417),(0.956, 1802)],
    },
    # init centroid test
    {   
        "params": {
            "n_ensembles": [1, 2],
        },
        "gpu_id": 0,
        "n_assignments": 1,
        "assign_margin": 1.0,
        "ensemble_selection_method": "partition",
        "init_centroids_list": centroids,
        "n_probe": 10,
        "expects": [(0.944, 1762)],
    },
]

from itertools import product
for test_condition in test_conditions:
    expects = test_condition["expects"]
    params = test_condition["params"]
    tests = [
        {**dict(zip(params, values)), **{
            k: v for k, v in test_condition.items() if k not in ["params", "expects"]
        }}
        for values in product(*params.values())
    ]
    for test, (exp_recall, exp_cand_size) in zip(tests, expects):
        gpu_id = test["gpu_id"]
        n_ensembles = test["n_ensembles"]
        n_assignments = test["n_assignments"]
        assign_margin = test["assign_margin"]
        ensemble_selection_method = test["ensemble_selection_method"]
        init_centroids_list = test.get("init_centroids_list", None)
        n_probe = test["n_probe"]

        print(f"""
######################################################################################
# gpu_id={gpu_id}
# n_ensembles={n_ensembles}
# n_assignments={n_assignments}
# assign_margin={assign_margin}
# ensemble_selection_method={ensemble_selection_method}
# n_probe={n_probe}
# init_centroids_list={init_centroids_list}
######################################################################################""")
        results = []

        error = None
        try:
            mivf = build_mivf(
                X_train, 
                n_ensembles,
                n_clusters, 
                gpu_id=gpu_id, 
                init_centroids_list=init_centroids_list,
            )
        except ValueError as ve:
            error = ve

        assignments = mivf.assign(X_train, n_assignments=n_assignments, assign_margin=assign_margin)
        (   recall_mean, 
            recall_std, 
            candidate_size_mean, 
            candidate_size_std
        ) = search(
            mivf, 
            assignments,
            n_probe, 
            all_gt_idxs=all_gt_idxs, 
            ensemble_selection_method=ensemble_selection_method)

        print(f"=> recall_mean={recall_mean:.03f}, recall_std={recall_std:.03f}, candidate_size_mean={candidate_size_mean:.0f}, candidate_size_std={candidate_size_std:.0f}\n")
        assert np.isclose(recall_mean, exp_recall, atol=1e-2)
        assert np.isclose(candidate_size_mean, exp_cand_size, atol=1e+2)
        results.append((ensemble_selection_method, n_probe, recall_mean, recall_std, candidate_size_mean, candidate_size_std))

    print()

    for method, n_probe, recall, recall_std, candidate, candidate_std in results:
        print(
            f"{method:<20} "
            f"n_probe={n_probe:<2} "
            f"Recall={recall:.3f} "
            f"Candidate={candidate:.0f}"
        )