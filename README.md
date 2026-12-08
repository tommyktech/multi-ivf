![multi-ivf](assets/header.png)

# `multi-ivf`: Efficient IVF with Multi-Assignment, Multi-Probe, and Multi-Index Ensemble


<a name="toc-overview"></a>

`multi-ivf` is an efficient IVF library for approximate nearest neighbor (ANN) search. It combines **Multi-Assignment**, **Multi-Probe**, and **Multi-Index Ensemble** to improve search efficiency while maintaining high recall.

- **Multi-Assignment:** Assigns each vector to multiple nearby centroids during indexing to reduce missed results near cluster boundaries.
- **Multi-Probe:** Searches multiple nearby clusters at query time to improve recall.
- **Multi-Index Ensemble:** Combines multiple independent IVF indexes to identify promising clusters more efficiently.

In benchmarks using 1 million Wiki40B embeddings, `multi-ivf` achieved the target Recall@10 and Recall@100 of 0.95 with **up to 54.6% lower search latency and 49.7% fewer candidate vectors** compared with conventional IVF using Multi-Probe.

## Contents
- [Overview](#toc-overview)
- [Algorithm](#toc-algorithm)
- [Benchmarks](#toc-benchmarks)
- [Installation](#toc-installation)
- [Basic Usage](#toc-basicusage)
- [Example Application](#toc-exampleapplication)
- [Planned Features](#toc-plannedfeatures)
- [References](#toc-references)


<a name="toc-algorithm"></a>
## Algorithm

### Multi-Assignment

Multi-Assignment is a method that assigns multiple nearby centroids to each vector during indexing.  
It is used to reduce missed results for vectors located near cluster boundaries.  
This library supports two methods for determining neighboring clusters:  

#### `n_assignments`: Top-N assignment

Assigns each vector to the `n_assignments` centroids with the highest similarity scores.

  <img src="assets/Pasted_image_2026-11-16_013734.png" width="500">

#### `assign_margin`: Margin-based assignment

Assigns each vector to all centroids whose similarity scores are within a specified margin of the highest similarity score.

  <img src="assets/Pasted_image_2026-11-16_014740.png" width="500">
  

### Multi-Index Ensemble

![](assets/Multi_IVF_ensemble_Global.png)

Multi-Index Ensemble builds multiple independent IVF and selects the best centroids for each query.
The ensemble selection process is as follows:

1. Compute the distances from the query to all centroids across all IVF.    
2. Select the `n_probe` centroids with the largest similarity globally.    
3. Return the IVF and centroid labels of the selected centroids.

This approach achieves the same recall with a lower latency and smaller candidate count than conventional IVF.
To disable Multi-Index Ensemble, set `n_ensembles=1`.

The above describes the ensemble in the `global` approach, but Multi-IVF also supports another approach called `partition` approach.
`Partition` ensemble selection process is as follows:

1. For each ensemble, find the `n_probe` centroids closest to the query.
2. Compute the average distance to those centroids.
3. Select the ensemble with the smallest average distance.
4. Return the labels of the selected centroids from the chosen ensemble.

![](assets/Multi_IVF_ensemble_Partition.png)

All of the above benchmarks were conducted using the `global` approach.

### Multi-Probe
  <img src="assets/Pasted_image_2026-11-16_023913.png" width="400">

Multi-Probe is a method that improves recall by searching multiple nearby clusters during query time.
While Multi-Assignment is applied during indexing, Multi-Probe is applied during search.
The `n_probe` nearest centroids are selected in order of distance, and their corresponding cluster labels are searched.


<a name="toc-benchmarks"></a>
## <u>Benchmarks</u>

See [Multi-IVF_Benchmark.md](https://multi-ivf-docs.pages.dev/Multi-IVF-Benchmark) ([日本語](https://multi-ivf-docs.pages.dev/Multi-IVF-Benchmark-ja))for the detailed benchmark setup and results.


### Benchmark Setup
- **Target recall:** Recall@10 = 0.95, Recall@100 = 0.95
- **Source Dataset:** [wiki40b (English)](https://huggingface.co/datasets/google/wiki40b)
	- **Dataset size:** 1,000,000+ vectors (Train vectors: 999,000, Query vectors: 1,000) extracted from wiki40b
	- **Dataset Download:** Available from [GitHub Releases](https://github.com/tommyktech/multi-ivf/releases/download/0.1.3/multi_ivf-0.1.3-py3-none-any.whl)
- **Embedding model:** [granite-embedding-97m-multilingual-r2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2)

### Reproducing the Results
Benchmarks were run using [`run_recall_evaluation.py`](scripts/benchmarks/run_recall_evaluation.py). 
Below is an example of the command used for the benchmark measurements:
> Before running, download the dataset from the [GitHub Releases](https://github.com/tommyktech/multi-ivf/releases/download/benchmark-0.1.0/wiki40b_en_embeddings_1000000.npy) link above and place it at `scripts/data/wiki40b_en_embeddings_1000000.npy`.


```bash
# Remove --gpu_id if you don't have a GPU.
# n_threads: Number of threads used by numerical computing libraries.
# n_eval_workers: Maximum number of worker threads for parallel query evaluation.
python scripts/benchmarks/run_recall_evaluation.py \
  --input scripts/data/wiki40b_en_embeddings_1000000.npy \
  --train_size 999000 \
  --query_size 1000 \
  --measure_knn_time true \
  --warmup_iterations 500 \
  --n_ensembles 1 \
  --n_clusters 999 \
  --n_assignments 1 \
  --assign_margin 1.0 \
  --ensemble_selection_method partition \
  --target_recall 0.95 \
  --recall_ks 1 10 100 \
  --eval_recall_ks 10 100 \
  --min_probe 1 \
  --max_probe 40 \
  --gpu_id 0 \
  --init_probe 35 \
  --n_threads 1
```

### Evaluation
We compare **Conventional IVF** (with Multi-Probe) and **Multi IVF** by measuring the search latency and the number of candidate vectors required to achieve approximately the same recall.
### Results

#### Recall@10 = 0.95

|                                   | Latency(s) |           |          | Candidate Count |           |          |
| --------------------------------- | ---------: | --------: | -------: | --------------: | --------: | -------: |
|                                   |   Baseline | Optimized | Red. (%) |        Baseline | Optimized | Red. (%) |
| n_clusters=999                    |     0.0391 |    0.0194 |     50.4 |           33732 |     18918 |     43.9 |
| n_clusters=1998                   |     0.0281 |    0.0158 |     43.9 |           25053 |     14151 |     43.5 |
| n_clusters=3996                   |     0.0185 |    0.0138 |     25.5 |           18267 |     11920 |     34.7 |

#### Recall@100 = 0.95

|                 | Latency(s) |           |          | Candidate Count |           |          |
| --------------- | ---------: | --------: | -------: | --------------: | --------: | -------: |
|                 |   Baseline | Optimized | Red. (%) |        Baseline | Optimized | Red. (%) |
| n_clusters=999  |     0.0421 |    0.0191 |     54.6 |           37691 |     18941 |     49.7 |
| n_clusters=1998 |     0.0337 |    0.0159 |     52.9 |           29617 |     15337 |     48.2 |
| n_clusters=3996 |     0.0263 |    0.0138 |     47.5 |           23447 |     12392 |     47.1 |


<a name="toc-installation"></a>
## Installation

```bash
pip install https://github.com/tommyktech/multi-ivf/releases/download/0.1.3/multi_ivf-0.1.3-py3-none-any.whl
```

> **Note:** PyPI support is coming soon. Please use the GitHub Release package for now.

<a name="toc-basicusage"></a>
## Basic Usage

See `examples/basic_usage.py` for a complete working example. 

```python
import numpy as np
import pandas as pd
from multi_ivf import MultiIVF
from sklearn.model_selection import train_test_split

# Load sample dataset
df = pd.read_...  # Your dataset
df_train, df_query = train_test_split(df, test_size=100, random_state=42)

# Extract embedding vectors as 2D numpy arrays
X_train = np.vstack(df_train["embedding"].values).astype('float32')
X_query = np.vstack(df_query["embedding"].values).astype('float32')

# Determine n_clusters.
N = X_train.shape[0]
n_clusters = int(N**0.5)
n_ensembles = 5
gpu_id = 0 # Set to None or omit this argument to use CPU only.

# Initialize
mivf = MultiIVF(n_clusters=n_clusters, n_ensembles=n_ensembles, gpu_id=gpu_id)

# Train
mivf.train(X_train)

# Save the model as a joblib file
model_path = "multi_ivf.joblib"
mivf.save(model_path)

# Load model from file
mivf = MultiIVF.load(model_path)

# Assign labels to each row
n_assignments = 5
assignments = mivf.assign(X_train, n_assignments=n_assignments)

# Convert assignments to separate label lists per row
ensemble_labels_per_row = []
cluster_labels_per_row = []

for assign in assignments:
    row_ensemble_labels = []
    row_cluster_labels = []
    for ensemble_label, cluster_labels in assign.items():
        row_ensemble_labels.extend([ensemble_label] * len(cluster_labels))
        row_cluster_labels.extend(cluster_labels)
    ensemble_labels_per_row.append(row_ensemble_labels)
    cluster_labels_per_row.append(row_cluster_labels)

df_train["ensemble_label"] = ensemble_labels_per_row
df_train["cluster_label"] = cluster_labels_per_row

# Search for candidate data
n_probe = 10
top_k = 5
for query in X_query:
    q_ensemble_label, q_cluster_labels = mivf.search(query, n_probe=n_probe)
    q_labels_set = {(q_ensemble_label, q_cluster_label) for q_cluster_label in q_cluster_labels}
    df_candidate = df_train.loc[
        df_train.apply(
            lambda row: not q_labels_set.isdisjoint(zip(row["ensemble_label"], row["cluster_label"])),
            axis=1
        )
    ]

    X_candidate = np.vstack(df_candidate["embedding"].values).astype("float32")
    query_2d = query.reshape(1, -1).astype("float32")

    # Calculate inner products
    scores = (X_candidate @ query_2d.T).ravel()

    # Search Top-K
    indices = np.argsort(scores)[::-1][:top_k]
    similarities = scores[indices]

    # Retrieve target rows
    df_topk = df_candidate.iloc[indices]
```

<a name="toc-exampleapplication"></a>
## Example Application

- Real-time news aggregation that identifies major stories across multiple sources
  https://bsky.app/profile/news-jp.bsky.social

<a name="toc-plannedfeatures"></a>
## Planned Features

* Learning-to-Rank–based routing approach (inspired by https://arxiv.org/pdf/2404.11731)
	* [`Experiment Report`](https://multi-ivf-docs.pages.dev/LTR-experiment.html) ([日本語](https://multi-ivf-docs.pages.dev/LTR-experiment-ja.html))
 	* [`Experiment Code`](https://github.com/tommyktech/multi-ivf/blob/main/scripts/benchmarks/LTR/linear.ipynb)
* ANN index search acceleration

<a name="toc-references"></a>
## References
- https://github.com/facebookresearch/faiss

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
See the LICENSE file for details.
