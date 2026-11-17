# Multi-IVF Benchmark Results

Multi-IVF implements three features: **multi-probe**, **multi-assignment**, and **multi-index ensemble**. To evaluate their effectiveness, I measured **search latency** and **candidate count** (the number of unique vectors retained by the ANN index) under various configurations.

The **Baseline** configuration disables multi-assignment and multi-index ensemble, making it equivalent to a conventional IVF index with multi-probe search enabled. The configuration that achieved the greatest improvement over the Baseline was selected as the **Optimized** configuration.

## Experimental Setup

- I varied `n_probe` and measured query latency and candidate count, targeting `Recall@10` and `Recall@100` values of 0.95.
- Since the measured recall rarely reached exactly 0.95, I used the two measurements bracketing 0.95 and linearly interpolated `n_probe`, latency, and candidate count.
- For latency measurements, the first 500 queries were used for warm-up, and latency was calculated as the average over the remaining 500 queries.
- I randomly sampled 1 million records from `google/wiki40b`, using 999,000 for training and 1,000 for testing.
- The 1,000 test embeddings were used as queries. Ground-truth nearest neighbors for each query were obtained by running exact KNN search against the entire training set.
- Cosine similarity was used as the similarity metric.
- Embeddings were generated using `ibm-granite/granite-embedding-97m-multilingual-r2`.
	- Embedding dimensionality: 384
- The machine specifications were as follows:
	- CPU: Ryzen 7 5800H
	- Memory: 32 GB
	- GPU: NVIDIA GeForce GTX 1650 (not used during latency measurements)
	- OS: Ubuntu 24.04
- Multithreading was disabled. All measurements of latency and candidate count were performed using a single thread.

### Measurements

- Search latency and candidate count were measured using the 1,000 test queries.
- We measured the following four latency components:
	- **Total Latency:** The average total time, calculated as the sum of the following three components.
	- **ANN Latency:** The average time required to search the ANN index.
	- **Gather Latency:** The average time required to retrieve the embeddings corresponding to the results returned by the ANN index.
	- **KNN Latency:** The average time required to run exact KNN search on the retrieved embeddings and obtain the top-K results.
- **Candidate Count:**
	- The average number of vectors retained by the ANN index, after duplicate vectors have been removed.


## Summary of Results

- Latency was reduced by up to **54.6%** compared with the Baseline.
- At the parameter settings that achieved the lowest latency, candidate count was reduced by **34.7–49.7%** compared with the Baseline.
- For multi-assignment, the **Top-N** method was more effective than the **Margin** method.
- For multi-index ensemble, **Global** mode was more effective than **Partition** mode.

The following sections describe the experiments and results leading to these findings.


## Multi-assignment Parameters and Their Effects

The multi-assignment feature in this library has two parameters: `n_assignments` and `assign_margin`. Both determine how far from the nearest centroid a vector may be assigned, but they control this in different ways:

### `n_assignments`: Specifies the number of centroids to which each vector is assigned, in descending order of similarity

![[imgs/Pasted_image_2026-11-16_013734.png|600]]

<div align="center"><em>Fig. 1. Top-N assignment using n_assignments</em></div>

### `assign_margin`: Specifies the maximum allowed similarity difference from the most similar centroid for including additional centroids as assignment targets

![[imgs/Pasted_image_2026-11-16_014740.png|600]]

<div align="center"><em>Fig. 2. Margin-based assignment using assign_margin</em></div>

For example, setting `n_assignments` to 3 assigns each vector to the three most similar centroids. Setting `assign_margin` to 0.1 assigns a vector to every centroid whose similarity is at least the highest similarity minus 0.1.

The two parameters can be used together. However, combining them would make the experiments and parameter tuning more complicated, so we evaluated each method separately.

Throughout this report, the method controlled by `n_assignments` is referred to as **Top-N**, and the method controlled by `assign_margin` is referred to as **Margin**.

## Benchmark Results: Top-N Method

### Parameters

- `n_clusters = 999, 1998, 3996`
- `top_k = 10, 100`
- **`n_assignments = 1–12`**
- `assign_margin = 1.0` (disables the margin condition, allowing all centroids up to the `n_assignments` limit to be added)
- `n_ensembles = 1`
- `ensemble_selection_method = partition`

### Results

![[imgs/Pasted_image_20261108055415.png]]

<div align="center"><em>Fig. 3. n_assignments versus search latency components</em></div>

- **Total Latency (upper left in Fig. 3):**
	- Increasing `n_assignments` generally improves latency, but the trend reverses when `n_assignments` becomes too large.
	- The best results are obtained at around `n_assignments = 5–7`.
	- A larger `n_clusters` generally results in lower Total Latency.
	- Gather Latency accounts for the largest proportion of Total Latency.
- **ANN Latency (upper right in Fig. 3):**
	- No clear change is observed as `n_assignments` increases.
	- A larger `n_clusters` results in higher latency.
- **Gather Latency (lower left in Fig. 3):**
	- The trend is similar to Total Latency, with the best results at around `n_assignments = 5–7`.
- **KNN Latency (lower right in Fig. 3):**
	- The trend is similar to that of Total Latency.


### Discussion

#### Changes in ANN Latency

- The increase in latency with larger `n_clusters` is consistent with the algorithm: more centroids must be evaluated when computing exact similarities between the query and the centroids.

#### Why Does Gather Latency Follow a U-shaped Curve?

- In principle, Gather Latency is affected by candidate count and `n_probe`; latency increases as either of these values increases.
- In the measurements, candidate count also follows a U-shaped trend as `n_assignments` increases, similar to Gather Latency. Meanwhile, `n_probe` generally decreases (see Fig. 4).
- These two effects appear to interact, limiting further improvements in Gather Latency.


![[imgs/Pasted_image_20261108064836.png]]

<div align="center"><em>Fig. 4. n_assignments versus candidate count and n_probe</em></div>

#### Why Does KNN Latency Increase at Large `n_assignments` Values?

- In principle, KNN Latency is strongly affected by candidate count.
- Candidate count tends to increase at larger `n_assignments` values (see Fig. 4), which is likely the reason for the increase in KNN Latency.

#### Why Does Candidate Count Increase When `n_assignments` Becomes Too Large?

- As `n_assignments` increases, vectors are assigned to increasingly distant centroids. Consequently, more irrelevant vectors are likely to be included among the candidates.
- This indicates that there is an appropriate range for `n_assignments`, depending on the dataset and the other parameters.

## Benchmark Results: Margin Method

### Parameters

- `n_clusters = 999, 1998, 3996`
- `top_k = 10, 100`
- **`assign_margin = 0.001–0.03`**
- **`n_assignments = 100`** (almost all centroids satisfying the `assign_margin` condition are added)
- `n_ensembles = 1`
- `ensemble_selection_method = partition`

### Results

![[imgs/Pasted_image_20261108070706.png]]

<div align="center"><em>Fig. 5. assign_margin versus search latency components</em></div>

- **Total Latency and Gather Latency:**
	- Increasing `assign_margin` reduces latency, but the improvement gradually diminishes.
- **ANN Latency:**
	- No clear trend is observed as `assign_margin` changes.
- **KNN Latency:**
	- KNN Latency shows a clear tendency to increase at larger `assign_margin` values.
- Compared with the Top-N method, the Margin method achieves a smaller reduction in Total Latency.

### Discussion

#### Why Does KNN Latency Increase at Large `assign_margin` Values?

- In principle, an increase in KNN Latency should be accompanied by an increase in candidate count.
- The measurements confirm that candidate count is higher at larger `assign_margin` values (see Fig. 6), which appears to be the direct cause.
- A possible explanation for why candidate count increases with `assign_margin` is as follows:
	1. `assign_margin` is increased.
	2. Vectors are assigned to more distant centroids.
	3. As a result, more irrelevant vectors are included among the candidates.
	4. A larger candidate count is therefore required to achieve the same `Recall@k`.

![[imgs/Pasted_image_20261109164947.png]]

<div align="center"><em>Fig. 6. assign_margin versus candidate count</em></div>

#### Why Does the Margin Method Improve Less Than the Top-N Method?

The Margin method assigns each vector to all centroids within the specified similarity threshold. As a result, the number of assignments can vary considerably across vectors, potentially leading to inefficient assignments compared with the Top-N method. I therefore examined the extent of this variation.


##### Candidate Count

- The p50 values are almost the same for the Top-N and Margin methods, whereas the mean and p95 values are higher for the Margin method.
- This indicates that candidate count varies more across queries with the Margin method.

![[imgs/Pasted_image_20261108081403.png]]

<div align="center"><em>Fig. 7. Assignment count versus candidate count</em></div>

<small>Note: **Assignment Count Mean** on the x-axis represents the average number of assignments per vector (i.e., the average number of assigned centroids). For the Top-N method, this is equal to `n_assignments`; for the Margin method, it is calculated from the actual number of assignments.</small>


##### `n_probe` and `assigned data count`

- `n_probe` is lower with the Top-N method in most cases.
	- The fact that a smaller `n_probe` is required to achieve the same `Recall@k = 0.95` suggests that the Top-N method produces more efficient assignments.
- The variation in `assigned data count` is clearly smaller with the Top-N method.
	- In contrast to assignment count, `assigned data count` refers to the average number of data vectors assigned to each centroid. Fig. 8 compares the standard deviations of these counts.
	- The smaller variation with the Top-N method may explain why its mean and p95 candidate counts, as well as its `n_probe`, are also lower.

![[imgs/Pasted_image_20261108084515.png]]

<div align="center"><em>Fig. 8. Assignment count, n_probe, and the standard deviation of assigned data count</em></div>

### Summary of the Multi-assignment Feature

- The Top-N method produces more effective assignments than the Margin method.
- Although the two methods can theoretically be combined, doing so would make parameter tuning more complicated. Therefore, only the Top-N method will be used in the remainder of this study.

## Multi-index Ensemble Parameters and Their Effects

Multi-index ensemble is a method that builds multiple IVF partitions and combines them in an ensemble, allowing centroids to be selected more efficiently.

This library provides two multi-index ensemble modes: `partition` and `global`.


#### `partition` Mode

![](imgs/Multi_IVF_ensemble_Partition.png)

<div align="center"><em>Fig. 9. partition mode</em></div>

- Within each partition, the `n_probe` centroids closest to the query are evaluated. The partition containing the closest group of centroids is then selected.

#### `global` Mode

![](imgs/Multi_IVF_ensemble_Global.png)

<div align="center"><em>Fig. 10. global mode</em></div>

- Partitions are not considered separately. Instead, the `n_probe` centroids closest to the query are selected from all centroids across all partitions.


We first benchmarked the `partition` mode by varying `n_ensembles` from 1 to 12 and measuring latency and candidate count.


## Benchmark Results: `partition` Mode

### Parameters

- `n_clusters = 999, 1998, 3996`
- `top_k = 10, 100`
- `n_assignments = 5`
- `assign_margin = 1.0`
- **`n_ensembles = 1–12`**
- **`ensemble_selection_method = partition`**

### Results

- **Total Latency:**
  - Depending on `n_clusters`, latency tends to increase when `n_ensembles` becomes too large.
- **ANN Latency:**
  - ANN Latency increases in line with `n_ensembles`.
- **Gather Latency and KNN Latency:**
  - Both tend to improve as `n_ensembles` increases, although the benefits gradually diminish.
- **Candidate Count:**
  - Candidate count tends to decrease as `n_ensembles` increases.

![[imgs/Pasted_image_20261108093031.png]]

<div align="center"><em>Fig. 11. n_ensembles versus latency components in partition mode</em></div>

![[imgs/Pasted_image_20261108165419.png]]

<div align="center"><em>Fig. 12. n_ensembles versus candidate count in partition mode</em></div>

### Discussion

#### Why Does Total Latency Worsen as `n_ensembles` Increases?

- Overall, Gather Latency is the dominant component, and it tends to decrease as `n_ensembles` increases.
- The implementation makes Gather Latency roughly proportional to candidate count. As shown in Fig. 12, the changes in Gather Latency closely follow the changes in candidate count.
- However, ANN Latency increases linearly with `n_ensembles`. As a result, its contribution to Total Latency becomes increasingly significant, eventually causing Total Latency to worsen.
- Therefore, further improvements in Total Latency require reducing the increase in ANN Latency.

#### Why Does ANN Latency Increase Linearly?

- The ANN search logic requires processing time proportional to the total number of clusters (`n_ensembles * n_clusters`), which is likely the reason for this trend.
- When ANN Latency is replotted against `n_ensembles * n_clusters` (defined as **Total Cluster Count** on the x-axis), the results for all configurations nearly overlap, as shown below.


![[imgs/Pasted_image_20261108204605.png]]

<div align="center"><em>Fig. 13. Total Cluster Count versus ANN Latency in partition mode</em></div>

## Benchmark Results: `global` Mode

### Parameters

- `n_clusters = 999, 1998, 3996`
- `top_k = 10, 100`
- `n_assignments = 5`
- `assign_margin = 1.0`
- **`n_ensembles = 1–12`**
- **`ensemble_selection_method = global`**

### Results

- The overall trends are almost the same as those observed in `partition` mode.
- However, `global` mode achieves lower latency and candidate counts (see Figs. 15 and 16).

![[imgs/Pasted_image_20261108174101.png]]

<div align="center"><em>Fig. 14. n_ensembles versus latency components in global mode</em></div>

![[imgs/Pasted_image_20261109015211.png]]

<div align="center"><em>Fig. 15. Total Latency: partition mode versus global mode</em></div>

![[imgs/Pasted_image_20261109015218.png]]

<div align="center"><em>Fig. 16. Candidate count: partition mode versus global mode</em></div>

### Discussion

#### Why Does `global` Mode Improve Total Latency?

- A breakdown of Total Latency shows that `global` mode improves all three components—ANN, Gather, and KNN Latency—compared with `partition` mode (see the three graphs below).
- The improvement in ANN Latency is smaller than that in the other components, possibly because the amount of centroids processed is the same and the underlying logic is nearly identical.
- Gather and KNN Latency are expected to vary roughly in proportion to candidate count. Their trends closely match the changes in candidate count shown in Fig. 16, suggesting that the reduction in candidate count directly leads to improvements in Gather and KNN Latency.


![[imgs/Pasted_image_20261109020524.png]]

<div align="center"><em>Fig. 17. ANN Latency: partition mode versus global mode</em></div>

![[imgs/Pasted_image_20261109020528.png]]

<div align="center"><em>Fig. 18. Gather Latency: partition mode versus global mode</em></div>

![[imgs/Pasted_image_20261109020533.png]]

<div align="center"><em>Fig. 19. KNN Latency: partition mode versus global mode</em></div>

### Key Findings

- `global` mode outperforms `partition` mode in both latency and candidate count.
- `n_clusters = 3996` performs better than `n_clusters = 999` in both latency and candidate count.


## Overall Summary

### Multi-assignment

- The Top-N method provides greater improvements than the Margin method.
- A larger `n_assignments` value is not necessarily better; an appropriate value should be selected.

### Multi-index Ensemble

- `global` mode provides greater improvements than `partition` mode.
- ANN Latency is the current bottleneck and should be the next target for optimization.

### Improvements in Latency and Candidate Count

- **Selection procedure:** For each combination of `k` and `n_clusters`, we varied `ensemble_method`, `n_ensembles`, and `n_assignments`, and selected the parameter configuration that achieved the greatest reduction in latency.
	- **Baseline:** `ensemble_method=partition`, `n_ensembles=1`, `n_assignments=1`
	- **Optimized:** `ensemble_method=global`, `n_ensembles=1–12`, `n_assignments=5`

- Latency was reduced by up to **54.6%**.
- At the parameter settings that achieved the minimum latency, candidate count was reduced by **34.7–49.7%**.
- The results confirm that multi-assignment and multi-index ensemble can reduce both latency and candidate count.

<div align="center"><em>Table 1. Latency and candidate count: Baseline versus Optimized</em></div>

|                                   | Latency(s) |           |          | Candidate Count |           |          |
| --------------------------------- | ----------:| ---------:| --------:| ---------------:| ---------:| --------:|
|                                   | Baseline   | Optimized | Red. (%) | Baseline        | Optimized | Red. (%) |
| Recall@10=0.95<br>n_clusters=999  | 0.0391     | 0.0194    | 50.4     | 33732           | 18918     | 43.9     |
| n_clusters=1998                   | 0.0281     | 0.0158    | 43.9     | 25053           | 14151     | 43.5     |
| n_clusters=3996                   | 0.0185     | 0.0138    | 25.5     | 18267           | 11920     | 34.7     |
| Recall@100=0.95<br>n_clusters=999 | 0.0421     | 0.0191    | 54.6     | 37691           | 18941     | 49.7     |
| n_clusters=1998                   | 0.0337     | 0.0159    | 52.9     | 29617           | 15337     | 48.2     |
| n_clusters=3996                   | 0.0263     | 0.0138    | 47.5     | 23447           | 12392     | 47.1     |


#### Detailed Parameters and Results

### `Recall@10 = 0.95`

<div align="center"><em>Table 2. Detailed Baseline and Optimized configurations and results (Recall@10 = 0.95)</em></div>

| n_clusters,<br>n_assignments,<br>n_ensembles,<br>method | Type      | nprobe (L/U) | Recall (L/U)  | Total Latency (s) (L/U) | Candidate Count (L/U) |
| ------------------------------------------------------- | --------- | ------------ | ------------- | ----------------------- | --------------------- |
| 999, 1, 1, partition                                    | Baseline  | 33/34        | 0.9496/0.9510 | 0.03937/0.03851         | 33449/34439           |
| 999, 5, 6,   global                                     | Optimized | 9/10         | 0.9497/0.9536 | 0.01923/0.02124         | 18808/20233           |
| 1998, 1, 1, partition                                   | Baseline  | 48/49        | 0.9494/0.9508 | 0.02781/0.02850         | 24837/25342           |
| 1998, 5, 6, global                                      | Optimized | 14/15        | 0.9475/0.9503 | 0.01516/0.01585         | 13524/14226           |
| 3996, 1, 1, partition                                   | Baseline  | 69/70        | 0.9499/0.9507 | 0.01845/0.01885         | 18235/18490           |
| 3996, 5, 4, global                                      | Optimized | 22/23        | 0.9493/0.9507 | 0.01366/0.01389         | 11720/12120           |

Note: L/U indicate the Lower and Upper measurement points used for linear interpolation.

### `Recall@100 = 0.95`

<div align="center"><em>Table 3. Detailed Baseline and Optimized configurations and results (Recall@100 = 0.95)</em></div>

| n_clusters,<br>n_assignments,<br>n_ensembles,<br>method | Type      | nprobe (L/U) | Recall (L/U)  | Total Latency (s) (L/U) | Candidate Count (L/U) |
| ------------------------------------------------------- | --------- | ------------ | ------------- | ----------------------- | --------------------- |
| 999, 1, 1, partition                                    | Baseline  | 37/38        | 0.9496/0.9511 | 0.04184/0.04270         | 37401/38397           |
| 999, 5, 6,   global                                     | Optimized | 9/10         | 0.9495/0.9550 | 0.01896/0.02059         | 18808/20233           |
| 1998, 1, 1, partition                                   | Baseline  | 57/58        | 0.9496/0.9505 | 0.03350/0.03406         | 29407/29923           |
| 1998, 5, 4, global                                      | Optimized | 13/14        | 0.9471/0.9504 | 0.01543/0.01596         | 14604/15430           |
| 3996, 1, 1, partition                                   | Baseline  | 89/90        | 0.9498/0.9505 | 0.02629/0.02619         | 23380/23640           |
| 3996, 5, 3, global                                      | Optimized | 20/21        | 0.9484/0.9508 | 0.01351/0.01391         | 12074/12547           |


## Future Work

- Repeat the experiments using different datasets and language models.
- Improve ANN search latency.
- Improve the quality of multi-assignment (see [RAIRS (Yang & Chen, SIGMOD 2026)](https://arxiv.org/pdf/2601.07183)).
