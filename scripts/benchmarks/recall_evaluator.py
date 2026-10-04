import time, faiss
from collections import defaultdict
import numpy as np
from pathlib import Path
from tqdm import tqdm
from contextlib import contextmanager
from typing import Literal

@contextmanager
def measure(times, name):
    start = time.perf_counter()
    yield
    if name not in times:
        times[name] = []
    times[name].append(time.perf_counter() - start)


class DatasetLoader:
    """
    Loads embedding datasets and prepares train/test/query splits.
    Supports optional shuffling, L2 normalization, and memory-mapped arrays for large datasets.
    """
    def __init__(
            self, 
            train_size:int, 
            test_size:int=0, 
            query_size:int=0, 
            use_memmap=False, 
            chunk_size=10000, 
            normalize_l2=True,
            random_state=None,
        ):
        self.train_size = train_size
        self.test_size  = test_size
        self.query_size = query_size
        self.use_memmap = use_memmap
        self.chunk_size = chunk_size
        self.normalize_l2 = normalize_l2
        self.random_state = random_state


    def load(self, input_path: str):
        if input_path.endswith(".npz"):
            npz = np.load(input_path, mmap_mode="r", allow_pickle=False)
            if len(npz.files) != 1:
                raise ValueError(f"NPZ must contain exactly one array, found: {npz.files}")
            X_raw = npz[npz.files[0]]
        else:
            X_raw = np.load(input_path, mmap_mode="r", allow_pickle=False)

        N, _ = X_raw.shape

        if N < 10000:
            raise Exception("Dataset too small. Prepare more than 10,000 embeddings.")
        if self.train_size > N:
            raise ValueError(f"train_size too large. train_size:{self.train_size} N:{N}")
        if self.query_size > N:
            raise ValueError(f"query_size too large. query_size:{self.query_size} N:{N}")
        if self.test_size > N:
            raise ValueError(f"test_size too large. test_size:{self.test_size} N:{N}")
        if self.train_size + self.test_size + self.query_size > N:
            raise ValueError(f"train_size + test_size + query_size too large. train_size:{self.train_size} test_size:{self.test_size} query_size:{self.query_size} N:{N}")

        if self.random_state:
            # shuffle
            rng = np.random.default_rng(self.random_state)
            X_raw_idx = rng.permutation(N)
        else:
            X_raw_idx = np.arange(N)

        query_index = None
        test_index  = None
        if self.query_size:
            query_index = X_raw_idx[:self.query_size]
        if self.test_size:
            test_index  = X_raw_idx[self.query_size:self.query_size+self.test_size]
        train_index = X_raw_idx[self.query_size+self.test_size:self.query_size+self.test_size+self.train_size]

        # Prepare temporary output directory
        base_dir = Path(__file__).resolve().parent
        tmp_output_dir = base_dir / "output"
        tmp_output_dir.mkdir(parents=True, exist_ok=True)

        train_mmap_path = tmp_output_dir / "tmp_X_train.npy"
        test_mmap_path  = tmp_output_dir / "tmp_X_test.npy"
        query_mmap_path = tmp_output_dir / "tmp_X_query.npy"

        X_test, X_query = None, None
        if self.use_memmap:
            X_train = self._to_memmap(X_raw, train_index, str(train_mmap_path))
            if test_index is not None:
                X_test  = self._to_memmap(X_raw, test_index, str(test_mmap_path))
            if query_index is not None:
                X_query = self._to_memmap(X_raw, query_index, str(query_mmap_path))
        else:
            X_train = np.asarray(X_raw[train_index], dtype=np.float32)
            if test_index is not None:
                X_test  = np.asarray(X_raw[test_index], dtype=np.float32)
            if query_index is not None:
                X_query = np.asarray(X_raw[query_index], dtype=np.float32)

        if self.normalize_l2:
            faiss.normalize_L2(X_train)
            if X_test is not None:
                faiss.normalize_L2(X_test)
            if X_query is not None:
                faiss.normalize_L2(X_query)

        return X_train, X_test, X_query

    
    def _to_memmap(self, X, data_index, output_path):
        _, D = X.shape

        mmap = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32, shape=(len(data_index), D))
        for i in range(0, len(data_index), self.chunk_size):
            end = min(i + self.chunk_size, len(data_index))
            idx_chunk = data_index[i:end]
            Xc = X[idx_chunk]
            mmap[i:end] = Xc

        mmap.flush()
        del mmap

        return np.load(output_path, mmap_mode="r+")


class RecallEvaluator:
    """
    Evaluates MultiIVF search performance using recall metrics.
    Supports ground truth generation, approximate search evaluation, and candidate size measurement.
    """
    def __init__(self, 
                 X:np.ndarray, 
                 X_query:np.ndarray, 
                 multi_ivf, 
                 assign_margin:float,
                 n_assignments:int,
                 eval_recall_k:int = 10,
                 recall_ks:list[int] = [1, 10],
                 gpu_id:int=None,
                 tqdm_disable:bool=True):
        """
        Args:
            X: Corpus embeddings of shape (n_corpus, d).
            X_query: Query embeddings of shape (n_query, d).
            multi_ivf: MultiIVF index instance used for approximate search and cluster assignment.
            assign_margin: Margin used when assigning corpus points to multiple clusters.
            n_assignments: Number of cluster assignments per corpus point.
            recall_ks: List of k values at which recall is measured.
            eval_recall_k: k value used for the final recall evaluation.
            gpu_id: GPU device id to use for FAISS indices, or None for CPU.
            tqdm_disable: If True, disables progress bars.
        """
        if eval_recall_k not in recall_ks:
            raise ValueError(f"eval_recall_k ({eval_recall_k}) does not exist in recall_ks ({recall_ks}) ")

        self.X = X 
        self.X_query = X_query
        self.mivf = multi_ivf
        self.recall_ks = recall_ks
        self.eval_recall_k = eval_recall_k
        self.gpu_id = gpu_id
        self.gpu_res_ = None

        recall_k_max = max(self.recall_ks)
        self.ground_truth_idxs_, _ = self.knn_chunked(X, X_query, recall_k_max, tqdm_disable=tqdm_disable)
        assignments = self.mivf.assign(X, n_assignments=n_assignments, assign_margin=assign_margin)

        print("Restructuring cluster_assignments data ...")
        self.labels_to_idxs_dict_ = defaultdict(lambda: defaultdict(list))
        for i, assignment in enumerate(assignments):
            for ensemble_label, cluster_labels in assignment.items():
                sub_dict = self.labels_to_idxs_dict_[ensemble_label]
                for label in cluster_labels:
                    sub_dict[label].append(i)

        # convert to numpy array
        for ensemble_label, cluster_labels in self.labels_to_idxs_dict_.items():
            for c in cluster_labels:
                cluster_labels[c] = np.asarray(cluster_labels[c], dtype=np.int64)


    def _get_faiss_flat_index(self, dimension):
        if self.gpu_id is None:
            return faiss.IndexFlatIP(dimension)

        if self.gpu_res_ is None:
            self.gpu_res_ = faiss.StandardGpuResources()

        cpu_index = faiss.IndexFlatIP(dimension)
        index = faiss.index_cpu_to_gpu(self.gpu_res_, 0, cpu_index)
        return index
    
  
    def knn(self, X_corpus, query, topk):
        sc = X_corpus @ query
        top = np.argpartition(sc, -topk)[-topk:]
        order = np.argsort(-sc[top], kind="stable")
        return sc[top][order][None, :], top[order][None, :]


    def knn_chunked(
        self,
        X_corpus:np.ndarray,
        X_query:np.ndarray,
        topk:int,
        query_chunk_size:int=1000,
        corpus_chunk_size:int=100000,
        tqdm_disable:bool=False
    ) -> np.ndarray:
        n_q, d = X_query.shape
        topk = min(topk, len(X_corpus))

        best_D:np.ndarray = None
        best_I:np.ndarray = None

        for offset in tqdm(
            range(0, len(X_corpus), corpus_chunk_size),
            desc="Calculating ground truth data...",
            disable=tqdm_disable
        ):
            corpus_chunk = X_corpus[offset : offset + corpus_chunk_size]

            index = self._get_faiss_flat_index(d)
            index.add(corpus_chunk)

            chunk_D = np.empty((n_q, min(topk, len(corpus_chunk))), dtype=np.float32)
            chunk_I = np.empty((n_q, min(topk, len(corpus_chunk))), dtype=np.int64)

            for i in range(0, n_q, query_chunk_size):
                j = min(i + query_chunk_size, n_q)
                D, I = index.search(X_query[i:j], chunk_D.shape[1])
                chunk_D[i:j] = D
                chunk_I[i:j] = I + offset

            if best_D is None:
                best_D = chunk_D
                best_I = chunk_I
            else:
                merged_D = np.concatenate([best_D, chunk_D], axis=1)
                merged_I = np.concatenate([best_I, chunk_I], axis=1)

                order  = np.argsort(-merged_D, axis=1, kind="stable")[:, :topk]
                best_D = np.take_along_axis(merged_D, order, axis=1)
                best_I = np.take_along_axis(merged_I, order, axis=1)

        return best_I, best_D
    
    
    def evaluate(
        self,
        n_probe: int,
        ensemble_selection_method: Literal["partition","global"] = "partition",
        measure_knn_time:bool=False,
        use_early_stopping:bool=False,
        early_stopping_target:float=None,
        early_stopping_warmup_iters:int=300,
        early_stopping_rounds:int=50,
        early_stopping_delta:float=0.01,
    ) -> tuple[dict, list, list, list]:
        """
        Evaluate recall@k, latency and candidate set sizes for a given n_probe.
        Args:
            n_probe: Number of clusters to probe
            ensemble_selection_method: Strategy for selecting/combining cluster search results across all ensembles.
            measure_knn_time: Whether to measure KNN search time
            use_early_stop: Whether to use early stopping to meet early_stop_target
            early_stopping_target: Early stopping objective recall value
            early_stopping_warmup_iters: Number of warmup iterations before early stopping
            early_stopping_rounds: Number of iterations to tolerate without meeting the early stopping target
            early_stopping_delta: Allowed difference from the early stopping target
        Returns:
            (final_results, all_cluster_size_list, candidate_size_list, search_elapsed_times)
        """
        if n_probe > self.mivf.n_clusters:
            raise ValueError("n_probe must be smaller than n_clusters. n_clusters=", self.mivf.n_clusters)

        recall_ks = np.asarray(self.recall_ks, dtype=np.int64)
        recall_k_max = int(recall_ks.max())
        eval_recall_index = self.recall_ks.index(self.eval_recall_k)

        recalls = []
        candidate_sizes = []
        times = {'ann':[], 'gather':[], 'knn':[]}
        current_rounds = 0

        def _print_progress(i: int) -> None:
            line = f"{i:>9d} "
            for k, r in zip(self.recall_ks, np.mean(recalls, axis=0)):
                line += f"{r:>{8+len(str(abs(k)))}.4f} "
            line += f"{np.mean(candidate_sizes):>15.0f}  "
            for k, v in times.items():
                if len(v) == 0:
                    line += f"{'-':>{6+len(k)}} "
                else:
                    line += f"{np.mean(v):>{6+len(k)}.6f} "
            print(line)

        headers = [f"{'iteration':>9}"]
        headers.extend([f"{f'recall@{k}':>{8+len(str(abs(k)))}}" for k in self.recall_ks])
        headers.extend([f"{'candidate_size':>15}", f"{'ann_time':>10}", f"{'gather_time':>12}", f"{'knn_time':>9}"])
        
        header_str = " ".join(headers)
        print(header_str)
        print("-" * len(header_str))

        i = -1
        for i, query in enumerate(self.X_query):
            with measure(times, "ann"):
                results = self.mivf.search(query, n_probe, ensemble_selection_method=ensemble_selection_method)

            with measure(times, "gather"):
                if ensemble_selection_method != "global":
                    results = [results]

                seen = np.zeros(self.X.shape[0], dtype=bool)
                for ensemble_label, cluster_ids in results:
                    per_ensemble_data:dict = self.labels_to_idxs_dict_[ensemble_label]

                    for cid in cluster_ids:
                        arr:np.ndarray = per_ensemble_data[cid]
                        if arr.size == 0:
                            continue
                        seen[arr] = True

                seen_count = np.count_nonzero(seen)

            topk_vectors = None
            with measure(times, "knn"):
                if measure_knn_time:
                    if seen_count > 0:
                        sub_vectors = np.ascontiguousarray(self.X[seen], dtype=np.float32)
                        query_vec = query.reshape(-1).astype(np.float32).copy()
                        _, local_idx = self.knn(sub_vectors, query_vec, recall_k_max)
                                            
                        candidate_idxs = np.flatnonzero(seen)
                        topk_vectors = candidate_idxs[local_idx[0]]

            # Calculate recall values
            recall_result = []
            for recall_k in self.recall_ks:
                true_idxs  = self.ground_truth_idxs_[i][:recall_k]
                if topk_vectors is not None:
                    recall_at_k = np.intersect1d(true_idxs, topk_vectors, assume_unique=True).size / len(true_idxs)
                else:
                    recall_at_k = np.count_nonzero(seen[true_idxs]) / len(true_idxs)
                recall_result.append(recall_at_k)
            recall = np.array(recall_result)

            candidate_sizes.append(seen_count)
            recalls.append(recall)

            if use_early_stopping and early_stopping_target is not None:
                if len(recalls) > early_stopping_warmup_iters:
                    mean_recall = np.mean(recalls, axis=0)
                    if early_stopping_target - early_stopping_delta < mean_recall[eval_recall_index] < early_stopping_target + early_stopping_delta:
                        current_rounds = 0
                    else:
                        current_rounds += 1

                    if current_rounds > early_stopping_rounds:
                        break

            if i % 100 == 0:
                _print_progress(i)

        if len(recalls) > 0:
            _print_progress(i)

        return recalls, candidate_sizes, times['ann'], times['gather'], times['knn']


    def find_optimal_n_probe(
        self, 
        target_recall: float, 
        min_probe: int = 5, 
        max_probe: int = 30,
        init_probe: int = None, 
        ensemble_selection_method: Literal["partition","global"] = "partition",
        warmup_iterations:int = 50,
        measure_knn_time:bool = False,
        use_early_stopping:bool=False,
        early_stopping_target:float=None,
        early_stopping_warmup_iters:int=300,
        early_stopping_rounds:int=50,
        early_stopping_delta:float=0.01,
    ) -> tuple[int, float, int]:

        """
        Find the minimum n_probe that achieves target_recall using binary search.

        Args:
            target_recall: The recall value to achieve (e.g. 0.9 for 90%).
            min_probe: Lower bound of the binary search range for n_probe.
            max_probe: Upper bound of the binary search range for n_probe.
            init_probe: Initial n_probe for binary search range.
            ensemble_selection_method: Strategy for selecting/combining cluster search results across all ensembles.
            warmup_iterations: Number of iterations excluded from time measurement
            measure_knn_time: Whether to measure KNN search time
            use_early_stop: Whether to use early stopping to meet early_stop_target
            early_stopping_target: Early stopping objective recall value
            early_stopping_warmup_iters: Number of warmup iterations before early stopping
            early_stopping_rounds: Number of iterations to tolerate without meeting the early stopping target
            early_stopping_delta: Allowed difference from the early stopping target

        Returns:
            A tuple of (best_upper_result, best_lower_result, all_eval_results): 
                best_upper_result: The smallest n_probe with recall above target_recall
                best_lower_result: The largest n_probe with recall below target_recall
                all_eval_results: All evaluation results obtained during the optimization process
        """

        if warmup_iterations > self.X_query.shape[0]:
            raise ValueError(f"warmup_iterations must be smaller than X_query count.")

        low  = min_probe
        high = max_probe
        if init_probe is None:
            mid = (low + high) // 2
        else:
            mid = init_probe

        best_upper_result = None
        best_lower_result = None
        all_eval_results = []

        while low <= high:
            print("="*15)
            print("n_probe:", mid)
            print("="*15)

            recalls, candidate_sizes, ann_times, gather_times, knn_times = self.evaluate(
                n_probe=mid, 
                ensemble_selection_method=ensemble_selection_method, 
                measure_knn_time=measure_knn_time,
                
                use_early_stopping=use_early_stopping,
                early_stopping_target=early_stopping_target,
                early_stopping_warmup_iters=early_stopping_warmup_iters,
                early_stopping_rounds=early_stopping_rounds,
                early_stopping_delta=early_stopping_delta,
            )

            if len(recalls) == 0:
                raise ValueError(f"Can't calculate recall for n_probe: {mid}. Review min_probe and max_probe. ")
            
            mean_recall = np.mean(recalls, axis=0)
            eval_recall_index = self.recall_ks.index(self.eval_recall_k)
            eval_recall_at_k = mean_recall[eval_recall_index]

            knn_time_mean, knn_time_std = 0, 0
            if len(knn_times) > 0:
                knn_time_mean = np.mean(knn_times[warmup_iterations:])
                knn_time_std = np.std(knn_times[warmup_iterations:])

            eval_result = dict(
                n_ensembles   = self.mivf.n_ensembles,
                n_clusters    = self.mivf.n_clusters,
                ensemble_selection_method = ensemble_selection_method,
                n_probe             = mid, 
                recall_at_k_mean    = eval_recall_at_k, 
                candidate_size_mean = np.mean(candidate_sizes), 
                candidate_size_std  = np.std(candidate_sizes), 
                candidate_size_p95  = np.percentile(candidate_sizes, 95), 
                ann_time_mean       = np.mean(ann_times[warmup_iterations:]), 
                ann_time_std        = np.std(ann_times[warmup_iterations:]), 
                gather_time_mean    = np.mean(gather_times[warmup_iterations:]),
                gather_time_std     = np.std(gather_times[warmup_iterations:]),
                knn_time_mean       = knn_time_mean,
                knn_time_std        = knn_time_std)
            all_eval_results.append(eval_result)
            print("Evaluation results: ", {k: f"{v:.8f}" if isinstance(v, float) else v for k, v in eval_result.items()})

            # Check whether the target recall has been achieved
            if eval_result["recall_at_k_mean"] >= target_recall:
                # Save as the current best, then search the left side (smaller n_probe) to see if it's still achievable
                best_upper_result = eval_result
                high = mid - 1
            else:
                # Target not met, search the right side (larger n_probe)
                best_lower_result = eval_result
                low = mid + 1
                
            mid = (low + high) // 2

        return best_upper_result, best_lower_result, all_eval_results
