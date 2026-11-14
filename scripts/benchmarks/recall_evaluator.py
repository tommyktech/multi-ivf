import time, faiss
import numpy as np
from pathlib import Path
from tqdm import tqdm
from contextlib import contextmanager
from typing import Literal
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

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

        if self.random_state is not None:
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
                 labels_to_idxs_dict,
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
        self.ground_truth_idxs_, _ = self._knn_chunked(X, X_query, recall_k_max, tqdm_disable=tqdm_disable)
        self.labels_to_idxs_dict_ = labels_to_idxs_dict

    def _get_faiss_flat_index(self, dimension):
        if self.gpu_id is None:
            return faiss.IndexFlatIP(dimension)

        if self.gpu_res_ is None:
            self.gpu_res_ = faiss.StandardGpuResources()

        cpu_index = faiss.IndexFlatIP(dimension)
        index = faiss.index_cpu_to_gpu(self.gpu_res_, self.gpu_id, cpu_index)
        return index
    
  
    def _knn(self, X_corpus, query, topk):
        sc = X_corpus @ query
        top = np.argpartition(sc, -topk)[-topk:]
        order = np.argsort(-sc[top], kind="stable")
        return sc[top][order][None, :], top[order][None, :]


    def _knn_chunked(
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
            (recalls, candidate_sizes, ann_times, gather_times, knn_times)
                recalls: Recall@k values for each evaluated query
                candidate_sizes: Number of candidate vectors collected for each query
                ann_times: ANN search times for each query
                gather_times: Candidate collection times for each query
                knn_times: Exact KNN search times for each query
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
                if ensemble_selection_method not in ["global"]:
                    results = [results]

            with measure(times, "gather"):
                seen = np.zeros(self.X.shape[0], dtype=bool)
                for ensemble_label, cluster_ids in results:
                    per_ensemble_data:dict = self.labels_to_idxs_dict_[ensemble_label]

                    for cid in cluster_ids:
                        arr:np.ndarray = per_ensemble_data[cid]
                        if arr.size == 0:
                            continue
                        seen[arr] = True

                seen_count = np.count_nonzero(seen)
                
                if measure_knn_time and seen_count > 0:
                    candidate_idxs = np.flatnonzero(seen)
                    sub_vectors = np.ascontiguousarray(self.X[candidate_idxs], dtype=np.float32)

            topk_vector_idxs = None
            with measure(times, "knn"):
                if measure_knn_time and seen_count > 0:
                    query_vec = query.reshape(-1).astype(np.float32).copy()
                    _, local_idx = self._knn(sub_vectors, query_vec, recall_k_max)
                    topk_vector_idxs = candidate_idxs[local_idx[0]]

            # Calculate recall values
            recall_result = []
            for recall_k in self.recall_ks:
                true_idxs  = self.ground_truth_idxs_[i][:recall_k]
                if topk_vector_idxs is not None:
                    recall_at_k = np.intersect1d(true_idxs, topk_vector_idxs[:recall_k], assume_unique=True).size / len(true_idxs)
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



    def evaluate_with_threads(
        self,
        n_probe: int,
        ensemble_selection_method: Literal["partition", "global"] = "partition",
        measure_knn_time: bool = False,
        use_early_stopping: bool = False,
        early_stopping_target: float = None,
        early_stopping_warmup_iters: int = 300,
        early_stopping_rounds: int = 50,
        early_stopping_delta: float = 0.01,
        n_workers: int = 2,
    ) -> tuple[list, list, list, list, list]:
        """
        Evaluate recall@k, latency and candidate set sizes for a given n_probe using multiple worker threads.

        Args:
            n_probe: Number of clusters to probe
            ensemble_selection_method: Strategy for selecting/combining cluster search results across all ensembles.
            measure_knn_time: Whether to measure KNN search time
            use_early_stopping: Whether to use early stopping based on the target recall
            early_stopping_target: Early stopping objective recall value
            early_stopping_warmup_iters: Number of completed queries before starting early stopping
            early_stopping_rounds: Number of consecutive iterations to tolerate without meeting the early stopping target
            early_stopping_delta: Allowed difference from the early stopping target
            n_workers: Maximum number of worker threads used for parallel query evaluation

        Returns:
            (recalls, candidate_sizes, ann_times, gather_times, knn_times)
                recalls: Recall@k values for each evaluated query
                candidate_sizes: Number of candidate vectors collected for each query
                ann_times: ANN search times for each query
                gather_times: Candidate collection times for each query
                knn_times: Exact KNN search times for each query
        """
        if n_probe > self.mivf.n_clusters:
            raise ValueError(f"n_probe must not exceed n_clusters. n_clusters={self.mivf.n_clusters}")

        if n_workers < 1:
            raise ValueError("n_workers must be at least 1.")

        recall_k_max = max(self.recall_ks)
        eval_recall_index = self.recall_ks.index(self.eval_recall_k)

        recalls = []
        candidate_sizes = []
        times = {"ann": [], "gather": [], "knn": []}
        current_rounds = 0

        def _print_progress(i: int) -> None:
            line = f"{i:>9d} "

            for k, r in zip(self.recall_ks, np.mean(recalls, axis=0)):
                line += f"{r:>{8 + len(str(abs(k)))}.4f} "

            line += f"{np.mean(candidate_sizes):>15.0f}  "

            for name, values in times.items():
                if not values:
                    line += f"{'-':>{6 + len(name)}} "
                else:
                    line += f"{np.mean(values):>{6 + len(name)}.6f} "

            print(line)

        headers = [f"{'iteration':>9}"]
        headers.extend([f"{f'recall@{k}':>{8 + len(str(abs(k)))}}" for k in self.recall_ks])
        headers.extend([f"{'candidate_size':>15}", f"{'ann_time':>10}", f"{'gather_time':>12}", f"{'knn_time':>9}"])

        header_str = " ".join(headers)
        print(header_str)
        print("-" * len(header_str))

        def evaluate_one(item):
            i, query = item
            local_times = {"ann": [], "gather": [], "knn": []}

            # Perform approximate nearest neighbor search.
            with measure(local_times, "ann"):
                results = self.mivf.search(query, n_probe, ensemble_selection_method=ensemble_selection_method)
                if ensemble_selection_method != "global":
                    results = [results]

            # Collect candidate vector indices.
            with measure(local_times, "gather"):
                seen = np.zeros(self.X.shape[0], dtype=bool)

                for ensemble_label, cluster_ids in results:
                    per_ensemble_data = self.labels_to_idxs_dict_[ensemble_label]

                    for cid in cluster_ids:
                        arr = per_ensemble_data[cid]

                        if arr.size > 0:
                            seen[arr] = True

                seen_count = np.count_nonzero(seen)

                if measure_knn_time and seen_count > 0:
                    candidate_idxs = np.flatnonzero(seen)
                    sub_vectors = np.ascontiguousarray(self.X[candidate_idxs], dtype=np.float32)

            # Optionally measure exact KNN search time.
            topk_vector_idxs = None

            with measure(local_times, "knn"):
                if measure_knn_time and seen_count > 0:
                    query_vec = query.reshape(-1).astype(np.float32).copy()
                    _, local_idx = self._knn(sub_vectors, query_vec, recall_k_max)
                    topk_vector_idxs = candidate_idxs[local_idx[0]]

            # Calculate recall at each requested k.
            recall_result = []

            for recall_k in self.recall_ks:
                true_idxs = self.ground_truth_idxs_[i][:recall_k]

                if topk_vector_idxs is not None:
                    recall_at_k = np.intersect1d(true_idxs, topk_vector_idxs[:recall_k], assume_unique=True).size / len(true_idxs)
                else:
                    recall_at_k = np.count_nonzero(seen[true_idxs]) / len(true_idxs)

                recall_result.append(recall_at_k)

            return (i, np.asarray(recall_result), seen_count, local_times)

        # Submit only enough tasks to fill the worker pool.
        items = iter(enumerate(self.X_query))
        pending = set()

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            try:
                for _ in range(min(n_workers, len(self.X_query))):
                    try:
                        item = next(items)
                    except StopIteration:
                        break

                    pending.add(executor.submit(evaluate_one, item))

                should_stop = False

                while pending:
                    # Process whichever tasks finish first.
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)

                    for future in done:
                        i, recall, seen_count, local_times = future.result()

                        # Aggregate results in the parent thread.
                        recalls.append(recall)
                        candidate_sizes.append(seen_count)

                        for name in times:
                            times[name].extend(local_times[name])

                        processed_count = len(recalls)

                        # Evaluate the early stopping condition.
                        if (use_early_stopping and early_stopping_target is not None and processed_count > early_stopping_warmup_iters):
                            mean_recall = np.mean(recalls, axis=0)
                            current_recall = mean_recall[eval_recall_index]

                            if (
                                early_stopping_target - early_stopping_delta
                                < current_recall
                                < early_stopping_target + early_stopping_delta
                            ):
                                current_rounds = 0
                            else:
                                current_rounds += 1

                            if current_rounds > early_stopping_rounds:
                                should_stop = True
                                break

                        # Print progress every 100 completed queries.
                        if processed_count == 1 or (processed_count - 1) % 100 == 0:
                            _print_progress(processed_count - 1)

                        # Submit the next query after a task completes.
                        try:
                            next_item = next(items)
                        except StopIteration:
                            continue

                        pending.add(executor.submit(evaluate_one, next_item))

                    if should_stop:
                        # Cancel tasks that have not started yet.
                        for future in pending:
                            future.cancel()
                        break

            finally:
                # Attempt to cancel any remaining tasks.
                for future in pending:
                    future.cancel()

        if recalls:
            _print_progress(len(recalls) - 1)

        return (recalls, candidate_sizes, times["ann"], times["gather"], times["knn"])


    def find_optimal_n_probe(
        self, 
        target_recall: float, 
        min_probe: int = 5, 
        max_probe: int = 30,
        init_probe: int = None, 
        ensemble_selection_method: Literal["partition","global"] = "partition",
        measure_knn_time:bool = False,
        warmup_iterations:int = 50,
        use_early_stopping:bool=False,
        early_stopping_target:float=None,
        early_stopping_warmup_iters:int=300,
        early_stopping_rounds:int=50,
        early_stopping_delta:float=0.01,
        n_eval_workers:int=1,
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

            recalls, candidate_sizes, ann_times, gather_times, knn_times = self.evaluate_with_threads(
                n_probe=mid, 
                ensemble_selection_method=ensemble_selection_method, 
                measure_knn_time=measure_knn_time,
                use_early_stopping=use_early_stopping,
                early_stopping_target=early_stopping_target,
                early_stopping_warmup_iters=early_stopping_warmup_iters,
                early_stopping_rounds=early_stopping_rounds,
                early_stopping_delta=early_stopping_delta,
                n_workers=n_eval_workers,
            )

            if len(recalls) == 0:
                raise ValueError(f"Can't calculate recall for n_probe: {mid}. Review min_probe and max_probe. ")
            
            mean_recall = np.mean(recalls, axis=0)
            eval_recall_index = self.recall_ks.index(self.eval_recall_k)
            eval_recall_at_k = mean_recall[eval_recall_index]

            knn_time_mean, knn_time_std, knn_time_p50, knn_time_p95 = 0, 0, 0, 0
            total_time = np.array(ann_times[warmup_iterations:]) + np.array(gather_times[warmup_iterations:])
            if len(knn_times) > 0:
                knn_time_mean = np.mean(knn_times[warmup_iterations:])
                knn_time_std  = np.std(knn_times[warmup_iterations:])
                knn_time_p50  = np.percentile(knn_times[warmup_iterations:], 50)
                knn_time_p95  = np.percentile(knn_times[warmup_iterations:], 95)
                total_time += np.array(knn_times[warmup_iterations:])


            eval_result = dict(
                n_ensembles   = self.mivf.n_ensembles,
                n_clusters    = self.mivf.n_clusters,
                ensemble_selection_method = ensemble_selection_method,
                n_probe             = mid, 
                recall_at_k_mean    = eval_recall_at_k, 
                candidate_size_mean = np.mean(candidate_sizes), 
                candidate_size_std  = np.std(candidate_sizes), 
                candidate_size_p50  = np.percentile(candidate_sizes, 50), 
                candidate_size_p95  = np.percentile(candidate_sizes, 95), 
                ann_time_mean       = np.mean(ann_times[warmup_iterations:]), 
                ann_time_std        = np.std(ann_times[warmup_iterations:]), 
                ann_time_p50        = np.percentile(ann_times[warmup_iterations:], 50), 
                ann_time_p95        = np.percentile(ann_times[warmup_iterations:], 95), 
                gather_time_mean    = np.mean(gather_times[warmup_iterations:]),
                gather_time_std     = np.std(gather_times[warmup_iterations:]),
                gather_time_p50     = np.percentile(gather_times[warmup_iterations:], 50), 
                gather_time_p95     = np.percentile(gather_times[warmup_iterations:], 95), 
                knn_time_mean       = knn_time_mean,
                knn_time_std        = knn_time_std,
                knn_time_p50        = knn_time_p50,
                knn_time_p95        = knn_time_p95,
                total_time_mean     = np.mean(total_time), 
                total_time_std      = np.std(total_time), 
                total_time_p50      = np.percentile(total_time, 50), 
                total_time_p95      = np.percentile(total_time, 95), 
            )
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
