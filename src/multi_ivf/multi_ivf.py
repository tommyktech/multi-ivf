import numpy as np
import random, faiss, joblib
from tqdm import tqdm
from typing import Literal

class MultiIVF:
    """
    Enhanced IVF index with support for multi-cluster, multi-assign, multi-probe search strategies.

    Parameters
    ----------
    n_clusters : int
        Number of clusters for each ensemble.
    n_ensembles : int, default=10
        Number of ensembles.
    max_iter : int, default=20
        Maximum number of KMeans iterations.
    max_points_per_centroid : int, default=256
        Number of samples used for Faiss KMeans training.
    flat_search_batch_size : int, default=8192
        Batch size used during faiss flat index search.
    n_init : int, default=1
        Number of KMeans initializations.
    spherical : bool, default=True
            Whether to apply L2-normalize to centroids during training.
    copy : bool, default=True
        Whether array-mutating operations (validation, normalization)
        copy the input first rather than modifying it in place. 
    gpu_id : int | None, default=None
        GPU device ID. If None, CPU is used.
    max_seed : int, default=99999
        Maximum value used when generating random seeds.
    random_state : int, default=432
        Random seed for reproducibility.
    tqdm_disable : bool, default=True
        Whether to disable tqdm progress bars.
    """
    def __init__(
            self, 
            n_clusters:int, 
            n_ensembles:int=10, 
            max_iter:int=20, 
            max_points_per_centroid:int=256,
            flat_search_batch_size:int=8192,
            n_init:int=1, 
            spherical:bool=True,
            copy:bool=True,
            gpu_id:int=None,
            max_seed:int=99999, 
            random_state:int=432, 
            tqdm_disable:bool=True,
        ):

        self.n_clusters = n_clusters
        self.n_ensembles = n_ensembles
        self.max_iter = max_iter
        self.max_points_per_centroid = max_points_per_centroid
        self.flat_search_batch_size = flat_search_batch_size
        self.n_init = n_init
        self.max_seed = max_seed
        self.gpu_id = gpu_id
        self.random_state = random_state
        self.tqdm_disable = tqdm_disable
        self.spherical = spherical
        self.copy = copy

        # parameters filled after `train`
        self.cluster_centers_ = None
        self.gpu_res_ = None

        if not self.is_gpu_available():
            self.gpu_id = None


    ########################################
    # save and load
    ########################################
    def save(self, path:str, level:int=3):
        joblib.dump(self, path, compress=("gzip", level))


    @classmethod
    def load(cls, path:str, gpu_id:int=None):
        obj = joblib.load(path)
        if gpu_id is not None and cls.is_gpu_available():
            obj.gpu_id = gpu_id
        else:
            obj.gpu_id = None
        return obj


    def __getstate__(self):
        # Exclude environmet dependent variables from joblib dump
        state = self.__dict__.copy()
        state.pop("gpu_id", None)
        state.pop("gpu_res_", None)
        return state


    def __setstate__(self, state: dict):
        attr_renames = {
            "n_seeds": "n_ensembles",
            "sample_size": "max_points_per_centroid",
            "batch_size": "flat_search_batch_size",
        }
        for old_name, new_name in attr_renames.items():
            if old_name in state:
                state[new_name] = state.pop(old_name)

        self.__dict__.update(state)

        self.gpu_id = None
        self.gpu_res_ = None


    ########################################
    # helpers
    ########################################
    def _build_concat(self):
        self.ensemble_labels_ = list(self.cluster_centers_.keys())
        mats = [self.cluster_centers_[label] for label in self.ensemble_labels_]
        self.all_centroids_ = np.ascontiguousarray(np.vstack(mats))

        
    def _iter_batches(self, X: np.ndarray, batch_size: int):
        n = X.shape[0]
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            yield start, X[start:end]


    def _generate_faiss_flat_index(self, dim:int):
        if self.gpu_id is None:
            return faiss.IndexFlatIP(dim)

        if self.gpu_res_ is None:
            self.gpu_res_ = faiss.StandardGpuResources()

        cpu_index = faiss.IndexFlatIP(dim)
        index = faiss.index_cpu_to_gpu(self.gpu_res_, self.gpu_id, cpu_index)
        return index


    @classmethod
    def is_gpu_available(cls):
        try:
            n_gpus = faiss.get_num_gpus()
            gpu_available = n_gpus > 0
        except AttributeError:
            gpu_available = False

        return gpu_available


    def _validate_input_array(self, X: np.ndarray) -> np.ndarray:
        if not isinstance(X, np.ndarray):
            raise ValueError("X must be an instance of ndarray.")

        if self.copy:
            return np.ascontiguousarray(X, dtype=np.float32)

        if X.dtype != np.float32 or not X.flags.c_contiguous:
            raise ValueError("X must be of dtype float32 and contiguous.")

        return X

    
    def is_trained(self):
        if self.cluster_centers_ is None:
            return False
        
        return True
        

    ########################################
    # kmeans trainer functions
    ########################################
    def _faiss_kmeans(
        self,
        X: np.ndarray,
        n_clusters: int,
        max_points_per_centroid: int,
        seed: int,
        max_iter: int = 10,
        nredo: int = 1,
        init_centroids:np.ndarray=None
    ) -> np.ndarray:
        N, D = X.shape
        if N == 0:
            raise ValueError("X must not be an empty data. ")

        kmeans = faiss.Kmeans(
            D,
            n_clusters,
            niter=max_iter,
            nredo=nredo if init_centroids is None else 1,
            spherical=self.spherical,
            verbose=False,
            seed=seed,
            max_points_per_centroid=max_points_per_centroid,
            gpu=False if self.gpu_id is None else True,
        )
        kmeans.train(X, init_centroids=init_centroids)
        centroids = np.asarray(kmeans.centroids, dtype=np.float32, order="C")

        return centroids


    def train(self, X:np.ndarray, init_centroids_list:list=None):
        """
        Train K-means clusters.
        Args:
            X: Embeddings used to train the clusters.
            init_centroids_list: 
        """
        X = self._validate_input_array(X)

        cluster_centers_ = {}
        base_rng = np.random.RandomState(self.random_state)
        ensemble_seeds = base_rng.randint(0, self.max_seed, size=self.n_ensembles)
        # ensemble_seeds = base_rng.choice(self.max_seed, size=self.n_ensembles, replace=False)
        for ensemble_seed in tqdm(ensemble_seeds, desc="Calculating K-means centroids...", disable=self.tqdm_disable):
            ensemble_seed = int(ensemble_seed)
            random.seed(ensemble_seed)
            np.random.seed(ensemble_seed)

            init_centroids = None
            if init_centroids_list is not None and len(init_centroids_list) >= len(cluster_centers_):
                centroids_idx = min(len(cluster_centers_), len(init_centroids_list) - 1)
                init_centroids = init_centroids_list[centroids_idx]

            centroids = self._faiss_kmeans(
                X=X,
                n_clusters=self.n_clusters,
                max_points_per_centroid=self.max_points_per_centroid,
                seed=ensemble_seed,
                max_iter=self.max_iter,
                nredo=self.n_init,
                init_centroids=init_centroids
            )
        
            cluster_centers_[ensemble_seed] = centroids

        self.cluster_centers_ = cluster_centers_
        self._build_concat()


    def _assign_to_clusters(self, X:np.ndarray, centroids:np.ndarray, assign_margin: float | None, n_assignments: int | None) -> list[list[int]]:
        """
        Assign each vector to cluster(s) within one ensemble based on similarity.
        
        Args:
        Returns:
            X: Embeddings to assign to cluster(s).
            centroids: Cluster centroids within the ensemble.
            assign_margin: Maximum allowed similarity difference from the most similar centroid.
            n_assignments: Number of top-similar centroids to assign.
        """
        if centroids.dtype != np.float32:
            raise ValueError("centroids.dtype must be np.float32")
        if X.dtype != np.float32:
            raise ValueError("X.dtype must be np.float32")

        N, D = X.shape
        index = self._generate_faiss_flat_index(D)
        index.add(centroids)

        labels = np.empty(N, dtype=object)

        # prepare topk variable for `index.search`
        search_topk = self.n_clusters
        if n_assignments is not None and n_assignments < self.n_clusters:
            # Limit the number of labels to n_assignments
            search_topk = n_assignments

        for i, X_chunk in self._iter_batches(X, self.flat_search_batch_size):
            d_chunk, l_chunk = index.search(X_chunk, search_topk)

            for r in range(len(l_chunk)):
                labels_r = l_chunk[r]
                sims_r = d_chunk[r]
                if assign_margin is not None:
                    keep = sims_r >= (sims_r[0] - assign_margin)
                    labels_r = labels_r[keep]

                labels[i + r] = labels_r

        return list(labels)
    

    def assign(self, X:np.ndarray, assign_margin:float=0.1, n_assignments:int=None) -> list[dict[int, np.ndarray]]:
        """
        Assign cluster labels for each embedding data
        
        Args:
            X: Embeddings to assign ensemble and cluster label(s)
            assign_margin: Maximum allowed similarity difference from the most similar centroid
            n_assignments: Number of top-similar centroids to assign
        Returns:

        """
        X = self._validate_input_array(X)

        if n_assignments is not None and n_assignments > self.n_clusters:
            raise ValueError("n_assignments > n_clusters")
        if n_assignments is not None and n_assignments < 1:
            raise ValueError("n_assignments < 1")

        N = X.shape[0]
        assignments = np.empty(N, dtype=object)
        for i in range(N):
            assignments[i] = {}

        for ensemble_label, centroids in tqdm(
            self.cluster_centers_.items(),
            desc="Assigning embeddings to clusters...",
            disable=self.tqdm_disable,
        ):
            cluster_ids_per_vec  = self._assign_to_clusters(X, centroids, assign_margin, n_assignments)
            for i, cluster_ids in enumerate(cluster_ids_per_vec):
                assignments[i][ensemble_label] = cluster_ids

        return assignments


    def _choose_ensemble_by_mean_similarity(self, query: np.ndarray, n_probe: int) -> tuple[int, np.ndarray]:
        """
        Select the ensemble whose top-`n_probe` centroids have the highest
        mean similarity to the query, and return its label along with the
        similarity scores of all its centroids.

        Args: 
            query: Query embedding
            n_probe: Number of clusters to probe
        Returns:
            A tuple of (ensemble label, set of centroid labels).
        """
        k = min(n_probe, self.n_clusters)
        if k <= 0:
            raise ValueError("n_probe must be larger than 0")

        sims = self.all_centroids_.dot(query)
        sims = sims.reshape(len(self.ensemble_labels_), self.n_clusters)

        if k < self.n_clusters:
            top = np.partition(sims, self.n_clusters - k, axis=1)[:, self.n_clusters - k:]
        else:
            top = sims
        best_i = int(top.mean(axis=1).argmax())
        top_cluster_idxs = np.argpartition(-sims[best_i], n_probe - 1)[:n_probe]

        return self.ensemble_labels_[best_i], top_cluster_idxs


    def _choose_ensembles_by_similarity(self, query: np.ndarray, n_probe: int) -> list[tuple[int, list[int]]]:
        """
        Select the top-`n_probe` centroids across all ensembles by similarity
        and return them grouped by ensemble label.

        Args: 
            query: Query embedding
            n_probe: Number of clusters to probe
        Returns:
            A list of (ensemble label, set of centroid labels).
        """
        if n_probe <= 0:
            raise ValueError("n_probe must be larger than 0")

        sims = self.all_centroids_.dot(query)

        total = sims.shape[0]
        if n_probe < total:
            selected = np.argpartition(-sims, n_probe - 1)[:n_probe]
        else:
            selected = np.arange(total)

        labels = {}
        for row in selected:
            p = row // self.n_clusters
            cidx = row % self.n_clusters
            labels.setdefault(self.ensemble_labels_[p], set()).add(cidx)

        return list(labels.items())

    
    def search(self, 
               query:np.ndarray,
               n_probe: int = 1, 
               ensemble_selection_method: Literal[
                   "partition",
                   "global"
               ] | None = "partition",
    ) -> tuple[int, set[int]] | list[tuple[int, set[int]]]:
        """
        Find the best-matching ensemble label for `query` and return the indices of its
        top-`n_probe` nearest centroid labels within that ensemble label.

        Args:
            query: Query embedding
            n_probe: Number of clusters to probe
            ensemble_selection_method: Strategy for selecting/combining cluster search results across all ensembles.
        Returns:
            A tuple | list of (ensemble label, set of centroid labels).
        """

        if not (query.ndim == 1 or (query.ndim == 2 and (query.shape[0] == 1 or query.shape[1] == 1))):
            raise ValueError("")
        
        query = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        n_probe = min(n_probe, self.n_clusters)
        query = query.reshape(-1)

        if ensemble_selection_method == "global":
            return self._choose_ensembles_by_similarity(query, n_probe)
        else:
            best_ensemble_labels, top_cluster_ids = self._choose_ensemble_by_mean_similarity(query, n_probe)

        return best_ensemble_labels, set(top_cluster_ids)