import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree


def r_squared_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Вычисляет коэффициент детерминации (R²) для кластеризации.

    R² = (total_var - var_within) / total_var

    где total_var — суммарная дисперсия по всем признакам (np.var(X, axis=0).sum()),
        var_within — сумма дисперсий по кластерам (для каждого кластера np.var(X_k, axis=0).sum()).

    Параметры:
        X: матрица объектов (n_samples, n_features)
        labels: метки кластеров для каждого объекта

    Возвращает:
        Значение R² (чем ближе к 1 — тем лучше).
    """
    X = np.asarray(X)
    labels = np.asarray(labels)
    total_var = np.var(X, axis=0).sum()
    if total_var == 0:
        return 1.0 
    var_within = 0.0
    unique_labels = np.unique(labels)
    for label in unique_labels:
        cluster_points = X[labels == label]
        if len(cluster_points) > 0:
            var_within += np.var(cluster_points, axis=0).sum()
    return (total_var - var_within) / total_var


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Вычисляет средний коэффициент силуэта.

    Для каждого объекта i:
        a(i) — среднее расстояние до объектов своего кластера
        b(i) — минимальное среднее расстояние до объектов другого кластера
        s(i) = (b(i) - a(i)) / max(a(i), b(i))

    Параметры:
        X: матрица объектов (n_samples, n_features)
        labels: метки кластеров для каждого объекта

    Возвращает:
        Среднее значение силуэта по всем объектам (от -1 до 1).
    """
    X = np.asarray(X)
    labels = np.asarray(labels)
    n_samples = len(X)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters == 1:
        return 0.0
    
    from scipy.spatial.distance import pdist, squareform
    dist_matrix = squareform(pdist(X))
    
    silhouettes = []
    for i in range(n_samples):
        label_i = labels[i]
        cluster_i = X[labels == label_i]
        if len(cluster_i) == 1:
            silhouettes.append(0.0)
            continue
        
        # a(i)
        same_cluster = (labels == label_i) & (np.arange(n_samples) != i)
        if np.sum(same_cluster) > 0:
            a_i = np.mean(dist_matrix[i, same_cluster])
        else:
            a_i = 0.0
        
        # b(i)
        b_i = float('inf')
        for label in unique_labels:
            if label != label_i:
                cluster_j = X[labels == label]
                if len(cluster_j) > 0:
                    mean_dist = np.mean(dist_matrix[i, labels == label])
                    b_i = min(b_i, mean_dist)
        
        if b_i == float('inf'):
            silhouettes.append(0.0)
        else:
            s_i = (b_i - a_i) / max(a_i, b_i)
            silhouettes.append(s_i)
    
    return float(np.mean(silhouettes))


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Вычисляет индекс Данна.

    Dunn = min(inter-cluster distance) / max(intra-cluster diameter)

    где inter-cluster distance — минимальное расстояние между объектами
        из разных кластеров,
        intra-cluster diameter — максимальное расстояние между объектами
        внутри одного кластера.

    Параметры:
        X: матрица объектов (n_samples, n_features)
        labels: метки кластеров для каждого объекта

    Возвращает:
        Значение индекса Данна (> 0, чем больше — тем лучше).
    """
    X = np.asarray(X)
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters == 1:
        return 0.0
    
    # Вычислить intra-cluster diameters
    max_diam = 0.0
    for label in unique_labels:
        cluster_points = X[labels == label]
        if len(cluster_points) > 1:
            from scipy.spatial.distance import pdist
            diam = np.max(pdist(cluster_points))
            max_diam = max(max_diam, diam)
    
    # Вычислить min inter-cluster distance
    min_inter = float('inf')
    for i in range(n_clusters):
        for j in range(i+1, n_clusters):
            cluster_i = X[labels == unique_labels[i]]
            cluster_j = X[labels == unique_labels[j]]
            dists = []
            for p in cluster_i:
                for q in cluster_j:
                    dists.append(np.linalg.norm(p - q))
            min_inter = min(min_inter, min(dists))
    
    if max_diam == 0:
        return float('inf')
    return min_inter / max_diam


def davies_bouldin_index(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Вычисляет индекс Девиса-Болдина.

    DBI = (1/k) * Σ max_{j≠i} (s_i + s_j) / d(c_i, c_j)

    где s_i — средний разброс кластера i (среднее расстояние от точек до центроида),
        d(c_i, c_j) — расстояние между центроидами кластеров i и j,
        k — количество кластеров.

    Параметры:
        X: матрица объектов (n_samples, n_features)
        labels: метки кластеров для каждого объекта

    Возвращает:
        Значение DBI (≥ 0, чем меньше — тем лучше).
    """
    X = np.asarray(X)
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters == 1:
        return 0.0
    
    # Вычислить центроиды и разбросы
    centroids = []
    scatters = []
    for label in unique_labels:
        cluster_points = X[labels == label]
        centroid = np.mean(cluster_points, axis=0)
        centroids.append(centroid)
        if len(cluster_points) > 1:
            scatter = np.mean([np.linalg.norm(p - centroid) for p in cluster_points])
        else:
            scatter = 0.0
        scatters.append(scatter)
    
    centroids = np.array(centroids)
    
    # Вычислить DBI
    dbi_sum = 0.0
    for i in range(n_clusters):
        max_ratio = 0.0
        for j in range(n_clusters):
            if i != j:
                dist_cent = np.linalg.norm(centroids[i] - centroids[j])
                if dist_cent > 0:
                    ratio = (scatters[i] + scatters[j]) / dist_cent
                    max_ratio = max(max_ratio, ratio)
        dbi_sum += max_ratio
    
    return dbi_sum / n_clusters


def dbcv_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Вычисляет индекс валидности по плотности кластеризации (DBCV).

    Алгоритм:
    1. Для каждой точки вычислить core distance
       (расстояние до d-го ближайшего соседа внутри кластера, d = n_features).
    2. Построить граф взаимной достижимости:
       mrd(a, b) = max(core_dist(a), core_dist(b), dist(a, b)).
    3. Для каждого кластера построить минимальное остовное дерево (MST)
       по взаимной достижимости и определить внутреннюю плотность
       (density sparseness — максимальный вес ребра в MST кластера).
    4. Для каждой пары кластеров определить плотность разделения
       (density separation — минимальная взаимная достижимость между кластерами).
    5. Для каждого кластера вычислить:
       VC(i) = min_{j≠i} (DSep(i,j) - DSpc(i)) / max(DSep(i,j), DSpc(i))
    6. DBCV = взвешенное среднее VC(i) по размерам кластеров.

    Параметры:
        X: матрица объектов (n_samples, n_features)
        labels: метки кластеров для каждого объекта

    Возвращает:
        Значение DBCV (от -1 до 1, чем больше — тем лучше).
    """
    X = np.asarray(X)
    labels = np.asarray(labels)
    n_samples, n_features = X.shape
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters == 1:
        return 0.0
    
    # Вычислить core distances для каждого кластера
    core_dists = np.full(n_samples, np.inf)
    for label in unique_labels:
        cluster_mask = labels == label
        cluster_points = X[cluster_mask]
        n_cluster = len(cluster_points)
        if n_cluster > 1:
            dist_matrix_cluster = squareform(pdist(cluster_points))
            d = min(n_features, n_cluster - 1)
            if d >= n_cluster:
                # Если кластер маленький
                core_dists[cluster_mask] = np.max(dist_matrix_cluster)
            else:
                # Для каждой точки, d-й ближайший сосед
                core_values = []
                for i in range(n_cluster):
                    sorted_dists = np.sort(dist_matrix_cluster[i])
                    core_values.append(sorted_dists[d])
                core_dists[cluster_mask] = core_values
    
    # Теперь вычислить density sparseness для каждого кластера
    density_sparseness = []
    for label in unique_labels:
        cluster_mask = labels == label
        cluster_points = X[cluster_mask]
        n_cluster = len(cluster_points)
        if n_cluster <= 1:
            density_sparseness.append(0.0)
            continue
        dist_matrix = squareform(pdist(cluster_points))
        mrd_matrix = np.maximum.outer(core_dists[cluster_mask], core_dists[cluster_mask])
        mrd_matrix = np.maximum(mrd_matrix, dist_matrix)
        mst = minimum_spanning_tree(mrd_matrix)
        max_edge = np.max(mst.data) if len(mst.data) > 0 else 0.0
        density_sparseness.append(max_edge)
    
    # Теперь density separation между кластерами
    density_separation = np.full((n_clusters, n_clusters), np.inf)
    for i in range(n_clusters):
        for j in range(i+1, n_clusters):
            mask_i = labels == unique_labels[i]
            mask_j = labels == unique_labels[j]
            points_i = X[mask_i]
            points_j = X[mask_j]
            min_mrd = np.inf
            for p in points_i:
                for q in points_j:
                    dist = np.linalg.norm(p - q)
                    core_p = core_dists[mask_i][np.argmin(np.sum((points_i - p)**2, axis=1))]
                    core_q = core_dists[mask_j][np.argmin(np.sum((points_j - q)**2, axis=1))]
                    mrd = max(core_p, core_q, dist)
                    min_mrd = min(min_mrd, mrd)
            density_separation[i, j] = min_mrd
            density_separation[j, i] = min_mrd
    
    # Теперь VC для каждого кластера
    vc = []
    cluster_sizes = [np.sum(labels == label) for label in unique_labels]
    for i in range(n_clusters):
        max_vc = -np.inf
        for j in range(n_clusters):
            if i != j:
                dsep = density_separation[min(i,j), max(i,j)]
                dspc_i = density_sparseness[i]
                if dsep == np.inf:
                    vc_val = -1.0
                else:
                    vc_val = (dsep - dspc_i) / max(dsep, dspc_i)
                max_vc = max(max_vc, vc_val)
        vc.append(max_vc)
    
    # DBCV = взвешенное среднее
    total_samples = sum(cluster_sizes)
    dbcv = sum(size / total_samples * v for size, v in zip(cluster_sizes, vc))
    return dbcv
