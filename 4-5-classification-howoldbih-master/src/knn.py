import numpy as np
from typing import Callable, Optional


def euclidean_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Вычисляет евклидово расстояние между двумя векторами."""
    return float(np.sqrt(np.sum((x - y) ** 2)))


def manhattan_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Вычисляет манхэттенское расстояние между двумя векторами."""
    return float(np.sum(np.abs(x - y)))


class KNNClassifier:
    def __init__(
        self,
        k: int = 3,
        metric: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
        weights: str = 'uniform'
    ):
        self.k = k
        self.metric = metric if metric is not None else euclidean_distance
        self.weights = weights
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X_train = X
        self.y_train = y

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.y_train is None:
            return np.array([])

        predictions = []
        for x in X:
            distances = np.array([self.metric(x, x_train) for x_train in self.X_train])
            k_indices = np.argsort(distances)[:self.k]
            k_labels = self.y_train[k_indices]
            k_distances = distances[k_indices]

            if self.weights == 'distance':
                class_weights = {}
                for label, dist in zip(k_labels, k_distances):
                    w = 1.0 / dist if dist > 0 else 1e10
                    class_weights[label] = class_weights.get(label, 0.0) + w
                predictions.append(max(class_weights, key=class_weights.get))
            else:
                counts = {}
                for label in k_labels:
                    counts[label] = counts.get(label, 0) + 1
                predictions.append(max(counts, key=counts.get))

        return np.array(predictions)
