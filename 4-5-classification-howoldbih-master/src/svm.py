import numpy as np


class LinearSVM:
    def __init__(
        self,
        learning_rate: float = 0.001,
        lambda_param: float = 0.01,
        n_iters: int = 1000
    ):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.n_iters):
            for i in range(n_samples):
                margin = y[i] * (X[i] @ self.w + self.b)
                # Изначальная функция L(w, b) = λ‖w‖² + 1 − yᵢ(w·xᵢ + b)
                if margin >= 1:
                    self.w -= self.learning_rate * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.learning_rate * (2 * self.lambda_param * self.w - y[i] * X[i])
                    self.b += self.learning_rate * y[i]

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Вычисляет значение решающей функции f(x) = w · x + b."""
        return X @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказывает метки классов {-1, +1} на основе знака решающей функции."""
        return np.where(self.decision_function(X) >= 0, 1, -1)
