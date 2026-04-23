import numpy as np
from typing import Union, Optional, Tuple


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Вычисляет матрицу неточностей (confusion matrix).

    Параметры:
        y_true: истинные метки классов
        y_pred: предсказанные метки классов

    Возвращает:
        Матрица размера (n_classes, n_classes), где элемент [i, j] —
        количество объектов класса i, предсказанных как класс j.
        Классы упорядочены по возрастанию.
    """
    classes = np.unique(np.concatenate([y_true, y_pred]))
    classes.sort()
    n_classes = len(classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for i, true_cls in enumerate(classes):
        for j, pred_cls in enumerate(classes):
            cm[i, j] = np.sum((y_true == true_cls) & (y_pred == pred_cls))
    return cm


def precision_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: Optional[str] = 'macro'
) -> Union[float, np.ndarray]:
    """
    Вычисляет точность (precision).

    Precision = TP / (TP + FP)

    При делении на ноль (класс не предсказан ни разу) precision = 0.

    Параметры:
        y_true: истинные метки классов
        y_pred: предсказанные метки классов
        average:
            'macro' — усреднение по классам (возвращает float)
            None — значение для каждого класса (возвращает np.ndarray)

    Возвращает:
        Значение точности.
    """
    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]
    precisions = np.zeros(n_classes)
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        if tp + fp == 0:
            precisions[i] = 0.0
        else:
            precisions[i] = tp / (tp + fp)
    if average == 'macro':
        return float(np.mean(precisions))
    elif average is None:
        return precisions
    else:
        raise ValueError("average must be 'macro' or None")


def recall_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: Optional[str] = 'macro'
) -> Union[float, np.ndarray]:
    """
    Вычисляет полноту (recall).

    Recall = TP / (TP + FN)

    При делении на ноль (класс отсутствует в y_true) recall = 0.

    Параметры:
        y_true: истинные метки классов
        y_pred: предсказанные метки классов
        average:
            'macro' — усреднение по классам (возвращает float)
            None — значение для каждого класса (возвращает np.ndarray)

    Возвращает:
        Значение полноты.
    """
    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]
    recalls = np.zeros(n_classes)
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        if tp + fn == 0:
            recalls[i] = 0.0
        else:
            recalls[i] = tp / (tp + fn)
    if average == 'macro':
        return float(np.mean(recalls))
    elif average is None:
        return recalls
    else:
        raise ValueError("average must be 'macro' or None")


def f1_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: Optional[str] = 'macro'
) -> Union[float, np.ndarray]:
    """
    Вычисляет F1-меру.

    F1 = 2 * (precision * recall) / (precision + recall)

    При делении на ноль (precision + recall = 0) F1 = 0.

    Параметры:
        y_true: истинные метки классов
        y_pred: предсказанные метки классов
        average:
            'macro' — усреднение по классам (возвращает float)
            None — значение для каждого класса (возвращает np.ndarray)

    Возвращает:
        Значение F1-меры.
    """
    p = precision_score(y_true, y_pred, average=None)
    r = recall_score(y_true, y_pred, average=None)
    p = np.asarray(p)
    r = np.asarray(r)
    denom = p + r
    f1 = np.where(denom > 0, 2 * p * r / denom, 0.0)
    if average == 'macro':
        return float(np.mean(f1))
    elif average is None:
        return f1
    else:
        raise ValueError("average must be 'macro' or None")


def roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Вычисляет ROC-кривую для бинарной классификации.

    Алгоритм:
    1. Отсортировать объекты по убыванию y_scores.
    2. Пройти по порогам, на каждом шаге вычисляя FPR и TPR.
    3. Вернуть массивы (FPR, TPR, thresholds), отсортированные
       по возрастанию FPR. Первая точка — (0, 0), последняя — (1, 1).

    Параметры:
        y_true: истинные бинарные метки (0 или 1)
        y_scores: оценки принадлежности к положительному классу

    Возвращает:
        (fpr, tpr, thresholds) — кортеж из трёх массивов.
    """
    # Убедимся, что y_true бинарный
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    
    # Получить уникальные thresholds
    thresholds = np.unique(y_scores)
    thresholds = np.sort(thresholds)[::-1]  # убывающий порядок
    
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    
    fpr_list = [0.0]
    tpr_list = [0.0]
    thresh_list = [thresholds[0] + 1e-6]  # чуть выше максимального
    
    for thresh in thresholds:
        y_pred = (y_scores >= thresh).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        tpr = tp / n_pos if n_pos > 0 else 0.0
        fpr = fp / n_neg if n_neg > 0 else 0.0
        fpr_list.append(fpr)
        tpr_list.append(tpr)
        thresh_list.append(thresh)
    
    # Добавить точку (1,1)
    fpr_list.append(1.0)
    tpr_list.append(1.0)
    thresh_list.append(thresholds[-1] - 1e-6)  # чуть ниже минимального
    
    fpr = np.array(fpr_list)
    tpr = np.array(tpr_list)
    thresholds_out = np.array(thresh_list)
    
    # Сортировать по возрастанию fpr
    sort_idx = np.argsort(fpr)
    fpr = fpr[sort_idx]
    tpr = tpr[sort_idx]
    thresholds_out = thresholds_out[sort_idx]
    
    return fpr, tpr, thresholds_out


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Вычисляет среднеквадратичную ошибку.

    MSE = (1/n) * Σ(y_true_i - y_pred_i)²

    Параметры:
        y_true: истинные значения
        y_pred: предсказанные значения

    Возвращает:
        Значение MSE.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def cross_val_score(
    model,
    X: np.ndarray,
    y: np.ndarray,
    k_folds: int = 5,
    metric_fn=None
) -> np.ndarray:
    """
    Выполняет K-fold кросс-валидацию.

    Данные разбиваются на k_folds непересекающихся частей (фолдов).
    На каждой итерации один фолд используется для тестирования,
    остальные — для обучения. Модель обучается заново на каждой итерации.

    Параметры:
        model: модель с методами fit(X, y) и predict(X)
        X: матрица признаков (n_samples, n_features)
        y: вектор меток (n_samples,)
        k_folds: количество фолдов
        metric_fn: функция оценки metric_fn(y_true, y_pred) -> float.
                   Если None — используется accuracy (доля верных ответов).

    Возвращает:
        Массив из k_folds значений метрики (по одному на каждый фолд).
    """
    n_samples = len(X)
    fold_size = n_samples // k_folds
    scores = []
    
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    for i in range(k_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < k_folds - 1 else n_samples
        test_indices = indices[start:end]
        train_indices = np.concatenate([indices[:start], indices[end:]])
        
        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]
        
        model_copy = model.__class__(**model.get_params())  # копируем модель
        model_copy.fit(X_train, y_train)
        y_pred = model_copy.predict(X_test)
        
        if metric_fn is None:
            score = np.mean(y_test == y_pred)
        else:
            score = metric_fn(y_test, y_pred)
        scores.append(score)
    
    return np.array(scores)
