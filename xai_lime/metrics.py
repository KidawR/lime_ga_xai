# Альтернативный файл metrics.py (упрощенный)
import numpy as np


def local_fidelity(explanation, model_outputs, label):
    """
    Упрощенная версия local_fidelity для быстрого тестирования.
    """
    try:
        if not hasattr(explanation, 'local_exp') or not explanation.local_exp:
            return 0.0

        if label not in explanation.local_exp:
            return 0.0

        # Получаем локальное объяснение
        local_exp = explanation.local_exp[label]

        if not local_exp:
            return 0.0

        # Простая метрика: сумма абсолютных значений весов
        total_weight = sum(abs(weight) for _, weight in local_exp)

        # Нормализуем (чем больше вес, тем лучше объяснение)
        normalized_weight = min(total_weight / 10.0, 1.0)

        return float(normalized_weight)

    except:
        return 0.0