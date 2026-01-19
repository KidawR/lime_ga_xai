import time

import numpy as np
import tensorflow as tf
from data.dataset import load_cifar10
from model.cnn import build_model
from xai_lime.lime_explainer import ImageLIME
from xai_lime.metrics import local_fidelity
from ga.genetic_optimizer import GeneticOptimizer


def run():
    """Основная функция эксперимента."""
    print("\n🔍 Шаг 1: Загрузка данных CIFAR-10...")
    x_train, y_train, x_test, y_test = load_cifar10()

    print(f"   ✓ Обучающая выборка: {x_train.shape}")
    print(f"   ✓ Тестовая выборка: {x_test.shape}")

    print("\n🧠 Шаг 2: Обучение CNN модели...")
    model = build_model()

    # Краткое обучение для демонстрации
    print("   Обучение модели (5 эпох)...")
    history = model.fit(
        x_train, y_train,
        epochs=5,
        validation_split=0.1,
        batch_size=32,
        verbose=1
    )

    # Оценка модели
    print("\n📊 Шаг 3: Оценка модели...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"   ✓ Точность на тестовых данных: {test_acc:.4f}")

    # Выбор изображения для объяснения
    image_idx = 0  # Можно изменить на другое изображение
    image = x_test[image_idx]
    true_label = y_test[image_idx]

    # Предсказание модели для выбранного изображения
    image_batch = np.expand_dims(image, axis=0)
    pred = model.predict(image_batch, verbose=0)
    pred_label = np.argmax(pred[0])
    pred_prob = np.max(pred[0])

    print(f"\n🖼️  Шаг 4: Анализ изображения {image_idx}...")
    print(f"   ✓ Истинная метка: {true_label}")
    print(f"   ✓ Предсказанная метка: {pred_label}")
    print(f"   ✓ Уверенность модели: {pred_prob:.4f}")

    # Базовые параметры LIME (значения по умолчанию из документации)
    baseline_params = {
        "num_samples": 1000,
        "kernel_width": 0.25,
        "num_features": 10
    }

    print(f"\n📋 Базовые параметры LIME:")
    for param, value in baseline_params.items():
        print(f"   {param:15} : {value}")



    # Запуск LIME с базовыми параметрами
    print("\n⚡ Запуск LIME с базовыми параметрами...")
    baseline_start_time = time.time()

    baseline_explainer = ImageLIME(
        num_samples=baseline_params["num_samples"],
        kernel_width=baseline_params["kernel_width"],
        num_features=baseline_params["num_features"]
    )

    baseline_exp, baseline_perturbed, baseline_outputs = baseline_explainer.explain(
        image, model
    )

    baseline_time = time.time() - baseline_start_time

    # Оценка качества базового объяснения
    baseline_fidelity = 0.0
    if hasattr(baseline_exp, 'local_exp') and baseline_exp.local_exp:
        baseline_label = list(baseline_exp.local_exp.keys())[0]
        baseline_fidelity = local_fidelity(baseline_exp, baseline_outputs, baseline_label)

    print(f"\n📊 Результаты стандартного LIME:")
    print(f"   ✓ Время выполнения: {baseline_time:.2f} сек")
    print(f"   ✓ Локальная верность: {baseline_fidelity:.4f}")



    # Функция приспособленности для генетического алгоритма
    def fitness(params):
        """
        Функция приспособленности для оценки параметров LIME.

        Аргументы:
            params: Словарь параметров LIME

        Возвращает:
            fitness_score: Оценка приспособленности (корреляция)
        """
        try:
            # Создание объяснителя LIME с текущими параметрами
            explainer = ImageLIME(
                num_samples=int(params["num_samples"]),
                kernel_width=float(params["kernel_width"]),
                num_features=int(params["num_features"])
            )

            # Генерация объяснения
            exp, perturbed, model_outputs = explainer.explain(image, model)

            # Проверка наличия объяснения
            if not hasattr(exp, 'local_exp') or not exp.local_exp:
                print("   ⚠️  Нет объяснения, приспособленность = 0.0")
                return 0.0

            # Получение метки для анализа
            label = list(exp.local_exp.keys())[0]

            # Вычисление локальной верности
            fidelity_score = local_fidelity(exp, model_outputs, label)

            # Проверка на NaN
            if np.isnan(fidelity_score):
                return 0.0

            print(f"   Параметры: samples={params['num_samples']}, "
                  f"width={params['kernel_width']:.3f}, "
                  f"features={params['num_features']} -> "
                  f"верность={fidelity_score:.4f}")

            return float(fidelity_score)

        except Exception as e:
            print(f"   ❌ Ошибка в fitness: {str(e)[:50]}...")
            return 0.0

    print("\n🧬 Шаг 5: Запуск генетического алгоритма...")
    print("   Оптимизация параметров LIME...")

    # Инициализация генетического алгоритма
    ga = GeneticOptimizer(
        population_size=15,  # Размер популяции
        generations=10,  # Количество поколений
        mutation_rate=0.25,  # Вероятность мутации
        elite_fraction=0.3  # Доля элиты
    )

    # Запуск оптимизации
    best_params = ga.optimize(fitness)

    print("\n✅ Шаг 6: Тестирование с лучшими параметрами...")

    # Создание объяснителя с лучшими параметрами
    final_explainer = ImageLIME(
        num_samples=int(best_params["num_samples"]),
        kernel_width=float(best_params["kernel_width"]),
        num_features=int(best_params["num_features"])
    )

    # Генерация финального объяснения
    final_exp, final_perturbed, final_outputs = final_explainer.explain(image, model)

    if hasattr(final_exp, 'local_exp') and final_exp.local_exp:
        final_label = list(final_exp.local_exp.keys())[0]
        final_fidelity = local_fidelity(final_exp, final_outputs, final_label)
        print(f"   ✓ Финальная локальная верность: {final_fidelity:.4f}")
    else:
        print("   ⚠️  Не удалось получить финальное объяснение")

    return best_params


if __name__ == '__main__':
    run()