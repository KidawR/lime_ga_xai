import random
import copy
import numpy as np


class GeneticOptimizer:
    def __init__(
            self,
            population_size=20,
            generations=15,
            mutation_rate=0.2,
            elite_fraction=0.2
    ):
        """
        Инициализация оптимизатора генетическим алгоритмом.

        Аргументы:
            population_size: Количество особей в популяции
            generations: Количество поколений для эволюции
            mutation_rate: Вероятность мутации
            elite_fraction: Доля лучших особей для сохранения
        """
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elite_fraction = elite_fraction

    def _random_individual(self):
        """Генерация случайной особи (набора параметров)."""
        return {
            "num_samples": random.randint(500, 2000),
            "num_features": random.randint(5, 50),
            "kernel_width": random.uniform(0.1, 5.0),
        }

    def _mutate(self, individual):
        """Применение мутации к особи."""
        ind = copy.deepcopy(individual)

        if random.random() < self.mutation_rate:
            ind["num_samples"] = max(
                100,
                min(5000, ind["num_samples"] + random.randint(-200, 200))
            )

        if random.random() < self.mutation_rate:
            ind["num_features"] = max(
                2,
                min(100, ind["num_features"] + random.randint(-5, 5))
            )

        if random.random() < self.mutation_rate:
            ind["kernel_width"] = max(
                0.01,
                min(10.0, ind["kernel_width"] + random.uniform(-0.5, 0.5))
            )

        return ind

    def _crossover(self, p1, p2):
        """Выполнение скрещивания между двумя родителями."""
        child = {}
        for key in p1:
            if random.random() < 0.5:
                child[key] = p1[key]
            else:
                child[key] = p2[key]
        return child

    def optimize(self, fitness_fn):
        """
        Запуск оптимизации генетическим алгоритмом.

        Аргументы:
            fitness_fn: Функция приспособленности для оценки особей

        Возвращает:
            best_individual: Найденный лучший набор параметров
        """
        # Инициализация популяции
        population = [self._random_individual()
                      for _ in range(self.population_size)]

        best_fitness_history = []

        for gen in range(self.generations):
            print(f"\nПоколение {gen + 1}/{self.generations}")

            # Оценка приспособленности для всех особей
            scores = []
            for i, ind in enumerate(population):
                fitness = fitness_fn(ind)
                scores.append((ind, fitness))
                if i % 5 == 0:  # Вывод прогресса
                    print(f"  Особь {i + 1}: приспособленность = {fitness:.4f}")

            # Сортировка по приспособленности (чем выше, тем лучше)
            scores.sort(key=lambda x: x[1], reverse=True)

            # Отслеживание лучшей приспособленности
            best_fitness = scores[0][1]
            best_fitness_history.append(best_fitness)
            print(f"  Лучшая приспособленность: {best_fitness:.4f}")

            # Выбор элиты
            elite_count = max(2, int(self.population_size * self.elite_fraction))
            elites = [copy.deepcopy(scores[i][0]) for i in range(elite_count)]

            # Создание новой популяции
            new_population = elites.copy()

            # Генерация потомства через скрещивание и мутацию
            while len(new_population) < self.population_size:
                # Выбор родителей из элиты с использованием турнирной селекции
                tournament_size = max(2, elite_count // 2)
                p1 = random.choice(elites[:tournament_size])
                p2 = random.choice(elites[:tournament_size])

                # Создание потомка
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                new_population.append(child)

            population = new_population

        # Возврат лучшей найденной особи
        final_scores = [(ind, fitness_fn(ind)) for ind in population]
        best_individual = max(final_scores, key=lambda x: x[1])[0]

        return best_individual