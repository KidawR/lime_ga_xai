#!/usr/bin/env python3
"""
LIME-GA-XAI: Оптимизация параметров LIME с использованием генетического алгоритма
"""

import sys
import os

# Добавление корня проекта в путь Python
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from experiments.run_experiment import run

if __name__ == '__main__':
    print("=" * 60)
    print("LIME-GA-XAI: Оптимизация параметров LIME")
    print("с использованием генетического алгоритма")
    print("=" * 60)

    try:
        best_params = run()

        print("\n" + "=" * 60)
        print("ОПТИМИЗАЦИЯ ЗАВЕРШЕНА!")
        print("=" * 60)
        print("\nЛучшие параметры LIME:")
        print("-" * 40)
        for param, value in best_params.items():
            print(f"{param:15} : {value}")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Ошибка во время выполнения: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)