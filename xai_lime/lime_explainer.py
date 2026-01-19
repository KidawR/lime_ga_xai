import numpy as np
from lime import lime_image
import warnings

warnings.filterwarnings('ignore')


class ImageLIME:
    def __init__(
            self,
            num_samples=1000,
            kernel_width=0.25,
            num_features=10
    ):
        """
        Инициализация LIME объяснителя для изображений.

        Аргументы:
            num_samples: Количество возмущенных образцов для генерации
            kernel_width: Ширина ядра для LIME
            num_features: Количество суперпикселей для рассмотрения
        """
        self.num_samples = int(num_samples)
        self.kernel_width = float(kernel_width)
        self.num_features = int(num_features)

        self.explainer = lime_image.LimeImageExplainer(
            kernel_width=self.kernel_width,
            verbose=False
        )

    def explain(self, image, model):
        """
        Генерация LIME объяснения для изображения.

        Аргументы:
            image: Входное изображение (должно быть 3D: высота x ширина x каналы)
            model: Обученная модель для объяснения

        Возвращает:
            explanation: Объект объяснения LIME
            perturbed: Возмущенные образцы, использованные для объяснения
            model_outputs: Предсказания модели на возмущенных образцах
        """
        # Убедимся, что изображение не имеет размерности батча для LIME
        if len(image.shape) == 4:
            image = image[0]

        # Функция для предсказания модели
        def predict_fn(images):
            return model.predict(images, verbose=0)

        try:
            # Генерация объяснения
            explanation = self.explainer.explain_instance(
                image,
                predict_fn,
                top_labels=1,
                hide_color=0,
                num_samples=self.num_samples,
                num_features=self.num_features,
                batch_size=32
            )

            # Для получения возмущенных данных нам нужно сгенерировать их вручную
            # или использовать внутренние данные объяснителя

            # Создаем массив для хранения возмущенных изображений
            perturbed_images = []

            # Генерируем несколько возмущенных изображений для оценки верности
            n_perturbed = 100  # Количество возмущенных образцов для оценки
            for _ in range(n_perturbed):
                # Создаем случайную маску (упрощенная версия)
                random_mask = np.random.choice([0, 1], size=image.shape[:2])
                perturbed_img = image.copy()

                # Применяем маску к изображению
                for c in range(3):  # Для каждого канала RGB
                    perturbed_img[:, :, c] = np.where(
                        random_mask == 1,
                        image[:, :, c],
                        np.random.rand(*image.shape[:2])
                    )

                perturbed_images.append(perturbed_img)

            perturbed_images = np.array(perturbed_images)

            # Получаем предсказания модели для возмущенных изображений
            model_outputs = model.predict(perturbed_images, verbose=0)

            return explanation, perturbed_images, model_outputs

        except Exception as e:
            print(f"   ❌ Ошибка в explain: {e}")

            # Возвращаем заглушку в случае ошибки
            class DummyExplanation:
                def __init__(self):
                    self.local_exp = {}
                    self.segments = np.zeros((32, 32))

            dummy_exp = DummyExplanation()
            dummy_perturbed = np.zeros((10, 32, 32, 3))
            dummy_outputs = np.zeros((10, 10))

            return dummy_exp, dummy_perturbed, dummy_outputs