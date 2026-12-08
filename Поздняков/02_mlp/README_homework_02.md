# Домашняя работа 2: полносвязная сеть для классификации изображений

Решены все 8 пунктов раздела «Самостоятельная работа» из `02_practice_MLP.ipynb`.

## Что сделано

- MLP из четырёх `nn.Linear` (три скрытых слоя 512 → 256 → 128), LayerNorm, GELU и Dropout; свёрточных слоёв нет.
- Обучение и оценка на [CIFAR-10](https://docs.pytorch.org/vision/master/generated/torchvision.datasets.CIFAR10.html) и [GTSRB](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.GTSRB.html) — дорожных знаках.
- Train/val разбиты в отношении 80/20; тестовые выборки использованы только для итоговой проверки. В GTSRB кадры одной серии целиком оставлены в одной части, чтобы близкие кадры не попадали одновременно в train и val.
- Для каждой эпохи вычислены loss, accuracy и macro F1 на train и val; лучшие веса выбраны по минимальному val loss. Посчитано число обучаемых параметров, сохранены графики и confusion matrix на test.

## Итоги (seed 42, CPU, до 12 эпох)

| Датасет | Train / val / test | Параметры | Лучшая эпоха | Test accuracy | Test macro F1 | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR10 | 40000 / 10000 / 10000 | 1,740,426 | 10 | 55.38% | 0.552 | 1.295 |
| GTSRB | 21360 / 5280 / 12630 | 1,744,683 | 10 | 77.13% | 0.688 | 0.928 |

`val` выбран по минимуму loss. У GTSRB условия test отличаются от train/val, поэтому test accuracy ниже, чем validation accuracy. У CIFAR-10 к концу обучения заметно переобучение; это ограничение MLP без свёрток.

## Файлы

- `cv_homework_02.py` — полный код обучения и оценки;
- `02_homework_solution.ipynb` — пояснения и результаты;
- `results/<датасет>/metrics.json` — история обучения и итоговые метрики;
- `results/<датасет>/learning_curves.png` — графики loss, accuracy, macro F1;
- `results/<датасет>/test_confusion.csv` — матрица ошибок;
- `results/<датасет>/best_model.pth` — веса лучшей модели.

## Повторный запуск

Текущая `.venv` проекта не содержит PyTorch. В PyCharm установите зависимости в выбранный интерпретатор (или выберите системный Python, в котором они уже есть).

```bash
python -m pip install -r requirements_02.txt
python cv_homework_02.py --dataset both --data-root ./data --output-root ./results
```

При отсутствии данных `torchvision` скачает их автоматически. Если в `data/` лежат `cifar_train.parquet` и `cifar_test.parquet` из [зеркала Университета Торонто](https://huggingface.co/datasets/uoft-cs/cifar10/tree/main/plain_text), скрипт использует их вместо архива CIFAR-10. Для GTSRB требуется загрузка через `torchvision`. Зависимости `pyarrow` нужны только для чтения Parquet.
