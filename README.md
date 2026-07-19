# Lead Prioritization решение

Решение ранжирует обращения по вероятности целевого действия в следующие пять
дней. Лучшая корректно отправленная версия получила **Daily AP 0.73026** и
**Average Precision 0.73163**

## История шести отправок

| № | Что проверялось | Daily AP | Average Precision |
|---:|---|---:|---:|
| 1 | CatBoost и циклические `sin/cos`-признаки времени | 0.51534 | 0.51474 |
| 2 | Подбор параметров CatBoost с Optuna | 0.53707 | 0.53685 |
| 3 | Расширенные безопасные агрегаты из `events.csv` | 0.68066 | 0.67870 |
| 4 | Ансамбль CatBoost разной глубины | 0.70401 | 0.70223 |
| 5 | Простые context counts и blend с предыдущей моделью | 0.72214 | 0.72072 |
| **6** | **Одна production-модель: context counts + context interactions** | **0.73026** | **0.73163** |

В репозитории воспроизводится эксперимент №6

После шестой отправки локально был проверен Ordered boosting: Daily AP
`0.73268` против `0.72514` у Plain на той же валидации. Корректной оценки на
hidden test нет: последняя попытка была случайно потрачена на пустой файл.

## Быстрый запуск

Исходные `train.csv`, `test.csv` и `events.csv`
нужно положить в `data/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Повторить временную валидацию:

```bash
python scripts/validate_walk_forward.py --data-dir data
```

Обучить финальную модель и получить предсказания:

```bash
python scripts/train_final_model.py \
  --data-dir data \
  --output submission_reproduced.csv
```

Пошаговый сценарий с той же таблицей экспериментов находится в
[`solution.ipynb`](solution.ipynb).

## Архитектура проекта

```text
final_solution/
├── solution.ipynb
├── submission.csv
├── requirements.txt
├── scripts/
│   ├── train_final_model.py          # финальное обучение и submission
│   └── validate_walk_forward.py      # основная временная валидация
├── experiments/
│   ├── run_feature_ablation.py       # сравнение слоёв признаков
│   └── run_model_experiment.py       # сравнение конфигураций модели
└── src/lead_prioritization/
    ├── config.py                     # seed и параметры CatBoost
    ├── data.py                       # чтение данных и сборка датасета
    ├── features.py                   # табличные и event-признаки
    ├── context_features.py           # context interactions
    ├── model.py                      # подготовка категорий и CatBoost
    ├── validation.py                 # daily walk-forward
    └── pipeline.py                   # сценарии validate/train
```

Поток выполнения:

```text
CSV → DatasetRepository → FeatureDatasetBuilder → LeadPriorityModel
                                            ├── DailyWalkForwardValidator
                                            └── submission.csv
```

## Валидация

Основная метрика усредняет AP по дням, поэтому для выбора решения использовано
расширяющееся временное окно на последних семи днях train. Для каждого дня
`d` модель видит только строки с `assignment_date < d`, после чего AP считается
на строках дня `d`. Полученные значения:

| Дата | Daily AP |
|---|---:|
| 2026-04-16 | 0.69859 |
| 2026-04-17 | 0.73117 |
| 2026-04-18 | 0.71328 |
| 2026-04-19 | 0.78356 |
| 2026-04-20 | 0.70225 |
| 2026-04-21 | 0.69617 |
| 2026-04-22 | 0.75098 |
| **Среднее** | **0.72514** |

Локальная оценка оказалась близка к hidden Daily AP `0.73026`

## Feature engineering и защита от лика данных

Итоговый набор содержит 394 признака:

- исходные признаки назначения, пользователя, объявления и истории обращений;
- `sin/cos` для часа и дня недели;
- интенсивности активности в непересекающихся частях окон и ускорения;
- отношения этапов воронки с устойчивым знаменателем;
- pre-assignment event counts, recency, span, decay и интервалы между событиями;
- последовательности последних событий и сессионные признаки;
- частоты `ctx_seq`, `src_slot`, а также `event_type × ctx_seq`;
- первый, последний и наиболее частый контекст, entropy и частота переключений.

До любых event-агрегатов выполняется фильтр
`event_ts < assignment_ts`

## Пропуски, категории и редкие значения

- Числовые `NaN` передаются в CatBoost: нулевая recency не подставляется,
  поскольку означала бы событие непосредственно перед назначением.
- Счётчики заполняются нулём только когда отсутствие действительно означает
  отсутствие событий.
- Категориальные пропуски заменяются отдельным значением `__MISSING__`.
- Категории передаются в CatBoost напрямую. Отдельное объединение редких
  категорий не применялось: кардинальности невысоки, а CatBoost сам строит
  регуляризованные статистики категорий.

## Финальная модель

```text
CatBoostClassifier(
    iterations=1044,
    learning_rate=0.04,
    depth=5,
    l2_leaf_reg=8.0,
    random_strength=1.5,
    bootstrap_type="Bernoulli",
    subsample=0.75,
    loss_function="Logloss",
    eval_metric="PRAUC",
    random_seed=42,
)
```

В `score` записывается вероятность класса 1. Дополнительная калибровка или
преобразование в дневные ранги не выполняются.

## Как повторять контролируемые эксперименты

Сравнить слои признаков при фиксированной модели:

```bash
python experiments/run_feature_ablation.py table_only --data-dir data
python experiments/run_feature_ablation.py basic_events --data-dir data
python experiments/run_feature_ablation.py advanced_events --data-dir data
python experiments/run_feature_ablation.py context_counts --data-dir data
python experiments/run_feature_ablation.py final_context_interactions --data-dir data
```

Сравнить модельные конфигурации при фиксированных финальных признаках:

```bash
python experiments/run_model_experiment.py selected_plain --data-dir data
python experiments/run_model_experiment.py strong_regularization --data-dir data
python experiments/run_model_experiment.py ordered_boosting --data-dir data
```

Результаты сохраняются в `artifacts/*.json`

