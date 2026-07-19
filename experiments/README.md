# Экспериментальные запуски

Эти скрипты отделены от финального обучения: они меняют ровно один слой фичей и
используют ту же семидневную walk-forward-валидацию.

## Feature ablation

```bash
python experiments/run_feature_ablation.py FEATURE_SET --data-dir data
```

Доступные наборы идут от простого к финальному:

- `table_only` — только исходная таблица и производные табличные признаки;
- `basic_events` — базовые агрегаты событий;
- `advanced_events` — recency, decay, последовательности и сессии;
- `context_counts` — дополнительные частоты `ctx_seq` и `src_slot`;
- `final_context_interactions` — выбранные `event_type × ctx_seq` и признаки
  структуры контекста.

## Model comparison

```bash
python experiments/run_model_experiment.py MODEL_CONFIG --data-dir data
```

- `selected_plain` — финальная отправленная конфигурация;
- `strong_regularization` — контроль более простой модели;
- `ordered_boosting` — локально перспективный вариант без hidden-test оценки.

JSON с метриками записывается в `artifacts/`. Таблица шести фактических
отправок находится в начале `solution.ipynb` и `README.md`; эти ablation-запуски
нужны для воспроизводимого анализа прошлых экспериментов
