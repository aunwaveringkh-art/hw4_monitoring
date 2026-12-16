# ДЗ 4 — Система мониторинга ML-модели

## Стек
- CatBoost — модель классификации
- Evidently 0.7.x — обнаружение дрейфа
- Prometheus 3.17.0 — сбор метрик и алертинг

## Результаты и выводы

| № | Этап / Пункт ДЗ | Что сделано | Фактический результат | Вывод / интерпретация |
|---|-----------------|-------------|------------------------|------------------------|
| 1 | **Датасет** | Загружен `sklearn.datasets.fetch_openml("credit-g")` | 1000 объектов, целевая `class` (good/bad), чувствительный признак — пол (из `personal_status`) | Данные подходят для бинарной классификации и анализа fairness |
| 2 | **Обучение модели** | CatBoostClassifier (300 итераций, depth=6) на 70% данных | **F1 reference = 0.9739**<br>**F1 production (до дрейфа) = 0.8507** | Модель хорошо обобщает: разрыв reference/production ~12 п.п. из-за переобучения на малой выборке, но production F1 приемлем |
| 3 | **Имитация дрейфа** | 1) `age` сдвинут на +5 лет<br>2) Инверсия 30% меток `target` | `age mean: 35.9 → 40.9`<br>Распределение классов: 70/30 → **57.7/42.3** | Сымитированы оба типа: **data drift** (сдвиг признака) и **concept drift** (изменение связи X→y) |
| 4 | **Evidently: обнаружение дрейфа** | `DataDriftPreset` + `ValueDrift(column="target")` | **Drift share = 18.18%** (4 из 22 признаков)<br>**Target drift score = 0.000156** (p-value < 0.05) | Data drift зафиксирован по 4 признакам (включая `age`). Concept drift подтверждён: p-value < 0.05 → распределение target значимо изменилось |
| 5 | **Fairness по sex** | Demographic Parity и Equal Opportunity | **DP gap = 0.0190**<br>**EO gap = 0.0828**<br>male: positive_rate=0.779, TPR=0.824, n=204<br>female: positive_rate=0.760, TPR=0.741, n=96 | DP gap < 0.1 — приемлемо. EO gap 0.083 близок к порогу 0.1: модель немного хуже выявляет положительный класс у женщин (TPR ниже на 8.3 п.п.) |
| 6 | **Prometheus + алерт** | Экспорт `model_f1_score` через Gauge на `:8000`; правило `model_f1_score < 0.75`, `for: 1m` | Метрика: **0.6815** (падение с 0.8507)<br>Алерт `ModelF1Degraded`: **FIRING** (Active Since 1m 21s) | Связка exporter → Prometheus → alert работает. Порог 0.75 выбран между «здоровым» F1 (0.85) и дрейфованным (0.68), алерт срабатывает корректно |

## Сводная таблица «до / после дрейфа»

| Метрика | До дрейфа | После дрейфа | Изменение |
|---------|-----------|--------------|-----------|
| F1 (production) | 0.8507 | 0.6815 | **−0.1692** (−17 п.п.) |
| Age mean | 35.9 | 40.9 | +5 лет |
| Доля класса 1 | ~70% | 57.7% | −12.3 п.п. |
| Drift share | — | 18.18% | 4 признака дрейфуют |
| Target drift p-value | — | 0.000156 | < 0.05 → значимо |
| DP gap (sex) | — | 0.0190 | приемлемо (<0.1) |
| EO gap (sex) | — | 0.0828 | близко к порогу 0.1 |

## Критерии и статусы

| Критерий | Значение | Порог / норма | Статус |
|----------|----------|---------------|--------|
| F1 reference | 0.9739 | — | — |
| F1 production (до дрейфа) | 0.8507 | — | — |
| F1 production (после дрейфа) | 0.6815 | ≥ 0.75 |  ниже порога → алерт |
| Drift share | 18.18% | < 50% (Evidently default) |  частичный дрейф |
| Target drift p-value | 0.000156 | ≥ 0.05 |  concept drift есть |
| DP gap | 0.0190 | < 0.1 |  приемлемо |
| EO gap | 0.0828 | < 0.1 |  близко к порогу |
| Алерт `ModelF1Degraded` | FIRING | — |  сработал |

## Выводы

1. **Модель и базовое качество.** CatBoost на `credit-g` показал F1 = 0.9739 на reference и 0.8507 на отложенной production-выборке. Разрыв объясняется переобучением на малой выборке (1000 объектов), но production-качество достаточно для демонстрации мониторинга.

2. **Имитация дрейфа.** Сдвиг `age` на +5 лет (35.9 → 40.9) создал data drift, инверсия 30% меток target сместила распределение классов с ~70/30 к 57.7/42.3 и создала concept drift.

3. **Обнаружение дрейфа.** Evidently зафиксировал дрейф 18.18% признаков (4 из 22) и значимое изменение распределения target (p-value = 0.000156 < 0.05). Это подтверждает, что оба типа дрейфа обнаружены.

4. **Fairness.** Demographic Parity gap = 0.0190 (приемлемо), Equal Opportunity gap = 0.0828 (близко к порогу 0.1). Модель немного хуже выявляет положительный класс у женщин: TPR 0.741 против 0.824 у мужчин — после дрейфа это стоит учитывать при переобучении.

5. **Мониторинг и алертинг.** F1 после дрейфа упал до 0.6815 и экспортирован в Prometheus. Алерт `ModelF1Degraded` с порогом 0.75 и `for: 1m` перешёл в статус FIRING, что подтверждает работоспособность связки exporter → Prometheus → alert.

6. **Практический смысл.** В реальной системе такой алерт должен запускать автоматический retraining (например, через Airflow DAG): событие `FIRING` → триггер пайплайна → AutoML-обучение → регистрация в MLflow → A/B-тест. В рамках ДЗ построен детектор и канал оповещения — основа для этой автоматизации.

## Запуск

```bash
python src/01_train_model.py
python src/02_simulate_drift.py
python src/03_detect_drift_evidently.py
python src/04_fairness_sex.py
python src/05_export_prometheus.py

## Prometheus + Alertmanager
```bash
python src/01_train_model.py
python src/02_simulate_drift.py
python src/03_detect_drift_evidently.py
python src/04_fairness_sex.py
python src/05_export_prometheus.py
```
Открыть:

http://localhost:9090 — Prometheus UI

http://localhost:9090/alerts — статус алертов

http://localhost:8000/metrics — метрики модели

reports/data_drift_report.html — отчёт Evidently


---

## Быстрая проверка в VS Code

1. **Терминал → New Terminal**
2. `python src/01_train_model.py` → должны увидеть F1 reference/production
3. `python src/02_simulate_drift.py` → `Age mean: 3x.x -> 3x.x+5`, изменившиеся классы
4. `python src/03_detect_drift_evidently.py` → `Dataset drift detected: True`
5. `python src/04_fairness_sex.py` → DP gap и EO gap
6. `python src/05_export_prometheus.py` → сервер на :8000
7. В другом терминале: `curl http://localhost:8000/metrics | findstr model_f1_score` (Windows) или `grep model_f1_score` (Linux/Mac)

---

## Что важно не перепутать (из презентации)

- **`age + 5`** — это **data drift** (меняется распределение X). Его ловит `DataDriftPreset`.
- **Инверсия меток** — это **concept drift** (меняется связь X→y). Его ловит `TargetDriftPreset`.
- **Fairness** считается по `sex`, а не по target — используйте `sex` как sensitive-колонку.
- **Prometheus alert** срабатывает на `model_f1_score < 0.60` — порог выбран между «чистым» F1 (~0.70) и «дрейфованным» (обычно ниже 0.60 после инверсии 30% меток).