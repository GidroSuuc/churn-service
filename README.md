# Churn Prediction Service

ML-сервис для прогнозирования оттока клиентов: **scikit-learn + FastAPI + Docker**.

## Стек
Python 3.13, pandas, scikit-learn, FastAPI, Pydantic, joblib, Docker

## Модель
- Алгоритм: `RandomForestClassifier` (200 деревьев, `class_weight="balanced"`)
- Preprocessing: `StandardScaler` для числовых + `OneHotEncoder(handle_unknown="ignore")` для категориальных, всё в `Pipeline`
- Датасет: Telco Customer Churn (7043 строки, 21 признак)
- Метрики на тесте: **F1 = 0.586**, accuracy = 0.76
- Модель сериализована через `joblib` → `app/model.pkl`

## Запуск

### Локально
```bash
pip install -r requirements.txt
python convert.py       # ARFF → CSV (если ещё не конвертировал)
python train.py         # обучение, сохраняет app/model.pkl
uvicorn app.main:app --reload