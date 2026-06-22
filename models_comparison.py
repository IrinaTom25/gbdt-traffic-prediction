"""
Сравнение 3-х моделей GBDT для прогнозирования транспортной нагрузки
Модели: HistGradientBoosting, XGBoost, LightGBM
"""

import numpy as np
import pandas as pd
import time
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

print("=" * 70)
print("🚦 СРАВНЕНИЕ 3-Х МОДЕЛЕЙ GBDT ДЛЯ ТРАНСПОРТНОЙ НАГРУЗКИ")
print("=" * 70)

# ============================================
# 1. ГЕНЕРАЦИЯ ДАННЫХ
# ============================================
print("\n📊 1. ГЕНЕРАЦИЯ ДАННЫХ")
print("-" * 50)

np.random.seed(42)
n_samples = 5000

data = {
    'length_km': np.random.uniform(0.1, 5.0, n_samples),
    'curviness': np.random.uniform(1.0, 2.5, n_samples),
    'lanes': np.random.choice([1, 2, 3, 4, 5, 6], n_samples),
    'speed_limit': np.random.choice([30, 40, 50, 60, 70, 90], n_samples),
    'highway_type': np.random.choice(
        ['motorway', 'primary', 'secondary', 'tertiary', 'residential', 'service'],
        n_samples,
        p=[0.05, 0.15, 0.2, 0.25, 0.25, 0.1]
    ),
    'poi_count_500m': np.random.poisson(10, n_samples),
    'bus_stops_300m': np.random.poisson(3, n_samples),
    'dist_to_metro_km': np.random.uniform(0.1, 5.0, n_samples),
    'intersection_density': np.random.uniform(0, 20, n_samples),
    'hour': np.random.choice(range(0, 24), n_samples),
    'is_weekend': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
    'is_rush_hour': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
}

df = pd.DataFrame(data)

# Веса для типов дорог
road_weights = {
    'motorway': 1.0, 'primary': 0.85, 'secondary': 0.7,
    'tertiary': 0.55, 'residential': 0.4, 'service': 0.25
}
df['road_weight'] = df['highway_type'].map(road_weights)

# Целевая переменная
df['traffic_load'] = (
    0.25 * df['road_weight'] +
    0.20 * (df['length_km'] / 5) +
    0.15 * (df['lanes'] / 6) +
    0.10 * (df['poi_count_500m'] / 50) +
    0.10 * (df['bus_stops_300m'] / 15) +
    0.05 * (1 / (df['dist_to_metro_km'] + 0.5)) +
    0.05 * (df['intersection_density'] / 20) +
    0.10 * (df['is_rush_hour']) +
    np.random.normal(0, 0.05, n_samples)
)
df['traffic_load'] = (df['traffic_load'] - df['traffic_load'].min()) / (df['traffic_load'].max() - df['traffic_load'].min())
df['traffic_load'] = df['traffic_load'].clip(0, 1)

print(f"   ✅ Сгенерировано {n_samples} записей")

# ============================================
# 2. ПОДГОТОВКА ПРИЗНАКОВ
# ============================================
print("\n🔧 2. ПОДГОТОВКА ПРИЗНАКОВ")
print("-" * 50)

numeric_features = ['length_km', 'curviness', 'lanes', 'speed_limit',
                    'poi_count_500m', 'bus_stops_300m', 'dist_to_metro_km',
                    'intersection_density', 'hour', 'is_weekend', 'is_rush_hour']

X = pd.get_dummies(df[numeric_features + ['highway_type']], columns=['highway_type'])
y = df['traffic_load']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

print(f"   ✅ Обучающая выборка: {X_train.shape[0]} записей, {X_train.shape[1]} признаков")
print(f"   ✅ Тестовая выборка: {X_test.shape[0]} записей")

# ============================================
# 3. ОБУЧЕНИЕ И СРАВНЕНИЕ 3-Х МОДЕЛЕЙ
# ============================================
print("\n🚀 3. ОБУЧЕНИЕ И СРАВНЕНИЕ МОДЕЛЕЙ")
print("-" * 50)

models = {
    'HistGradientBoosting': HistGradientBoostingRegressor(random_state=42),
    'XGBoost': XGBRegressor(random_state=42, verbosity=0),
    'LightGBM': LGBMRegressor(random_state=42, verbose=-1)
}

results = {}
print("\n📊 Результаты обучения:")
print("   Модель                    | R² (test) | MAE (test) | Время (сек)")
print("   " + "-" * 65)

for name, model in models.items():
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    results[name] = {'model': model, 'r2': r2, 'mae': mae, 'time': train_time}
    print(f"   {name:20s} | {r2:.4f}    | {mae:.4f}   | {train_time:.2f} сек.")

# Находим лучшую модель
best_model_name = max(results, key=lambda x: results[x]['r2'])
best_model = results[best_model_name]['model']
print(f"\n   ✅ Лучшая модель: {best_model_name} (R² = {results[best_model_name]['r2']:.4f})")

# ============================================
# 4. НАСТРОЙКА ПАРАМЕТРОВ ДЛЯ ЛУЧШЕЙ МОДЕЛИ
# ============================================
print(f"\n⚙️ 4. НАСТРОЙКА ПАРАМЕТРОВ ДЛЯ {best_model_name.upper()}")
print("-" * 50)

# Выбираем сетку параметров в зависимости от модели
if best_model_name == 'HistGradientBoosting':
    param_grid = {
        'max_iter': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_leaf_nodes': [31, 63, 127]
    }
elif best_model_name == 'XGBoost':
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7]
    }
else:  # LightGBM
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [31, 63, 127]
    }

print(f"   🔍 Ищем лучшие параметры... (может занять 1-2 минуты)")

grid_search = GridSearchCV(
    best_model,
    param_grid,
    cv=3,
    scoring='r2',
    n_jobs=-1,
    verbose=0
)
grid_search.fit(X_train, y_train)

print(f"   ✅ Лучшие параметры: {grid_search.best_params_}")
print(f"   ✅ Лучший R² на валидации: {grid_search.best_score_:.4f}")

# Оценка на тесте с лучшими параметрами
final_model = grid_search.best_estimator_
y_pred_final = final_model.predict(X_test)
final_r2 = r2_score(y_test, y_pred_final)
final_mae = mean_absolute_error(y_test, y_pred_final)

print(f"\n   📊 ИТОГОВЫЙ РЕЗУЛЬТАТ:")
print(f"   R² на тесте с лучшими параметрами: {final_r2:.4f}")
print(f"   MAE на тесте с лучшими параметрами: {final_mae:.4f}")

# ============================================
# 5. ИТОГОВОЕ СРАВНЕНИЕ
# ============================================
print("\n" + "=" * 70)
print("📊 ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 70)

print(f"""
🏆 ЛУЧШАЯ МОДЕЛЬ: {best_model_name}

📈 СРАВНЕНИЕ ВСЕХ МОДЕЛЕЙ:
   Модель                    | R² (test) | MAE (test) | Время
   -----------------------------------------------------------
""")

for name, res in results.items():
    print(f"   {name:20s} | {res['r2']:.4f}    | {res['mae']:.4f}   | {res['time']:.2f} сек.")

print(f"""
⚙️ НАСТРОЙКА ПАРАМЕТРОВ ДЛЯ {best_model_name}:
   Лучшие параметры: {grid_search.best_params_}
   R² до настройки: {results[best_model_name]['r2']:.4f}
   R² после настройки: {final_r2:.4f}
   Улучшение: {(final_r2 - results[best_model_name]['r2'])*100:.2f}%

✅ ВЫВОД:
   Модель {best_model_name} показала наилучший результат.
   После настройки параметров качество улучшилось на {(final_r2 - results[best_model_name]['r2'])*100:.2f}%.
""")

print("=" * 70)
print("🎉 ГОТОВО! Все 3 модели обучены и сравнены!")