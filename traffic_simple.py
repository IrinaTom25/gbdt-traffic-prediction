"""
Упрощённая версия GBDT для транспортной нагрузки
Без скачивания данных из интернета - генерируем свои данные
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("🚗 GBDT ДЛЯ ПРОГНОЗИРОВАНИЯ ТРАНСПОРТНОЙ НАГРУЗКИ")
print("=" * 60)

# ============================================
# 1. СОЗДАЁМ ИСКУССТВЕННЫЕ ДАННЫЕ
# ============================================
print("\n📊 1. ГЕНЕРАЦИЯ ДАННЫХ О ДОРОГАХ")
print("-" * 40)

np.random.seed(42)
n_samples = 5000

# Создаём признаки дорог
data = {
    # Геометрические признаки
    'length_km': np.random.uniform(0.1, 5.0, n_samples),           # длина в км
    'curviness': np.random.uniform(1.0, 2.5, n_samples),           # извилистость
    'lanes': np.random.choice([1, 2, 3, 4, 5, 6], n_samples),      # полос
    'speed_limit': np.random.choice([30, 40, 50, 60, 70, 90], n_samples),  # ограничение скорости
    
    # Тип дороги (категориальный признак)
    'highway_type': np.random.choice(
        ['motorway', 'primary', 'secondary', 'tertiary', 'residential', 'service'],
        n_samples, 
        p=[0.05, 0.15, 0.2, 0.25, 0.25, 0.1]
    ),
    
    # Признаки окружения
    'poi_count_500m': np.random.poisson(10, n_samples),            # магазинов рядом
    'bus_stops_300m': np.random.poisson(3, n_samples),             # остановок
    'dist_to_metro_km': np.random.uniform(0.1, 5.0, n_samples),    # расстояние до метро
    'intersection_density': np.random.uniform(0, 20, n_samples),    # плотность перекрёстков
    
    # Временные признаки
    'hour': np.random.choice(range(0, 24), n_samples),             # час дня
    'is_weekend': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]), # выходной?
    'is_rush_hour': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]), # час пик?
}

df = pd.DataFrame(data)

# Веса для разных типов дорог (чем выше класс, тем больше нагрузка)
road_weights = {
    'motorway': 1.0,
    'primary': 0.85,
    'secondary': 0.7,
    'tertiary': 0.55,
    'residential': 0.4,
    'service': 0.25
}

df['road_weight'] = df['highway_type'].map(road_weights)

print(f"   ✅ Сгенерировано {n_samples} сегментов дорог")
print(f"   📊 Типы дорог: {df['highway_type'].unique()}")

# ============================================
# 2. СОЗДАЁМ ЦЕЛЕВУЮ ПЕРЕМЕННУЮ (нагрузка)
# ============================================
print("\n🎯 2. СОЗДАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ (транспортная нагрузка)")
print("-" * 40)

# Формула нагрузки: чем больше значения, тем выше нагрузка
df['traffic_load'] = (
    0.25 * df['road_weight'] +           # тип дороги
    0.20 * (df['length_km'] / 5) +       # длина
    0.15 * (df['lanes'] / 6) +           # количество полос
    0.10 * (df['poi_count_500m'] / 50) + # магазины рядом
    0.10 * (df['bus_stops_300m'] / 15) + # остановки
    0.05 * (1 / (df['dist_to_metro_km'] + 0.5)) + # близость к метро
    0.05 * (df['intersection_density'] / 20) +    # перекрёстки
    0.10 * (df['is_rush_hour']) +        # час пик
    np.random.normal(0, 0.05, n_samples) # шум
)

# Нормализуем нагрузку в диапазон 0-1
df['traffic_load'] = (df['traffic_load'] - df['traffic_load'].min()) / (df['traffic_load'].max() - df['traffic_load'].min())
df['traffic_load'] = df['traffic_load'].clip(0, 1)

print(f"   ✅ Целевая переменная создана")
print(f"   📊 Диапазон: {df['traffic_load'].min():.2f} - {df['traffic_load'].max():.2f}")
print(f"   📊 Средняя нагрузка: {df['traffic_load'].mean():.3f}")

# ============================================
# 3. ПОДГОТОВКА ПРИЗНАКОВ
# ============================================
print("\n🔧 3. ПОДГОТОВКА ДАННЫХ ДЛЯ МОДЕЛИ")
print("-" * 40)

# Числовые признаки
numeric_features = ['length_km', 'curviness', 'lanes', 'speed_limit', 
                    'poi_count_500m', 'bus_stops_300m', 'dist_to_metro_km',
                    'intersection_density', 'hour', 'is_weekend', 'is_rush_hour']

# One-hot encoding для типа дороги
X = pd.get_dummies(df[numeric_features + ['highway_type']], columns=['highway_type'])
y = df['traffic_load']

# Разделяем на обучение и тест
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

print(f"   ✅ Обучающая выборка: {X_train.shape[0]} дорог, {X_train.shape[1]} признаков")
print(f"   ✅ Тестовая выборка: {X_test.shape[0]} дорог")

# ============================================
# 4. ОБУЧЕНИЕ МОДЕЛИ GBDT
# ============================================
print("\n🤖 4. ОБУЧЕНИЕ МОДЕЛИ")
print("-" * 40)

model = HistGradientBoostingRegressor(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=31,
    random_state=42
)

model.fit(X_train, y_train)

# Предсказания
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Метрики
train_mae = mean_absolute_error(y_train, y_pred_train)
test_mae = mean_absolute_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

print(f"\n   📊 РЕЗУЛЬТАТЫ:")
print(f"   ─────────────────────────────────")
print(f"   Train MAE: {train_mae:.4f}")
print(f"   Test MAE:  {test_mae:.4f}")
print(f"   Train R²:  {train_r2:.4f}")
print(f"   Test R²:   {test_r2:.4f}")
print(f"   ─────────────────────────────────")

# ============================================
# 5. ВАЖНОСТЬ ПРИЗНАКОВ (исправлено)
# ============================================
print("\n⭐ 5. ВАЖНОСТЬ ПРИЗНАКОВ")
print("-" * 40)

# Для HistGradientBoostingRegressor используем permutation importance
perm = permutation_importance(
    model, X_test, y_test,
    n_repeats=5,
    random_state=42,
    scoring='neg_mean_absolute_error'
)

importance = pd.DataFrame({
    'feature': X_test.columns,
    'importance': perm.importances_mean
}).sort_values('importance', ascending=False)

print("\n   🔝 ТОП-10 САМЫХ ВАЖНЫХ ПРИЗНАКОВ:")
print("   ─────────────────────────────────────────────")
for i, row in importance.head(10).iterrows():
    print(f"   {row['feature']:30s}: {row['importance']:.4f}")

# ============================================
# 6. ВИЗУАЛИЗАЦИЯ
# ============================================
print("\n📊 6. СОЗДАНИЕ ГРАФИКОВ")
print("-" * 40)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('GBDT для прогнозирования транспортной нагрузки', fontsize=14, fontweight='bold')

# График 1: Важность признаков
top_features = importance.head(10).sort_values('importance', ascending=True)
axes[0, 0].barh(top_features['feature'], top_features['importance'])
axes[0, 0].set_xlabel('Важность (увеличение ошибки)')
axes[0, 0].set_title('Топ-10 важных признаков')

# График 2: Реальные vs Предсказанные
axes[0, 1].scatter(y_test, y_pred_test, alpha=0.3, s=10)
axes[0, 1].plot([0, 1], [0, 1], 'r--', lw=2)
axes[0, 1].set_xlabel('Реальная нагрузка')
axes[0, 1].set_ylabel('Предсказанная нагрузка')
axes[0, 1].set_title(f'Реальные vs Предсказанные\nR² = {test_r2:.3f}')

# График 3: Распределение ошибок
errors = y_test - y_pred_test
axes[1, 0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Ошибка предсказания')
axes[1, 0].set_ylabel('Количество')
axes[1, 0].set_title('Распределение ошибок')
axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=2)

# График 4: Нагрузка по типам дорог
df_with_pred = df.copy()
df_with_pred['predicted'] = model.predict(X)
road_type_load = df_with_pred.groupby('highway_type')[['traffic_load', 'predicted']].mean().sort_values('traffic_load', ascending=False)

x_pos = range(len(road_type_load))
axes[1, 1].bar(x_pos, road_type_load['traffic_load'], width=0.4, label='Реальная', alpha=0.8)
axes[1, 1].bar([x + 0.4 for x in x_pos], road_type_load['predicted'], width=0.4, label='Предсказанная', alpha=0.8)
axes[1, 1].set_xticks([x + 0.2 for x in x_pos])
axes[1, 1].set_xticklabels(road_type_load.index, rotation=45, ha='right')
axes[1, 1].set_ylabel('Средняя нагрузка')
axes[1, 1].set_title('Нагрузка по типам дорог')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('traffic_gbdt_results.png', dpi=150, bbox_inches='tight')
print("   ✅ График сохранен как 'traffic_gbdt_results.png'")

# ============================================
# 7. ИТОГОВЫЙ ОТЧЕТ
# ============================================
print("\n" + "=" * 60)
print("📊 ИТОГОВЫЙ ОТЧЕТ")
print("=" * 60)
print(f"""
✅ ПРОЕКТ ВЫПОЛНЕН УСПЕШНО!

📁 ФАЙЛЫ:
   • traffic_gbdt_results.png - визуализация результатов

📊 КАЧЕСТВО МОДЕЛИ:
   • R²: {test_r2:.4f} (чем ближе к 1, тем лучше)
   • MAE: {test_mae:.4f} (средняя ошибка)

🔝 САМЫЕ ВАЖНЫЕ ПРИЗНАКИ:
   1. {importance.iloc[0]['feature']} - {importance.iloc[0]['importance']:.4f}
   2. {importance.iloc[1]['feature']} - {importance.iloc[1]['importance']:.4f}
   3. {importance.iloc[2]['feature']} - {importance.iloc[2]['importance']:.4f}

💡 ВЫВОД:
   Модель успешно предсказывает транспортную нагрузку.
   R² = {test_r2:.2f} означает, что модель объясняет {test_r2*100:.1f}% вариации данных.
""")

print("=" * 60)
print("🎉 ГОТОВО! Файл traffic_gbdt_results.png создан!")
print("=" * 60)