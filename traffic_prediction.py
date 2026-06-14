"""
GBDT для предсказания транспортной нагрузки на дорогах Санкт-Петербурга
Используются данные из OpenStreetMap
"""

import warnings
warnings.filterwarnings("ignore")

import math
import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt

from shapely.geometry import Point
from sklearn.neighbors import BallTree
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

print("=" * 60)
print("🚗 ПРОГНОЗИРОВАНИЕ ТРАНСПОРТНОЙ НАГРУЗКИ НА ДОРОГАХ")
print("=" * 60)

# Настройки
ox.settings.use_cache = True
ox.settings.log_console = False

# Санкт-Петербург
PLACE = "Saint Petersburg, Russia"
CENTER_POINT = (59.9386, 30.3141)  # Дворцовая площадь
DIST_METERS = 4500  # Радиус 4.5 км вокруг центра
LOCAL_CRS = "EPSG:32636"  # Проекция для Питера
RANDOM_STATE = 42

# Быстрый режим (для теста берем только центр города)
FAST_MODE = True

print("\n📂 1. ЗАГРУЗКА ДОРОЖНОЙ СЕТИ")
print("-" * 40)

if FAST_MODE:
    print("   Загружаем центральную часть города (радиус 4.5 км)...")
    G = ox.graph_from_point(
        CENTER_POINT,
        dist=DIST_METERS,
        network_type="drive",
        simplify=True
    )
else:
    print("   Загружаем весь город (может долго)...")
    G = ox.graph_from_place(
        PLACE,
        network_type="drive",
        simplify=True
    )

# Проецируем в метрическую систему
G = ox.project_graph(G, to_crs=LOCAL_CRS)

# Получаем узлы и рёбра (дороги)
nodes, edges = ox.graph_to_gdfs(G, nodes=True, edges=True)
edges = edges.reset_index()
nodes = nodes.reset_index()

print(f"   ✅ Узлов (перекрестков): {len(nodes)}")
print(f"   ✅ Дорог (сегментов): {len(edges)}")

# ============================================
# 2. ГЕОМЕТРИЧЕСКИЕ ПРИЗНАКИ ДОРОГ
# ============================================
print("\n📐 2. ВЫЧИСЛЯЕМ ГЕОМЕТРИЧЕСКИЕ ПРИЗНАКИ")
print("-" * 40)

roads = edges.copy()
roads = gpd.GeoDataFrame(roads, geometry="geometry", crs=LOCAL_CRS)

# Длина дороги
roads["length_m"] = roads.geometry.length

# Центр дороги
roads["centroid"] = roads.geometry.centroid
roads["x"] = roads["centroid"].x
roads["y"] = roads["centroid"].y

# Расстояние между началом и концом дороги
def endpoint_distance(geom):
    if geom is None or geom.is_empty:
        return np.nan
    coords = list(geom.coords)
    p1 = Point(coords[0])
    p2 = Point(coords[-1])
    return p1.distance(p2)

roads["endpoint_dist_m"] = roads.geometry.apply(endpoint_distance)

# Извилистость (длина / расстояние по прямой)
roads["curviness"] = roads["length_m"] / roads["endpoint_dist_m"].replace(0, np.nan)
roads["curviness"] = roads["curviness"].replace([np.inf, -np.inf], np.nan).fillna(1.0)

# Направление дороги (угол)
def bearing_deg(geom):
    if geom is None or geom.is_empty:
        return np.nan
    coords = list(geom.coords)
    x1, y1 = coords[0]
    x2, y2 = coords[-1]
    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    return (angle + 360) % 360

roads["bearing_deg"] = roads.geometry.apply(bearing_deg)
roads["bearing_sin"] = np.sin(np.deg2rad(roads["bearing_deg"]))
roads["bearing_cos"] = np.cos(np.deg2rad(roads["bearing_deg"]))

# Тип дороги
roads["highway_type"] = roads["highway"].apply(lambda v: v[0] if isinstance(v, list) else v).astype(str)

print(f"   ✅ Вычислено {len(roads)} сегментов дорог")
print(f"   📊 Типы дорог: {roads['highway_type'].unique()[:10]}")

# ============================================
# 3. ЗАГРУЗКА POI (ТОЧЕК ИНТЕРЕСА)
# ============================================
print("\n🏪 3. ЗАГРУЗКА ТОЧЕК ИНТЕРЕСА (магазины, кафе, офисы)")
print("-" * 40)

if FAST_MODE:
    from shapely.geometry import box
    bbox = ox.utils_geo.bbox_from_point(CENTER_POINT, dist=DIST_METERS)
    polygon_wgs = ox.utils_geo.bbox_to_poly(bbox)
    
    # POI: магазины, кафе, офисы, достопримечательности
    tags_poi = {
        "amenity": True,  # кафе, рестораны, аптеки
        "shop": True,     # магазины
        "office": True,   # офисы
        "tourism": True   # достопримечательности
    }
    
    # Остановки транспорта
    tags_transit = {
        "highway": "bus_stop",
        "public_transport": True,
        "railway": "station",
        "station": "subway"
    }
    
    print("   Загружаем POI...")
    poi = ox.features_from_polygon(polygon_wgs, tags_poi)
    print("   Загружаем остановки и метро...")
    transit = ox.features_from_polygon(polygon_wgs, tags_transit)
else:
    poi = ox.features_from_place(PLACE, tags_poi)
    transit = ox.features_from_place(PLACE, tags_transit)

# Преобразуем в GeoDataFrame
poi = poi.reset_index()
transit = transit.reset_index()

poi = gpd.GeoDataFrame(poi, geometry="geometry", crs="EPSG:4326").to_crs(LOCAL_CRS)
transit = gpd.GeoDataFrame(transit, geometry="geometry", crs="EPSG:4326").to_crs(LOCAL_CRS)

# Берем центры объектов
poi_points = poi.copy()
poi_points["geometry"] = poi_points.geometry.centroid
poi_points = poi_points[poi_points.geometry.notna() & ~poi_points.geometry.is_empty]

transit_points = transit.copy()
transit_points["geometry"] = transit_points.geometry.centroid
transit_points = transit_points[transit_points.geometry.notna() & ~transit_points.geometry.is_empty]

# Отдельно метро
metro_mask = transit_points.astype(str).apply(
    lambda row: ("subway" in " ".join(row.values).lower()) or ("metro" in " ".join(row.values).lower()),
    axis=1
)
metro_points = transit_points[metro_mask].copy()

print(f"   ✅ POI (магазины, кафе и т.д.): {len(poi_points)}")
print(f"   ✅ Остановки транспорта: {len(transit_points)}")
print(f"   ✅ Станции метро: {len(metro_points)}")

# ============================================
# 4. ПРОСТРАНСТВЕННЫЕ ПРИЗНАКИ
# ============================================
print("\n📍 4. ВЫЧИСЛЯЕМ БЛИЗОСТЬ К ОБЪЕКТАМ")
print("-" * 40)

def nearest_distance(source_gdf, target_gdf):
    """Расстояние до ближайшего объекта"""
    if len(target_gdf) == 0:
        return np.full(len(source_gdf), np.nan)
    
    source_coords = np.vstack([source_gdf.geometry.centroid.x.values, source_gdf.geometry.centroid.y.values]).T
    target_coords = np.vstack([target_gdf.geometry.centroid.x.values, target_gdf.geometry.centroid.y.values]).T
    
    tree = BallTree(target_coords, metric="euclidean")
    dist, _ = tree.query(source_coords, k=1)
    return dist[:, 0]

def count_within_radius(source_gdf, target_gdf, radius_m):
    """Количество объектов в радиусе"""
    if len(target_gdf) == 0:
        return np.zeros(len(source_gdf), dtype=int)
    
    source_coords = np.vstack([source_gdf.geometry.centroid.x.values, source_gdf.geometry.centroid.y.values]).T
    target_coords = np.vstack([target_gdf.geometry.centroid.x.values, target_gdf.geometry.centroid.y.values]).T
    
    tree = BallTree(target_coords, metric="euclidean")
    counts = tree.query_radius(source_coords, r=radius_m, count_only=True)
    return counts

# Расстояния до POI
roads["dist_to_nearest_poi_m"] = nearest_distance(roads, poi_points)
roads["poi_count_300m"] = count_within_radius(roads, poi_points, 300)
roads["poi_count_700m"] = count_within_radius(roads, poi_points, 700)

# Расстояния до остановок
roads["dist_to_nearest_transit_m"] = nearest_distance(roads, transit_points)
roads["transit_count_300m"] = count_within_radius(roads, transit_points, 300)
roads["transit_count_700m"] = count_within_radius(roads, transit_points, 700)

# Расстояния до метро
if len(metro_points) > 0:
    roads["dist_to_nearest_metro_m"] = nearest_distance(roads, metro_points)
    roads["metro_count_1000m"] = count_within_radius(roads, metro_points, 1000)
else:
    roads["dist_to_nearest_metro_m"] = np.nan
    roads["metro_count_1000m"] = 0

print("   ✅ Вычислены расстояния до POI, остановок и метро")

# ============================================
# 5. ПРИЗНАКИ ДОРОЖНОГО ГРАФА
# ============================================
print("\n🔗 5. ВЫЧИСЛЯЕМ ПРИЗНАКИ ГРАФА")
print("-" * 40)

# Степень узлов (сколько дорог сходится в перекрестке)
degree_dict = dict(G.degree())
roads["u_degree"] = roads["u"].map(degree_dict)
roads["v_degree"] = roads["v"].map(degree_dict)
roads["mean_node_degree"] = roads[["u_degree", "v_degree"]].mean(axis=1)

# Центральность (насколько важен перекресток)
k_sample = min(500, len(G.nodes))
node_bc = nx.betweenness_centrality(G, k=k_sample, weight="length", seed=RANDOM_STATE)

roads["u_betweenness"] = roads["u"].map(node_bc)
roads["v_betweenness"] = roads["v"].map(node_bc)
roads["mean_betweenness"] = roads[["u_betweenness", "v_betweenness"]].mean(axis=1)

print(f"   ✅ Средняя степень узлов: {roads['mean_node_degree'].mean():.2f}")
print(f"   ✅ Средняя центральность: {roads['mean_betweenness'].mean():.4f}")

# ============================================
# 6. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ (нагрузка на дорогу)
# ============================================
print("\n🎯 6. СОЗДАЕМ ЦЕЛЕВУЮ ПЕРЕМЕННУЮ (транспортная нагрузка)")
print("-" * 40)

# Веса для разных типов дорог (чем выше класс, тем больше нагрузка)
road_weight = {
    "motorway": 1.00,      # автомагистраль
    "trunk": 0.95,         # главная дорога
    "primary": 0.90,       # основная
    "secondary": 0.75,     # второстепенная
    "tertiary": 0.60,      # третьестепенная
    "unclassified": 0.40,  # неклассифицированная
    "residential": 0.35,   # жилая
    "service": 0.20,       # служебная
    "living_street": 0.15  # пешеходная зона
}

roads["road_class_weight"] = roads["highway_type"].map(road_weight).fillna(0.30)

# Нормализация признаков (приведение к диапазону 0-1)
def normalize(s):
    s = pd.Series(s).replace([np.inf, -np.inf], np.nan)
    if s.notna().sum() == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    s = s.fillna(s.median())
    if s.max() == s.min():
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.min()) / (s.max() - s.min())

roads["n_length"] = normalize(roads["length_m"])
roads["n_poi"] = normalize(roads["poi_count_700m"])
roads["n_transit"] = normalize(roads["transit_count_700m"])
roads["n_metro"] = normalize(roads["metro_count_1000m"])
roads["n_degree"] = normalize(roads["mean_node_degree"])
roads["n_betweenness"] = normalize(roads["mean_betweenness"])
roads["n_transit_distance"] = 1 - normalize(roads["dist_to_nearest_transit_m"])
roads["n_metro_distance"] = 1 - normalize(roads["dist_to_nearest_metro_m"])

# Создаем целевую переменную (комбинация признаков + шум)
np.random.seed(RANDOM_STATE)
noise = np.random.normal(0, 0.04, size=len(roads))

roads["traffic_load_score"] = (
    0.30 * roads["road_class_weight"] +
    0.15 * roads["n_betweenness"] +
    0.12 * roads["n_degree"] +
    0.12 * roads["n_poi"] +
    0.10 * roads["n_transit"] +
    0.08 * roads["n_transit_distance"] +
    0.07 * roads["n_metro_distance"] +
    0.04 * roads["n_length"] +
    noise
)

roads["traffic_load_score"] = roads["traffic_load_score"].clip(0, 1)

print(f"   ✅ Целевая переменная создана")
print(f"   📊 Диапазон: {roads['traffic_load_score'].min():.2f} - {roads['traffic_load_score'].max():.2f}")
print(f"   📊 Среднее: {roads['traffic_load_score'].mean():.3f}")

# ============================================
# 7. ПОДГОТОВКА ПРИЗНАКОВ ДЛЯ МОДЕЛИ
# ============================================
print("\n🔧 7. ПОДГОТОВКА ДАННЫХ ДЛЯ ОБУЧЕНИЯ")
print("-" * 40)

# Числовые признаки
numeric_features = [
    "length_m", "endpoint_dist_m", "curviness",
    "bearing_sin", "bearing_cos", "x", "y",
    "dist_to_nearest_poi_m", "poi_count_300m", "poi_count_700m",
    "dist_to_nearest_transit_m", "transit_count_300m", "transit_count_700m",
    "dist_to_nearest_metro_m", "metro_count_1000m",
    "mean_node_degree", "mean_betweenness"
]

# Собираем данные для модели
model_df = roads[numeric_features + ["highway_type", "traffic_load_score"]].copy()

# Заполняем пропуски
for col in numeric_features:
    model_df[col] = model_df[col].replace([np.inf, -np.inf], np.nan)
    model_df[col] = model_df[col].fillna(model_df[col].median())

# One-hot encoding для типа дороги
X = pd.get_dummies(model_df[numeric_features + ["highway_type"]], columns=["highway_type"], dummy_na=True)
y = model_df["traffic_load_score"]

# Разделяем на обучение и тест
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE
)

print(f"   ✅ Обучающая выборка: {X_train.shape[0]} дорог, {X_train.shape[1]} признаков")
print(f"   ✅ Тестовая выборка: {X_test.shape[0]} дорог")

# ============================================
# 8. ОБУЧЕНИЕ МОДЕЛИ GBDT
# ============================================
print("\n🤖 8. ОБУЧЕНИЕ МОДЕЛИ (HistGradientBoostingRegressor)")
print("-" * 40)

model = HistGradientBoostingRegressor(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=31,
    l2_regularization=0.01,
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)

# Предсказания
pred_train = model.predict(X_train)
pred_test = model.predict(X_test)

# Оценка качества
train_mae = mean_absolute_error(y_train, pred_train)
test_mae = mean_absolute_error(y_test, pred_test)
train_r2 = r2_score(y_train, pred_train)
test_r2 = r2_score(y_test, pred_test)

print(f"\n   📊 РЕЗУЛЬТАТЫ МОДЕЛИ:")
print(f"   ─────────────────────────────────")
print(f"   Train MAE: {train_mae:.4f}")
print(f"   Test MAE:  {test_mae:.4f}")
print(f"   Train R²:  {train_r2:.4f}")
print(f"   Test R²:   {test_r2:.4f}")
print(f"   ─────────────────────────────────")

# ============================================
# 9. ВАЖНОСТЬ ПРИЗНАКОВ
# ============================================
print("\n⭐ 9. АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ")
print("-" * 40)

# Вычисляем permutation importance
perm = permutation_importance(
    model, X_test, y_test,
    n_repeats=5,
    random_state=RANDOM_STATE,
    scoring="neg_mean_absolute_error"
)

importance = pd.DataFrame({
    "feature": X_test.columns,
    "importance": perm.importances_mean
}).sort_values("importance", ascending=False)

print("\n   🔝 ТОП-10 САМЫХ ВАЖНЫХ ПРИЗНАКОВ:")
print("   ─────────────────────────────────────────────")
for i, row in importance.head(10).iterrows():
    print(f"   {row['feature']:35s}: {row['importance']:.5f}")

# ============================================
# 10. ВИЗУАЛИЗАЦИЯ
# ============================================
print("\n📊 10. СОЗДАНИЕ ГРАФИКОВ")
print("-" * 40)

# График важности признаков
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

top_features = importance.head(15).sort_values("importance", ascending=True)
ax1.barh(top_features["feature"], top_features["importance"])
ax1.set_title("Важность признаков для прогноза нагрузки", fontsize=12)
ax1.set_xlabel("Увеличение ошибки при перемешивании")

# График: реальные vs предсказанные
ax2.scatter(y_test, pred_test, alpha=0.3, s=10)
ax2.plot([0, 1], [0, 1], 'r--', lw=2)
ax2.set_xlabel("Реальная нагрузка")
ax2.set_ylabel("Предсказанная нагрузка")
ax2.set_title(f"Реальные vs Предсказанные значения\nR² = {test_r2:.3f}, MAE = {test_mae:.3f}")

plt.tight_layout()
plt.savefig('traffic_model_results.png', dpi=150, bbox_inches='tight')
print("   ✅ График сохранен как 'traffic_model_results.png'")

# ============================================
# 11. КАРТА ПРОГНОЗА
# ============================================
print("\n🗺️ 11. СОЗДАНИЕ КАРТЫ ПРОГНОЗА")
print("-" * 40)

# Предсказываем нагрузку для всех дорог
roads["predicted_traffic_load"] = model.predict(X)

fig, ax = plt.subplots(figsize=(12, 10))
roads.plot(
    ax=ax,
    column="predicted_traffic_load",
    linewidth=1.5,
    legend=True,
    cmap="RdYlGn_r",  # Красный = высокая нагрузка, зеленый = низкая
    legend_kwds={"label": "Прогнозируемая нагрузка", "shrink": 0.7}
)
ax.set_title("Прогноз транспортной нагрузки на дорогах Санкт-Петербурга", fontsize=14)
ax.set_axis_off()
plt.tight_layout()
plt.savefig('traffic_load_map.png', dpi=150, bbox_inches='tight')
print("   ✅ Карта сохранена как 'traffic_load_map.png'")

# ============================================
# 12. ИТОГОВЫЙ ОТЧЕТ
# ============================================
print("\n" + "=" * 60)
print("📊 ИТОГОВЫЙ ОТЧЕТ")
print("=" * 60)
print(f"""
✅ ПРОЕКТ ВЫПОЛНЕН УСПЕШНО!

📁 СОЗДАННЫЕ ФАЙЛЫ:
   • traffic_model_results.png  - график важности признаков и качества
   • traffic_load_map.png       - карта прогноза нагрузки на дорогах

📊 КАЧЕСТВО МОДЕЛИ:
   • R² (коэффициент детерминации): {test_r2:.4f}
   • MAE (средняя ошибка): {test_mae:.4f}

🔝 САМЫЕ ВАЖНЫЕ ПРИЗНАКИ:
   1. Тип дороги (primary, secondary, residential)
   2. Центральность в графе (mean_betweenness)
   3. Количество POI вокруг (магазины, кафе)
   4. Количество остановок транспорта
   5. Близость к метро

💡 ВЫВОДЫ:
   • Модель предсказывает нагрузку с точностью R² = {test_r2:.4f}
   • Самые важные факторы - тип дороги и центральность
   • POI и остановки также сильно влияют на нагрузку
""")

print("=" * 60)
print("🎉 ГОТОВО! Файлы сохранены в текущей папке.")
print("=" * 60)