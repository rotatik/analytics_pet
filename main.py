import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

# 1 ЗАГРУЗКА И ОЧИСТКА 
df = pd.read_csv("movies.csv")
df = df.drop_duplicates()
df = df[(df['budget'] > 0) & (df['revenue'] > 0)]
df['profit'] = df['revenue'] - df['budget']
df['release_date'] = pd.to_datetime(df['release_date'])
df['year'] = df['release_date'].dt.year
df['roi'] = df['profit'] / df['budget']  # return on investment

print(f"Датасет: {len(df)} фильмов")


# 2 ЛИНЕЙНАЯ РЕГРЕССИЯ
# Задача: предсказать выручку по бюджету и рейтингу
print("\n ЛИНЕЙНАЯ РЕГРЕССИЯ ")

features = ['budget', 'vote_average', 'vote_count']
target = 'revenue'

# Убираем строки с пропусками в нужных столбцах
ml_df = df[features + [target]].dropna()

X = ml_df[features]
y = ml_df[target]

# Делим на обучающую и тестовую выборки (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Обучаем модель
model = LinearRegression()
model.fit(X_train, y_train)

# Оцениваем качество
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"R² score: {r2:.3f}  (чем ближе к 1 — тем лучше)")
print(f"MAE: ${mae/1e6:.1f} млн  (средняя ошибка предсказания)")
print(f"\nВлияние признаков на выручку:")
for feat, coef in zip(features, model.coef_):
    print(f"  {feat}: {coef:.2f}")

# Предсказание для нового фильма
new_film = pd.DataFrame([[50_000_000, 7.5, 1000]], columns=features)
prediction = model.predict(new_film)[0]
print(f"\nПредсказание для фильма (бюджет $50M, рейтинг 7.5): ${prediction/1e6:.1f} млн")


# 3 КЛАСТЕРИЗАЦИЯ KMeans (sklearn)
# Задача: разбить фильмы на группы по бюджету и прибыли
print("\n КЛАСТЕРИЗАЦИЯ KMeans ")

cluster_features = ['budget', 'profit', 'vote_average']
cluster_df = df[cluster_features].dropna()

# Масштабируем данные (важно для KMeans!)
scaler = StandardScaler()
scaled = scaler.fit_transform(cluster_df)

# Обучаем KMeans на 4 кластера
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_df = cluster_df.copy()
cluster_df['cluster'] = kmeans.fit_predict(scaled)

# Смотрим что получилось
print(cluster_df.groupby('cluster').agg({
    'budget': lambda x: f"${x.mean()/1e6:.0f}M",
    'profit': lambda x: f"${x.mean()/1e6:.0f}M",
    'vote_average': 'mean'
}).rename(columns={'budget': 'средний бюджет', 'profit': 'средняя прибыль', 'vote_average': 'средний рейтинг'}))


#  4 ВИЗУАЛИЗАЦИЯ 
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Анализ фильмов + ML", fontsize=16, fontweight='bold')

# График 1: Предсказание vs реальность
axes[0, 0].scatter(y_test/1e6, y_pred/1e6, alpha=0.4, color='steelblue')
axes[0, 0].plot([0, y_test.max()/1e6], [0, y_test.max()/1e6], 'r--', linewidth=2)
axes[0, 0].set_title(f"Регрессия: предсказание vs реальность\nR² = {r2:.3f}")
axes[0, 0].set_xlabel("Реальная выручка (млн $)")
axes[0, 0].set_ylabel("Предсказанная выручка (млн $)")

# График 2: Кластеры
colors_list = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
for i in range(4):
    mask = cluster_df['cluster'] == i
    axes[0, 1].scatter(
        cluster_df[mask]['budget']/1e6,
        cluster_df[mask]['profit']/1e6,
        alpha=0.5, label=f'Кластер {i}', color=colors_list[i]
    )
axes[0, 1].set_title("Кластеры фильмов")
axes[0, 1].set_xlabel("Бюджет (млн $)")
axes[0, 1].set_ylabel("Прибыль (млн $)")
axes[0, 1].legend()

# График 3: Корреляционная матрица
corr_cols = ['budget', 'revenue', 'profit', 'vote_average', 'vote_count']
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            ax=axes[1, 0], square=True)
axes[1, 0].set_title("Корреляции между признаками")

# График 4: Топ-10 прибыльных фильмов
top10 = df.nlargest(10, 'profit')[['title', 'profit']]
axes[1, 1].barh(top10['title'], top10['profit']/1e6, color='mediumpurple')
axes[1, 1].set_title("Топ-10 прибыльных фильмов")
axes[1, 1].set_xlabel("Прибыль (млн $)")

plt.tight_layout()
plt.savefig("analysis_ml.png", dpi=150)
plt.show()
print("\nГотово! Графики сохранены в analysis_ml.png")