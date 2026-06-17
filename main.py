# ======================================
# Pet Project: Анализ данных о фильмах
# ======================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. ЗАГРУЗКА ДАННЫХ ---
# Датасет: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
# Скачай movies.csv и положи рядом с этим файлом

df = pd.read_csv("movies.csv")

print("=== ПЕРВЫЙ ВЗГЛЯД НА ДАННЫЕ ===")
print(df.head())
print(f"\nРазмер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")
print(f"\nТипы данных:\n{df.dtypes}")
print(f"\nПропущенные значения:\n{df.isnull().sum()}")


# --- 2. ОЧИСТКА ДАННЫХ ---
print("\n=== ОЧИСТКА ДАННЫХ ===")

# Убираем дубликаты
df = df.drop_duplicates()

# Убираем строки где нет бюджета или выручки
df = df[(df['budget'] > 0) & (df['revenue'] > 0)]

# Добавляем новый столбец - прибыль
df['profit'] = df['revenue'] - df['budget']

# Конвертируем дату выхода
df['release_date'] = pd.to_datetime(df['release_date'])
df['year'] = df['release_date'].dt.year

print(f"Датасет после очистки: {df.shape[0]} строк")


# --- 3. БАЗОВАЯ СТАТИСТИКА ---
print("\n=== БАЗОВАЯ СТАТИСТИКА ===")
print(df[['budget', 'revenue', 'profit', 'vote_average']].describe().round(2))

print(f"\nСредний рейтинг фильмов: {df['vote_average'].mean():.2f}")
print(f"Самый прибыльный фильм: {df.loc[df['profit'].idxmax(), 'title']}")
print(f"Самый убыточный фильм: {df.loc[df['profit'].idxmin(), 'title']}")


# --- 4. ВИЗУАЛИЗАЦИЯ ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Анализ фильмов", fontsize=16, fontweight='bold')

# График 1: Распределение рейтингов
axes[0, 0].hist(df['vote_average'], bins=20, color='steelblue', edgecolor='white')
axes[0, 0].set_title("Распределение рейтингов")
axes[0, 0].set_xlabel("Рейтинг")
axes[0, 0].set_ylabel("Количество фильмов")

# График 2: Бюджет vs Выручка
axes[0, 1].scatter(df['budget'] / 1e6, df['revenue'] / 1e6, alpha=0.4, color='coral')
axes[0, 1].set_title("Бюджет vs Выручка (млн $)")
axes[0, 1].set_xlabel("Бюджет")
axes[0, 1].set_ylabel("Выручка")

# График 3: Количество фильмов по годам
films_by_year = df.groupby('year').size()
axes[1, 0].plot(films_by_year.index, films_by_year.values, color='green', linewidth=2)
axes[1, 0].set_title("Количество фильмов по годам")
axes[1, 0].set_xlabel("Год")
axes[1, 0].set_ylabel("Количество")

# График 4: Топ-10 самых прибыльных фильмов
top10 = df.nlargest(10, 'profit')[['title', 'profit']]
axes[1, 1].barh(top10['title'], top10['profit'] / 1e6, color='mediumpurple')
axes[1, 1].set_title("Топ-10 прибыльных фильмов (млн $)")
axes[1, 1].set_xlabel("Прибыль")

plt.tight_layout()
plt.savefig("analysis.png", dpi=150)
plt.show()
print("\nГрафики сохранены в analysis.png")


# --- 5. ВЫВОДЫ ---
print("\n=== ВЫВОДЫ ===")
print(f"• Всего проанализировано фильмов: {len(df)}")
print(f"• Средний бюджет: ${df['budget'].mean()/1e6:.1f} млн")
print(f"• Средняя выручка: ${df['revenue'].mean()/1e6:.1f} млн")
print(f"• Корреляция бюджета и выручки: {df['budget'].corr(df['revenue']):.2f}")
print(f"• % прибыльных фильмов: {(df['profit'] > 0).mean()*100:.1f}%")