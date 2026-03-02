# Netflix / Media Dataset - EDA Project
# Internship Project - Data Science

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("netflix_titles.csv")

# Display basic info
print("Dataset Shape:", df.shape)
print("\nColumns:\n", df.columns)
print("\nMissing Values:\n", df.isnull().sum())

# Data Cleaning
# Convert date_added to datetime
df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

# Extract year added
df['year_added'] = df['date_added'].dt.year

# Fill missing country with 'Unknown'
df['country'] = df['country'].fillna("Unknown")

# 1️⃣ Count by Type (Movie / TV Show)
plt.figure()
sns.countplot(x='type', data=df)
plt.title("Count of Content by Type")
plt.xlabel("Type")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("1_content_type_count.png")
plt.show()

# 2️⃣ Content Growth Over Years
plt.figure()
df['year_added'].value_counts().sort_index().plot()
plt.title("Content Growth Over Time")
plt.xlabel("Year Added")
plt.ylabel("Number of Titles")
plt.tight_layout()
plt.savefig("2_content_growth.png")
plt.show()

# 3️⃣ Top 10 Genres
# Split genres
genres = df['listed_in'].str.split(', ')
genres = genres.explode()
top_genres = genres.value_counts().head(10)
plt.figure()
top_genres.plot(kind='bar')
plt.title("Top 10 Genres")
plt.xlabel("Genre")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("3_top_10_genres.png")
plt.show()

# 4️⃣ Runtime Distribution (Movies Only)
# Extract numeric duration for movies
movies = df[df['type'] == "Movie"].copy()
movies['duration'] = movies['duration'].str.replace(" min", "")
movies['duration'] = pd.to_numeric(movies['duration'], errors='coerce')

plt.figure()
sns.histplot(movies['duration'], bins=30, kde=True)
plt.title("Movie Runtime Distribution")
plt.xlabel("Duration (Minutes)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("4_runtime_distribution.png")
plt.show()

# ----------------------------
# 5️⃣ Top 10 Years with Most Releases
# ----------------------------

top_years = df['release_year'].value_counts().head(10)

plt.figure()
top_years.sort_index().plot(kind='bar')
plt.title("Top 10 Release Years")
plt.xlabel("Year")
plt.ylabel("Number of Titles")
plt.tight_layout()
plt.savefig("5_top_10_release_years.png")
plt.show()

# ----------------------------
# 6️⃣ Movies vs TV Shows Over Time
# ----------------------------

content_trend = df.groupby(['year_added', 'type']).size().unstack()

plt.figure()
content_trend.plot()
plt.title("Movies vs TV Shows Added Over Time")
plt.xlabel("Year")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("6_movies_vs_tv_trend.png")
plt.show()

# ----------------------------
# 7️⃣ Summary Report
# ----------------------------

print("\n========== SUMMARY ==========")
print("Total Titles:", len(df))
print("Total Movies:", len(df[df['type'] == 'Movie']))
print("Total TV Shows:", len(df[df['type'] == 'TV Show']))
print("Most Common Genre:", top_genres.index[0])
print("Year with Most Additions:", df['year_added'].value_counts().idxmax())
print("=============================")