import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# 1. Basic Info
print(df.head())
print(df.info())
print(df.describe())

# 2. Missing Values
print(df.isnull().sum())

# 3. Histogram
df.hist(figsize=(10,8))
plt.show()

# 4. Boxplot
plt.figure(figsize=(6,4))
sns.boxplot(x=df['Age'])
plt.show()

# 5. Correlation Matrix
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.show()

# 6. Pairplot
sns.pairplot(df)
plt.show()

# 7. Survival Count
sns.countplot(x='Survived', data=df)
plt.show()

# 8. Gender vs Survival
sns.countplot(x='Sex', hue='Survived', data=df)
plt.show()

# Histogram
fig = px.histogram(df, x="Age", title="Age Distribution")
fig.show()

# Scatter Plot
fig = px.scatter(df, x="Age", y="Fare", color="Survived",
                 title="Age vs Fare")
fig.show()

# Pie Chart
fig = px.pie(df, names="Survived", title="Survival Distribution")
fig.show()

# Bar Chart
fig = px.bar(df, x="Pclass", color="Survived",
             title="Passenger Class vs Survival")
