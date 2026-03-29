import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR, "data", "titanic.csv")
cleaned_path = os.path.join(BASE_DIR, "data", "cleaned_titanic.csv")
image_path = os.path.join(BASE_DIR, "images")

os.makedirs(image_path, exist_ok=True)

df = pd.read_csv(data_path)

print("\nFirst 5 Rows:\n", df.head())
print("\nDataset Info:\n")
df.info()
print("\nStatistical Summary:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())

df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

if 'Cabin' in df.columns:
    df.drop(columns=['Cabin'], inplace=True)

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

sns.set(style="whitegrid")

plt.figure()
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.savefig(os.path.join(image_path, "survival_count.png"))
plt.close()

plt.figure()
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.savefig(os.path.join(image_path, "survival_by_gender.png"))
plt.close()

plt.figure()
sns.histplot(df['Age'], bins=30)
plt.title("Age Distribution")
plt.savefig(os.path.join(image_path, "age_distribution.png"))
plt.close()

df['AgeGroup'] = pd.cut(
    df['Age'],
    bins=[0, 12, 20, 40, 60, 80],
    labels=['Child', 'Teen', 'Adult', 'MidAge', 'Senior']
)

for col in ['Name', 'Ticket', 'PassengerId']:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

df.to_csv(cleaned_path, index=False)

print("\nFinal Dataset Preview:\n", df.head())
print("\n✅ Project Completed Successfully!")
print("Files saved in:")
print("- data/cleaned_titanic.csv")
print("- images/")