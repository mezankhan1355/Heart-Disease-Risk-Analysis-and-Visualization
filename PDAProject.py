# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import StringIO

# -----------------------------
# Dataset (Embedded inside code)
# -----------------------------
data_text = """age,sex,cp,trestbps,chol,target
63,1,3,145,233,1
37,1,2,130,250,1
41,0,1,130,204,1
56,1,1,120,236,1
57,0,0,120,354,1
54,1,0,140,239,0
48,0,2,130,275,0
49,1,1,130,266,0
"""

# Convert text to DataFrame
data = pd.read_csv(StringIO(data_text))

# -----------------------------
# Basic Information
# -----------------------------
print("First 5 rows:\n", data.head())
print("\nDataset Summary:\n", data.describe())

# -----------------------------
# Handle Missing Values
# -----------------------------
data = data.fillna(data.mean())

# -----------------------------
# Visualization Section
# -----------------------------

# 1. Age Distribution
plt.figure()
data['age'].hist(bins=10)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

# 2. Cholesterol Distribution
plt.figure()
data['chol'].hist(bins=10)
plt.title("Cholesterol Distribution")
plt.xlabel("Cholesterol")
plt.ylabel("Frequency")

# 3. Age vs Cholesterol
plt.figure()
plt.scatter(data['age'], data['chol'])
plt.title("Age vs Cholesterol")
plt.xlabel("Age")
plt.ylabel("Cholesterol")

# 4. Age vs Blood Pressure
plt.figure()
plt.scatter(data['age'], data['trestbps'])
plt.title("Age vs Blood Pressure")
plt.xlabel("Age")
plt.ylabel("Blood Pressure")

# 5. Heart Disease Count
plt.figure()
data['target'].value_counts().plot(kind='bar')
plt.title("Heart Disease Count (0 = No, 1 = Yes)")
plt.xlabel("Condition")
plt.ylabel("Count")

# 6. Gender vs Heart Disease
plt.figure()
pd.crosstab(data['sex'], data['target']).plot(kind='bar')
plt.title("Gender vs Heart Disease")
plt.xlabel("Gender (0 = Female, 1 = Male)")
plt.ylabel("Count")

# 7. Average Cholesterol by Age
plt.figure()
data.groupby('age')['chol'].mean().plot()
plt.title("Average Cholesterol by Age")
plt.xlabel("Age")
plt.ylabel("Average Cholesterol")

# -----------------------------
# Show Graphs
# -----------------------------
plt.show()

print("\nProject Completed Successfully!")