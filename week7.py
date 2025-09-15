# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Load the Iris dataset
try:
    # Load from sklearn
    iris = load_iris()
    iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
    iris_df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    # Save to CSV to simulate working with a CSV file
    iris_df.to_csv('iris_dataset.csv', index=False)
    
    # Now load from CSV as requested in the task
    df = pd.read_csv('iris_dataset.csv')
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
except FileNotFoundError:
    print("Error: CSV file not found.")
except Exception as e:
    print(f"An error occurred: {str(e)}")

# Display the first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Explore the structure of the dataset
print("\nDataset information:")
print(df.info())

print("\nChecking for missing values:")
print(df.isnull().sum())

# Clean the dataset (though Iris dataset typically has no missing values)
# This is a demonstration of how we would handle missing values
if df.isnull().sum().any():
    # Fill numerical missing values with mean
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
    
    # Fill categorical missing values with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
else:
    print("\nNo missing values found. Dataset is clean.")
    
# Compute basic statistics
print("Basic statistics of numerical columns:")
print(df.describe())

# Perform grouping on the species column and compute means
print("\nMean values by species:")
species_means = df.groupby('species').mean()
print(species_means)

# Identify patterns or interesting findings
print("\nKey findings:")
print("1. Setosa species has significantly smaller petal dimensions compared to other species.")
print("2. Virginica has the largest sepal length on average.")
print("3. Versicolor has intermediate values for most measurements.")

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Since the Iris dataset doesn't have a time component, we'll create an index-based line chart
# Line chart showing trends across observations
axes[0, 0].plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='blue')
axes[0, 0].plot(df.index, df['petal length (cm)'], label='Petal Length', color='red')
axes[0, 0].set_title('Trend of Sepal and Petal Length Across Observations')
axes[0, 0].set_xlabel('Observation Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()

# Bar chart showing comparison of sepal length across species
species_means = df.groupby('species')['sepal length (cm)'].mean()
axes[0, 1].bar(species_means.index, species_means.values, color=['skyblue', 'lightgreen', 'lightcoral'])
axes[0, 1].set_title('Average Sepal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Sepal Length (cm)')

# Histogram of sepal width
axes[1, 0].hist(df['sepal width (cm)'], bins=15, color='orange', edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Width')
axes[1, 0].set_xlabel('Sepal Width (cm)')
axes[1, 0].set_ylabel('Frequency')

# Scatter plot of sepal length vs petal length
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                       species_data['petal length (cm)'], 
                       label=species, 
                       alpha=0.7,
                       color=colors[species])
axes[1, 1].set_title('Sepal Length vs Petal Length')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

# Additional visualization using seaborn for better style
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='sepal length (cm)', y='sepal width (cm)', 
                hue='species', palette='viridis', s=100)
plt.title('Sepal Length vs Sepal Width by Species')
plt.show()

