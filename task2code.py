import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("Mall_Customers.csv")

# Select features for clustering
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Apply K-Means clustering
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X)

# Add cluster labels to dataset
data['Cluster'] = kmeans.labels_

# Print first few clustered customers
print("Clustered Customer Data:")
print(data.head())

# Plot the clusters
plt.figure(figsize=(8, 6))
plt.scatter(
    X.iloc[:, 0],
    X.iloc[:, 1],
    c=data['Cluster']
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")
plt.show()
