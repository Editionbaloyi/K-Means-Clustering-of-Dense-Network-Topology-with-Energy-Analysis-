# Hard-to-count dense K-Means clustered network with centroids
# Goal: make visual counting difficult so students must use code to answer questions
# Use the Python interpreter directly

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.cluster import KMeans
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata
import matplotlib.cm as cm
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Check if all required libraries are installed
try:
    print("✓ All required libraries imported successfully")
    print(f"  - NumPy version: {np.__version__}")
    print(f"  - Pandas version: {pd.__version__}")
    print(f"  - Matplotlib version: {plt.matplotlib.__version__}")
    print(f"  - NetworkX version: {nx.__version__}")
    print(f"  - Scikit-learn version: {KMeans.__module__.split('.')[0]}")
except Exception as e:
    print(f"Error importing libraries: {e}")
    print("Please install required libraries using: pip install numpy pandas matplotlib networkx scikit-learn scipy")
    exit(1)

# -------------------------------------------------
# 1. Create a very dense graph with 600 nodes
# -------------------------------------------------
print("\nCreating dense network with 600 nodes...")
sizes = [85, 95, 80, 90, 75, 90, 85]   # total = 600

p_in = [0.30, 0.28, 0.32, 0.29, 0.31, 0.27, 0.30]
p_out = 0.05

n_blocks = len(sizes)
probs = np.full((n_blocks, n_blocks), p_out, dtype=float)
for i in range(n_blocks):
    probs[i, i] = p_in[i]

G = nx.stochastic_block_model(sizes, probs, seed=42)
print(f"✓ Network created with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

# -------------------------------------------------
# 2. Force overlapping cluster positions
# -------------------------------------------------
print("Generating node positions...")
base_pos = nx.spring_layout(G, seed=42, k=0.11, iterations=300)

nodes = list(G.nodes())
xy = np.array([base_pos[n] for n in nodes])

# Normalize first
xy[:, 0] = (xy[:, 0] - xy[:, 0].min()) / (xy[:, 0].max() - xy[:, 0].min())
xy[:, 1] = (xy[:, 1] - xy[:, 1].min()) / (xy[:, 1].max() - xy[:, 1].min())

# Manually compress communities closer together to make counting harder
community_centers = np.array([
    [0.25, 0.45],
    [0.38, 0.68],
    [0.52, 0.74],
    [0.68, 0.55],
    [0.68, 0.28],
    [0.48, 0.20],
    [0.22, 0.22]
])

membership = []
for block_id, sz in enumerate(sizes):
    membership.extend([block_id] * sz)
membership = np.array(membership)

new_xy = np.zeros_like(xy)
for block_id in range(len(sizes)):
    idx = np.where(membership == block_id)[0]
    local = xy[idx].copy()

    # recenter each block around its own mean
    local[:, 0] -= local[:, 0].mean()
    local[:, 1] -= local[:, 1].mean()

    # compress spread to make nodes overlap more
    local *= 0.18

    # add slight random jitter
    local += np.random.normal(0, 0.025, local.shape)

    # move to target center
    local += community_centers[block_id]
    new_xy[idx] = local

# Scale to plotting coordinates
x = new_xy[:, 0] * 100
y = new_xy[:, 1] * 100

# -------------------------------------------------
# 3. Hidden energy values
# -------------------------------------------------
energy = np.random.randint(10, 101, size=len(nodes))

df = pd.DataFrame({
    "Node": [f"N{n}" for n in nodes],
    "X": x,
    "Y": y,
    "Energy": energy
})

print(f"✓ Dataframe created with {len(df)} nodes")

# -------------------------------------------------
# 4. KMeans clustering on node positions
# -------------------------------------------------
# YOU CAN MODIFY THIS VALUE FOR THE EXPERIMENT (k = 7 or k = 3)
k = 3  # Change to 3 for Part 2 experiment
print(f"\nApplying K-Means clustering with k={k}...")

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(df[["X", "Y"]])
centroids = kmeans.cluster_centers_

print(f"✓ Clustering completed")
for cluster_id in sorted(df["Cluster"].unique()):
    cluster_size = len(df[df["Cluster"] == cluster_id])
    print(f"  - Cluster {cluster_id}: {cluster_size} nodes")

# -------------------------------------------------
# 5. Build plotting graph with node names
# -------------------------------------------------
G2 = nx.Graph()
for u, v in G.edges():
    G2.add_edge(f"N{u}", f"N{v}")

coord_map = dict(zip(df["Node"], zip(df["X"], df["Y"])))

cluster_colors = {
    0: "#e41a1c",  # red
    1: "#377eb8",  # blue
    2: "#984ea3",  # purple
    3: "#999999",  # gray
    4: "#a65628",  # brown
    5: "#ff7f00",  # orange
    6: "#f781bf",  # pink
}

# -------------------------------------------------
# 6. Dense network plot
# -------------------------------------------------
print("\nGenerating visualizations...")
plt.figure(figsize=(12, 12), facecolor="#efefef")
ax = plt.gca()
ax.set_facecolor("#efefef")

# Draw edges
nx.draw_networkx_edges(
    G2,
    pos=coord_map,
    edge_color="black",
    width=0.35,
    alpha=0.10
)

# Draw nodes by cluster
for cluster_id in sorted(df["Cluster"].unique()):
    cluster_nodes = df[df["Cluster"] == cluster_id]["Node"].tolist()
    color = cluster_colors.get(cluster_id, "#000000")
    nx.draw_networkx_nodes(
        G2,
        pos=coord_map,
        nodelist=cluster_nodes,
        node_color=color,
        node_size=95,
        alpha=0.82,
        linewidths=0.25,
        edgecolors="white"
    )

# Draw centroids
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    s=430,
    c="black",
    marker="X",
    linewidths=1.5,
    label="Centroids"
)

plt.title(f"Dense K-Means Clustered Network with Centroids (k={k})", fontsize=15)
plt.axis("off")
plt.legend()
plt.tight_layout()
plt.savefig("network_2d_plot.png", dpi=150, bbox_inches='tight')
plt.show()
print("✓ 2D network plot saved as 'network_2d_plot.png'")

# -------------------------------------------------
# 7. 3D scatter plot
# -------------------------------------------------
fig = plt.figure(figsize=(11, 9))
ax = fig.add_subplot(111, projection="3d")

for cluster_id in sorted(df["Cluster"].unique()):
    cdf = df[df["Cluster"] == cluster_id]
    ax.scatter(
        cdf["X"], cdf["Y"], cdf["Energy"],
        s=12,
        alpha=0.85,
        label=f"Cluster {cluster_id}"
    )

centroid_energy = []
for cluster_id in sorted(df["Cluster"].unique()):
    centroid_energy.append(df[df["Cluster"] == cluster_id]["Energy"].mean())

ax.scatter(
    centroids[:, 0],
    centroids[:, 1],
    centroid_energy,
    s=250,
    c="black",
    marker="X",
    label="Centroids"
)

ax.set_title(f"3D Clustered Network with Node Energy (k={k})")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Energy")
ax.legend()
plt.tight_layout()
plt.savefig("network_3d_scatter.png", dpi=150)
plt.show()
print("✓ 3D scatter plot saved as 'network_3d_scatter.png'")

# -------------------------------------------------
# 8. Smooth 3D surface plot
# -------------------------------------------------
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

# Create grid for smooth interpolation
grid_x, grid_y = np.meshgrid(
    np.linspace(df["X"].min(), df["X"].max(), 150),
    np.linspace(df["Y"].min(), df["Y"].max(), 150)
)

# Interpolate energy values onto grid
grid_z = griddata(
    (df["X"], df["Y"]),
    df["Energy"],
    (grid_x, grid_y),
    method='cubic'  # smooth interpolation
)

# Plot smooth surface with colormap
surf = ax.plot_surface(
    grid_x,
    grid_y,
    grid_z,
    cmap=cm.viridis,
    linewidth=0,
    antialiased=True,
    alpha=0.85
)

# Add color bar
fig.colorbar(surf, ax=ax, shrink=0.6, aspect=12, label="Energy Level")

# Overlay actual nodes (small)
ax.scatter(
    df["X"], df["Y"], df["Energy"],
    s=5,
    alpha=0.4,
    color='blue'
)

# Overlay centroids
ax.scatter(
    centroids[:, 0],
    centroids[:, 1],
    centroid_energy,
    s=250,
    c="red",
    marker="X",
    label="Centroids"
)

ax.set_title(f"Smooth 3D Energy Surface with K-Means Clusters (k={k})")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Energy")
ax.legend()
plt.tight_layout()
plt.savefig("network_3d_surface.png", dpi=150)
plt.show()
print("✓ 3D surface plot saved as 'network_3d_surface.png'")

# -------------------------------------------------
# 9. Statistical Analysis
# -------------------------------------------------
print("\n" + "="*50)
print("STATISTICAL ANALYSIS")
print("="*50)

# Cluster statistics
print("\nCluster Statistics:")
print("-" * 50)
cluster_stats = df.groupby('Cluster').agg({
    'Energy': ['count', 'mean', 'min', 'max', 'std']
}).round(2)
print(cluster_stats)

# Find critical nodes
print("\nCritical Nodes Analysis:")
print("-" * 50)
lowest_energy_nodes = df.nsmallest(5, 'Energy')
print("5 Nodes with Lowest Energy:")
print(lowest_energy_nodes[['Node', 'Energy', 'Cluster', 'X', 'Y']].to_string(index=False))

highest_energy_nodes = df.nlargest(5, 'Energy')
print("\n5 Nodes with Highest Energy:")
print(highest_energy_nodes[['Node', 'Energy', 'Cluster', 'X', 'Y']].to_string(index=False))

# Cluster centroids
print("\nCluster Centroids (X, Y coordinates):")
print("-" * 50)
for i, centroid in enumerate(centroids):
    print(f"Cluster {i}: ({centroid[0]:.2f}, {centroid[1]:.2f})")

print("\n✓ Analysis complete!")
print("All plots saved to current directory")