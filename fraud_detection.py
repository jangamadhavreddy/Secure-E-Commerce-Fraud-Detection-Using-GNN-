import os
import matplotlib
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

df = pd.read_csv(r'C:\Users\ADMIN\Downloads\Data set.csv')
print("Shape of dataset:", df.shape)
print("Columns:", df.columns)

print(df['is_fraud'].value_counts())  
print(df.info())
print(df.describe())

categorical_cols = df.select_dtypes(include=['object']).columns

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

df = df.fillna(0)

X = df.drop('is_fraud', axis=1)
y = df['is_fraud']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

importances = model.feature_importances_
features = X.columns
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(12,6))
sns.barplot(x=importances[indices], y=features[indices])
plt.title('Feature Importances')
plt.tight_layout()
plt.show()

def create_edge_index(df, edge_keys):
    edge_index = []
    key_maps = {k: {} for k in edge_keys}

    for idx, row in df.iterrows():
        for key in edge_keys:
            value = row[key]
            if value not in key_maps[key]:
                key_maps[key][value] = []
            for other in key_maps[key][value]:
                edge_index.append([idx, other])
                edge_index.append([other, idx])
            key_maps[key][value].append(idx)

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    return edge_index

class FraudGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels=64):
        super(FraudGNN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 2) 

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

edge_index = create_edge_index(df, edge_keys=["user_id", "ip_address"])

x = torch.tensor(X_scaled, dtype=torch.float)
target = df['is_fraud'].astype(int)
y = torch.tensor(target.values, dtype=torch.long)

data = Data(x=x, edge_index=edge_index, y=y)

idx = list(range(len(y)))
train_idx, test_idx = train_test_split(idx, stratify=y, test_size=0.2, random_state=42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FraudGNN(in_channels=x.shape[1]).to(device)
data = data.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = torch.nn.NLLLoss()

model.train()
for epoch in range(100):
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = criterion(out[train_idx], data.y[train_idx])
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}")
        
model.eval()
pred = out[test_idx].argmax(dim=1)
acc = pred.eq(data.y[test_idx]).sum().item() / len(test_idx)
print("Test Accuracy:", acc)

def visualize_fraud_subgraph(df, edge_index):

    if hasattr(edge_index, "shape") and edge_index.shape[0] == 2:
        edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    else:
        raise ValueError("edge_index must be a 2xN tensor")

    G_full = nx.Graph()
    G_full.add_edges_from(edges)

    fraud_nodes = set(df[df["is_fraud"] == 1].index.tolist())

    fraud_edges = [(u, v) for u, v in G_full.edges() if u in fraud_nodes and v in fraud_nodes]

    G_fraud = nx.Graph()
    G_fraud.add_edges_from(fraud_edges)

    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G_fraud, seed=42)
    nx.draw(
        G_fraud, pos,
        node_color="red",
        edge_color="gray",
        with_labels=True,
        node_size=300
    )
    plt.title("Fraud Ring Detection: Interconnected Fraudulent Nodes")
    plt.show()


visualize_fraud_subgraph(df, edge_index)

print("Number of fraud transactions:", df[df['is_fraud'] == 1].shape[0])

def plot_fraud_vs_nonfraud(df):
    if 'is_fraud' not in df.columns:
        print("Missing column 'is_fraud'")
        return
    fraud_counts = df['is_fraud'].value_counts().sort_index()
    fraud_labels = ['Non-Fraud', 'Fraud']

    plt.figure(figsize=(6, 5))
    sns.barplot(
        x=fraud_labels,
        y=fraud_counts.values,
        
    )


    plt.title("Transaction Class Distribution")
    plt.xlabel("Transaction Type")
    plt.ylabel("Number of Transactions")
    plt.tight_layout()
    plt.show()

plot_fraud_vs_nonfraud(df)


def plot_fraud_vs_nonfraud(df):
    fraud_counts = df['is_fraud'].value_counts()
    labels = ['Non-Fraud', 'Fraud']
    sizes = [fraud_counts.get(0, 0), fraud_counts.get(1, 0)]

    # Ensure the 'static' folder exists
    output_dir = 'static'
    os.makedirs(output_dir, exist_ok=True)

    # Plot and save
    plt.figure(figsize=(6, 6))
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'salmon'])
    plt.title('Fraud vs Non-Fraud Transactions')
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fraud_vs_nonfraud_piechart.png"))
    plt.close()
def run_pipeline(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    df = pd.read_csv(filepath)
    plot_fraud_vs_nonfraud(df)

    fraud_count = df['is_fraud'].sum()
    total = len(df)
    fraud_rate = fraud_count / total if total > 0 else 0

    return fraud_count, total, fraud_rate

def plot_fraud_bar_chart(df):
    counts = df['is_fraud'].value_counts()
    labels = ['Non-Fraud', 'Fraud']
    values = [counts.get(0, 0), counts.get(1, 0)]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=['skyblue', 'salmon'])
    plt.title("Fraud vs Non-Fraud Bar Chart")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("static/fraud_bar.png")
    plt.close()

def plot_feature_importance(X, y):
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    importances = model.feature_importances_
    feature_names = X.columns

    indices = importances.argsort()[::-1]

    plt.figure(figsize=(8, 6))
    plt.bar(range(len(importances)), importances[indices], color='green', align='center')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.title("Feature Importance (Random Forest)")
    plt.tight_layout()
    plt.savefig("static/feature_importance.png")
    plt.close()

def run_pipeline(filepath):
    df = pd.read_csv(filepath)

    os.makedirs("static", exist_ok=True)

    # Generate visualizations
    plot_fraud_bar_chart(df)

    X = df.drop(columns=['is_fraud'], errors='ignore')
    y = df['is_fraud']
    X = X.select_dtypes(include=['number'])

    if not X.empty:
        plot_feature_importance(X, y)

    fraud_count = y.sum()
    total = len(df)
    fraud_rate = fraud_count / total if total > 0 else 0

    return fraud_count, total, fraud_rate

