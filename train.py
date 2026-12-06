import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import NeuMF

# تنظیم سید برای تکرارپذیری نتایج
np.random.seed(42)
torch.manual_seed(42)

# --- 1. بارگذاری و آماده‌سازی داده‌ها ---
print("Loading MovieLens 100K dataset...")
ratings_path = os.path.join("data", "ml-100k", "u.data")
df = pd.read_csv(ratings_path, sep="\t", names=["user_id", "item_id", "rating", "timestamp"])

# صفر-مبنا کردن شناسه‌ها (0-indexed)
df["user_id"] = df["user_id"] - 1
df["item_id"] = df["item_id"] - 1

num_users = df["user_id"].nunique()
num_items = df["item_id"].max() + 1
print(f"Total Users: {num_users}, Total Items: {num_items}, Total Ratings: {len(df)}")

# مرتب‌سازی بر اساس زمان برای روش Leave-One-Out (دقیقاً متدولوژی مقاله)
df = df.sort_values(by=["user_id", "timestamp"])

# ساخت مجموعه آیتم‌های تعامل‌داشته هر کاربر
user_interactions = df.groupby("user_id")["item_id"].apply(set).to_dict()

# تقسیم به Train و Test (آخرین فیلم هر کاربر برای تست)
train_ratings = []
test_ratings = {}

for user, items in df.groupby("user_id")["item_id"]:
    item_list = list(items)
    test_ratings[user] = item_list[-1]
    for item in item_list[:-1]:
        train_ratings.append((user, item))

# ساخت نمونه‌های منفی برای بخش ارزیابی تست (99 آیتم منفی برای هر کاربر)
all_items_set = set(range(num_items))
test_negatives = {}
for u in range(num_users):
    negatives = list(all_items_set - user_interactions[u])
    test_negatives[u] = np.random.choice(negatives, 99, replace=False)

# --- 2. کلاس Dataset و Negative Sampling برای آموزش ---
class NCFDataset(Dataset):
    def __init__(self, train_positives, num_items, num_negatives=4):
        self.train_positives = train_positives
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.users = []
        self.items = []
        self.labels = []
        self._sample_negatives()

    def _sample_negatives(self):
        self.users = []
        self.items = []
        self.labels = []
        for u, i in self.train_positives:
            # نمونه مثبت
            self.users.append(u)
            self.items.append(i)
            self.labels.append(1.0)
            # نمونه‌های منفی
            for _ in range(self.num_negatives):
                neg = np.random.randint(self.num_items)
                while neg in user_interactions[u]:
                    neg = np.random.randint(self.num_items)
                self.users.append(u)
                self.items.append(neg)
                self.labels.append(0.0)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return (torch.tensor(self.users[idx], dtype=torch.long),
                torch.tensor(self.items[idx], dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.float32))

# --- 3. تابع ارزیابی (Hit Ratio@10 و NDCG@10) ---
def evaluate(model, test_ratings, test_negatives):
    model.eval()
    hits, ndcgs = [], []
    with torch.no_grad():
        for u, target_item in test_ratings.items():
            candidate_items = [target_item] + list(test_negatives[u])
            u_tensor = torch.tensor([u] * 100, dtype=torch.long)
            i_tensor = torch.tensor(candidate_items, dtype=torch.long)
            
            predictions = model(u_tensor, i_tensor).numpy()
            rank = np.argsort(-predictions)
            top_10 = [candidate_items[idx] for idx in rank[:10]]
            
            if target_item in top_10:
                hits.append(1)
                idx = top_10.index(target_item)
                ndcgs.append(math.log(2) / math.log(idx + 2))
            else:
                hits.append(0)
                ndcgs.append(0)
                
    return np.mean(hits), np.mean(ndcgs)

# --- 4. حلقه آموزش (Training Loop) ---
device = torch.device("cpu")
model = NeuMF(num_users, num_items).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 5
BATCH_SIZE = 256

print("\nStarting Training NeuMF on CPU...")
for epoch in range(1, EPOCHS + 1):
    train_dataset = NCFDataset(train_ratings, num_items, num_negatives=4)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    model.train()
    total_loss = 0.0
    for batch_users, batch_items, batch_labels in train_loader:
        optimizer.zero_grad()
        predictions = model(batch_users, batch_items)
        loss = criterion(predictions, batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    avg_loss = total_loss / len(train_loader)
    hr, ndcg = evaluate(model, test_ratings, test_negatives)
    print(f"Epoch [{epoch}/{EPOCHS}] - Loss: {avg_loss:.4f} | HR@10: {hr:.4f} | NDCG@10: {ndcg:.4f}")

print("\nTraining completed successfully!")
