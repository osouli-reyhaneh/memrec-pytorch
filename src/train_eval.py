import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from memory_graph import CollaborativeMemoryGraph
from memrec_engine import LLMRecEngine

class MemRecDataset(Dataset):
    def __init__(self, samples, memory_graph, num_collab_pad=5):
        self.samples = samples
        self.memory_graph = memory_graph
        self.num_collab_pad = num_collab_pad

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        user_id, item_id, label = self.samples[idx]
        collab_items = self.memory_graph.get_collaborative_context(user_id, max_peers=3, max_peer_items=2)
        if len(collab_items) == 0:
            collab_items = [0] * self.num_collab_pad
        elif len(collab_items) < self.num_collab_pad:
            collab_items = collab_items + [0] * (self.num_collab_pad - len(collab_items))
        else:
            collab_items = collab_items[:self.num_collab_pad]
        
        return (
            torch.tensor(user_id, dtype=torch.long),
            torch.tensor(item_id, dtype=torch.long),
            torch.tensor(collab_items, dtype=torch.long),
            torch.tensor(label, dtype=torch.float32)
        )

def load_data(filepath, max_users=250):
    df = pd.read_csv(filepath, sep='\t', names=['user_id', 'item_id', 'rating', 'timestamp'])
    filtered_users = df['user_id'].unique()[:max_users]
    df = df[df['user_id'].isin(filtered_users)].copy()
    return df

def evaluate_metrics(model, test_cases, memory_graph, num_items, device, k=10):
    model.eval()
    hits, ndcgs = [], []
    num_collab_pad = 5

    with torch.no_grad():
        for user_id, pos_item in test_cases:
            collab = memory_graph.get_collaborative_context(user_id, max_peers=3, max_peer_items=2)
            if len(collab) == 0:
                collab = [0] * num_collab_pad
            elif len(collab) < num_collab_pad:
                collab = collab + [0] * (num_collab_pad - len(collab))
            else:
                collab = collab[:num_collab_pad]

            # Sample 99 negatives
            negs = np.random.choice([i for i in range(1, num_items + 1) if i != pos_item], 99, replace=False)
            candidate_items = [pos_item] + list(negs)

            user_tensor = torch.tensor([user_id] * 100, dtype=torch.long).to(device)
            item_tensor = torch.tensor(candidate_items, dtype=torch.long).to(device)
            collab_tensor = torch.tensor([collab] * 100, dtype=torch.long).to(device)

            scores = model(user_tensor, item_tensor, collab_tensor).cpu().numpy()
            ranked_indices = np.argsort(scores)[::-1]
            pos_rank = np.where(ranked_indices == 0)[0][0]

            if pos_rank < k:
                hits.append(1.0)
                ndcgs.append(1.0 / math.log2(pos_rank + 2))
            else:
                hits.append(0.0)
                ndcgs.append(0.0)

    return float(np.mean(hits)), float(np.mean(ndcgs))

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("MemRec: Collaborative Memory-Augmented Agentic Recommender System")
    print(f"ACL 2026 Replication | Device: {device}")
    print("=" * 65)

    data_path = os.path.join("data", "u.data")
    df = load_data(data_path, max_users=250)
    
    num_users = int(df['user_id'].max())
    num_items = int(df['item_id'].max())
    print(f"Dataset summary: {num_users} Users, {num_items} Items, {len(df)} Interactions")

    # Build collaborative memory graph
    print("Constructing Collaborative Memory Graph (LM_Mem background)...")
    graph = CollaborativeMemoryGraph()
    for _, row in df.iterrows():
        graph.add_interaction(int(row['user_id']), int(row['item_id']), rating=float(row['rating']))

    # Train / test split (leave-one-out)
    train_samples = []
    test_cases = []
    
    for uid, group in df.groupby('user_id'):
        items = group.sort_values('timestamp')['item_id'].tolist()
        if len(items) > 3:
            test_cases.append((uid, items[-1]))
            for it in items[:-1]:
                train_samples.append((uid, it, 1.0))
                # Add negative sample
                neg = np.random.randint(1, num_items + 1)
                train_samples.append((uid, neg, 0.0))

    train_dataset = MemRecDataset(train_samples, graph)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    model = LLMRecEngine(num_users=num_users, num_items=num_items, embed_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    print("\nStarting Decoupled Memory-Augmented Optimization:")
    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0
        for u_batch, it_batch, col_batch, lbl_batch in train_loader:
            u_batch = u_batch.to(device)
            it_batch = it_batch.to(device)
            col_batch = col_batch.to(device)
            lbl_batch = lbl_batch.to(device)

            optimizer.zero_grad()
            preds = model(u_batch, it_batch, col_batch)
            loss = criterion(preds, lbl_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(lbl_batch)

        avg_loss = total_loss / len(train_dataset)
        hit10, ndcg10 = evaluate_metrics(model, test_cases, graph, num_items, device, k=10)
        print(f"Epoch {epoch:02d}/05 | Loss: {avg_loss:.4f} | Hit@10: {hit10:.4f} | NDCG@10: {ndcg10:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = os.path.join("checkpoints", "memrec_weights.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"\nTraining completed! Model weights saved to: {ckpt_path}")

if __name__ == "__main__":
    main()
