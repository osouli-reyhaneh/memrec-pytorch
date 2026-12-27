import torch
import torch.nn as nn
import torch.nn.functional as F

class LMMemoryDistiller(nn.Module):
    """
    Lightweight LM_Mem: Background memory manager that distills high-signal
    collaborative memory graph subgraphs into clean semantic prompts/representations,
    preventing context overload and noise for downstream LLM_Rec.
    """
    def __init__(self, item_dim=64):
        super(LMMemoryDistiller, self).__init__()
        self.distill_gate = nn.Sequential(
            nn.Linear(item_dim * 2, item_dim),
            nn.ReLU(),
            nn.Linear(item_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, user_emb, collaborative_embs):
        # user_emb: (batch_size, dim)
        # collaborative_embs: (batch_size, num_cand, dim)
        batch_size, num_cand, dim = collaborative_embs.size()
        user_expanded = user_emb.unsqueeze(1).expand(-1, num_cand, -1)
        pair = torch.cat([user_expanded, collaborative_embs], dim=-1)
        gates = self.distill_gate(pair) # (batch, num_cand, 1)
        distilled_repr = torch.sum(gates * collaborative_embs, dim=1) / (torch.sum(gates, dim=1) + 1e-8)
        return distilled_repr

class LLMRecEngine(nn.Module):
    """
    Heavyweight LLM_Rec: Consumes distilled collaborative semantic memory
    alongside user profile to produce accurate recommendation rankings.
    """
    def __init__(self, num_users, num_items, embed_dim=64):
        super(LLMRecEngine, self).__init__()
        self.user_embedding = nn.Embedding(num_users + 1, embed_dim)
        self.item_embedding = nn.Embedding(num_items + 1, embed_dim)
        self.lm_mem = LMMemoryDistiller(item_dim=embed_dim)

        self.reasoning_head = nn.Sequential(
            nn.Linear(embed_dim * 3, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user_ids, target_item_ids, collab_item_ids):
        # user_ids: (B,)
        # target_item_ids: (B,)
        # collab_item_ids: (B, num_collab)
        u_emb = self.user_embedding(user_ids)
        t_emb = self.item_embedding(target_item_ids)
        c_embs = self.item_embedding(collab_item_ids)

        distilled_collab = self.lm_mem(u_emb, c_embs)
        combined_features = torch.cat([u_emb, distilled_collab, t_emb], dim=-1)
        scores = self.reasoning_head(combined_features).squeeze(-1)
        return scores
