import torch
import torch.nn as nn

class DKT(nn.Module):
    def __init__(self, num_questions, embed_dim, hidden_dim, use_concepts, num_concepts, concept_embed_dim):
        super(DKT, self).__init__()
        
        self.use_concepts = use_concepts
        
        self.q_embed = nn.Embedding(num_questions + 1, embed_dim, padding_idx=0)

        if self.use_concepts:
            self.c_embed = nn.Embedding(max(num_concepts, 1) + 1, concept_embed_dim, padding_idx=0)
            in_dim = embed_dim + concept_embed_dim + 1  
        else:
            self.c_embed = None
            in_dim = embed_dim + 1

        self.proj = nn.Linear(in_dim, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, num_questions + 1)

    def forward(self, q, y, c=None):
        
        q_e = self.q_embed(q)
        
        y = y.unsqueeze(-1)

        if self.use_concepts:
            c_e = self.c_embed(c)
            
            x = torch.cat([q_e, c_e, y], dim=-1)
        else:
            x = torch.cat([q_e, y], dim=-1)

        
        x = self.proj(x)
        h, _ = self.lstm(x)
        
        
        return self.out(h)