import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dkt.data_utils import set_seed, build_id_maps
from dkt.dataset import InteractionDataset, collate_fn
from dkt.model import DKT

DATA_DIR = "data"
ARTIFACTS_DIR = "artifacts"
TRAIN_FILE = os.path.join(DATA_DIR, "train.xlsx")

MAX_SEQ_LEN = 100
EMBED_DIM = 64
HIDDEN_DIM = 128
CONCEPT_EMBED_DIM = 64
BATCH_SIZE = 32
EPOCHS = 25
LR = 1e-3
USE_CONCEPTS = True

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()

    loss_sum = 0.0
    n_points = 0 

    for q, y, c in loader:
        q, y, c = q.to(device), y.to(device), c.to(device)

        y_in = y.clone()
        y_in[y_in < 0] = 0.0
        logits = model(q[:, :-1], y_in[:, :-1], c[:, :-1] if USE_CONCEPTS else None)

        target = y[:, 1:]
        next_q = q[:, 1:]

        pred = torch.gather(logits, 2, next_q.unsqueeze(-1)).squeeze(-1)

        mask = (next_q > 0) & (target != -1)
        valid = int(mask.sum().item())
        if valid == 0:
            continue

        loss = criterion(pred[mask], target[mask])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_sum += float(loss.item()) * valid
        n_points += valid

    return loss_sum / max(n_points, 1)

if __name__ == "__main__":
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    q_map_path = os.path.join(ARTIFACTS_DIR, "question_id_map.json")
    c_map_path = os.path.join(ARTIFACTS_DIR, "concept_id_map.json")

    q_map, c_map = build_id_maps(TRAIN_FILE, USE_CONCEPTS, q_map_path, c_map_path)
    print(f"Questions: {len(q_map)}, Concepts: {len(c_map)}")

    dataset = InteractionDataset(
        TRAIN_FILE, q_map, c_map,
        use_concepts=USE_CONCEPTS,
        max_seq_len=MAX_SEQ_LEN
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    model = DKT(
        num_questions=len(q_map),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        use_concepts=USE_CONCEPTS,
        num_concepts=len(c_map),
        concept_embed_dim=CONCEPT_EMBED_DIM
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, loader, optimizer, criterion, device)
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {loss:.4f}")



    save_path = os.path.join(ARTIFACTS_DIR, "dkt_model.pth")
    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "num_questions": len(q_map),
            "num_concepts": len(c_map),
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "concept_embed_dim": CONCEPT_EMBED_DIM,
            "max_seq_len": MAX_SEQ_LEN,
            "use_concepts": USE_CONCEPTS,
        }
    }, save_path)
    print(f"Model saved to {save_path}")
