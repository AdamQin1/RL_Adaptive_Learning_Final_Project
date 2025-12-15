import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from dkt.data_utils import load_id_maps
from dkt.dataset import InteractionDataset, collate_fn
from dkt.model import DKT

DATA_DIR = "data"
ARTIFACTS_DIR = "artifacts"
TEST_FILE = os.path.join(DATA_DIR, "test.csv")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "dkt_model.pth")

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    q_map_path = os.path.join(ARTIFACTS_DIR, "question_id_map.json")
    c_map_path = os.path.join(ARTIFACTS_DIR, "concept_id_map.json")

    q_map, c_map = load_id_maps(q_map_path, c_map_path)

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    cfg = checkpoint["config"]

    use_concepts = bool(cfg.get("use_concepts", True))

    model = DKT(
        num_questions=cfg["num_questions"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        use_concepts=use_concepts,
        num_concepts=cfg.get("num_concepts", 0),
        concept_embed_dim=cfg.get("concept_embed_dim", 64),
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    dataset = InteractionDataset(
        TEST_FILE, q_map, c_map,
        use_concepts=use_concepts,
        max_seq_len=int(cfg.get("max_seq_len", 100))
    )
    loader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn)

    y_true = []
    y_pred = []

    
    print(f"[Eval] samples={len(dataset)} use_concepts={use_concepts} device={device}")

    with torch.no_grad():
        for q, y, c in loader:
            q, y, c = q.to(device), y.to(device), c.to(device)

            y_in = y.clone()
            y_in[y_in < 0] = 0.0
            logits = model(q[:, :-1], y_in[:, :-1], c[:, :-1] if use_concepts else None)

            next_q = q[:, 1:]
            target = y[:, 1:]

            pred = torch.gather(logits, 2, next_q.unsqueeze(-1)).squeeze(-1)
            pred_prob = torch.sigmoid(pred)

            mask = (next_q > 0) & (target != -1)

            if mask.sum().item() == 0:
                continue

            y_true.extend(target[mask].cpu().numpy().astype(np.float32))
            y_pred.extend(pred_prob[mask].cpu().numpy().astype(np.float32))

    if len(y_true) == 0:
        print("No valid data points found for evaluation.")
        return

    auc = roc_auc_score(y_true, y_pred)
    print(f"Test AUC: {auc:.4f}")

if __name__ == "__main__":
    evaluate()
