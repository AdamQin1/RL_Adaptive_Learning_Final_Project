import json
import os
import random
import numpy as np
import pandas as pd
import torch

def set_seed(seed):
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_table(path):
    
    if path.endswith(".xlsx"):
        return pd.read_excel(path, engine="openpyxl")
    return pd.read_csv(path)

def parse_list(x):
    
    if pd.isna(x) or x == "":
        return []
    
    s = str(x).replace("[", "").replace("]", "")
    return [int(float(v)) for v in s.split(",") if v.strip()]

def parse_str_list(x):
    
    if pd.isna(x) or x == "":
        return []
    s = str(x).replace("[", "").replace("]", "")
    return [v.strip() for v in s.split(",") if v.strip()]

def build_id_maps(train_path, use_concepts, question_map_path, concept_map_path):
    
    df = load_table(train_path)
    
    q_set = set()
    c_set = set()

    for _, row in df.iterrows():
        q_set.update(parse_list(row["questions"]))
        if use_concepts and "concepts" in row:
            c_set.update(parse_str_list(row["concepts"]))

    
    q_map = {q: i + 1 for i, q in enumerate(sorted(q_set))}
    c_map = {c: i + 1 for i, c in enumerate(sorted(c_set))} if use_concepts else {}

    os.makedirs(os.path.dirname(question_map_path) or ".", exist_ok=True)
    
    with open(question_map_path, "w") as f:
        json.dump(q_map, f)
    
    with open(concept_map_path, "w") as f:
        json.dump(c_map, f)

    return q_map, c_map

def load_id_maps(question_map_path, concept_map_path):
    
    with open(question_map_path, "r") as f:
        q_map_raw = json.load(f)
    
    q_map = {int(k): v for k, v in q_map_raw.items()}

    c_map = {}
    if os.path.exists(concept_map_path):
        with open(concept_map_path, "r") as f:
            c_map = json.load(f)

    return q_map, c_map