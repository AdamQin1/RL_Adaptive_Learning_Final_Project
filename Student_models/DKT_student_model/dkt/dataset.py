import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from .data_utils import load_table, parse_list, parse_str_list

class InteractionDataset(Dataset):
    def __init__(self, path, q_map, c_map, use_concepts=False, max_seq_len=100):
        self.df = load_table(path)
        self.q_map = q_map
        self.c_map = c_map
        self.use_concepts = use_concepts
        self.max_seq_len = max_seq_len
        self.samples = []

        self._load_data()

    def _load_data(self):
        for _, row in self.df.iterrows():
            qs = parse_list(row["questions"])
            ys = parse_list(row["responses"])

            if len(qs) < 2 or len(qs) != len(ys):
                continue

            cs = []
            if self.use_concepts:
                raw_cs = parse_str_list(row.get("concepts"))
                cs = [self.c_map.get(c, 0) for c in raw_cs]

                

            q_seq, y_seq, c_seq = [], [], []
            for i, q in enumerate(qs):
                if q in self.q_map:
                    q_seq.append(self.q_map[q])
                    y_seq.append(ys[i])
                    c_seq.append(cs[i] if self.use_concepts else 0)

           
            if len(q_seq) >= 2:
                self.samples.append((
                    q_seq[-self.max_seq_len:],
                    y_seq[-self.max_seq_len:],
                    c_seq[-self.max_seq_len:],
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        q, y, c = self.samples[idx]
        return (
            torch.tensor(q, dtype=torch.long),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(c, dtype=torch.long),
        )

def collate_fn(batch):
    q, y, c = zip(*batch)
    return (
        pad_sequence(q, batch_first=True, padding_value=0),
        pad_sequence(y, batch_first=True, padding_value=-1),
        pad_sequence(c, batch_first=True, padding_value=0),
    )
