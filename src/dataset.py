"""
PyTorch Dataset for windowed MELD dialogues.
Each sample is a window of up to WINDOW_SIZE utterances,
tokenised and padded to a fixed token length.
"""

import torch
from torch.utils.data import Dataset
from transformers import RobertaTokenizer

MAX_TOKEN_LEN = 64


class MELDWindowDataset(Dataset):
    def __init__(self, windows, tokenizer: RobertaTokenizer, max_token_len: int = MAX_TOKEN_LEN):
        self.windows = windows
        self.tokenizer = tokenizer
        self.max_token_len = max_token_len
        self.window_size = max(w["length"] for w in windows)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        utterances = w["utterances"]
        labels = w["labels"]
        length = w["length"]

        # Tokenise each utterance
        encoded = self.tokenizer(
            utterances,
            padding="max_length",
            truncation=True,
            max_length=self.max_token_len,
            return_tensors="pt",
        )
        # encoded: input_ids (S, T), attention_mask (S, T)

        # Pad window to fixed window_size
        pad_len = self.window_size - length
        T = self.max_token_len

        input_ids = encoded["input_ids"]           # (S, T)
        attention_mask = encoded["attention_mask"] # (S, T)

        if pad_len > 0:
            pad_ids = torch.zeros(pad_len, T, dtype=torch.long)
            pad_mask = torch.zeros(pad_len, T, dtype=torch.long)
            input_ids = torch.cat([input_ids, pad_ids], dim=0)
            attention_mask = torch.cat([attention_mask, pad_mask], dim=0)
            labels = labels + [0] * pad_len

        seq_mask = torch.zeros(self.window_size, dtype=torch.bool)
        seq_mask[:length] = True

        return {
            "input_ids": input_ids,             # (W, T)
            "attention_mask": attention_mask,   # (W, T)
            "labels": torch.tensor(labels, dtype=torch.long),  # (W,)
            "seq_mask": seq_mask,               # (W,)
            "length": length,
        }
