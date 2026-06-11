"""
Context-Aware Emotion Recognition Model.

Architecture (per paper):
  1. RoBERTa-base utterance encoder (fine-tuned, [CLS] pooling)
  2. BiGRU contextual aggregation module
  3. Multi-head self-attention over BiGRU outputs
  4. CRF temporally-consistent classifier

Baseline: same RoBERTa encoder, no BiGRU/attention, linear + softmax per utterance.
"""

import torch
import torch.nn as nn
from transformers import RobertaModel
from TorchCRF import CRF


class ContextAwareERC(nn.Module):
    def __init__(
        self,
        num_classes: int,
        roberta_name: str = "roberta-base",
        hidden_size: int = 768,
        gru_hidden: int = 256,
        num_heads: int = 8,
        dropout: float = 0.3,
        use_context: bool = True,
        use_crf: bool = True,
    ):
        super().__init__()
        self.use_context = use_context
        self.use_crf = use_crf
        self.num_classes = num_classes

        # Utterance encoder
        self.encoder = RobertaModel.from_pretrained(roberta_name)
        self.dropout = nn.Dropout(dropout)

        if use_context:
            # BiGRU contextual aggregation
            self.bigru = nn.GRU(
                input_size=hidden_size,
                hidden_size=gru_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
                dropout=0.0,
            )
            ctx_dim = gru_hidden * 2  # bidirectional

            # Multi-head self-attention over BiGRU outputs
            self.attn = nn.MultiheadAttention(
                embed_dim=ctx_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.classifier = nn.Linear(ctx_dim, num_classes)
        else:
            # Baseline: direct projection from RoBERTa hidden state
            self.classifier = nn.Linear(hidden_size, num_classes)

        self.class_weights = None  # set after init if desired

        if use_crf:
            self.crf = CRF(num_classes, batch_first=True)

    def encode_utterances(self, input_ids, attention_mask):
        """
        Encode a batch of utterances with RoBERTa.
        input_ids / attention_mask: (batch, seq_len, token_len)
        Returns: (batch, seq_len, hidden_size)
        """
        B, S, T = input_ids.shape
        flat_ids = input_ids.view(B * S, T)
        flat_mask = attention_mask.view(B * S, T)

        out = self.encoder(input_ids=flat_ids, attention_mask=flat_mask)
        cls = out.last_hidden_state[:, 0, :]  # [CLS] token
        cls = self.dropout(cls)
        return cls.view(B, S, -1)

    def forward(self, input_ids, attention_mask, labels=None, seq_mask=None):
        """
        input_ids:      (B, S, T)
        attention_mask: (B, S, T)
        labels:         (B, S) — optional, for loss computation
        seq_mask:       (B, S) bool — True for valid positions (padding mask)

        Returns dict with 'loss' (if labels given) and 'predictions'.
        """
        # (B, S, H)
        utt_repr = self.encode_utterances(input_ids, attention_mask)

        if self.use_context:
            # Pack for efficiency with variable-length sequences
            gru_out, _ = self.bigru(utt_repr)           # (B, S, 2*gru_hidden)
            attn_out, _ = self.attn(gru_out, gru_out, gru_out)  # (B, S, ctx_dim)
            logits = self.classifier(self.dropout(attn_out))     # (B, S, C)
        else:
            logits = self.classifier(utt_repr)                   # (B, S, C)

        result = {}

        # Scale logits by class weights to upweight minority classes
        if self.class_weights is not None:
            logits = logits * self.class_weights.to(logits.device)

        if self.use_crf:
            if seq_mask is None:
                seq_mask = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
            if labels is not None:
                loss = -self.crf(logits, labels, mask=seq_mask, reduction="mean")
                result["loss"] = loss
            result["predictions"] = self.crf.decode(logits, mask=seq_mask)
        else:
            if labels is not None:
                B, S, C = logits.shape
                flat_logits = logits.view(B * S, C)
                flat_labels = labels.view(B * S)
                if seq_mask is not None:
                    flat_mask = seq_mask.view(B * S)
                    flat_logits = flat_logits[flat_mask]
                    flat_labels = flat_labels[flat_mask]
                if self.class_weights is not None:
                    loss = nn.functional.cross_entropy(flat_logits, flat_labels,
                                                       weight=self.class_weights.to(logits.device))
                else:
                    loss = nn.functional.cross_entropy(flat_logits, flat_labels)
                result["loss"] = loss
            preds = logits.argmax(dim=-1)
            result["predictions"] = preds.tolist()

        return result
