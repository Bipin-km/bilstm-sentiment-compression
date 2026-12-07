"""BiLSTM sentiment classifier.

Embedding(V, 64) -> BiLSTM(64->64) -> BiLSTM(128->64) -> FC(128->64) -> FC(64->1).

Sequences are packed with their true lengths, so the final hidden state comes from each
review's last real token rather than from padding.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int = 20_000,
        embedding_dim: int = 64,
        hidden_size: int = 64,
        pad_id: int = 0,
        dropout: float = 0.3,
        embedding_rank: int | None = None,
    ):
        """embedding_rank: if set, use an ALBERT-style factorized embedding: a
        vocab_size x embedding_rank table followed by a linear projection to
        embedding_dim. This reduces embedding parameters from vocab*dim to
        vocab*rank + rank*dim."""
        super().__init__()
        self.embedding_rank = embedding_rank
        if embedding_rank is None:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
            self.embedding_proj = None
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_rank, padding_idx=pad_id)
            self.embedding_proj = nn.Linear(embedding_rank, embedding_dim, bias=False)
        self.bilstm1 = nn.LSTM(
            embedding_dim, hidden_size, batch_first=True, bidirectional=True
        )
        self.bilstm2 = nn.LSTM(
            hidden_size * 2, hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor, return_features: bool = False):
        """Return raw logits of shape (batch,).

        With return_features=True, also return a dict of intermediate features used for
        feature distillation:
            bilstm1_seq, bilstm2_seq: per-timestep outputs, (batch, seq, 2*hidden_size)
            pooled: final concatenated hidden state fed to the classifier, (batch, 2*hidden_size)
            mask: (batch, seq) bool, True at non-padding positions
        """
        embedded = self.embedding(input_ids)
        if self.embedding_proj is not None:
            embedded = self.embedding_proj(embedded)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out1, _ = self.bilstm1(packed)
        packed_out2, (h_n2, _) = self.bilstm2(packed_out1)
        # Concatenate the final forward and backward hidden states.
        final = torch.cat([h_n2[0], h_n2[1]], dim=-1)
        x = self.dropout(final)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x).squeeze(-1)

        if not return_features:
            return logits

        seq_len = input_ids.size(1)
        bilstm1_seq, _ = pad_packed_sequence(packed_out1, batch_first=True, total_length=seq_len)
        bilstm2_seq, _ = pad_packed_sequence(packed_out2, batch_first=True, total_length=seq_len)
        mask = torch.arange(seq_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1).to(lengths.device)
        feats = {
            "bilstm1_seq": bilstm1_seq,
            "bilstm2_seq": bilstm2_seq,
            "pooled": final,
            "mask": mask,
        }
        return logits, feats
