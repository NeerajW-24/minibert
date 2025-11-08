"""Minimal BERT-like encoder implementation (MiniBERT) with MLM and NSP heads.
This is a pedagogical, simplified version – not production optimized.
"""
from dataclasses import dataclass
from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class MiniBertConfig:
    vocab_size: int = 30522  # standard BERT vocab size
    hidden_size: int = 256   # smaller than 768 for speed
    num_hidden_layers: int = 4
    num_attention_heads: int = 4  # must divide hidden_size
    intermediate_size: int = 512
    max_position_embeddings: int = 512
    type_vocab_size: int = 2      # segment embeddings A/B
    layer_norm_eps: float = 1e-12
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1

class Embeddings(nn.Module):
    def __init__(self, config: MiniBertConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None):
        seq_len = input_ids.size(1)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        w = self.word_embeddings(input_ids)
        p = self.position_embeddings(position_ids)
        t = self.token_type_embeddings(token_type_ids)
        x = w + p + t
        x = self.layer_norm(x)
        x = self.dropout(x)
        return x

class SelfAttention(nn.Module):
    def __init__(self, config: MiniBertConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_heads * self.head_dim
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)

    def transpose_heads(self, x):
        bsz, seq_len, all_head = x.size()
        x = x.view(bsz, seq_len, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)  # (bsz, heads, seq_len, head_dim)

    def forward(self, hidden_states, attention_mask=None):
        q = self.transpose_heads(self.query(hidden_states))
        k = self.transpose_heads(self.key(hidden_states))
        v = self.transpose_heads(self.value(hidden_states))
        # scaled dot-product
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            # mask shape broadcast to (bsz, 1, 1, seq_len)
            scores = scores + attention_mask
        probs = torch.softmax(scores, dim=-1)
        probs = self.dropout(probs)
        context = torch.matmul(probs, v)  # (bsz, heads, seq_len, head_dim)
        context = context.permute(0, 2, 1, 3).contiguous().view(hidden_states.size(0), hidden_states.size(1), self.all_head_size)
        output = self.out(context)
        return output

class TransformerLayer(nn.Module):
    def __init__(self, config: MiniBertConfig):
        super().__init__()
        self.attn = SelfAttention(config)
        self.attn_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ff = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Linear(config.intermediate_size, config.hidden_size),
        )
        self.ff_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x, attention_mask=None):
        attn_out = self.attn(x, attention_mask)
        x = self.attn_layer_norm(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.ff_layer_norm(x + self.dropout(ff_out))
        return x

class MiniBertEncoder(nn.Module):
    def __init__(self, config: MiniBertConfig):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, x, attention_mask=None):
        for layer in self.layers:
            x = layer(x, attention_mask)
        return x

class MiniBertModel(nn.Module):
    def __init__(self, config: MiniBertConfig):
        super().__init__()
        self.config = config
        self.embeddings = Embeddings(config)
        self.encoder = MiniBertEncoder(config)
        # MLM head: projection back to vocab (weight tying with word embeddings)
        self.mlm_dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.mlm_act = nn.GELU()
        self.mlm_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlm_classifier = nn.Linear(config.hidden_size, config.vocab_size)
        # NSP head
        self.nsp_classifier = nn.Linear(config.hidden_size, 2)

        # Tie weights
        self.mlm_classifier.weight = self.embeddings.word_embeddings.weight

    def forward(
        self,
        input_ids,
        token_type_ids=None,
        attention_mask=None,
        mlm_labels=None,
        nsp_labels=None,
    ):
        # attention mask -> additive mask: 0 for keep, large negative for masked positions
        if attention_mask is not None:
            extended_mask = (1 - attention_mask).unsqueeze(1).unsqueeze(2) * -10000.0
        else:
            extended_mask = None
        hidden = self.embeddings(input_ids, token_type_ids)
        encoded = self.encoder(hidden, extended_mask)
        # NSP logits from [CLS] (position 0)
        cls = encoded[:, 0]
        nsp_logits = self.nsp_classifier(cls)
        # MLM logits
        mlm_hidden = self.mlm_dense(encoded)
        mlm_hidden = self.mlm_act(mlm_hidden)
        mlm_hidden = self.mlm_layer_norm(mlm_hidden)
        mlm_logits = self.mlm_classifier(mlm_hidden)

        outputs = {
            'sequence_output': encoded,
            'mlm_logits': mlm_logits,
            'nsp_logits': nsp_logits,
        }

        loss = None
        if mlm_labels is not None:
            # ignore index -100 convention
            mlm_loss = F.cross_entropy(
                mlm_logits.view(-1, self.config.vocab_size),
                mlm_labels.view(-1),
                ignore_index=-100
            )
        else:
            mlm_loss = None
        if nsp_labels is not None:
            nsp_loss = F.cross_entropy(
                nsp_logits.view(-1, 2),
                nsp_labels.view(-1)
            )
        else:
            nsp_loss = None
        if mlm_loss is not None and nsp_loss is not None:
            loss = mlm_loss + nsp_loss
        elif mlm_loss is not None:
            loss = mlm_loss
        elif nsp_loss is not None:
            loss = nsp_loss
        outputs['loss'] = loss
        outputs['mlm_loss'] = mlm_loss
        outputs['nsp_loss'] = nsp_loss
        return outputs

if __name__ == '__main__':
    # quick shape test
    cfg = MiniBertConfig()
    model = MiniBertModel(cfg)
    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.zeros_like(input_ids)
    attention_mask = torch.ones_like(input_ids)
    mlm_labels = input_ids.clone()
    # fake masking
    mlm_labels[:, :4] = torch.randint(0, cfg.vocab_size, (batch_size, 4))
    nsp_labels = torch.randint(0, 2, (batch_size,))
    out = model(input_ids, token_type_ids, attention_mask, mlm_labels, nsp_labels)
    print(out['mlm_logits'].shape, out['nsp_logits'].shape, out['loss'])
