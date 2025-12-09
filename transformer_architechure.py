# transformer.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ----------------------------
# Embeddings + PositionalEncoding
# ----------------------------
class TokenEmbedding(nn.Module):
    """
    Token embedding layer.
    maps token ids -> d_model vectors

    Args:
        vocab_size: number of tokens
        d_model: embedding dimension
        padding_idx: token id used for padding (optional)
    """
    def __init__(self, vocab_size: int, d_model: int, padding_idx: Optional[int] = 0):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq)
        # returns: (batch, seq, d_model)
        return self.embed(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding (non-learnable), precomputed up to max_len.
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer('pe', pe)  # saved with model, not trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :].requires_grad_(False)
        return self.dropout(x)


# ----------------------------
# Scaled Dot-Product & Multi-Head Attention
# ----------------------------
def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 mask: Optional[torch.Tensor], dropout: Optional[nn.Dropout]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    q,k,v shapes: (batch, heads, seq, d_k)
    mask shape (if provided): broadcastable to (batch, heads, seq, seq)
    returns: (output, attn_weights)
    """
    d_k = q.size(-1)
    # scores: (batch, heads, seq, seq)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # mask expects 0 where we want to mask; set very negative
        scores = scores.masked_fill(mask == 0, float('-1e9'))

    attn = F.softmax(scores, dim=-1)  # (batch, heads, seq, seq)
    if dropout is not None:
        attn = dropout(attn)
    output = torch.matmul(attn, v)  # (batch, heads, seq, d_k)
    return output, attn


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention module.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # project input to queries, keys, values (we keep out_features = d_model and split later)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # output projection (W_o)
        self.w_o = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        query/key/value: (batch, seq, d_model)
        mask: should be broadcastable to (batch, 1, seq_q, seq_k) or (batch, num_heads, seq_q, seq_k)
        returns:
            output: (batch, seq_q, d_model)
            attn_weights: (batch, num_heads, seq_q, seq_k)
        """
        batch_size = query.size(0)

        # Linear projections
        q = self.w_q(query)  # (batch, seq_q, d_model)
        k = self.w_k(key)    # (batch, seq_k, d_model)
        v = self.w_v(value)  # (batch, seq_k, d_model)

        # Split heads: (batch, seq, num_heads, d_k) -> (batch, num_heads, seq, d_k)
        def split_heads(x):
            b, seq, _ = x.size()
            x = x.view(b, seq, self.num_heads, self.d_k)
            return x.transpose(1, 2).contiguous()

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # If mask provided, expand/broadcast to (batch, num_heads, seq_q, seq_k)
        if mask is not None:
            # mask could be shape (batch, 1, 1, seq_k) or (batch, 1, seq_q, seq_k) or (batch, seq_q, seq_k)
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (batch,1,seq_q,seq_k)
            elif mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(1)  # (batch,1,1,seq_k)
            # else assume already broadcastable

        # Scaled dot-product attention
        x, attn = scaled_dot_product_attention(q, k, v, mask, self.attn_dropout)  # x: (batch, heads, seq_q, d_k)

        # Concatenate heads: (batch, heads, seq_q, d_k) -> (batch, seq_q, d_model)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)

        # Final linear
        x = self.w_o(x)
        x = self.out_dropout(x)
        return x, attn


# ----------------------------
# Position-wise Feed-Forward
# ----------------------------
class PositionwiseFeedForward(nn.Module):
    """
    Two-layer feed-forward network with ReLU activation in between.
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model)
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


# ----------------------------
# Encoder / Decoder Layers
# ----------------------------
class EncoderLayer(nn.Module):
    """
    Single encoder layer: Self-attention -> Add&Norm -> FFN -> Add&Norm
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq, d_model)
        src_mask: mask for padding (batch, 1, 1, seq) or (batch, seq, seq)
        returns: (output, attn_weights)
        """
        # Self-attention sublayer
        x_norm = self.norm1(x)
        attn_out, attn_weights = self.self_attn(x_norm, x_norm, x_norm, mask=src_mask)
        x = x + self.dropout(attn_out)

        # FFN sublayer
        x_norm = self.norm2(x)
        ff_out = self.ff(x_norm)
        x = x + self.dropout(ff_out)

        return x, attn_weights


class DecoderLayer(nn.Module):
    """
    Single decoder layer:
      masked self-attn -> Add&Norm
      encoder-decoder attention -> Add&Norm
      FFN -> Add&Norm
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.enc_dec_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm3 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None, memory_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (batch, tgt_seq, d_model)
        memory: encoder output (batch, src_seq, d_model)
        tgt_mask: look-ahead + padding mask broadcastable to (batch, 1, tgt_seq, tgt_seq)
        memory_mask: padding mask for encoder keys (batch, 1, 1, src_seq)
        returns: (x, self_attn_weights, enc_dec_attn_weights)
        """
        # Masked self-attention
        x_norm = self.norm1(x)
        self_attn_out, self_attn_weights = self.self_attn(x_norm, x_norm, x_norm, mask=tgt_mask)
        x = x + self.dropout(self_attn_out)

        # Encoder-decoder attention
        x_norm = self.norm2(x)
        enc_dec_out, enc_dec_attn_weights = self.enc_dec_attn(x_norm, memory, memory, mask=memory_mask)
        x = x + self.dropout(enc_dec_out)

        # Feed-forward
        x_norm = self.norm3(x)
        ff_out = self.ff(x_norm)
        x = x + self.dropout(ff_out)

        return x, self_attn_weights, enc_dec_attn_weights


# ----------------------------
# Encoder / Decoder Stacks
# ----------------------------
class Encoder(nn.Module):
    def __init__(self, num_layers: int, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, list]:
        """
        src: (batch, src_seq, d_model)
        src_mask: (batch, 1, 1, src_seq) or similar
        returns: (memory, list_of_attn_weights_per_layer)
        """
        attn_weights_all = []
        x = src
        for layer in self.layers:
            x, attn = layer(x, src_mask)
            attn_weights_all.append(attn)
        x = self.norm(x)
        return x, attn_weights_all


class Decoder(nn.Module):
    def __init__(self, num_layers: int, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None, memory_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, list, list]:
        """
        tgt: (batch, tgt_seq, d_model)
        memory: encoder output (batch, src_seq, d_model)
        returns: (output, list_self_attn_weights, list_encdec_attn_weights)
        """
        self_attns = []
        enc_dec_attns = []
        x = tgt
        for layer in self.layers:
            x, self_attn, enc_dec_attn = layer(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
            self_attns.append(self_attn)
            enc_dec_attns.append(enc_dec_attn)
        x = self.norm(x)
        return x, self_attns, enc_dec_attns


# ----------------------------
# Full Transformer
# ----------------------------
class Transformer(nn.Module):
    """
    Simple encoder-decoder Transformer.

    Forward signature:
        src: (batch, src_seq) token ids
        tgt: (batch, tgt_seq) token ids (input to decoder; usually shifted right)
        src_mask: optional mask for src padding (batch, 1, 1, src_seq)
        tgt_mask: optional combined tgt mask (look-ahead + padding) (batch, 1, tgt_seq, tgt_seq)
    """
    def __init__(self, vocab_size: int, d_model: int = 512, num_heads: int = 8,
                 num_encoder_layers: int = 6, num_decoder_layers: int = 6,
                 d_ff: int = 2048, dropout: float = 0.1, pad_idx: int = 0, max_len: int = 5000):
        super().__init__()
        self.token_embed = TokenEmbedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embed = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.encoder = Encoder(num_encoder_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_decoder_layers, d_model, num_heads, d_ff, dropout)

        self.projection = nn.Linear(d_model, vocab_size)

        # initialize weights like in the paper (optional here we use default)
        self._reset_parameters()

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx

    def _reset_parameters(self):
        # follow standard init (this is optional; PyTorch default is ok usually)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None, tgt_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, dict]:
        """
        src: (batch, src_seq) token ids
        tgt: (batch, tgt_seq) token ids
        src_mask: (batch, 1, 1, src_seq) or (batch, src_seq) padding mask
        tgt_mask: (batch, 1, tgt_seq, tgt_seq) or (batch, tgt_seq, tgt_seq)
        returns:
            logits: (batch, tgt_seq, vocab_size)
            diagnostics dict: contains attention maps
        """
        # Embedding + positional
        src_emb = self.pos_embed(self.token_embed(src))  # (batch, src_seq, d_model)
        tgt_emb = self.pos_embed(self.token_embed(tgt))  # (batch, tgt_seq, d_model)

        # Encoder
        memory, enc_attns = self.encoder(src_emb, src_mask)

        # Decoder
        out, self_attns, enc_dec_attns = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask, memory_mask=src_mask)

        # Project to vocab logits
        logits = self.projection(out)  # (batch, tgt_seq, vocab_size)

        diagnostics = {
            "encoder_attns": enc_attns,
            "decoder_self_attns": self_attns,
            "decoder_enc_dec_attns": enc_dec_attns
        }

        return logits, diagnostics


# ----------------------------
# Helper mask creators
# ----------------------------
def make_src_padding_mask(src: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """
    src: (batch, src_seq)
    returns: mask broadcastable to (batch, 1, 1, src_seq) with 1 where tokens are valid and 0 where padding.
    """
    mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)  # (batch,1,1,src_seq)
    return mask  # True/1 for valid tokens


def make_tgt_mask(tgt: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """
    Creates combined mask for target:
      - padding mask to avoid attending to pad tokens
      - subsequent mask (look-ahead) to prevent attending to future tokens

    tgt: (batch, tgt_seq)
    returns: (batch, 1, tgt_seq, tgt_seq) boolean mask with 1 where allowed.
    """
    batch_size, tgt_len = tgt.size()
    # padding mask (batch, 1, 1, tgt_len)
    pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)

    # subsequent mask (1, tgt_len, tgt_len): lower triangular
    subsequent_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=tgt.device)).unsqueeze(0)  # (1, tgt_len, tgt_len)

    # combine: pad_mask broadcasted over seq dims
    combined = pad_mask & subsequent_mask.unsqueeze(1)  # (batch,1,tgt_len,tgt_len)
    return combined


# ----------------------------
# Tiny usage example
# ----------------------------
if __name__ == "__main__":
    # small sanity check
    batch = 2
    src_seq = 7
    tgt_seq = 5
    vocab = 1000
    pad_idx = 0

    model = Transformer(vocab_size=vocab, d_model=64, num_heads=8,
                        num_encoder_layers=2, num_decoder_layers=2, d_ff=256, dropout=0.1, pad_idx=pad_idx, max_len=50)

    src = torch.randint(1, vocab, (batch, src_seq))
    tgt = torch.randint(1, vocab, (batch, tgt_seq))

    src_mask = make_src_padding_mask(src, pad_idx=pad_idx)   # (batch,1,1,src_seq)
    tgt_mask = make_tgt_mask(tgt, pad_idx=pad_idx)          # (batch,1,tgt_seq,tgt_seq)

    logits, diag = model(src, tgt, src_mask=src_mask, tgt_mask=tgt_mask)
    print("Logits shape:", logits.shape)  # -> (batch, tgt_seq, vocab)
    # print attention shapes for inspection
    print("Encoder attn per layer shape:", [a.shape for a in diag["encoder_attns"]])
    print("Decoder self-attn per layer shape:", [a.shape for a in diag["decoder_self_attns"]])
    print("Decoder enc-dec attn per layer shape:", [a.shape for a in diag["decoder_enc_dec_attns"]])
