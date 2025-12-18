# https://magazine.sebastianraschka.com/p/qwen3-from-scratch

############################################################
## RMSNorm is often preferred in large-scale LLMs because it is computationally cheaper. 
# Unlike LayerNorm, RMSNorm does not use a bias (shift) term by default, which reduces the number of trainable parameters. 
# Moreover, RMSNorm reduces the expensive mean and variance computations to a single root-mean-square operation. 
# This reduces the number of cross-feature reductions from two to one, which lowers communication overhead on GPUs and slightly improves training efficiency.
############################################################

############################################################
# - While GLU variants usually have fewer parameters than regular feed forward modules, they perform better. 
#   The improvement comes from the additional multiplicative interaction introduced by the gating mechanism, activation(x_fc1) * x_fc2, which increases the model's expressivity. 
#   This is similar to how deeper, slimmer networks can outperform shallower, wider ones, given proper training.


# - GELU involves the Gaussian cumulative distribution function (CDF). 
#   Computing this CDF is slow because it uses piecewise logic and exponentials, which makes it hard to write fused, optimized GPU kernels. 
#   Newer models have largely replaced GELU with the SiLU (also known as Swish)

# - RoPE (short for rotary position embeddings) introduced a different approach: 
#   instead of adding position information as separate embeddings, 
#   it encodes position information by rotating the query and key vectors in the attention mechanism (section 7) in a way that depends on each token's position.
############################################################

import torch
import torch
import torch.nn as nn


############################################################
# RoPE stuff
############################################################
def compute_rope_params(
    head_dim,
    theta_base=10_000,
    context_length=4096,
    dtype=torch.float32,
):
    assert head_dim % 2 == 0, "Embedding dim must be even"

    inv_freq = 1.0 / (
        theta_base
        ** (
            torch.arange(0, head_dim, 2, dtype=dtype)[: head_dim // 2]
            .float()
            / head_dim
        )
    )

    positions = torch.arange(context_length, dtype=dtype)
    angles = positions[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=1)

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin

def apply_rope(x, cos, sin, offset=0):
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"

    # Split x into first half and second half
    x1 = x[..., : head_dim // 2]  # First half
    x2 = x[..., head_dim // 2:]  # Second half

    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
    # Shape after:  (1, 1, seq_len, head_dim)

    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)

    
    return x_rotated.to(dtype=x.dtype)

############################################################
# Core Qwen-3 architecture
############################################################

### Used in Qwen-3 and other newer larger LLMs
### Computationally cheaper than LayerNorm and has one less parameter
class RMSNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-6
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        input_dtype = x.dtype
        x = x.to(torch.float32)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        norm_x = x * torch.rsqrt(var + self.eps)
        norm_x = norm_x * self.scale 
        return norm_x.to(input_dtype)

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_in, num_heads, num_kv_groups, head_dim, dtype=torch.bfloat16):
        super().__init__()
        assert num_heads % num_kv_groups == 0

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        self.head_dim = head_dim
        self.d_out = num_heads * self.head_dim

        self.W_Query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
        self.W_Key = nn.Linear(d_in, num_kv_groups * self.head_dim, bias=False, dtype=dtype)
        self.W_Value = nn.Linear(d_in, num_kv_groups * self.head_dim, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dtype)

        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(self, x, mask, cos, sin):
        b, num_tokens, _ = x.shape

        Q = self.W_Query(x) # (b, n_tok, n_heads * head_dim)
        Q = Q.view(b, num_tokens, self.num_heads, self.head_dim) # (b, n_tok, n_heads, head_dim)
        Q = Q.transpose(1,2) # (b, n_heads, n_tok, head_dim)

        K = self.W_Key(x) # (b, n_tok, n_kv_groups * head_dim)
        K = K.view(b, num_tokens, self.num_kv_groups, self.head_dim) # (b, n_tok, n_kv_groups, head_dim)
        K = K.transpose(1,2) # (b, n_kv_groups, n_tok, head_dim)

        V = self.W_Value(x) # (b, n_tok, n_kv_groups * head_dim)
        V = V.view(b, num_tokens, self.num_kv_groups, self.head_dim) # (b, n_tok, n_kv_groups, head_dim)
        V = V.transpose(1,2) # (b, n_kv_groups, n_tok, head_dim)

        # QK norm
        Q = self.q_norm(Q)
        K = self.k_norm(K)

        Q = apply_rope(Q, cos, sin)        
        K = apply_rope(K, cos, sin)

        # Expand K & V to match number of heads
        K = K.repeat_interleave(self.group_size, dim=1) # (b, n_heads, n_tok, head_dim)
        V = V.repeat_interleave(self.group_size, dim=1) # (b, n_heads, n_tok, head_dim)

        attn_scores = Q @ K.transpose(2,3)
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)

        context = (attn_weights @ V) # (b, n_heads, n_tok, head_dim)
        context = context.transpose(1,2) # (b, n_tok, n_heads, head_dim)
        context = context.reshape(b, num_tokens, self.d_out) # (b, n_tok, n_heads * head_dim)
        return self.out_proj(context)

class FeedForward(nn.Module):
    def __init__(self, cfg, dtype=torch.bfloat16):
        super().__init__()
        self.fc1 = nn.Linear(cfg['emb_dim'], cfg['hidden_dim'], dtype=dtype, bias=False)
        self.fc2 = nn.Linear(cfg['emb_dim'], cfg['hidden_dim'], dtype=dtype, bias=False)
        self.fc3 = nn.Linear(cfg['hidden_dim'], cfg['emb_dim'], dtype=dtype, bias=False)

    def forward(self, x):
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = nn.functional.silu(x_fc1) * x_fc2
        return self.fc3(x)

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = GroupedQueryAttention(d_in=cfg['emb_dim'],num_heads=cfg['n_heads'], 
            head_dim=cfg['head_dim'], num_kv_groups=cfg['n_kv_groups'])

        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(emb_dim=cfg['emb_dim'])
        self.norm2 = RMSNorm(emb_dim=cfg['emb_dim'])

    def forward(self, x, mask, cos, sin):
        # shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, mask, cos, sin)
        x = x + shortcut

        # shortcut connection for feedforward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut

        return x
        
class Qwen3Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.tok_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'], dtype=cfg['dtype'])
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg['n_layers'])]
        )
        self.final_norm = RMSNorm(emb_dim=cfg['emb_dim'])
        self.out_head = nn.Linear(cfg['emb_dim'], cfg['vocab_size'], bias=False, dtype=cfg['dtype'])

        cos, sin = compute_rope_params(head_dim=cfg['head_dim'], 
                                        theta_base=cfg['rope_base'],
                                        context_length=cfg['context_length'])

        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent= False)

    def forward(self, in_idx, get_hidden_state=False):
        x = self.tok_emb(in_idx)

        num_tokens = x.shape[1]
        mask = torch.triu(torch.ones(num_tokens, num_tokens, device=x.device, dtype=torch.bool), diagonal=1)

        # shape (1,1,num_tokens,num_tokens) to broadcast across batch & heads
        mask = mask[None, None, :, :]

        for block in self.trf_blocks:
            x = block(x, mask, self.cos, self.sin)
        x = self.final_norm(x)
        if get_hidden_state:
            return x
        else:
            logits = self.out_head(x)
            return logits