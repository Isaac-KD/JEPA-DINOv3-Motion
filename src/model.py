import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearProbing(nn.Module):
    def __init__(self,D,c=174):
        super().__init__()
        self.ln = nn.Linear(D,c)

    def forward(self,x):
        logits=self.ln(x)
        return logits,torch.argmax(logits,dim=1)

class MLP(nn.Module):
    def __init__(self,D:int,c:int=174,hidden_dim:int=160):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.l1 = nn.Linear(D,hidden_dim)
        self.l2 = nn.Linear(hidden_dim,hidden_dim)
        self.l3 = nn.Linear(hidden_dim,c)

    def forward(self,x:torch.Tensor):
        h = self.ln(x)
        h = F.gelu(self.l1(h))
        h = h + F.gelu(self.l2(h))
        h = h.mean(dim=1)
        h = self.l3(h)
        return h, torch.argmax(h,dim=1)


class CNN(nn.Module):
    def __init__(self, D:int,c:int=174,kernel_size:int=3,padding:int=1,hidden_dim:int=160):
        super().__init__()
        self.conv = nn.Conv1d(D, hidden_dim, kernel_size=kernel_size, padding=padding,padding_mode="replicate")
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding,padding_mode="replicate")
        self.proj= nn.Linear(4*hidden_dim, c)
        self.ln = nn.LayerNorm(D)

    def forward(self, x:torch.Tensor):
        h = self.ln(x).transpose(1, 2)
        h = F.gelu(self.conv(h))
        h = F.gelu(self.conv2(h))
        h = F.adaptive_avg_pool1d(h, 4).flatten(1)
        logits = self.proj(h)
        return logits, torch.argmax(logits, dim=1)


class TCN(nn.Module):
    def __init__(self, D:int,c:int=174,kernel_size:int=3,hidden_dim:int=160,p_dropout:float=0):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        p = (kernel_size-1)//2
        self.conv = nn.Conv1d(D, hidden_dim, kernel_size=kernel_size, padding=p,padding_mode="replicate")
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=2*p,padding_mode="replicate",dilation=2)
        self.conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=4*p,padding_mode="replicate",dilation=4)
        self.proj= nn.Linear(4*hidden_dim, c)
        self.dropout = nn.Dropout1d(p_dropout)

    def forward(self, x:torch.Tensor):
        h = self.ln(x).transpose(1, 2)
        h = self.dropout(F.gelu(self.conv(h)))
        h = h + self.dropout(F.gelu(self.conv2(h)))
        h = h + self.dropout(F.gelu(self.conv3(h)))
        h = F.adaptive_avg_pool1d(h, 4).flatten(1)
        logits = self.proj(h)
        return logits, torch.argmax(logits, dim=1)


# Gemini a verifier
class RoPE(nn.Module):  
    def __init__(self, head_dim: int, max_seq_len: int = 16, base: float = 100.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(max_seq_len).float(), inv_freq)[None, None]
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        T, half = x.shape[-2], x.shape[-1] // 2
        cos, sin = self.cos[:, :, :T].to(x.dtype), self.sin[:, :, :T].to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        return self._rotate(q), self._rotate(k)


class TransformerBlock(nn.Module):
    def __init__(self,embed_dim:int,num_head:int=4,dropout:float=0,rope=False,mlp_ratio:int=2):
        super().__init__()
        assert embed_dim % num_head == 0
        self.num_head =  num_head
        self.head_dim = embed_dim // num_head
        self.rope=rope
        self.dropout=dropout

        if self.rope: 
            assert self.head_dim % 2 == 0
            self.RoPE = RoPE(self.head_dim)
            
        self.qkv = nn.Linear(embed_dim,3*embed_dim,bias=False)
        self.ln=nn.LayerNorm(embed_dim)
        self.ln2=nn.LayerNorm(embed_dim)
        self.out = nn.Linear(embed_dim,embed_dim)
        self.out_drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim,mlp_ratio*embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_ratio*embed_dim,embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self,x:torch.Tensor):
        B,T,D = x.shape
        Q,K,V = self.qkv(self.ln(x)).chunk(3, dim=-1)   # on decoup les QKV qui etait coller
        Q = Q.view(B,T,self.num_head,self.head_dim).transpose(1, 2)  # [B, H, T, hd]
        K = K.view(B,T,self.num_head,self.head_dim).transpose(1, 2)  # [B, H, T, hd]
        V = V.view(B,T,self.num_head,self.head_dim).transpose(1, 2)  # [B, H, T, hd]

        if self.rope: Q,K= self.RoPE(Q,K)

        attn = F.scaled_dot_product_attention(Q,K,V,dropout_p=self.dropout if self.training else 0.0)
        attn = attn.transpose(1,2).contiguous().view(B,T,D)
        x = x + self.out_drop(self.out(attn))
        x = x + self.mlp(self.ln2(x))
        return x


class Transformer(nn.Module):
    def __init__(self,D,c:int=174,hidden_dim:int=160,num_head:int=4,num_bloc:int=2,dropout:float=0,rope=False,num_loops:int=1,mlp_ratio:int=2):
        super().__init__()
        self.num_loops = num_loops

        list_bloc_transf = [ TransformerBlock(hidden_dim,num_head,dropout,rope,mlp_ratio=mlp_ratio) for _ in range(num_bloc)]
        self.list_bloc_transf = nn.ModuleList(list_bloc_transf)
        self.ln = nn.LayerNorm(D)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.proj_in = nn.Linear(D,hidden_dim)
        self.proj_out = nn.Linear(hidden_dim,c)

    def forward(self,x:torch.Tensor):
        h = self.proj_in(self.ln(x))
        h0 = h
        for n in range(self.num_loops):
            if n > 0: h = 0.5 * (h + h0)
            for bloc in self.list_bloc_transf: h = bloc(h)

        h = self.ln2(h)
        logits = self.proj_out(h.mean(dim=1))
        return logits,torch.argmax(logits,dim=1)


class GRU(nn.Module):
    def __init__(self,D:int,c:int=174,hidden_dim:int=256,num_layers:int=1,bidirectional:bool=False,p_dropout:float=0):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.bidirectional = bidirectional
        self.gru = nn.GRU(D,hidden_dim,num_layers=num_layers,batch_first=True,bidirectional=bidirectional,dropout=p_dropout if num_layers>1 else 0.0)
        out_dim = hidden_dim*(2 if bidirectional else 1)
        self.proj = nn.Linear(out_dim,c)

    def forward(self,x:torch.Tensor):
        _,h_n = self.gru(self.ln(x))
        h = torch.cat((h_n[-2],h_n[-1]),dim=-1) if self.bidirectional else h_n[-1]
        logits = self.proj(h)
        return logits,torch.argmax(logits,dim=1)


try:
    from mamba_ssm import Mamba as _FastMamba
except Exception:
    _FastMamba = None


class _FastMambaBlock(nn.Module):
    def __init__(self,d_model:int,d_state:int=16,d_conv:int=4,expand:int=2):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.mamba = _FastMamba(d_model=d_model,d_state=d_state,d_conv=d_conv,expand=expand)

    def forward(self,x:torch.Tensor):
        return x + self.mamba(self.ln(x))


class MambaBlock(nn.Module):
    def __init__(self,d_model:int,d_state:int=16,d_conv:int=4,expand:int=2):
        super().__init__()
        self.d_inner = d_model*expand
        self.d_state = d_state
        self.dt_rank = max(1,(d_model+15)//16)

        self.ln = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model,2*self.d_inner,bias=False)
        self.conv = nn.Conv1d(self.d_inner,self.d_inner,d_conv,padding=d_conv-1,groups=self.d_inner)
        self.x_proj = nn.Linear(self.d_inner,self.dt_rank+2*d_state,bias=False)
        self.dt_proj = nn.Linear(self.dt_rank,self.d_inner,bias=True)
        A = torch.arange(1,d_state+1,dtype=torch.float32).repeat(self.d_inner,1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner,d_model,bias=False)

    def forward(self,x:torch.Tensor):
        B,T,_ = x.shape
        h,z = self.in_proj(self.ln(x)).chunk(2,dim=-1)
        h = F.silu(self.conv(h.transpose(1,2))[...,:T].transpose(1,2))

        dt_raw,B_s,C_s = self.x_proj(h).split([self.dt_rank,self.d_state,self.d_state],dim=-1)
        dt = F.softplus(self.dt_proj(dt_raw).float())
        A = -torch.exp(self.A_log.float())
        h_f,B_f,C_f = h.float(),B_s.float(),C_s.float()
        D_f = self.D.float()

        state = h_f.new_zeros(B,self.d_inner,self.d_state)
        ys = []
        for t in range(T):
            dt_t = dt[:,t].unsqueeze(-1)
            state = torch.exp(dt_t*A)*state + dt_t*h_f[:,t].unsqueeze(-1)*B_f[:,t].unsqueeze(1)
            ys.append((state*C_f[:,t].unsqueeze(1)).sum(-1) + D_f*h_f[:,t])

        y = torch.stack(ys,dim=1).to(x.dtype)*F.silu(z)
        return x + self.out_proj(y)


class Mamba(nn.Module):
    def __init__(self,D:int,c:int=174,hidden_dim:int=256,num_bloc:int=2,d_state:int=16,d_conv:int=4,expand:int=2,use_fast:bool|None=None):
        super().__init__()
        fast = (_FastMamba is not None and torch.cuda.is_available()) if use_fast is None else bool(use_fast)
        if fast and _FastMamba is None:
            raise ImportError("mamba_ssm non installe")
        self.backend = "mamba_ssm" if fast else "pytorch"
        bloc_cls = _FastMambaBlock if fast else MambaBlock
        self.ln = nn.LayerNorm(D)
        self.proj_in = nn.Linear(D,hidden_dim)
        self.blocs = nn.ModuleList([bloc_cls(hidden_dim,d_state,d_conv,expand) for _ in range(num_bloc)])
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.proj_out = nn.Linear(hidden_dim,c)

    def forward(self,x:torch.Tensor):
        h = self.proj_in(self.ln(x))
        for bloc in self.blocs: h = bloc(h)
        logits = self.proj_out(self.ln2(h).mean(dim=1))
        return logits,torch.argmax(logits,dim=1)
        
