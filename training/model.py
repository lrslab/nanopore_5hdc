"""New local-C signal classifiers. All parameters use random initialization.
No teacher weights/checkpoints/probabilities are loaded by this module.
CNN+Transformer is primary; CNN+BiLSTM is a matched-input comparator.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.signal=nn.Sequential(nn.Conv1d(1,32,5,padding=2),nn.GELU(),nn.Conv1d(32,64,5,padding=2),nn.GELU(),nn.Conv1d(64,96,15,stride=6,padding=7),nn.GELU())
        self.sequence=nn.Sequential(nn.Conv1d(36,32,5,padding=2),nn.GELU(),nn.Conv1d(32,32,5,padding=2),nn.GELU())
        self.duration=nn.Sequential(nn.Conv1d(2,16,1),nn.GELU())
        self.merge=nn.Conv1d(144,128,5,padding=2)
        self.norm=nn.LayerNorm(128)
        positions=torch.arange(64,dtype=torch.float32).unsqueeze(1)
        div=torch.exp(torch.arange(0,128,2,dtype=torch.float32)*(-math.log(10000.)/128))
        pe=torch.zeros(1,64,128);pe[0,:,0::2]=torch.sin(positions*div);pe[0,:,1::2]=torch.cos(positions*div)
        self.register_buffer('position_encoding',pe)
    def forward(self,signal,sequence,aux):
        z=self.merge(torch.cat((self.signal(signal),self.sequence(sequence),self.duration(aux)),1)).transpose(1,2)
        return self.norm(z)+self.position_encoding

class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__();self.norm1=nn.LayerNorm(128);self.norm2=nn.LayerNorm(128)
        self.qkv=nn.Linear(128,384);self.proj=nn.Linear(128,128)
        self.ff=nn.Sequential(nn.Linear(128,512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,128))
        self.drop=nn.Dropout(.1)
    def forward(self,z):
        b,t,d=z.shape
        qkv=self.qkv(self.norm1(z)).reshape(b,t,3,4,32).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        a=F.scaled_dot_product_attention(q,k,v,dropout_p=.1 if self.training else 0.).transpose(1,2).reshape(b,t,d)
        z=z+self.drop(self.proj(a));return z+self.drop(self.ff(self.norm2(z)))

class TransformerC(nn.Module):
    def __init__(self):
        super().__init__();self.stem=Stem()
        self.blocks=nn.ModuleList([AttentionBlock() for _ in range(3)])
        self.norm=nn.LayerNorm(128);self.head=nn.Linear(128,2)
    @torch.jit.export
    def logits(self,signal,sequence,aux):
        z=self.stem(signal,sequence,aux)
        for block in self.blocks:z=block(z)
        return self.head(self.norm(z))
    def forward(self,signal,sequence,aux,focus):
        z=self.logits(signal,sequence,aux)
        return z[torch.arange(z.shape[0],device=z.device),focus]

class BiLSTMC(nn.Module):
    def __init__(self):
        super().__init__();self.stem=Stem()
        self.temporal=nn.LSTM(128,128,num_layers=2,batch_first=True,bidirectional=True,dropout=.1)
        self.norm=nn.LayerNorm(256);self.head=nn.Linear(256,2)
    @torch.jit.export
    def logits(self,signal,sequence,aux):
        z=self.temporal(self.stem(signal,sequence,aux))[0]
        return self.head(self.norm(z))
    def forward(self,signal,sequence,aux,focus):
        z=self.logits(signal,sequence,aux)
        return z[torch.arange(z.shape[0],device=z.device),focus]

def make_model(architecture):
    if architecture=='transformer':return TransformerC()
    if architecture=='bilstm':return BiLSTMC()
    raise ValueError(architecture)
