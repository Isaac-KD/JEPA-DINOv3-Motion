import torch
import torch.nn as nn

class LinearProbing(nn.Module):
    def __init__(self,D,c=174):
        super().__init__()
        self.ln = nn.Linear(D,c)

    def forward(self,x):
        logits=self.ln(x)
        return logits,torch.argmax(logits,dim=1)