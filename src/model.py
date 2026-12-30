import torch
import torch.nn as nn

class LinearProbing(nn.Module):
    def __init__(self,D,c=174):
        super().__init__()
        self.ln = nn.Linear(D,c)

    def forward(self,x):
        logits=self.ln(x)
        return logits,torch.argmax(logits,dim=1)


class Convolution(nn.Module):
    def __init__(self, D, T, largeur=160):
        super().__init__()
        self.conv = nn.Conv1d(D, largeur, kernel_size=3, padding=1)
        self.sortie = nn.Linear(largeur, 174)

    def forward(self, x):
        h = x.transpose(1, 2)
        h = torch.relu(self.conv(h))
        h = h.mean(-1)
        notes = self.sortie(h)
        return notes, torch.argmax(notes, dim=1)


class Attention(nn.Module):
    def __init__(self, D, T, largeur=192):
        super().__init__()
        self.raccourcir = nn.Linear(D, largeur)
        self.place = nn.Parameter(0.02*torch.randn(T, largeur))
        self.bloc = nn.TransformerEncoderLayer(largeur, nhead=4, dim_feedforward=largeur, dropout=0.0, batch_first=True)
        self.sortie = nn.Linear(largeur, 174)

    def forward(self, x):
        h = self.raccourcir(x) + self.place
        h = self.bloc(h)
        h = h.mean(1)
        notes = self.sortie(h)
        return notes, torch.argmax(notes, dim=1)
