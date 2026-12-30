import torch
import torch.optim as optim
import torch.nn as nn

import json
from google.colab import drive

def train(model:nn.Module,train_loader,val_loader=None,lr=1e-3,max_iter=10000):
    optimizer = optim.Adam(model.parameters(),lr=lr)
    criterion = nn.CrossEntropyLoss()
    device = next(model.parameters()).device
    hist = {"lr":lr,"max_iter":max_iter,"nb_parm":sum(p.numel() for p in model.parameters() if p.requires_grad),"train loss":{},"val loss":{}}

    for epoch in range(max_iter):
        model.train()
        train_loss=0
        n=0
        for x,y in train_loader:
            x,y = x.to(device),y.to(device) 
            logits,pred = model(x)
            loss = criterion(logits,y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_size = y.size(0)
            train_loss+= loss.item()*batch_size
            n+=batch_size

        train_loss/=n
        hist["train loss"][epoch] = train_loss

        if not ( val_loader is None or epoch%100): 
            model.eval()
            with torch.no_grad():
                val_total_loss=0
                acc=0
                n=0

                for x,y in val_loader:  
                    x,y = x.to(device),y.to(device)  
                    logits,pred = model(x)
                    loss = criterion(logits,y)
                    batch_size = y.size(0)
                    val_total_loss+=loss.item()*batch_size
                    acc+= torch.sum(pred == y).item()
                    n+=batch_size

                val_total_loss/=n
                acc/=n
                hist["val loss"][epoch] = [val_total_loss,acc]
                print(f"Epoch : {epoch},  val loss : {val_total_loss},  train loss : {train_loss}, val acc : {acc}")
    return hist

def save(hist,nom):
    with open(nom,"a") as f:
        f.write(json.dumps(hist)+"\n")
    drive.flush_and_unmount()



