import torch
import torch.optim as optim
import torch.nn as nn

import json
import random
import numpy as np

def train(model:nn.Module,train_loader,val_loader=None,lr=1e-3,weight_decay=1e-2,max_iter=50,seed=28092004):
    set_seed(seed)
    optimizer = optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    device = next(model.parameters()).device
    hist = {"lr":lr,"weight_decay":weight_decay,"max_iter":max_iter,"seed":seed,"nb_parm":sum(p.numel() for p in model.parameters() if p.requires_grad),"best_val_acc":None,"best_epoch":None,"train loss":{},"val loss":{}}
    best_val_acc = -1.0

    for epoch in range(max_iter):
        model.train()
        train_loss=0
        n=0
        for x,y in train_loader:
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True)
            logits,pred = model(x)
            loss = criterion(logits,y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = y.size(0)
            train_loss+= loss.item()*batch_size
            n+=batch_size

        train_loss/=n
        hist["train loss"][epoch] = train_loss

        if val_loader is not None and (epoch % 5 == 0 or epoch == max_iter - 1):
            model.eval()
            with torch.no_grad():
                val_total_loss=0
                acc=0
                n=0

                for x,y in val_loader:  
                    x = x.to(device, non_blocking=True).float()
                    y = y.to(device, non_blocking=True)
                    logits,pred = model(x)
                    loss = criterion(logits,y)
                    batch_size = y.size(0)
                    val_total_loss+=loss.item()*batch_size
                    acc+= torch.sum(pred == y).item()
                    n+=batch_size

                val_total_loss/=n
                acc/=n
                hist["val loss"][epoch] = [val_total_loss,acc]
                if acc > best_val_acc:
                    best_val_acc = acc
                    hist["best_val_acc"] = acc
                    hist["best_epoch"] = epoch
                print(f"Epoch : {epoch},  val loss : {val_total_loss},  train loss : {train_loss}, val acc : {acc}",flush=True)
    return hist

def save(hist,nom):
    with open(nom,"a") as f:
        f.write(json.dumps(hist)+"\n")

def set_seed(seed=28092004):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
