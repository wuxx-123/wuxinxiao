"""Memory-aware CIFAR-10 fine-tuning of ImageNet-21k ViT-B/16."""
import json, os, random, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from transformers import ViTForImageClassification, ViTImageProcessor

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(parents=True,exist_ok=True)
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(4)
if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
DEVICE=torch.device('cuda')
MODEL_ID='google/vit-base-patch16-224-in21k'
IMAGE_SIZE=128
BATCH=8
ACCUM=4
EPOCHS=12
LR=5e-5
processor=ViTImageProcessor.from_pretrained(MODEL_ID)
MEAN=tuple(processor.image_mean); STD=tuple(processor.image_std)

train_tf=transforms.Compose([
    transforms.RandomCrop(32,padding=4), transforms.RandomHorizontalFlip(),
    transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)), transforms.ToTensor(), transforms.Normalize(MEAN,STD)])
eval_tf=transforms.Compose([
    transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
root=ROOT.parent/'data'
train_aug=datasets.CIFAR10(str(root),train=True,download=False,transform=train_tf)
train_eval=datasets.CIFAR10(str(root),train=True,download=False,transform=eval_tf)
targets=np.asarray(train_aug.targets); rng=np.random.default_rng(SEED)
tr=[];va=[]
for cls in range(10):
    ids=np.flatnonzero(targets==cls);rng.shuffle(ids);va.extend(ids[:500].tolist());tr.extend(ids[500:].tolist())
if set(tr)&set(va):raise RuntimeError('split overlap')
(OUT/'split.json').write_text(json.dumps({'seed':SEED,'train':tr,'validation':va}),encoding='utf-8')
train_loader=DataLoader(Subset(train_aug,tr),batch_size=BATCH,shuffle=True,num_workers=4,pin_memory=True,persistent_workers=True)
val_loader=DataLoader(Subset(train_eval,va),batch_size=64,num_workers=4,pin_memory=True,persistent_workers=True)

model=ViTForImageClassification.from_pretrained(MODEL_ID,num_labels=10,ignore_mismatched_sizes=True)
model.config.id2label={i:n for i,n in enumerate(train_aug.classes)}
model.config.label2id={n:i for i,n in enumerate(train_aug.classes)}
# Freeze patch embedding and the first 8 encoder blocks to limit activation and optimizer memory.
for p in model.vit.embeddings.parameters():p.requires_grad=False
for block in model.vit.encoder.layer[:8]:
    for p in block.parameters():p.requires_grad=False
model.to(DEVICE)
opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=LR,weight_decay=0.01)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
scaler=torch.amp.GradScaler('cuda',enabled=True)
config={'model':MODEL_ID,'architecture':'ViT-B/16','pretraining':'ImageNet-21k','image_size':IMAGE_SIZE,
 'frozen_encoder_blocks':8,'epochs':EPOCHS,'batch_size':BATCH,'gradient_accumulation':ACCUM,
 'effective_batch_size':BATCH*ACCUM,'seed':SEED,'optimizer':'AdamW','lr':LR,'weight_decay':0.01,
 'train_size':45000,'validation_size':5000,'torch':torch.__version__,'device':torch.cuda.get_device_name(0)}
(OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
print(json.dumps(config),flush=True)

def evaluate(loader):
    model.eval(); correct=total=0
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        for x,y in loader:
            logits=model(pixel_values=x.to(DEVICE,non_blocking=True),interpolate_pos_encoding=True).logits
            correct+=int((logits.argmax(1).cpu()==y).sum());total+=len(y)
    return correct,total

history=[];best=-1;best_path=OUT/'best.safetensors'
for epoch in range(EPOCHS):
    tick=time.perf_counter();model.train();loss_sum=0.;correct=total=0;opt.zero_grad(set_to_none=True)
    for i,(x,y) in enumerate(train_loader):
        x=x.to(DEVICE,non_blocking=True); y=y.to(DEVICE,non_blocking=True)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=model(pixel_values=x,interpolate_pos_encoding=True).logits
            group_size=min(ACCUM,len(train_loader)-(i//ACCUM)*ACCUM)
            raw_loss=torch.nn.functional.cross_entropy(logits,y)
            loss=raw_loss/group_size
        scaler.scale(loss).backward()
        if (i+1)%ACCUM==0 or i+1==len(train_loader):
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.0)
            scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
        loss_sum+=float(raw_loss.detach())*len(y);correct+=int((logits.argmax(1)==y).sum());total+=len(y)
    vc,vt=evaluate(val_loader);row={'epoch':epoch+1,'train_loss':loss_sum/total,'train_accuracy':correct/total,
      'validation_accuracy':vc/vt,'validation_correct':vc,'seconds':time.perf_counter()-tick,'lr':opt.param_groups[0]['lr']}
    history.append(row)
    if row['validation_accuracy']>best:
        best=row['validation_accuracy'];model.save_pretrained(OUT/'best_model',safe_serialization=True);processor.save_pretrained(OUT/'best_model')
    sched.step();(OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    with (OUT/'training.log').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    torch.cuda.synchronize()
    print(f"Epoch {epoch+1}/{EPOCHS} loss={row['train_loss']:.4f} val={row['validation_accuracy']:.2%} best={best:.2%} seconds={row['seconds']:.1f} vram={torch.cuda.max_memory_allocated()/1024**3:.1f}GiB",flush=True)

best_model=ViTForImageClassification.from_pretrained(OUT/'best_model').to(DEVICE)
testset=datasets.CIFAR10(str(root),train=False,download=False,transform=eval_tf)
test_loader=DataLoader(testset,batch_size=64,num_workers=4,pin_memory=True)
model=best_model;tc,tt=evaluate(test_loader)
result={'selected_epoch':max(history,key=lambda r:r['validation_accuracy'])['epoch'],
 'validation_accuracy':best,'test_correct':tc,'test_total':tt,'test_accuracy':tc/tt,'target_reached':tc/tt>=.9}
(OUT/'test_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('FINAL',json.dumps(result),flush=True)
