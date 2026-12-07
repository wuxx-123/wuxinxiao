"""CIFAR-10 ResNet-18: fixed stratified validation split, final test once."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps'))
import argparse
import json
import random
import time
import numpy as np
import torch
from torch import nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

def build_model():
    net = models.resnet18(weights=None, num_classes=10)
    net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=32)
    args=parser.parse_args()
    out=Path(__file__).resolve().parent/'results';out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for this run')
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False
    mean=(.4914,.4822,.4465);std=(.2470,.2435,.2616)
    aug=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(mean,std)])
    plain=transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean,std)])
    train=datasets.CIFAR10(str(ROOT/'data'),train=True,download=False,transform=aug)
    val=datasets.CIFAR10(str(ROOT/'data'),train=True,download=False,transform=plain)
    rng=np.random.default_rng(42);train_ids=[];val_ids=[]
    targets=np.array(train.targets)
    for label in range(10):
        ids=np.flatnonzero(targets==label);rng.shuffle(ids)
        val_ids.extend(ids[:500].tolist());train_ids.extend(ids[500:].tolist())
    assert not set(train_ids)&set(val_ids)
    (out/'split.json').write_text(json.dumps({'seed':42,'train':train_ids,'validation':val_ids}),encoding='utf-8')
    gen=torch.Generator().manual_seed(42)
    tl=DataLoader(Subset(train,train_ids),batch_size=args.batch_size,shuffle=True,num_workers=0,generator=gen)
    vl=DataLoader(Subset(val,val_ids),batch_size=args.batch_size,num_workers=0)
    net=build_model().cuda()
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=5e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    scaler=torch.amp.GradScaler('cuda')
    loss_fn=nn.CrossEntropyLoss()
    config={'model':'CIFAR-10 ResNet-18','epochs':args.epochs,'batch_size':args.batch_size,'seed':42,'train_size':45000,'validation_size':5000,'optimizer':'SGD','lr':.1,'momentum':.9,'weight_decay':5e-4,'pretrained':False,'normalization_mean':mean,'normalization_std':std,'torch':torch.__version__,'device':torch.cuda.get_device_name(0)}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    history=[];best=-1;start_epoch=0
    last=out/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        # Hardware and CUDA build may change when migrating a checkpoint.
        invariant_keys=set(config)-{'device','torch'}
        assert all(ck['config'].get(k)==config[k] for k in invariant_keys),'Resume training configuration differs'
        (out/'resume_metadata.json').write_text(json.dumps({'source_config':ck['config'],'destination_config':config,'resume_epoch':ck['epoch']},indent=2),encoding='utf-8')
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        history=ck['history'];best=ck['best'];start_epoch=ck['epoch']
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);gen.set_state(ck['loader_rng'])
    def evaluate(loader):
        net.eval();correct=total=0
        with torch.inference_mode():
            for x,y in loader:
                pred=net(x.cuda()).argmax(1).cpu()
                correct+=int((pred==y).sum());total+=len(y)
        return correct,total
    print(json.dumps(config),flush=True)
    for epoch in range(start_epoch,args.epochs):
        tick=time.perf_counter();net.train();ls=0;correct=total=0
        for x,y in tl:
            x=x.cuda();y=y.cuda();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                logits=net(x);loss=loss_fn(logits,y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            ls+=float(loss.detach())*len(y);correct+=int((logits.argmax(1)==y).sum());total+=len(y)
        vc,vt=evaluate(vl);acc=vc/vt
        row={'epoch':epoch+1,'train_loss':ls/total,'train_accuracy':correct/total,'validation_accuracy':acc,'validation_correct':vc,'seconds':time.perf_counter()-tick,'lr':opt.param_groups[0]['lr']}
        history.append(row)
        if acc>best:
            best=acc;torch.save({'model':net.state_dict(),'epoch':epoch+1,'validation_accuracy':acc,'config':config},out/'best.pt')
        sched.step()
        torch.save({'config':config,'model':net.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch+1,'history':history,'best':best,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'loader_rng':gen.get_state()},out/'last.tmp')
        os.replace(out/'last.tmp',last)
        (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        with (out/'training.log').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(f'Epoch {epoch+1}/{args.epochs} loss={ls/total:.4f} val={acc:.2%} best={best:.2%} seconds={row["seconds"]:.1f}',flush=True)
    best_ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);net.load_state_dict(best_ck['model'])
    test=datasets.CIFAR10(str(ROOT/'data'),train=False,download=False,transform=plain)
    tc,tt=evaluate(DataLoader(test,batch_size=args.batch_size,num_workers=0))
    result={'selected_epoch':best_ck['epoch'],'validation_accuracy':best_ck['validation_accuracy'],'test_correct':tc,'test_total':tt,'test_accuracy':tc/tt,'target_reached':tc/tt>=.9}
    (out/'test_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    torch.save(net.cpu().state_dict(),out/'resnet18_cifar10.pt')
    print('FINAL',json.dumps(result),flush=True)

if __name__=='__main__':main()
