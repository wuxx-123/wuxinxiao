"""Course PGD experiments: untargeted multi-step and cyclic targeted PGD."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from fgsm_cifar10 import Net, load_models, logits

def pgd(model, proc, mean, std, raw, labels, eps, alpha, steps, targeted=False, seed=0):
    x0=raw.detach(); n,c,h,w=x0.shape
    gen=torch.Generator(device=x0.device).manual_seed(seed)
    delta=torch.empty_like(x0).uniform_(-eps,eps,generator=gen)
    x_adv=(x0+delta).clamp(0,1).detach()
    target=(labels+1)%10 if targeted else None
    best=x_adv.clone(); best_success=torch.zeros(labels.shape,dtype=torch.bool,device=labels.device)
    best_score=torch.full(labels.shape,float('inf') if targeted else -float('inf'),device=labels.device)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        scores=logits(model,proc,mean,std,x_adv)
        loss=F.cross_entropy(scores,target if targeted else labels)
        grad,=torch.autograd.grad(loss,x_adv)
        with torch.no_grad():
            pred=scores.argmax(1)
            success=pred.eq(target) if targeted else pred.ne(labels)
            per_loss=F.cross_entropy(scores,target if targeted else labels,reduction='none')
            improve=(success & ~best_success) | (success.eq(best_success) & (per_loss < best_score if targeted else per_loss > best_score))
            best[improve]=x_adv.detach()[improve]; best_score[improve]=per_loss[improve]; best_success[improve]=success[improve]
        direction=-grad.sign() if targeted else grad.sign()
        x_adv=(x_adv.detach()+alpha*direction).clamp(x0-eps,x0+eps).maximum(torch.zeros_like(x0)).minimum(torch.ones_like(x0))
    with torch.no_grad():
        scores=logits(model,proc,mean,std,x_adv); pred=scores.argmax(1)
        success=pred.eq(target) if targeted else pred.ne(labels)
        per_loss=F.cross_entropy(scores,target if targeted else labels,reduction='none')
        improve=(success & ~best_success) | (success.eq(best_success) & (per_loss < best_score if targeted else per_loss > best_score))
        best[improve]=x_adv[improve]; best_score[improve]=per_loss[improve]
    return best.detach()

def pgd_restarts(model, proc, mean, std, raw, labels, eps, alpha, steps, restarts, targeted=False):
    target=(labels+1)%10 if targeted else None
    best=raw.detach().clone(); best_success=torch.zeros(labels.shape,dtype=torch.bool,device=labels.device)
    best_score=torch.full(labels.shape,float('inf') if targeted else -float('inf'),device=labels.device)
    for restart in range(restarts):
        cand=pgd(model,proc,mean,std,raw,labels,eps,alpha,steps,targeted,seed=8000+restart)
        with torch.no_grad():
            scores=logits(model,proc,mean,std,cand); pred=scores.argmax(1)
            success=pred.eq(target) if targeted else pred.ne(labels)
            score=F.cross_entropy(scores,target if targeted else labels,reduction='none')
            improve=(success & ~best_success) | (success.eq(best_success) & (score < best_score if targeted else score > best_score))
            best[improve]=cand[improve]; best_success[improve]=success[improve]; best_score[improve]=score[improve]
    return best

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data');p.add_argument('--teacher-weights',default='reference/cifar_net.pt')
    p.add_argument('--vit-weights',default='ViT-B16/results/finetuned_blocks_fp16.safetensors')
    p.add_argument('--vit-model',default='google/vit-base-patch16-224-in21k');p.add_argument('--out',default='adversarial/pgd_output')
    p.add_argument('--limit',type=int,default=1000);p.add_argument('--eps',type=float,default=8/255);p.add_argument('--restarts',type=int,default=1)
    p.add_argument('--steps',type=int,default=20);p.add_argument('--alpha',type=float,default=2/255)
    p.add_argument('--include-vit',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds=datasets.CIFAR10(a.data,train=False,download=False,transform=transforms.ToTensor())
    loader=DataLoader(Subset(ds,range(a.limit)),batch_size=32,shuffle=False,num_workers=0)
    models=load_models(a,device)
    if not a.include_vit:models={k:v for k,v in models.items() if k=='Teacher CNN'}
    results={'protocol':{'attack':'PGD with random start','epsilon':a.eps,'alpha':a.alpha,'steps':a.steps,
       'norm':'L_inf in raw [0,1] RGB space, clipped to [0,1]','restarts':a.restarts,'subset':f'test indices 0..{a.limit-1}',
       'untargeted':'maximize CE(true label)','targeted':'cyclic target=(true_class+1) mod 10, minimize CE(target)',
       'targeted_denominator':'clean-correct examples in each source class','device':str(device)},'models':{}}
    Path(a.out).mkdir(parents=True,exist_ok=True)
    for name,(model,proc,mean,std) in models.items():
        clean_ok=untargeted_ok=targeted_ok=total=0;ce_clean=ce_unt=ce_tar=0.;byclass={str(i):{'eligible':0,'target_success':0} for i in range(10)}
        sample={};model.eval()
        for batch_i,(raw,y) in enumerate(loader):
            raw=raw.to(device);y=y.to(device)
            with torch.no_grad():clean_logits=logits(model,proc,mean,std,raw);clean_pred=clean_logits.argmax(1)
            base=clean_pred.eq(y);clean_ok+=int(base.sum());eligible=y.numel();total+=eligible
            ce_clean+=float(F.cross_entropy(clean_logits,y,reduction='sum'))
            adv=pgd_restarts(model,proc,mean,std,raw,y,a.eps,a.alpha,a.steps,a.restarts,False)
            tar=pgd_restarts(model,proc,mean,std,raw,y,a.eps,a.alpha,steps=a.steps,restarts=a.restarts,targeted=True)
            with torch.no_grad():
                out_u=logits(model,proc,mean,std,adv);out_t=logits(model,proc,mean,std,tar)
                pred_u=out_u.argmax(1);pred_t=out_t.argmax(1);target=(y+1)%10
                untargeted_ok+=int(pred_u.eq(y).sum());targeted_ok+=int((base & pred_t.eq(target)).sum())
                ce_unt+=float(F.cross_entropy(out_u,y,reduction='sum'));ce_tar+=float(F.cross_entropy(out_t,target,reduction='sum'))
                for cls in range(10):
                    mask=(y==cls)&base
                    byclass[str(cls)]['eligible']+=int(mask.sum());byclass[str(cls)]['target_success']+=int((mask & pred_t.eq((y+1)%10)).sum())
                if batch_i==0:
                    sample={'index':1,'label':int(y[1]),'clean_prediction':int(clean_pred[1]),'untargeted_pgd_prediction':int(pred_u[1]),
                      'target_class':int(target[1]),'targeted_pgd_prediction':int(pred_t[1]),'clean_ce_true':float(F.cross_entropy(clean_logits[1:2],y[1:2])),
                      'untargeted_pgd_ce_true':float(F.cross_entropy(out_u[1:2],y[1:2])),'targeted_ce_target':float(F.cross_entropy(out_t[1:2],target[1:2])),
                      'actual_linf_untargeted':float((adv[1]-raw[1]).abs().max()),'actual_linf_targeted':float((tar[1]-raw[1]).abs().max())}
                    folder=Path(a.out)/name.replace('/','_');folder.mkdir(parents=True,exist_ok=True)
                    for key,img in [('clean',raw[1]),('pgd_untargeted',adv[1]),('pgd_targeted',tar[1])]:save_image(img.cpu(),folder/f'test1_{key}.png')
        results['models'][name]={'sample_test_image_1':sample,'clean_correct':clean_ok,'clean_accuracy':clean_ok/total,
          'untargeted_pgd_correct':untargeted_ok,'untargeted_pgd_accuracy':untargeted_ok/total,'untargeted_flipped_from_clean_correct':clean_ok-untargeted_ok,
          'untargeted_flip_rate_clean_correct':(clean_ok-untargeted_ok)/clean_ok if clean_ok else 0,'untargeted_mean_ce_true':ce_unt/total,
          'targeted_success':targeted_ok,'targeted_success_rate_clean_correct':targeted_ok/clean_ok if clean_ok else 0,'targeted_mean_ce_target':ce_tar/total,
          'clean_mean_ce_true':ce_clean/total,'cyclic_target_by_source_class':byclass}
        print(name,json.dumps(results['models'][name],ensure_ascii=False),flush=True)
    (Path(a.out)/'metrics.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
if __name__=='__main__':main()
