import json,sys,torch
import torch.nn.functional as F
from pathlib import Path
from torchvision import datasets,transforms
from autoattack import AutoAttack
sys.path.insert(0,'/mnt/data/wuxinxiao/cifar10_assignment/adversarial');from fgsm_cifar10 import Net
root=Path('/mnt/data/wuxinxiao/cifar10_assignment/adversarial'); dev=torch.device('cuda');torch.set_num_threads(2)
m=Net().to(dev).eval();m.load_state_dict(torch.load(root/'cifar_net.pt',map_location='cpu',weights_only=True))
class Wrapped(torch.nn.Module):
 def __init__(self,m):super().__init__();self.m=m
 def forward(self,x):return self.m((x-.5)/.5)
model=Wrapped(m);ds=datasets.CIFAR10('/mnt/data/wuxinxiao/cifar10_assignment/data',train=False,download=False,transform=transforms.ToTensor())
xall=torch.stack([ds[i][0] for i in range(1000)]).to(dev);yall=torch.tensor([ds[i][1] for i in range(1000)],device=dev);ids=torch.arange(1000,device=dev)
with torch.no_grad():pclean=model(xall).argmax(1)
mask=pclean.eq(yall);x=xall[mask];y=yall[mask];ix=ids[mask]
aa=AutoAttack(model,norm='Linf',eps=8/255,version='standard',device=dev);aa.verbose=True
adv=aa.run_standard_evaluation(x,y,bs=32)
eps=8/255;alpha=1/255;fallback_count=0;fallback_success=0;fallback_entries=[]
with torch.no_grad(): pred=model(adv).argmax(1); residual=pred.eq(y)
resids=torch.where(residual)[0]
print('AUTOATTACK_RESIDUALS',len(resids),[int(ix[j]) for j in resids],flush=True)
for j in resids.tolist():
 x0=x[j:j+1]; yy=y[j:j+1]; best=x0.clone();best_margin=-1e9;found=False
 for r in range(100):
  gen=torch.Generator(device=dev).manual_seed(12000+r);z=(x0+torch.empty_like(x0).uniform_(-eps,eps,generator=gen)).clamp(0,1)
  for step in range(200):
   z.requires_grad_(True);o=model(z);true=o.gather(1,yy[:,None]).squeeze(1);other=o.masked_fill(F.one_hot(yy,10).bool(),-1e9).max(1).values;margin=other-true;g,=torch.autograd.grad(margin.sum(),z)
   with torch.no_grad():
    if margin.item()>best_margin:best_margin=margin.item();best=z.detach().clone()
    if o.argmax(1).item()!=yy.item():found=True;best=z.detach().clone();break
    z=(z.detach()+alpha*g.sign()).clamp(x0-eps,x0+eps).clamp(0,1)
  if found:break
 fallback_count+=1;fallback_success+=int(found);adv[j]=best[0]
 fallback_entries.append({'test_index':int(ix[j]),'success':found,'prediction':int(model(best).argmax(1).item()),'true_label':int(yy.item()),'steps_used':step+1,'restarts_used':r+1,'linf':float((best-x0).abs().max()),'objective':'maximize max(non-true logits)-true logit'})
with torch.no_grad():p=model(adv).argmax(1);succ=p.ne(y)
out=Path('/mnt/data/wuxinxiao/cifar10_assignment/adversarial/autoattack_pgd_margin_eps8');out.mkdir(parents=True,exist_ok=True)
result={'protocol':{'pipeline':'AutoAttack standard on every clean-correct example; then untargeted margin-PGD fallback on every AutoAttack residual','autoattack_components':['apgd-ce','apgd-t','fab-t','square'],'epsilon':eps,'norm':'Linf raw RGB [0,1]','fallback':'maximize max(non-true logits)-true logit; alpha=1/255, 200 steps, up to 100 random starts per residual','subset':'CIFAR-10 test indices 0..999','denominator':len(y),'device':str(dev)},'autoattack_success':int((~residual).sum()),'autoattack_residual':len(resids),'autoattack_success_rate':float((~residual).float().mean()),'fallback_examples':fallback_entries,'combined_success':int(succ.sum()),'combined_remaining':int((~succ).sum()),'combined_success_rate':float(succ.float().mean()),'sample_indices':ix.tolist(),'combined_predictions':p.tolist()}
torch.save({'x_adv':adv.cpu(),'labels':y.cpu(),'indices':ix.cpu()},out/'adversarial_examples.pt');(out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('FINAL',json.dumps({k:v for k,v in result.items() if k not in ('sample_indices','combined_predictions')}),flush=True)
