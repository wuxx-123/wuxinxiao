import json,sys,torch,torch.nn.functional as F
from pathlib import Path
from torchvision import datasets,transforms
from autoattack import AutoAttack
sys.path.insert(0,'/mnt/data/wuxinxiao/cifar10_assignment/adversarial')
from fgsm_cifar10 import Net
root=Path('/mnt/data/wuxinxiao/cifar10_assignment/adversarial')
data='/mnt/data/wuxinxiao/cifar10_assignment/data'; weights=root/'cifar_net.pt'; out=root/'autoattack_plus_eps8_seed0'
torch.set_num_threads(2); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model=Net().to(device); model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)); model.eval()
class Wrapped(torch.nn.Module):
 def __init__(self,m): super().__init__(); self.m=m
 def forward(self,x): return self.m((x-0.5)/0.5)
ds=datasets.CIFAR10(data,train=False,download=False,transform=transforms.ToTensor())
xs=[]; ys=[]; indices=[]
for i in range(1000):
 x,y=ds[i]; xs.append(x);ys.append(y);indices.append(i)
x=torch.stack(xs).to(device); y=torch.tensor(ys,device=device)
with torch.no_grad(): clean_pred=Wrapped(model)(x).argmax(1)
mask=clean_pred.eq(y); x0=x[mask]; y0=y[mask]; ids=torch.tensor(indices,device=device)[mask]
print('clean_correct',len(y0),'device',device,flush=True)
aa=AutoAttack(Wrapped(model),norm='Linf',eps=8/255,version='plus',seed=0,device=device)
aa.verbose=True
adv=aa.run_standard_evaluation(x0,y0,bs=32)
with torch.no_grad(): pred=Wrapped(model)(adv).argmax(1)
success=pred.ne(y0); result={'protocol':{'suite':'AutoAttack plus','attacks':aa.attacks_to_run,'epsilon':8/255,'norm':'Linf on raw RGB [0,1]','subset':'official CIFAR-10 test indices 0..999, clean-correct subset only','clean_correct_count':len(y0),'device':str(device)},'attack_success_count':int(success.sum()),'remaining_correct':int((~success).sum()),'attack_success_rate':float(success.float().mean()),'examples':[]}
for j in range(len(y0)):
 if bool(success[j]) or int(ids[j]) in (16,):
  result['examples'].append({'test_index':int(ids[j]),'true_label':int(y0[j]),'clean_pred':int(clean_pred[ids[j]]),'adv_pred':int(pred[j]),'success':bool(success[j]),'linf':float((adv[j]-x0[j]).abs().max())})
out.mkdir(parents=True,exist_ok=True); torch.save({'x_adv':adv.cpu(),'labels':y0.cpu(),'indices':ids.cpu()},out/'adversarial_examples.pt'); (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print({k:v for k,v in result.items() if k != 'examples'},flush=True)
