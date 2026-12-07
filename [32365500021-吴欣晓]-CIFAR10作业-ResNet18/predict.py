"""Evaluate the saved CIFAR-10 ResNet-18 checkpoint on the official test set."""
import argparse
from pathlib import Path
import torch
from torch import nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

def build_model():
    model=models.resnet18(weights=None,num_classes=10)
    model.conv1=nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
    model.maxpool=nn.Identity()
    return model

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='data',help='CIFAR-10 data directory')
    parser.add_argument('--weights',default=str(Path(__file__).resolve().parent/'resnet18_cifar10.pt'))
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.4914,.4822,.4465),(.2470,.2435,.2616))])
    data=datasets.CIFAR10(args.data,train=False,download=args.download,transform=transform)
    model=build_model().to(device)
    state=torch.load(args.weights,map_location='cpu',weights_only=True)
    model.load_state_dict(state);model.eval();correct=total=0
    with torch.inference_mode():
        for x,y in DataLoader(data,batch_size=32,num_workers=0,pin_memory=device.type=='cuda'):
            pred=model(x.to(device,non_blocking=True)).argmax(1).cpu()
            correct+=int((pred==y).sum());total+=len(y)
    print(f'Test accuracy: {correct}/{total} = {correct/total:.2%}')

if __name__=='__main__':main()
