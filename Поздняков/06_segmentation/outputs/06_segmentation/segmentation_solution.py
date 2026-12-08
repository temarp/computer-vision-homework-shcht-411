"""Homework 06: PH2 lesion segmentation and a controlled loss comparison.

Run from the directory containing this script. The PH2 archive is cached in work/.
All six experiments use the same split, U-Net initialization and training schedule.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(os.environ.get('CV06_ROOT', Path.cwd())).resolve()
WORK = ROOT / 'work'
OUT = ROOT / 'outputs' / '06_segmentation'
ARCHIVE = WORK / 'PH2.zip'
DATA = WORK / 'ph2_128.npz'
SIZE = 128
SEED = 17
N_EPOCHS = 15
LOSSES = ('BCE', 'Dice', 'Focal', 'Tversky', 'Boundary', 'Boundary+Dice')
torch.set_num_threads(4)


def ensure_archive():
    WORK.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        url = 'https://zenodo.org/records/17498821/files/PH2.zip'
        print('Downloading', url, flush=True)
        urllib.request.urlretrieve(url, ARCHIVE)
    md5 = hashlib.file_digest(ARCHIVE.open('rb'), 'md5').hexdigest()
    if md5 != 'a37f6a83c777ca861f055fdf49757991':
        raise ValueError(f'PH2 archive checksum mismatch: {md5}')


def signed_distance(mask):
    """Signed distance to GT contour: negative inside, positive outside.

    Follows one_hot2dist in the authors' boundary-loss implementation; the
    one-pixel offset makes the GT boundary's inner pixels have distance zero.
    """
    mask = mask.astype(bool)
    if not mask.any() or mask.all():
        return np.zeros(mask.shape, dtype=np.float32)
    result = distance_transform_edt(~mask).astype(np.float32)
    result[mask] = -(distance_transform_edt(mask)[mask] - 1).astype(np.float32)
    return result


def prepare_data():
    if DATA.exists():
        d = np.load(DATA)
        return d['images'], d['masks'], d['distances'], d['ids'].tolist()
    ensure_archive()
    images, masks, distances, ids = [], [], [], []
    with zipfile.ZipFile(ARCHIVE) as zf:
        prefix = 'ph2_dataset/' if 'ph2_dataset/trainx/IMD002.bmp' in zf.namelist() else ''
        image_paths = sorted(n for n in zf.namelist() if n.startswith(prefix+'trainx/') and n.endswith('.bmp'))
        if len(image_paths) != 200: raise ValueError(f'Expected 200 PH2 images, got {len(image_paths)}')
        for path in image_paths:
            name = Path(path).stem
            mpath = f'{prefix}trainy/{name}_lesion.bmp'
            image = Image.open(io.BytesIO(zf.read(path))).convert('RGB').resize((SIZE,SIZE), Image.Resampling.BILINEAR)
            mask = Image.open(io.BytesIO(zf.read(mpath))).convert('L').resize((SIZE,SIZE), Image.Resampling.NEAREST)
            x = np.asarray(image, dtype=np.uint8)
            y = (np.asarray(mask) > 127).astype(np.uint8)
            images.append(x); masks.append(y); distances.append(signed_distance(y)); ids.append(name)
    images=np.stack(images); masks=np.stack(masks); distances=np.stack(distances)
    np.savez_compressed(DATA,images=images,masks=masks,distances=distances,ids=np.array(ids))
    print(f'Prepared {len(ids)} PH2 images at {SIZE}x{SIZE}; foreground fraction={masks.mean():.3f}',flush=True)
    return images,masks,distances,ids


def split_ids(ids, masks):
    # One deterministic image-level split, reused without modification in all runs.
    order=np.random.default_rng(SEED).permutation(len(ids))
    split={'train':order[:140].tolist(),'val':order[140:170].tolist(),'test':order[170:].tolist()}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'split.json').write_text(json.dumps({k:[ids[i] for i in v] for k,v in split.items()},indent=2))
    for k,v in split.items():
        print(f'{k}: {len(v)} images, foreground fraction {masks[v].mean():.3f}',flush=True)
    return split


class PH2Dataset(Dataset):
    def __init__(self, images, masks, distances, indices, mean, std):
        self.images=images;self.masks=masks;self.distances=distances
        self.indices=indices;self.mean=mean;self.std=std
    def __len__(self):return len(self.indices)
    def __getitem__(self,j):
        i=self.indices[j]
        image=(self.images[i].astype(np.float32)/255-self.mean)/self.std
        x=torch.from_numpy(image.transpose(2,0,1).copy())
        y=torch.from_numpy(self.masks[i][None].astype(np.float32))
        d=torch.from_numpy(self.distances[i][None].astype(np.float32))
        return x,y,d


class DoubleConv(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(4,cout),nn.ReLU(inplace=True),
                               nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.GroupNorm(4,cout),nn.ReLU(inplace=True))
    def forward(self,x):return self.net(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=DoubleConv(3,16);self.e2=DoubleConv(16,32);self.e3=DoubleConv(32,64)
        self.bridge=DoubleConv(64,128)
        self.d3=DoubleConv(128+64,64);self.d2=DoubleConv(64+32,32);self.d1=DoubleConv(32+16,16)
        self.head=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(F.max_pool2d(a,2));c=self.e3(F.max_pool2d(b,2))
        z=self.bridge(F.max_pool2d(c,2))
        z=self.d3(torch.cat([F.interpolate(z,size=c.shape[-2:],mode='bilinear',align_corners=False),c],dim=1))
        z=self.d2(torch.cat([F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b],dim=1))
        z=self.d1(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a],dim=1))
        return self.head(z)


def dice_loss(logits,y):
    p=torch.sigmoid(logits);dims=(1,2,3)
    overlap=(p*y).sum(dims);den=p.sum(dims)+y.sum(dims)
    return (1-(2*overlap+1)/(den+1)).mean()


def focal_loss(logits,y,alpha=.75,gamma=2):
    bce=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    p=torch.sigmoid(logits);pt=p*y+(1-p)*(1-y)
    at=alpha*y+(1-alpha)*(1-y)
    return (at*(1-pt).pow(gamma)*bce).mean()


def tversky_loss(logits,y,alpha=.3,beta=.7):
    p=torch.sigmoid(logits);dims=(1,2,3)
    tp=(p*y).sum(dims);fp=(p*(1-y)).sum(dims);fn=((1-p)*y).sum(dims)
    return (1-(tp+1)/(tp+alpha*fp+beta*fn+1)).mean()


def boundary_loss(logits,distance):
    # Eq. (5) of Kervadec et al.: mean is the discrete integral / pixel count.
    return (torch.sigmoid(logits)*distance).mean()


def compute_loss(name,logits,y,distance):
    if name=='BCE':return F.binary_cross_entropy_with_logits(logits,y)
    if name=='Dice':return dice_loss(logits,y)
    if name=='Focal':return focal_loss(logits,y)
    if name=='Tversky':return tversky_loss(logits,y)
    if name=='Boundary':return boundary_loss(logits,distance)
    if name=='Boundary+Dice':return dice_loss(logits,y)+.01*boundary_loss(logits,distance)
    raise KeyError(name)


@torch.no_grad()
def evaluate(model,loader,return_predictions=False):
    model.eval(); rows=[]; predictions=[]
    for x,y,_ in loader:
        p=torch.sigmoid(model(x)); pred=(p>=.5).float()
        dims=(1,2,3);tp=(pred*y).sum(dims);fp=(pred*(1-y)).sum(dims);fn=((1-pred)*y).sum(dims)
        eps=1e-7
        metrics=torch.stack([(tp+eps)/(tp+fp+fn+eps),(2*tp+eps)/(2*tp+fp+fn+eps),
                             (tp+eps)/(tp+fp+eps),(tp+eps)/(tp+fn+eps)],dim=1)
        rows.extend(metrics.cpu().numpy().tolist())
        if return_predictions:predictions.extend(p[:,0].cpu().numpy())
    scores=np.asarray(rows).mean(axis=0)
    result=dict(zip(('IoU','Dice','Precision','Recall'),map(float,scores)))
    if return_predictions:return result,np.stack(predictions)
    return result


def train_all(epochs=N_EPOCHS):
    images,masks,distances,ids=prepare_data(); split=split_ids(ids,masks)
    train_image=images[split['train']].astype(np.float32)/255
    mean=train_image.mean((0,1,2));std=train_image.std((0,1,2)).clip(.01)
    (OUT/'preprocessing.json').write_text(json.dumps({'size':SIZE,'mean':mean.tolist(),'std':std.tolist(),
        'seed':SEED,'epochs':epochs,'batch_size':8,'lr':.001,'hybrid_boundary_weight':.01},indent=2))
    datasets={k:PH2Dataset(images,masks,distances,v,mean,std) for k,v in split.items()}
    val_loader=DataLoader(datasets['val'],batch_size=8)
    test_loader=DataLoader(datasets['test'],batch_size=8)
    torch.manual_seed(SEED);initial=copy.deepcopy(UNet().state_dict())
    parameter_count=sum(p.numel() for p in UNet().parameters())
    print('U-Net parameters:',parameter_count,flush=True)
    all_history={};results=[];qualitative={}
    for name in LOSSES:
        torch.manual_seed(SEED);model=UNet();model.load_state_dict(initial)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        generator=torch.Generator().manual_seed(SEED)
        train_loader=DataLoader(datasets['train'],batch_size=8,shuffle=True,generator=generator)
        history=[];best=-1;best_epoch=None
        for epoch in range(1,epochs+1):
            model.train();epoch_losses=[]
            for x,y,d in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits=model(x);loss=compute_loss(name,logits,y,d)
                loss.backward();optimizer.step();epoch_losses.append(float(loss.item()))
            val=evaluate(model,val_loader)
            row={'epoch':epoch,'train_loss':float(np.mean(epoch_losses)),**{'val_'+k:v for k,v in val.items()}}
            history.append(row)
            print(f'{name:14s} epoch {epoch:2d}/{epochs} loss={row["train_loss"]:.4f} val IoU={val["IoU"]:.4f} Dice={val["Dice"]:.4f}',flush=True)
            if val['IoU']>best+1e-8:
                best=val['IoU'];best_epoch=epoch
                torch.save({'model':model.state_dict(),'loss':name,'epoch':epoch,'val':val,
                            'parameters':parameter_count},OUT/f'best_{name.replace("+","_")}.pth')
            (OUT/'history.json').write_text(json.dumps({**all_history,name:history},indent=2))
        all_history[name]=history
        # Test is read only after selection by validation; one evaluation per loss.
        ckpt=torch.load(OUT/f'best_{name.replace("+","_")}.pth',map_location='cpu',weights_only=False)
        model.load_state_dict(ckpt['model'])
        test,preds=evaluate(model,test_loader,return_predictions=True)
        qualitative[name]=preds
        results.append({'loss':name,'best_epoch':best_epoch,'val_IoU':best,**test})
        (OUT/'results.json').write_text(json.dumps(results,indent=2))
        print('TEST',results[-1],flush=True)
    save_plots(all_history,results)
    save_qualitative(images,masks,split['test'],qualitative)
    return results


def save_plots(history,results):
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for name,rows in history.items():
        ax[0].plot([r['epoch'] for r in rows],[r['val_IoU'] for r in rows],label=name)
        ax[1].plot([r['epoch'] for r in rows],[r['val_Dice'] for r in rows],label=name)
    ax[0].set(xlabel='Epoch',ylabel='Validation IoU',title='Convergence by loss')
    ax[1].set(xlabel='Epoch',ylabel='Validation Dice',title='Convergence by loss')
    for a in ax:a.grid(alpha=.2);a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'convergence.png',dpi=180);plt.close(fig)
    names=[r['loss'] for r in results];x=np.arange(len(names));width=.18
    fig,ax=plt.subplots(figsize=(12,5))
    for j,key in enumerate(('IoU','Dice','Precision','Recall')):
        ax.bar(x+(j-1.5)*width,[r[key] for r in results],width,label=key)
    ax.set_xticks(x,names,rotation=20);ax.set_ylim(0,1);ax.set_ylabel('Mean test score')
    ax.legend(ncol=4);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(OUT/'test_comparison.png',dpi=180);plt.close(fig)


def save_qualitative(images,masks,test_indices,predictions):
    # Four fixed test examples, with image, GT and each model's binary prediction.
    selected=[0,5,12,20]
    fig,ax=plt.subplots(len(selected),2+len(LOSSES),figsize=(16,8))
    for row,j in enumerate(selected):
        idx=test_indices[j]
        ax[row,0].imshow(images[idx]);ax[row,1].imshow(masks[idx],cmap='gray',vmin=0,vmax=1)
        for col,name in enumerate(LOSSES,2):ax[row,col].imshow(predictions[name][j]>=.5,cmap='gray',vmin=0,vmax=1)
        for a in ax[row]:a.axis('off')
    for a,title in zip(ax[0],['Image','Ground truth',*LOSSES]):a.set_title(title,fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'qualitative.png',dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=N_EPOCHS)
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare_data();return
    train_all(args.epochs)


if __name__=='__main__':main()
