"""Homework 07: face AE, MNIST VAE/CVAE, denoising and latent retrieval.

Run from the directory containing this file. Source datasets and caches live in
work/07_data. Results and small checkpoints live in outputs/07_vae.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST

ROOT=Path(os.environ.get('CV07_ROOT',Path.cwd())).resolve()
WORK=ROOT/'work'/'07_data'
OUT=ROOT/'outputs'/'07_vae'
FACE_CACHE=WORK/'faces_48.npz'
ATTR_FILE=WORK/'lfw_attributes.txt'
SEED=17
torch.set_num_threads(4)


def prepare_faces():
    if FACE_CACHE.exists():
        z=np.load(FACE_CACHE)
        return {k:z[k] for k in ('images','people','names','smile','glasses','mustache')}
    WORK.mkdir(parents=True,exist_ok=True)
    if not ATTR_FILE.exists():
        urllib.request.urlretrieve('https://www.cs.columbia.edu/CAVE/databases/pubfig/download/lfw_attributes.txt',ATTR_FILE)
    cached=WORK/'kaggle_cache/datasets/jessicali9530/lfw-dataset/versions/4'
    if cached.exists():
        downloaded=cached
    else:
        sys.path.insert(0,str(ROOT/'work'/'07_vendor'))
        import kagglehub
        os.environ.setdefault('KAGGLEHUB_CACHE',str(WORK/'kaggle_cache'))
        downloaded=Path(kagglehub.dataset_download('jessicali9530/lfw-dataset/4'))
    photos=sorted(downloaded.rglob('*.jpg'))
    if len(photos)!=13233:raise ValueError(f'Expected 13233 LFW images, got {len(photos)}')
    records=[]
    for path in photos:
        person,num=path.stem.rsplit('_',1)
        records.append((person.replace('_',' '),int(num),str(path)))
    photo_df=pd.DataFrame(records,columns=['person','imagenum','path'])
    raw=pd.read_csv(ATTR_FILE,sep='\t',skiprows=1)
    # The source header has a leading '#' column; shift labels exactly as in the exercise.
    attrs=pd.DataFrame(raw.iloc[:,:-1].values,columns=raw.columns[1:])
    attrs['imagenum']=attrs['imagenum'].astype(int)
    df=attrs.merge(photo_df,on=['person','imagenum'],validate='one_to_one')
    if len(df)!=13143:raise ValueError(f'Expected 13143 attribute-matched faces, got {len(df)}')
    images=[]
    for i,path in enumerate(df['path']):
        with Image.open(path) as im:
            im=im.convert('RGB')
            im=im.crop((80,80,im.width-80,im.height-80)).resize((48,48),Image.Resampling.BILINEAR)
            images.append(np.asarray(im,dtype=np.uint8))
        if (i+1)%3000==0:print(f'Prepared faces {i+1}/{len(df)}',flush=True)
    data={'images':np.stack(images),'people':df['person'].to_numpy(dtype=str),
          'names':df['path'].map(lambda x:Path(x).stem).to_numpy(dtype=str),
          'smile':df['Smiling'].to_numpy(dtype=np.float32),
          'glasses':df['Eyeglasses'].to_numpy(dtype=np.float32),
          'mustache':df['Mustache'].to_numpy(dtype=np.float32)}
    np.savez_compressed(FACE_CACHE,**data)
    print('Face cache',len(data['images']),data['images'].shape,flush=True)
    return data


def face_split(data):
    indices=np.arange(len(data['images']))
    train,hold=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(indices,groups=data['people']))
    val_rel,test_rel=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED+1).split(hold,groups=data['people'][hold]))
    split={'train':train,'val':hold[val_rel],'test':hold[test_rel]}
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/'face_split_indices.npz',**split)
    assert not(set(data['people'][train])&set(data['people'][split['val']]))
    assert not(set(data['people'][train])&set(data['people'][split['test']]))
    summary={k:{'images':len(v),'people':len(set(data['people'][v]))} for k,v in split.items()}
    (OUT/'face_split_summary.json').write_text(json.dumps(summary,indent=2))
    print('Face split:',summary,flush=True)
    return split


class FaceData(Dataset):
    def __init__(self,images,indices):self.images=images;self.indices=indices
    def __len__(self):return len(self.indices)
    def __getitem__(self,j):
        x=self.images[self.indices[j]].copy()
        return torch.from_numpy(x).permute(2,0,1).float()/255


class FaceAE(nn.Module):
    def __init__(self,latent_dim=64):
        super().__init__();self.latent_dim=latent_dim
        self.encoder=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),nn.ReLU(),
                                   nn.Conv2d(64,128,4,2,1),nn.ReLU())
        self.to_code=nn.Linear(128*6*6,latent_dim)
        self.from_code=nn.Linear(latent_dim,128*6*6)
        self.decoder=nn.Sequential(nn.ConvTranspose2d(128,64,4,2,1),nn.ReLU(),
                                   nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),
                                   nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def encode(self,x):return self.to_code(self.encoder(x).flatten(1))
    def decode(self,z):return self.decoder(self.from_code(z).reshape(-1,128,6,6))
    def forward(self,x):
        z=self.encode(x);return self.decode(z),z


def face_loader(data,indices,shuffle=False,seed=SEED):
    return DataLoader(FaceData(data['images'],indices),batch_size=256,shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed) if shuffle else None,num_workers=0)


@torch.no_grad()
def face_mse(model,loader):
    model.eval();total=n=0
    for x in loader:
        recon,_=model(x);total+=F.mse_loss(recon,x,reduction='sum').item();n+=x.numel()
    return total/n


def train_face_ae(data,split,epochs=8):
    torch.manual_seed(SEED);model=FaceAE();opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    train_loader=face_loader(data,split['train'],True)
    val_loader=face_loader(data,split['val'])
    history=[];best=float('inf');best_epoch=0
    for epoch in range(1,epochs+1):
        model.train();total=n=0
        for x in train_loader:
            opt.zero_grad(set_to_none=True);recon,_=model(x);loss=F.mse_loss(recon,x)
            loss.backward();opt.step();total+=loss.item()*len(x);n+=len(x)
        val=face_mse(model,val_loader)
        history.append({'epoch':epoch,'train_mse':total/n,'val_mse':val})
        print(f'Face AE epoch {epoch}/{epochs}: train={total/n:.5f} val={val:.5f}',flush=True)
        if val<best:
            best=val;best_epoch=epoch
            torch.save({'model':model.state_dict(),'epoch':epoch,'latent_dim':64},OUT/'face_ae_best.pth')
        (OUT/'face_ae_history.json').write_text(json.dumps(history,indent=2))
    model.load_state_dict(torch.load(OUT/'face_ae_best.pth',map_location='cpu',weights_only=False)['model'])
    test=face_mse(model,face_loader(data,split['test']))
    stats={'best_epoch':best_epoch,'val_mse':best,'test_mse':test,'test_psnr_db':10*math.log10(1/test),
           'parameters':sum(p.numel() for p in model.parameters())}
    (OUT/'face_ae_metrics.json').write_text(json.dumps(stats,indent=2))
    save_face_outputs(model,data,split,history)
    return model,stats


@torch.no_grad()
def face_codes(model,data,indices):
    model.eval();return torch.cat([model.encode(x) for x in face_loader(data,indices)]).numpy()


def _show_face_grid(path,columns,rows,titles=None):
    fig,ax=plt.subplots(rows,columns,figsize=(columns*1.6,rows*1.8))
    ax=np.asarray(ax).reshape(rows,columns)
    for i,a in enumerate(ax.flat):
        a.imshow(np.asarray(_show_face_grid.images[i]).transpose(1,2,0));a.axis('off')
        if titles and i<columns:a.set_title(titles[i],fontsize=9)
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


@torch.no_grad()
def save_face_outputs(model,data,split,history):
    model.eval();test=split['test'];sel=test[:10]
    x=next(iter(face_loader(data,sel)))
    recon,_=model(x)
    _show_face_grid.images=[*x.numpy(),*recon.numpy()]
    _show_face_grid(OUT/'face_reconstructions.png',10,2,['Original']*10)
    train_codes=face_codes(model,data,split['train'])
    mu=train_codes.mean(axis=0);sigma=train_codes.std(axis=0).clip(.05)
    rng=np.random.default_rng(SEED);z=torch.from_numpy(rng.normal(mu,sigma,size=(25,64)).astype(np.float32))
    generated=model.decode(z).numpy();_show_face_grid.images=list(generated)
    _show_face_grid(OUT/'face_samples.png',5,5)
    # Continuous attribute scores, contrasted using train-only quartiles.
    edit_indices=[]
    for attr in ('smile','glasses'):
        scores=data[attr][split['train']]
        low=np.quantile(scores,.25);high=np.quantile(scores,.75)
        vec=train_codes[scores>=high].mean(axis=0)-train_codes[scores<=low].mean(axis=0)
        edit_indices.append(vec)
    low_test=np.argsort(data['smile'][test])[:5]
    x=next(iter(face_loader(data,test[low_test])))
    z=model.encode(x)
    smile=model.decode(z+torch.from_numpy(1.5*edit_indices[0]).float()).numpy()
    glasses=model.decode(z+torch.from_numpy(1.5*edit_indices[1]).float()).numpy()
    base=model.decode(z).numpy()
    fig,ax=plt.subplots(5,4,figsize=(8,10))
    for i in range(5):
        for j,im in enumerate((x[i].numpy(),base[i],smile[i],glasses[i])):
            ax[i,j].imshow(im.transpose(1,2,0));ax[i,j].axis('off')
    for j,title in enumerate(('Original','AE reconstruction','+ smile vector','+ glasses vector')):ax[0,j].set_title(title,fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'face_attribute_edits.png',dpi=150);plt.close(fig)
    np.savez_compressed(OUT/'face_attribute_vectors.npz',smile=edit_indices[0],glasses=edit_indices[1],
                        code_mean=mu,code_std=sigma)
    fig,ax=plt.subplots(figsize=(6,4))
    ax.plot([r['epoch'] for r in history],[r['train_mse'] for r in history],label='train')
    ax.plot([r['epoch'] for r in history],[r['val_mse'] for r in history],label='validation')
    ax.set(xlabel='Epoch',ylabel='MSE',title='Face AE reconstruction loss');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'face_ae_curves.png',dpi=160);plt.close(fig)
    # Bonus: nearest neighbours in AE latent space. Train/test identities are disjoint.
    index=NearestNeighbors(n_neighbors=10,metric='euclidean').fit(train_codes)
    qidx=int(test[len(test)//3]);qcode=face_codes(model,data,np.array([qidx]))
    distances,positions=index.kneighbors(qcode)
    neighbors=split['train'][positions[0]]
    fig,ax=plt.subplots(2,6,figsize=(12,4))
    for a in ax.flat:a.axis('off')
    ax[0,0].imshow(data['images'][qidx]);ax[0,0].set_title('Test query')
    for j,(idx,distance) in enumerate(zip(neighbors,distances[0])):
        a=ax.flat[j+1];a.imshow(data['images'][idx]);a.set_title(f'd={distance:.2f}',fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'face_retrieval.png',dpi=160);plt.close(fig)
    (OUT/'face_retrieval.json').write_text(json.dumps({'query':str(data['names'][qidx]),
        'neighbors':[{'name':str(data['names'][i]),'distance':float(d)} for i,d in zip(neighbors,distances[0])]},indent=2))


def _noise(x,generator,scale=.35):
    return (x+scale*torch.randn(x.shape,generator=generator)).clamp(0,1)


@torch.no_grad()
def denoise_mse(model,loader,seed=123):
    model.eval();gen=torch.Generator().manual_seed(seed);total=baseline=n=0
    for clean in loader:
        noisy=_noise(clean,gen);recon,_=model(noisy)
        total+=F.mse_loss(recon,clean,reduction='sum').item()
        baseline+=F.mse_loss(noisy,clean,reduction='sum').item();n+=clean.numel()
    return total/n,baseline/n


def train_denoiser(data,split,epochs=5):
    torch.manual_seed(SEED+1);model=FaceAE();opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    train_loader=face_loader(data,split['train'],True,SEED+1);val_loader=face_loader(data,split['val'])
    history=[];best=float('inf');best_epoch=0
    gen=torch.Generator().manual_seed(SEED+1)
    for epoch in range(1,epochs+1):
        model.train();total=n=0
        for clean in train_loader:
            noisy=_noise(clean,gen);opt.zero_grad(set_to_none=True)
            recon,_=model(noisy);loss=F.mse_loss(recon,clean)
            loss.backward();opt.step();total+=loss.item()*len(clean);n+=len(clean)
        val,_=denoise_mse(model,val_loader)
        history.append({'epoch':epoch,'train_mse':total/n,'val_mse':val})
        print(f'Denoising AE epoch {epoch}/{epochs}: train={total/n:.5f} val={val:.5f}',flush=True)
        if val<best:
            best=val;best_epoch=epoch
            torch.save({'model':model.state_dict(),'epoch':epoch,'noise_std':.35},OUT/'denoising_ae_best.pth')
        (OUT/'denoising_history.json').write_text(json.dumps(history,indent=2))
    model.load_state_dict(torch.load(OUT/'denoising_ae_best.pth',map_location='cpu',weights_only=False)['model'])
    test,baseline=denoise_mse(model,face_loader(data,split['test']),seed=456)
    stats={'best_epoch':best_epoch,'test_noisy_mse':baseline,'test_denoised_mse':test,
           'test_noisy_psnr_db':10*math.log10(1/baseline),'test_denoised_psnr_db':10*math.log10(1/test)}
    (OUT/'denoising_metrics.json').write_text(json.dumps(stats,indent=2))
    model.eval();clean=next(iter(face_loader(data,split['test'][:8])))
    noisy=_noise(clean,torch.Generator().manual_seed(456))
    with torch.no_grad():recon,_=model(noisy)
    fig,ax=plt.subplots(3,8,figsize=(12,5))
    for j,group in enumerate((clean,noisy,recon)):
        for i in range(8):ax[j,i].imshow(group[i].detach().numpy().transpose(1,2,0));ax[j,i].axis('off')
    for j,title in enumerate(('Clean','Noisy','Denoised')):ax[j,0].set_ylabel(title)
    fig.tight_layout();fig.savefig(OUT/'denoising_examples.png',dpi=150);plt.close(fig)
    return stats


class DigitData(Dataset):
    def __init__(self,images,labels,indices):self.images=images;self.labels=labels;self.indices=indices
    def __len__(self):return len(self.indices)
    def __getitem__(self,j):
        i=int(self.indices[j]);return self.images[i].unsqueeze(0).float()/255,int(self.labels[i])


def digit_loaders():
    data_root=WORK/'mnist'
    train=MNIST(str(data_root),train=True,download=True)
    test=MNIST(str(data_root),train=False,download=True)
    order=np.random.default_rng(42).permutation(len(train))
    train_idx,val_idx=order[:55000],order[55000:]
    loaders={
        'train':DataLoader(DigitData(train.data,train.targets,train_idx),batch_size=256,shuffle=True,
                           generator=torch.Generator().manual_seed(SEED),num_workers=0),
        'val':DataLoader(DigitData(train.data,train.targets,val_idx),batch_size=256,num_workers=0),
        'test':DataLoader(DigitData(test.data,test.targets,np.arange(len(test))),batch_size=256,num_workers=0),
    }
    return loaders


class DigitVAE(nn.Module):
    def __init__(self,conditional=False,latent_dim=16):
        super().__init__();self.conditional=conditional;self.latent_dim=latent_dim
        self.encoder=nn.Sequential(nn.Conv2d(11 if conditional else 1,16,4,2,1),nn.ReLU(),
                                   nn.Conv2d(16,32,4,2,1),nn.ReLU())
        self.mu=nn.Linear(32*7*7,latent_dim);self.logvar=nn.Linear(32*7*7,latent_dim)
        self.from_code=nn.Linear(latent_dim+(10 if conditional else 0),32*7*7)
        self.decoder=nn.Sequential(nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),
                                   nn.ConvTranspose2d(16,1,4,2,1),nn.Sigmoid())
    def _onehot(self,y):return F.one_hot(y.long(),10).float()
    def encode(self,x,y=None):
        if self.conditional:
            if y is None:raise ValueError('CVAE needs class labels')
            c=self._onehot(y)[:,:,None,None].expand(-1,-1,28,28)
            x=torch.cat([x,c],dim=1)
        h=self.encoder(x).flatten(1);return self.mu(h),self.logvar(h)
    def reparameterize(self,mu,logvar):
        if not self.training:return mu
        return mu+torch.randn_like(mu)*torch.exp(.5*logvar)
    def decode(self,z,y=None):
        if self.conditional:
            if y is None:raise ValueError('CVAE needs class labels')
            z=torch.cat([z,self._onehot(y)],dim=1)
        return self.decoder(self.from_code(z).reshape(-1,32,7,7))
    def forward(self,x,y=None):
        mu,logvar=self.encode(x,y);recon=self.decode(self.reparameterize(mu,logvar),y)
        return mu,logvar,recon


def vae_loss(x,mu,logvar,recon):
    bce=F.binary_cross_entropy(recon,x,reduction='sum')/len(x)
    kl=(-.5*(1+logvar-mu.square()-logvar.exp()).sum())/len(x)
    return bce+kl,bce,kl


@torch.no_grad()
def digit_metrics(model,loader):
    model.eval();sums=np.zeros(3);count=0
    for x,y in loader:
        mu,logvar,recon=model(x,y if model.conditional else None)
        _,bce,kl=vae_loss(x,mu,logvar,recon)
        sums+=np.array([bce.item()+kl.item(),bce.item(),kl.item()])*len(x);count+=len(x)
    return dict(zip(('loss','reconstruction_bce','kl'),(sums/count).tolist()))


def train_digit_model(name,loaders,epochs=4):
    conditional=name=='CVAE';torch.manual_seed(SEED+(1 if conditional else 0))
    model=DigitVAE(conditional);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    history=[];best=float('inf');best_epoch=0
    for epoch in range(1,epochs+1):
        model.train();sums=np.zeros(3);n=0
        for x,y in loaders['train']:
            opt.zero_grad(set_to_none=True)
            mu,logvar,recon=model(x,y if conditional else None)
            loss,bce,kl=vae_loss(x,mu,logvar,recon)
            loss.backward();opt.step()
            sums+=np.array([loss.item(),bce.item(),kl.item()])*len(x);n+=len(x)
        val=digit_metrics(model,loaders['val'])
        row={'epoch':epoch,'train_loss':float(sums[0]/n),'train_reconstruction_bce':float(sums[1]/n),
             'train_kl':float(sums[2]/n),'val_loss':val['loss'],'val_reconstruction_bce':val['reconstruction_bce'],'val_kl':val['kl']}
        history.append(row)
        print(f'{name} epoch {epoch}/{epochs}: train={row["train_loss"]:.2f} val={val["loss"]:.2f} val BCE={val["reconstruction_bce"]:.2f} KL={val["kl"]:.2f}',flush=True)
        if val['loss']<best:
            best=val['loss'];best_epoch=epoch
            torch.save({'model':model.state_dict(),'epoch':epoch,'latent_dim':16,'conditional':conditional},OUT/f'{name.lower()}_best.pth')
        (OUT/f'{name.lower()}_history.json').write_text(json.dumps(history,indent=2))
    model.load_state_dict(torch.load(OUT/f'{name.lower()}_best.pth',map_location='cpu',weights_only=False)['model'])
    test=digit_metrics(model,loaders['test']);stats={'best_epoch':best_epoch,'test':test,
        'parameters':sum(p.numel() for p in model.parameters())}
    (OUT/f'{name.lower()}_metrics.json').write_text(json.dumps(stats,indent=2))
    save_digit_outputs(model,name,loaders)
    return model,stats


@torch.no_grad()
def save_digit_outputs(model,name,loaders):
    model.eval();x,y=next(iter(loaders['test']));x=x[:12];y=y[:12]
    mu,logvar,recon=model(x,y if model.conditional else None)
    fig,ax=plt.subplots(2,12,figsize=(12,2.4))
    for i in range(12):
        ax[0,i].imshow(x[i,0],cmap='gray',vmin=0,vmax=1)
        ax[1,i].imshow(recon[i,0],cmap='gray',vmin=0,vmax=1)
        for j in (0,1):ax[j,i].axis('off')
    ax[0,0].set_ylabel('Original');ax[1,0].set_ylabel('Reconstruction')
    fig.tight_layout();fig.savefig(OUT/f'{name.lower()}_reconstructions.png',dpi=160);plt.close(fig)
    if not model.conditional:
        z=torch.randn(100,16,generator=torch.Generator().manual_seed(SEED))
        samples=model.decode(z).numpy().reshape(10,10,28,28)
        title='VAE: random z ~ N(0,I)'
    else:
        base=torch.randn(10,16,generator=torch.Generator().manual_seed(SEED))
        z=base.repeat(10,1);labels=torch.arange(10).repeat_interleave(10)
        samples=model.decode(z,labels).numpy().reshape(10,10,28,28)
        title='CVAE: same 10 z vectors across classes 0..9'
    fig,ax=plt.subplots(10,10,figsize=(8,8))
    for i in range(10):
        for j in range(10):ax[i,j].imshow(samples[i,j],cmap='gray',vmin=0,vmax=1);ax[i,j].axis('off')
    fig.suptitle(title,fontsize=10);fig.tight_layout();fig.savefig(OUT/f'{name.lower()}_samples.png',dpi=160);plt.close(fig)


@torch.no_grad()
def digit_codes(model,loader,limit=2000):
    model.eval();codes=[];labels=[];n=0
    for x,y in loader:
        mu,_=model.encode(x,y if model.conditional else None)
        codes.append(mu.numpy());labels.append(y.numpy());n+=len(x)
        if n>=limit:break
    return np.concatenate(codes)[:limit],np.concatenate(labels)[:limit]


def save_tsne(vae,cvae,loader):
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for a,model,title in zip(ax,(vae,cvae),('VAE latent means','CVAE latent means')):
        codes,labels=digit_codes(model,loader)
        points=TSNE(n_components=2,learning_rate='auto',init='pca',random_state=SEED,
                    perplexity=30,max_iter=500).fit_transform(codes)
        sc=a.scatter(points[:,0],points[:,1],c=labels,cmap='tab10',s=5,alpha=.7,vmin=-.5,vmax=9.5)
        a.set_title(title);a.set_xticks([]);a.set_yticks([])
    fig.colorbar(sc,ax=ax,label='digit',ticks=range(10),fraction=.025,pad=.02)
    fig.savefig(OUT/'mnist_latent_tsne.png',dpi=160,bbox_inches='tight');plt.close(fig)


def save_digit_curves():
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for a,name in zip(ax,('vae','cvae')):
        h=json.loads((OUT/f'{name}_history.json').read_text())
        a.plot([r['epoch'] for r in h],[r['train_loss'] for r in h],marker='o',label='train')
        a.plot([r['epoch'] for r in h],[r['val_loss'] for r in h],marker='o',label='validation')
        a.set(xlabel='Epoch',ylabel='BCE + KL per image',title=name.upper());a.legend();a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'mnist_vae_curves.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=('all','faces','digits','bonus'),default='all')
    parser.add_argument('--face-epochs',type=int,default=8);parser.add_argument('--digit-epochs',type=int,default=4)
    parser.add_argument('--denoise-epochs',type=int,default=5)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.phase in ('all','faces','bonus'):
        data=prepare_faces();split=face_split(data)
    if args.phase in ('all','faces'):
        train_face_ae(data,split,args.face_epochs)
    if args.phase in ('all','digits'):
        loaders=digit_loaders()
        vae,_=train_digit_model('VAE',loaders,args.digit_epochs)
        cvae,_=train_digit_model('CVAE',loaders,args.digit_epochs)
        save_tsne(vae,cvae,loaders['test']);save_digit_curves()
    if args.phase in ('all','bonus'):
        train_denoiser(data,split,args.denoise_epochs)


if __name__=='__main__':main()
