"""Homework 05: video-grouped vehicle detection and a from-scratch Kalman MOT.

Run from the Codex task directory. The downloaded source archives are kept in work/.
Only NumPy/SciPy are used for the tracker; torchvision supplies the detector.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(os.environ.get("CV05_ROOT", Path.cwd())).resolve()
WORK = ROOT / "work"
DATA = WORK / "05_frames"
OUT = ROOT / "outputs" / "05_tracking"
SEQS = {
    "train": ("VNTraffic", 510, 1920, 1080, 5),
    "val": ("AICC22-Custom", 200, 1280, 720, 2),
    "test": ("cars", 382, 1280, 720, 3),
}
WIDTH, HEIGHT = 640, 360
SCORE = 0.45
torch.set_num_threads(4)


def source_paths(name):
    if name == "cars":
        base = WORK / "static_vehicle_data/project/ds0"
        return base / "video/cars.mp4", base / "ann/cars.mp4.json"
    base = WORK / "vehicle_tracking_data" / name
    return base / f"{name}_Original-video.mp4", base / f"{name}_GroundTruth.txt"


def ensure_sources():
    """Fetch the two publicly offered source archives on a clean checkout."""
    archives = [
        ("vehicle_tracking_data/VNTraffic/VNTraffic_Original-video.mp4", "Vehicle_Tracking.zip",
         "https://zenodo.org/records/18195750/files/Vehicle_Tracking.zip", "vehicle_tracking_data"),
        ("static_vehicle_data/project/ds0/video/cars.mp4", "static_vehicle_sample.zip",
         "https://github.com/supervisely-ecosystem/static-camera-vehicle-tracking-sample/releases/download/v1.0.0/project.zip",
         "static_vehicle_data"),
    ]
    WORK.mkdir(parents=True, exist_ok=True)
    for sentinel, filename, url, directory in archives:
        if (WORK / sentinel).exists(): continue
        archive = WORK / filename
        if not archive.exists():
            print(f"Downloading {url}", flush=True)
            urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                target = (WORK / directory / member.filename).resolve()
                if not target.is_relative_to((WORK / directory).resolve()):
                    raise ValueError(f"Unsafe ZIP path: {member.filename}")
            zf.extractall(WORK / directory)


def read_labels(name):
    video, ann = source_paths(name)
    labels = defaultdict(list)
    if name == "cars":
        d = json.loads(ann.read_text())
        ids = {x["key"]: i + 1 for i, x in enumerate(d["objects"])}
        for frame in d["frames"]:
            for fig in frame["figures"]:
                p = fig["geometry"]["points"]["exterior"]
                x1, y1 = p[0]; x2, y2 = p[1]
                labels[frame["index"]].append([x1/2, y1/2, x2/2, y2/2, ids[fig["objectKey"]]])
    else:
        _, _, sw, sh, _ = next(v for v in SEQS.values() if v[0] == name)
        sx, sy = WIDTH/sw, HEIGHT/sh
        # AICC's source files are numbered 3..200, while its video has frames 0..199.
        offset = 3 if name == "AICC22-Custom" else 0
        for line in ann.read_text().splitlines():
            frame, obj_id, x, y, w, h = map(float, line.split(",")[:6])
            box = [x*sx, y*sy, (x+w)*sx, (y+h)*sy, int(obj_id)]
            if box[2] > box[0] and box[3] > box[1]:
                labels[int(frame)-offset].append(box)
    return labels


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    split = {}
    for role, (name, nframes, _, _, stride) in SEQS.items():
        video, _ = source_paths(name)
        if not video.exists():
            raise FileNotFoundError(f"Missing source video: {video}")
        labels = read_labels(name)
        dest = DATA / name
        dest.mkdir(exist_ok=True)
        selected = list(range(0, nframes, stride))
        if all((dest / f"{i:04d}.jpg").exists() for i in selected):
            print(f"Cached {name}: {len(selected)} frames", flush=True)
        else:
            proc = subprocess.Popen([
                "ffmpeg", "-loglevel", "error", "-i", str(video),
                "-vf", f"scale={WIDTH}:{HEIGHT}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ], stdout=subprocess.PIPE)
            assert proc.stdout is not None
            frame_bytes = WIDTH * HEIGHT * 3
            for i in range(nframes):
                raw = proc.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    break
                if i % stride == 0:
                    Image.frombytes("RGB", (WIDTH, HEIGHT), raw).save(dest / f"{i:04d}.jpg", quality=88)
            proc.stdout.close(); proc.wait()
        valid = [i for i in selected if (dest / f"{i:04d}.jpg").exists() and i in labels]
        split[role] = [{"sequence": name, "frame": i, "path": str(dest / f"{i:04d}.jpg"), "boxes": labels[i]} for i in valid]
        print(f"{role}: {name}, {len(valid)} frames, {sum(len(labels[i]) for i in valid)} boxes", flush=True)
    (DATA / "manifest.json").write_text(json.dumps(split, indent=2))
    return split


class VehicleDataset(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        image = np.asarray(Image.open(r["path"]).convert("RGB")).copy()
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        boxes = torch.tensor([b[:4] for b in r["boxes"]], dtype=torch.float32).reshape(-1,4)
        target = {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64),
                  "image_id": torch.tensor([i]), "area": (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]),
                  "iscrowd": torch.zeros(len(boxes), dtype=torch.int64)}
        return image, target


def collate(batch): return tuple(zip(*batch))


def make_model(pretrained=True):
    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights, weights_backbone=None)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    # Fine-tune the proposal and ROI heads; the COCO backbone remains a fixed feature extractor.
    for p in model.backbone.parameters(): p.requires_grad_(False)
    model.transform.min_size = (320,)
    model.transform.max_size = 640
    return model


def iou_matrix(a, b):
    a = np.asarray(a, dtype=float).reshape(-1,4); b = np.asarray(b,dtype=float).reshape(-1,4)
    if len(a)==0 or len(b)==0: return np.zeros((len(a),len(b)))
    lt = np.maximum(a[:,None,:2], b[None,:,:2]); rb = np.minimum(a[:,None,2:],b[None,:,2:])
    wh = np.maximum(0,rb-lt); inter = wh[:,:,0]*wh[:,:,1]
    aa = np.maximum(0,a[:,2]-a[:,0])*np.maximum(0,a[:,3]-a[:,1])
    bb = np.maximum(0,b[:,2]-b[:,0])*np.maximum(0,b[:,3]-b[:,1])
    return inter / np.maximum(aa[:,None]+bb[None,:]-inter,1e-9)


def ap_single(preds, truths, threshold):
    n_gt = sum(len(x) for x in truths)
    if n_gt == 0: return float("nan")
    records = sorted(((float(score), i, box) for i,p in enumerate(preds) for box,score in zip(p["boxes"],p["scores"])), reverse=True)
    matched = [set() for _ in truths]; tp=[]; fp=[]
    for _, i, box in records:
        overlaps = iou_matrix([box], truths[i])[0]
        j = int(np.argmax(overlaps)) if len(overlaps) else -1
        if j >= 0 and overlaps[j]>=threshold and j not in matched[i]: matched[i].add(j);tp.append(1);fp.append(0)
        else: tp.append(0);fp.append(1)
    if not tp: return 0.0
    precision = np.cumsum(tp) / np.maximum(np.cumsum(tp)+np.cumsum(fp),1)
    recall = np.cumsum(tp)/n_gt
    return float(np.mean([max(precision[recall>=r],default=0) for r in np.linspace(0,1,101)]))


def maps(preds, rows):
    gt = [[b[:4] for b in r["boxes"]] for r in rows]
    aps = [ap_single(preds, gt, float(t)) for t in np.arange(.5, .951, .05)]
    return {"mAP50": aps[0], "mAP50_95": float(np.nanmean(aps)), "AP_by_IoU": {f"{t:.2f}":v for t,v in zip(np.arange(.5,.951,.05),aps)}}


@torch.no_grad()
def predict(model, rows):
    model.eval(); result=[]
    for i, r in enumerate(rows):
        im = torch.from_numpy(np.asarray(Image.open(r["path"]).convert("RGB")).copy()).permute(2,0,1).float()/255
        p = model([im])[0]
        keep = (p["labels"]==1) & (p["scores"]>=.05)
        result.append({"boxes":p["boxes"][keep].cpu().numpy().tolist(),"scores":p["scores"][keep].cpu().numpy().tolist()})
        if (i+1)%25==0: print(f"Predicted {i+1}/{len(rows)}",flush=True)
    return result


def train(split, epochs=3):
    OUT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(17); np.random.seed(17)
    model = make_model(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: trainable={trainable:,}, total={total:,}",flush=True)
    loader = DataLoader(VehicleDataset(split["train"]),batch_size=2,shuffle=True,collate_fn=collate,num_workers=0)
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4,weight_decay=1e-4)
    history=[]; best=-1
    for epoch in range(1,epochs+1):
        model.train(); losses=[]
        for j,(images,targets) in enumerate(loader):
            loss_dict=model(list(images),list(targets)); loss=sum(loss_dict.values())
            optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),5);optim.step()
            losses.append(loss.item())
            if (j+1)%10==0:print(f"Epoch {epoch}/{epochs}, batch {j+1}/{len(loader)}, loss {np.mean(losses[-10:]):.3f}",flush=True)
        val_pred=predict(model,split["val"]); m=maps(val_pred,split["val"])
        row={"epoch":epoch,"train_loss":float(np.mean(losses)),"val_mAP50":m["mAP50"],"val_mAP50_95":m["mAP50_95"]}
        history.append(row); print(row,flush=True)
        if row["val_mAP50_95"]>best:
            best=row["val_mAP50_95"]
            torch.save({"model":model.state_dict(),"epoch":epoch,"trainable_parameters":trainable,"total_parameters":total},OUT/"detector_best.pth")
            (OUT/"val_detections.json").write_text(json.dumps(val_pred))
        (OUT/"history.json").write_text(json.dumps(history,indent=2))
    fig,ax=plt.subplots(1,2,figsize=(10,4));
    ax[0].plot([x["epoch"] for x in history],[x["train_loss"] for x in history],marker="o");ax[0].set(xlabel="Epoch",ylabel="Training loss",title="Detector training")
    ax[1].plot([x["epoch"] for x in history],[x["val_mAP50_95"] for x in history],marker="o",label="mAP50:95")
    ax[1].plot([x["epoch"] for x in history],[x["val_mAP50"] for x in history],marker="o",label="mAP50")
    ax[1].set(xlabel="Epoch",ylabel="Validation AP",title="Validation by epoch");ax[1].legend();fig.tight_layout();fig.savefig(OUT/"training_curves.png",dpi=160);plt.close(fig)
    return history


def load_model():
    model=make_model(False)
    state=torch.load(OUT/"detector_best.pth",map_location="cpu",weights_only=False)
    model.load_state_dict(state["model"]);model.eval()
    return model,state


def xyxy_to_z(box):
    x1,y1,x2,y2=box
    return np.array([(x1+x2)/2,(y1+y2)/2,max(x2-x1,1),max(y2-y1,1)],dtype=float)


def z_to_xyxy(z):
    cx,cy,w,h=z[:4];w=max(float(w),1);h=max(float(h),1)
    return [float(cx-w/2),float(cy-h/2),float(cx+w/2),float(cy+h/2)]


@dataclass
class TrackerConfig:
    max_age:int=3
    min_hits:int=2
    iou_threshold:float=.25
    q_scale:float=1.0
    r_scale:float=1.0


class KalmanTrack:
    """Constant-velocity center/size state, explicit predict/update equations."""
    F=np.eye(8);F[:4,4:]=np.eye(4)
    H=np.zeros((4,8));H[:4,:4]=np.eye(4)
    def __init__(self,box,track_id,cfg):
        self.x=np.r_[xyxy_to_z(box),np.zeros(4)]
        self.P=np.diag([20,20,20,20,100,100,100,100]).astype(float)
        self.Q=np.diag([1,1,2,2,4,4,8,8]).astype(float)*cfg.q_scale
        self.R=np.diag([9,9,16,16]).astype(float)*cfg.r_scale
        self.id=track_id;self.age=0;self.hits=1;self.history=[]
    def predict(self):
        self.x=self.F@self.x;self.P=self.F@self.P@self.F.T+self.Q
        self.x[2:4]=np.maximum(self.x[2:4],1)
        self.age+=1
    def update(self,box):
        z=xyxy_to_z(box); innovation=z-self.H@self.x
        S=self.H@self.P@self.H.T+self.R
        K=np.linalg.solve(S,(self.P@self.H.T).T).T
        self.x=self.x+K@innovation
        I=np.eye(8);IKH=I-K@self.H
        self.P=IKH@self.P@IKH.T+K@self.R@K.T
        self.age=0;self.hits+=1
    def box(self): return z_to_xyxy(self.x)


class KalmanTracker:
    def __init__(self,cfg):self.cfg=cfg;self.tracks=[];self.next_id=1;self.created=0
    def step(self,boxes):
        for t in self.tracks:t.predict()
        existing=np.array([t.box() for t in self.tracks],dtype=float).reshape(-1,4)
        boxes=np.asarray(boxes,dtype=float).reshape(-1,4)
        ious=iou_matrix(existing,boxes)
        matches=[]
        if ious.size:
            cost=1-ious;cost[ious<self.cfg.iou_threshold]=1e6
            rr,cc=linear_sum_assignment(cost)
            matches=[(int(r),int(c)) for r,c in zip(rr,cc) if cost[r,c]<1e6]
        assigned_tracks={r for r,c in matches};assigned_dets={c for r,c in matches}
        for r,c in matches:self.tracks[r].update(boxes[c])
        self.tracks=[t for t in self.tracks if t.age<=self.cfg.max_age]
        for j,box in enumerate(boxes):
            if j not in assigned_dets:
                self.tracks.append(KalmanTrack(box,self.next_id,self.cfg));self.next_id+=1;self.created+=1
        published=[]
        for t in self.tracks:
            if t.age==0 and t.hits>=self.cfg.min_hits:
                cx,cy=t.x[:2];t.history.append([float(cx),float(cy)])
                t.history=t.history[-25:]
                published.append({"id":t.id,"box":t.box(),"trajectory":list(t.history)})
        return published


def run_tracker(preds,cfg,score=SCORE):
    tracker=KalmanTracker(cfg);tracks=[];stored=[];published=[]
    for p in preds:
        boxes=[b for b,s in zip(p["boxes"],p["scores"]) if s>=score]
        tracks.append(tracker.step(boxes));stored.append(len(tracker.tracks));published.append(len(tracks[-1]))
    return {"tracks":tracks,"stored":stored,"published":published,"total_ids":tracker.created}


def mot_metrics(track_frames, rows, threshold=.5):
    """CLEAR-style MOTA, ID switches and global-assignment IDF1 (one video)."""
    gt_count=fp=fn=ids=0; last_match={};pair_counts=defaultdict(int);pred_counts=defaultdict(int);gt_counts=defaultdict(int)
    for frame, row in zip(track_frames,rows):
        gt=row["boxes"];gt_ids=[int(x[4]) for x in gt];pred_ids=[int(x["id"]) for x in frame]
        gt_count+=len(gt); gboxes=[x[:4] for x in gt];pboxes=[x["box"] for x in frame]
        ious=iou_matrix(gboxes,pboxes);pairs=[]
        if ious.size:
            cost=1-ious;cost[ious<threshold]=1e6
            rr,cc=linear_sum_assignment(cost);pairs=[(int(r),int(c)) for r,c in zip(rr,cc) if cost[r,c]<1e6]
        fp+=len(pred_ids)-len(pairs);fn+=len(gt_ids)-len(pairs)
        for gid in gt_ids:gt_counts[gid]+=1
        for pid in pred_ids:pred_counts[pid]+=1
        for r,c in pairs:
            gid,pid=gt_ids[r],pred_ids[c]
            if gid in last_match and last_match[gid]!=pid:ids+=1
            last_match[gid]=pid;pair_counts[gid,pid]+=1
    gids=list(gt_counts);pids=list(pred_counts)
    matched=0
    if gids and pids:
        weights=np.array([[pair_counts[g,p] for p in pids] for g in gids])
        rr,cc=linear_sum_assignment(-weights);matched=int(weights[rr,cc].sum())
    idfp=sum(pred_counts.values())-matched;idfn=sum(gt_counts.values())-matched
    return {"MOTA":1-(fp+fn+ids)/gt_count if gt_count else float("nan"),
            "IDF1":2*matched/max(2*matched+idfp+idfn,1),"ID_switches":ids,
            "FP":fp,"FN":fn,"GT_boxes":gt_count}


def compare_settings(preds,rows):
    baseline=TrackerConfig(); trials=[("baseline",baseline)]
    for name,value in [("max_age",1),("max_age",8),("min_hits",1),("min_hits",4),
                       ("iou_threshold",.10),("iou_threshold",.45),("q_scale",.1),("q_scale",10.),
                       ("r_scale",.1),("r_scale",10.)]:
        d=asdict(baseline);d[name]=value;trials.append((f"{name}={value}",TrackerConfig(**d)))
    results=[];baseline_run=None
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for label,cfg in trials:
        run=run_tracker(preds,cfg);metric=mot_metrics(run["tracks"],rows)
        result={"setting":label,**asdict(cfg),"total_ids":run["total_ids"],"mean_stored":float(np.mean(run["stored"])),
                "mean_published":float(np.mean(run["published"])),**metric}
        results.append(result)
        if label=="baseline": baseline_run=run
        if label in ("baseline","max_age=1","min_hits=4","iou_threshold=0.45","q_scale=10.0","r_scale=10.0"):
            axes[0].plot(run["stored"],label=label,alpha=.8);axes[1].plot(run["published"],label=label,alpha=.8)
    axes[0].set(ylabel="Stored tracks",title="Validation video: track counts by frame")
    axes[1].set(xlabel="Sampled frame",ylabel="Published tracks")
    for ax in axes:ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/"tracker_comparison.png",dpi=160);plt.close(fig)
    with (OUT/"tracker_comparison.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    # Choose only from validation; optimize identity continuity, then detection coverage.
    best=max(results,key=lambda r:(r["IDF1"],r["MOTA"]))
    (OUT/"tracker_selection.json").write_text(json.dumps(best,indent=2))
    return results,best


def render_detections(rows,preds):
    examples=[]
    for r,p in zip(rows,preds):
        gt=np.array([b[:4] for b in r["boxes"]]).reshape(-1,4)
        pb=np.array([b for b,s in zip(p["boxes"],p["scores"]) if s>=SCORE]).reshape(-1,4)
        overlaps=iou_matrix(pb,gt)
        quality=float(np.mean(np.max(overlaps,axis=1))) if overlaps.size else 0
        examples.append((quality,r,p))
    chosen=[examples[-1],examples[len(examples)//2],min(examples,key=lambda x:x[0]),max(examples,key=lambda x:x[0])]
    canvas=Image.new("RGB",(WIDTH*2,HEIGHT*2))
    for n,(quality,r,p) in enumerate(chosen):
        im=Image.open(r["path"]).convert("RGB");d=ImageDraw.Draw(im)
        for box in r["boxes"]:d.rectangle(box[:4],outline="#00ff66",width=3)
        for box,score in zip(p["boxes"],p["scores"]):
            if score>=SCORE:d.rectangle(box,outline="#ff4040",width=2)
        d.text((8,8),f"frame {r['frame']} | GT green, prediction red",fill="white",stroke_fill="black",stroke_width=2)
        canvas.paste(im,((n%2)*WIDTH,(n//2)*HEIGHT))
    canvas.save(OUT/"test_predictions.jpg",quality=90)


def render_video(rows,tracks,path,fps):
    proc=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
                           "-s",f"{WIDTH}x{HEIGHT}","-r",str(fps),"-i","-","-c:v","libx264","-pix_fmt","yuv420p",str(path)],stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for r,frame in zip(rows,tracks):
        im=Image.open(r["path"]).convert("RGB");d=ImageDraw.Draw(im)
        for t in frame:
            color=tuple(int(x) for x in np.random.default_rng(t["id"]).integers(64,255,3))
            d.rectangle(t["box"],outline=color,width=3)
            d.text((t["box"][0],max(0,t["box"][1]-15)),f"ID {t['id']}",fill=color,stroke_fill="black",stroke_width=1)
            if len(t["trajectory"])>1:d.line([tuple(x) for x in t["trajectory"]],fill=color,width=2)
        proc.stdin.write(im.tobytes())
    proc.stdin.close();returncode=proc.wait()
    if returncode:raise RuntimeError(f"ffmpeg failed: {returncode}")


def evaluate(split):
    model,state=load_model()
    val_path=OUT/"val_detections.json"
    val_pred=json.loads(val_path.read_text()) if val_path.exists() else predict(model,split["val"])
    results,best=compare_settings(val_pred,split["val"])
    print("Best tracker on val",best,flush=True)
    test_pred=predict(model,split["test"])
    (OUT/"test_detections.json").write_text(json.dumps(test_pred))
    test_map=maps(test_pred,split["test"])
    cfg=TrackerConfig(**{k:best[k] for k in asdict(TrackerConfig())})
    test_run=run_tracker(test_pred,cfg);test_mot=mot_metrics(test_run["tracks"],split["test"])
    result={"dataset":{"train":{"video":"VNTraffic","frames":len(split["train"])},
                        "val":{"video":"AICC22-Custom","frames":len(split["val"])},
                        "test":{"video":"cars","frames":len(split["test"])}},
            "selected_detector_epoch":state["epoch"],"trainable_parameters":state["trainable_parameters"],
            "total_parameters":state["total_parameters"],"test_detection":test_map,
            "selected_tracker":asdict(cfg),"test_tracking":test_mot,"test_total_created_ids":test_run["total_ids"]}
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    render_detections(split["test"],test_pred)
    render_video(split["test"],test_run["tracks"],OUT/"tracking_test.mp4",25/3)
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--epochs",type=int,default=3);parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args();ensure_sources();split=prepare()
    if args.prepare_only:return
    train(split,args.epochs);evaluate(split)


if __name__=="__main__":main()
