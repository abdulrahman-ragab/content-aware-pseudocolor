"""Train on grayscale train/validation splits; compare three test representations."""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.methods.saliency.core import build_model, DISEASE_CLASSES, CLASS_TO_IDX, INPUT_SIZE

PREPARED = ROOT / "data" / "prepared"
SPLITS = PREPARED / "splits"
BASELINE = ROOT / "results" / "baseline" / "test"
SALIENCY = ROOT / "results" / "saliency" / "test" / "images"
OUT = ROOT / "results" / "evaluation" / "cross_representation"
CHECKPOINT = ROOT / "models" / "checkpoints" / "grayscale_experiment.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 16
EPOCHS = 10
THRESHOLD = 0.5

def labels(value):
    result = np.zeros(len(DISEASE_CLASSES), dtype=np.float32)
    for label in str(value).split("|"):
        if label in CLASS_TO_IDX:
            result[CLASS_TO_IDX[label]] = 1
    return result

class SplitImages(Dataset):
    def __init__(self, csv_path, mode):
        self.df = pd.read_csv(csv_path)
        self.mode = mode
        self.transform = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225]),
        ])
        if mode == "gray":
            self.root = PREPARED
            self.paths = [self.root / str(p) for p in self.df.image_path]
        else:
            self.root = BASELINE if mode == "viridis" else SALIENCY
            self.paths = [self.root / Path(str(n)).name for n in self.df["Image Index"]]
        missing = [p for p in self.paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} {mode} images; first: {missing[0]}")
        self.targets = np.stack([labels(v) for v in self.df["Finding Labels"]])
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("L" if self.mode == "gray" else "RGB")
            if self.mode == "gray": im = im.convert("RGB")
            return self.transform(im), torch.from_numpy(self.targets[i])

def predict(model, loader):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in tqdm(loader, desc="Test inference", leave=False):
            ys.append(y.numpy()); ps.append(torch.sigmoid(model(x.to(DEVICE))).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)

def score(y,p,representation):
    pred=(p>=THRESHOLD).astype(int)
    try: auc=roc_auc_score(y,p,average="macro")
    except ValueError: auc=float("nan")
    return {"representation":representation,"macro_precision":precision_score(y,pred,average="macro",zero_division=0),"macro_recall":recall_score(y,pred,average="macro",zero_division=0),"macro_f1":f1_score(y,pred,average="macro",zero_division=0),"macro_roc_auc":auc}

def main(test_only=False):
    OUT.mkdir(parents=True,exist_ok=True); CHECKPOINT.parent.mkdir(parents=True,exist_ok=True)
    if test_only and not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Test-only mode requires a checkpoint: {CHECKPOINT}")
    model=build_model(pretrained=True).to(DEVICE)
    if not test_only:
        train=DataLoader(SplitImages(SPLITS/"train.csv","gray"),batch_size=BATCH,shuffle=True,num_workers=0)
        val=DataLoader(SplitImages(SPLITS/"val.csv","gray"),batch_size=BATCH,num_workers=0)
        loss_fn=torch.nn.BCEWithLogitsLoss(); opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        best=float("inf")
        for epoch in range(EPOCHS):
            model.train(); total=0
            for x,y in tqdm(train,desc=f"Train {epoch+1}/{EPOCHS}"):
                x=x.to(DEVICE); y=y.to(DEVICE); opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); opt.step(); total+=loss.item()*len(y)
            model.eval(); vtotal=0
            with torch.no_grad():
                for x,y in tqdm(val,desc="Validate",leave=False): vtotal+=loss_fn(model(x.to(DEVICE)),y.to(DEVICE)).item()*len(y)
            vloss=vtotal/len(val.dataset); print(f"Epoch {epoch+1}: train_loss={total/len(train.dataset):.4f}, val_loss={vloss:.4f}")
            if vloss<best:
                best=vloss; torch.save({"model_state_dict":model.state_dict(),"disease_classes":DISEASE_CLASSES,"epoch":epoch+1},CHECKPOINT)
    checkpoint=torch.load(CHECKPOINT,map_location=DEVICE,weights_only=True); model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Testing checkpoint from epoch {checkpoint.get('epoch', 'unknown')} on {DEVICE}.")
    results=[]
    for mode in ("gray","viridis","saliency"):
        ds=SplitImages(SPLITS/"test.csv",mode); y,p=predict(model,DataLoader(ds,batch_size=BATCH,num_workers=0)); results.append(score(y,p,mode))
    pd.DataFrame(results).to_csv(OUT/"test_metrics.csv",index=False)
    print(f"Saved test metrics to {OUT/'test_metrics.csv'}; checkpoint: {CHECKPOINT}")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-only",action="store_true",help="Skip training and evaluate the saved best-validation checkpoint.")
    main(test_only=parser.parse_args().test_only)
