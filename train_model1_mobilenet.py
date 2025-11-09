# Train MobileNetV2 on face images for drowsiness/distraction classification.
import argparse, os
import torch, torch.nn as nn
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from tqdm import tqdm

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/face', help='train/val folder with class subfolders')
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--out', default='saved_models/mobilenet_face.pth')
    return p.parse_args()

def main():
    args = get_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tf_train = transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                                   transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    tf_val = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                                   transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    train_ds = datasets.ImageFolder(os.path.join(args.data_dir,'train'), transform=tf_train)
    val_ds = datasets.ImageFolder(os.path.join(args.data_dir,'val'), transform=tf_val)
    tr = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4)
    va = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)

    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.last_channel, len(train_ds.classes))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    best = 0.0
    for ep in range(args.epochs):
        model.train()
        running=0.0
        for imgs, labels in tqdm(tr, desc=f'Train ep{ep}'):
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            out = model(imgs)
            loss = crit(out, labels)
            loss.backward()
            opt.step()
            running += loss.item()*imgs.size(0)
        model.eval()
        correct=0;total=0
        with torch.no_grad():
            for imgs,labels in va:
                imgs,labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                preds = out.argmax(1)
                correct += (preds==labels).sum().item(); total+=labels.size(0)
        acc = correct/total
        print(f"Epoch {ep} val_acc={acc:.4f}")
        if acc>best:
            best=acc
            torch.save({'model_state_dict':model.state_dict(),'classes':train_ds.classes}, args.out)
            print('Saved', args.out)

if __name__=='__main__':
    main()
