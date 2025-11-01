import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR

from model import AlexNet
from helper_functions import evaluate, topk_accuracy, perturbation, EarlyStopper
import math
import os


# Prepare and load data
train_data_path = './data/train'
test_data_path = './data/test'

cifar100_mean = [0.5071, 0.4867, 0.4408]
cifar100_std  = [0.2675, 0.2565, 0.2761]

train_transforms = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(cifar100_mean, cifar100_std),
])

test_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(cifar100_mean, cifar100_std),
])

train_data = datasets.CIFAR10(root=train_data_path, train=True, download=True, transform=train_transforms)
test_data = datasets.CIFAR10(root=test_data_path, train=False, download=True, transform=test_transforms)
print("successfully loaded data")

# Params
batch_size = 128
input_channels = 3
num_classes = 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_interval = 100  # print every n batches

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True) #, num_workers=2)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False) #, num_workers=2)

model = AlexNet(in_channels=input_channels, num_classes=num_classes)
m = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=2e-4)

num_epochs = 80
warmup_epochs = 5

def lr_lambda(epoch):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs  # linear warmup from 0 → 1
    # cosine from epoch = warmup_epochs … num_epochs
    progress = (epoch - warmup_epochs) / max(1, (num_epochs - warmup_epochs))
    return 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
early_stopper = EarlyStopper(patience=15, min_delta=5e-4, restore_best=True)


# PCA color jitter
egval, egvec = perturbation(train_data)
P = egvec.to(device=device, dtype=torch.float32)
L = egval.to(device=device, dtype=torch.float32)


for epoch in range(num_epochs):
    m.train()
    
    color_sigma = 0.02
    mixup_alpha = 0.2
    running_loss = 0.0
    train_top1_sum = 0.0
    train_count = 0

    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # --- PCA color jitter ---
        b = images.size(0)
        color_eps = torch.randn(b, 3, device=device, dtype=torch.float32) * color_sigma
        delta = (color_eps * L) @ P.T              # (b,3)
        images = images + delta.view(b, 3, 1, 1)

        # --- MixUp ---
        lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().to(device)
        lam = torch.maximum(lam, 1 - lam)

        perm = torch.randperm(b, device=device)
        images_mix = lam * images + (1 - lam) * images[perm]
        labels_a, labels_b = labels, labels[perm]
        images = images_mix

        optimizer.zero_grad()
        outputs = m(images)

        loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=5.0)
        optimizer.step()

        running_loss += loss.item()
        if (i + 1) % train_interval == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], "
                  f"Loss: {running_loss/train_interval:.4f}")
            running_loss = 0.0
        
        # optional: batch train top-1 under MixUp-weighting
        acc1_a, _ = topk_accuracy(outputs, labels_a, ks=(1,5))
        acc1_b, _ = topk_accuracy(outputs, labels_b, ks=(1,5))
        train_top1_sum += (lam * acc1_a + (1 - lam) * acc1_b) * b
        train_count += b

    train_acc = train_top1_sum / train_count  # real epoch train acc under MixUp weighting

    val_loss, val_top1, val_top5 = evaluate(m, test_loader, criterion, device)
    print(f"End of Epoch {epoch+1}: "
          f"Train: Loss={running_loss:.4f} Top-1={train_acc*100:.2f}%, "
          f"Val: Loss={val_loss:.4f}, Top-1={val_top1*100:.2f}%, Top-5={val_top5*100:.2f}%, "
          f"LR={scheduler.get_last_lr()[0]:.6f}")
    scheduler.step()
    
    break
    
    # if i == 1:
    #     break

    # early stopping check
    if early_stopper.step(val_loss, m):
        print(f"Early stopping triggered at epoch {epoch+1}")
        break

print("Training complete!")
early_stopper.restore(m)
print("Restored best model weights.")