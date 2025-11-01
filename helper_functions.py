import torch
from torch.optim.lr_scheduler import LambdaLR
import math

### function to compute the eigenvalues and eigenvectors of the covariance matrix of the dataset ###
def perturbation(train_set):
    s = torch.zeros(3, dtype=torch.float64)
    C = torch.zeros((3, 3), dtype=torch.float64)
    M = 0

    for image in train_set:
        im = image[0].view(3, -1).to(torch.float64)
        
        s += torch.sum(im, dim=1)
        C += im @ im.T
        M += im.shape[1]
    
    mu = s / M
    cov = (C - M*torch.outer(mu, mu)) / (M - 1)
    egval, egvec = torch.linalg.eigh(cov)

    return egval, egvec


### eval functions ###
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    top1_sum = 0.0
    top5_sum = 0.0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            b = images.size(0)
            total_loss += loss.item() * b
            total_samples += b

            acc1, acc5 = topk_accuracy(outputs, labels, ks=(1,5))
            top1_sum += acc1 * b
            top5_sum += acc5 * b

    avg_loss = total_loss / total_samples
    top1 = top1_sum / total_samples
    top5 = top5_sum / total_samples
    return avg_loss, top1, top5


def topk_accuracy(logits, targets, ks=(1,)):
    with torch.no_grad():
        maxk = max(ks)
        batch_size = targets.size(0)

        _, pred = logits.topk(maxk, dim=1)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1))

        out = []
        for k in ks:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            out.append((correct_k / batch_size).item())
        return out
    

### early stopping ###
class EarlyStopper:
    def __init__(self, patience=10, min_delta=1e-3, restore_best=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.best_loss = float('inf')
        self.counter = 0
        self.best_state = None

    def step(self, val_loss, model):
        # Improvement?
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best:
                self.best_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}
            return False  # do not stop
        else:
            # No improvement
            self.counter += 1
            return self.counter >= self.patience

    def restore(self, model):
        if self.restore_best and self.best_state is not None:
            model.load_state_dict(self.best_state)