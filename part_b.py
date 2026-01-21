import os
import random
from copy import deepcopy
from typing import List
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


config = {
    'dataset': 'MNIST',            
    'data_dir': './data',
    'input_size': 28*28,           
    'num_classes': 10,
    'hidden_layers': [256, 128],     
    'lr': 0.01,
    'batch_size': 64,
    'epochs': 15,
    'seed': 42,
    'validation_split': 0.1,
    'early_stopping_patience': 5,
    'checkpoint_dir': './checkpoints',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',    
}
os.makedirs(config['data_dir'], exist_ok=True)
os.makedirs(config['checkpoint_dir'], exist_ok=True)

def set_seed(seed: int): #for having the same result(same random state each time)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_MNIST():
    transform = transforms.Compose([transforms.ToTensor()]) 
    mnist_train = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    mnist_test = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    mnist_labels_combine = torch.cat([mnist_train.targets, mnist_test.targets], dim=0)
    mnist_imgs_combine = torch.cat(
        [mnist_train.data.unsqueeze(1).float() / 255.0, mnist_test.data.unsqueeze(1).float() / 255.0], dim=0)
    return mnist_imgs_combine, mnist_labels_combine

def flatten_imgs(images, pixels):
    imgs_flattened = images.reshape(images.shape[0], pixels)
    return imgs_flattened

def split_data(data, labels, training_size, validation_size, test_size):
    total = training_size + validation_size + test_size
    if total != 1.0:
        if total > 1:
            training_size = training_size / total
            validation_size = validation_size / total
            test_size = test_size / total

    X = data
    y = labels

    was_tensor = isinstance(X, torch.Tensor)
    if was_tensor:
        X_np = X.numpy()
        y_np = y.numpy()
    else:
        X_np = np.array(X)
        y_np = np.array(y)

    X_train, X_temp, y_train, y_temp = __import__('sklearn.model_selection').model_selection.train_test_split(
        X_np, y_np, test_size=(validation_size + test_size), random_state=42, stratify=y_np
    )
    X_validation, X_test, y_validation, y_test = __import__('sklearn.model_selection').model_selection.train_test_split(
        X_temp, y_temp,
        test_size=(test_size / (validation_size + test_size)),
        random_state=42, stratify=y_temp
    )

    X_train = torch.from_numpy(X_train).float()
    X_validation = torch.from_numpy(X_validation).float()
    X_test = torch.from_numpy(X_test).float()

    y_train = torch.from_numpy(y_train).long()
    y_validation = torch.from_numpy(y_validation).long()
    y_test = torch.from_numpy(y_test).long()

    return X_train, X_validation, X_test, y_train, y_validation, y_test

def get_dataset(root: str = './data', train=True): 
    transform = transforms.Compose([ #Chains multiple transformations together
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))#normalization (pixel-mean/std)
    ])
    dataset = datasets.MNIST(root=root, train=train, download=True, transform=transform)
    return dataset

def create_compatible_data_loaders(X_train, X_validation, X_test, y_train, y_validation, y_test, batch_size=64):# creating batches
   
    X_train = X_train.float(); X_validation = X_validation.float(); X_test = X_test.float()#change to float
    y_train = y_train.long(); y_validation = y_validation.long(); y_test = y_test.long()

    def ensure_flat(t):
        
        if t.dim() == 4:
            return t.view(t.size(0), -1)
        return t

    X_train = ensure_flat(X_train)
    X_validation = ensure_flat(X_validation)
    X_test = ensure_flat(X_test)
    #  Create Dataset objects  pairs each image with its label
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    validation_dataset = torch.utils.data.TensorDataset(X_validation, y_validation)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pin_memory = (device.type == 'cuda')
    #Create DataLoaders the actual pipelines
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=pin_memory, num_workers=0)
    val_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_memory, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_memory, num_workers=0)

    return train_loader, val_loader, test_loader

class FlexibleNet(nn.Module):
    def __init__(self, input_dim: int, hidden_layers: List[int], num_classes: int):
        super().__init__()
        layers = []
        dims = [input_dim] + hidden_layers + [num_classes]
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:# add ReLU activation after each layer except the last
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self): # Initialize weights using Xavier initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        
        if x.dim() == 4:  # (batch,1,28,28)
            x = x.view(x.size(0), -1) # flatten to 2D
        elif x.dim() == 3 and x.shape[1] == 1 and x.shape[-1] == 28:
            x = x.view(x.size(0), -1)
        return self.net(x)

def compute_accuracy(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

def train_one_epoch(model, dataloader, lossfn, sgd, device):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    n_samples = 0
    for x, y in dataloader:
        x = x.to(device); y = y.to(device)
        logits = model(x)#get model predictions
        loss = lossfn(logits, y)
        sgd.zero_grad(); loss.backward(); sgd.step()
        batch_size = x.size(0)# Gets the number of images in this batch
        running_loss += loss.item() * batch_size
        running_acc += compute_accuracy(logits, y) * batch_size
        n_samples += batch_size
    return running_loss / n_samples, running_acc / n_samples

def evaluate(model, dataloader, lossfn, device):#Test how good the model is without changing any weights
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    n_samples = 0
    with torch.no_grad():  # No gradient tracking
        for x, y in dataloader:
            x = x.to(device); y = y.to(device)
            logits = model(x) # Forward pass only
            loss = lossfn(logits, y)
            batch_size = x.size(0)
            running_loss += loss.item() * batch_size
            running_acc += compute_accuracy(logits, y) * batch_size
            n_samples += batch_size
    return running_loss / n_samples, running_acc / n_samples


def run_training(cfg, custom_model=None, train_loader=None, val_loader=None, test_loader=None):
    set_seed(cfg['seed'])
    device = torch.device(cfg['device'])
    if train_loader is None:
        train_full = get_dataset(root=cfg['data_dir'], train=True)
        test_set = get_dataset(root=cfg['data_dir'], train=False)
        val_size = int(len(train_full) * cfg['validation_split'])
        train_size = len(train_full) - val_size
        train_set, val_set = torch.utils.data.random_split(train_full, [train_size, val_size],
                                                           generator=torch.Generator().manual_seed(cfg['seed']))
        pin_memory = True if device.type == 'cuda' else False
        train_loader = DataLoader(train_set, batch_size=cfg['batch_size'], shuffle=True, pin_memory=pin_memory, num_workers=0)
        val_loader = DataLoader(val_set, batch_size=cfg['batch_size'], shuffle=False, pin_memory=pin_memory, num_workers=0)
        test_loader = DataLoader(test_set, batch_size=cfg['batch_size'], shuffle=False, pin_memory=pin_memory, num_workers=0)
    else:
        print("Using external data loaders from Part A splits")

    if custom_model is not None:
        model = custom_model.to(device)
    else:
        model = FlexibleNet(cfg['input_size'], cfg['hidden_layers'], cfg['num_classes']).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'])
    # Initialize tracking variables for early stopping and history
    best_state = deepcopy(model.state_dict())  
    best_val_loss = float('inf')
    epochs_no_improve = 0
    history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}
    os.makedirs(cfg['checkpoint_dir'], exist_ok=True)

    for epoch in range(cfg['epochs']):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss); history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc); history['val_acc'].append(val_acc)
        print(f"Epoch {epoch+1}/{cfg['epochs']}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss; epochs_no_improve = 0
            best_state = deepcopy(model.state_dict())
            torch.save({'model_state': best_state, 'epoch': epoch+1}, os.path.join(cfg['checkpoint_dir'], 'best.pt'))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg['early_stopping_patience']:
                print(f"No improvement for {cfg['early_stopping_patience']} epochs — stopping early.")
                break

    try:
        model.load_state_dict(best_state)
    except Exception:
        pass

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test: loss={test_loss:.4f}, acc={test_acc:.4f}")
    return history, test_loss, test_acc

def run_multiple_experiments(num_runs=5, use_part_a_data=True):
    print(f"Running {num_runs} experiments for statistical analysis...")
    all_histories = []; test_losses = []; test_accuracies = []

    if use_part_a_data:
        data, labels = load_MNIST()
        data_flat = flatten_imgs(data, 28*28)

    for run in range(num_runs):
        print(f"\n--- Run {run+1}/{num_runs} ---")
        current_config = config.copy()
        current_config['seed'] = config['seed'] + run # Create unique random seed for each run

        if use_part_a_data:
            X_train, X_val, X_test, y_train, y_val, y_test = split_data(data_flat, labels, 0.6, 0.2, 0.2)
            train_loader, val_loader, test_loader = create_compatible_data_loaders(
                X_train, X_val, X_test, y_train, y_val, y_test, batch_size=current_config['batch_size']
            )
            history, test_loss, test_acc = run_training(current_config, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader)
        else:
            history, test_loss, test_acc = run_training(current_config)

        all_histories.append(history); test_losses.append(test_loss); test_accuracies.append(test_acc)

    print("\n" + "="*60)
    print("STATISTICAL SUMMARY ACROSS ALL RUNS:")
    print(f"Average Test Loss: {np.mean(test_losses):.4f} ± {np.std(test_losses):.4f}")
    print(f"Average Test Accuracy: {np.mean(test_accuracies):.4f} ± {np.std(test_accuracies):.4f}")
    print(f"Best Accuracy: {np.max(test_accuracies):.4f}")
    print(f"Worst Accuracy: {np.min(test_accuracies):.4f}")
    print("="*60)
    return all_histories, test_losses, test_accuracies


def plot_multiple_runs_results(all_histories):
    if len(all_histories) > 1:
        plot_learning_curves_with_errorbars(all_histories)
    else:
        print("Need at least 2 runs to plot error bars. Run multiple experiments first.")

# PLOTS

def plot_loss(history):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Loss'); plt.legend(); plt.grid(True)
    plt.show()

def plot_accuracy(history):
    epochs = range(1, len(history['train_acc']) + 1)
    plt.plot(epochs, history['train_acc'], label='Train Acc')
    plt.plot(epochs, history['val_acc'], label='Val Acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Accuracy'); plt.legend(); plt.grid(True)
    plt.show()

def plot_learning_curves_with_errorbars(histories):
    #Plot mean & std of loss and accuracy for multiple runs
    num_runs = len(histories)
    max_epochs = max(len(h['train_loss']) for h in histories)
    epochs = range(1, max_epochs + 1)

    def get_mean_std(key):
        data = np.array([np.pad(h[key], (0, max_epochs - len(h[key])), constant_values=np.nan) for h in histories])
        return np.nanmean(data, axis=0), np.nanstd(data, axis=0)

    train_loss_mean, train_loss_std = get_mean_std('train_loss')
    val_loss_mean, val_loss_std = get_mean_std('val_loss')
    train_acc_mean, train_acc_std = get_mean_std('train_acc')
    val_acc_mean, val_acc_std = get_mean_std('val_acc')

    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.errorbar(epochs, train_loss_mean, yerr=train_loss_std, fmt='-o', label='Train Loss')
    plt.errorbar(epochs, val_loss_mean, yerr=val_loss_std, fmt='-o', label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Learning Curves (±std)')
    plt.legend(); plt.grid(True)

    plt.subplot(1,2,2)
    plt.errorbar(epochs, train_acc_mean, yerr=train_acc_std, fmt='-o', label='Train Acc')
    plt.errorbar(epochs, val_acc_mean, yerr=val_acc_std, fmt='-o', label='Val Acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Accuracy (±std)')
    plt.legend(); plt.grid(True)

    plt.tight_layout()
    plt.show()

def plot_convergence(history):
    #Plot validation loss change over epochs to show convergence
    val_loss = np.array(history['val_loss'])
    diff = np.abs(np.diff(val_loss, prepend=val_loss[0]))

    plt.figure(figsize=(6,4))
    plt.plot(range(1, len(val_loss)+1), diff, '-o')
    plt.xlabel('Epoch')
    plt.ylabel('|Δ Validation Loss|')
    plt.title('Convergence Analysis')
    plt.grid(True)
    plt.show()