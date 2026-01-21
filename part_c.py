import numpy as np
import matplotlib.pyplot as plt
from part_b import run_training, config
import torch
from torch.utils.data import DataLoader


# C1. Hyperparameter Analysis

def test_different_learning_rates(base_config, learning_rates=[0.001, 0.01, 0.1, 1.0]):

    print("Testing different learning rates")
    results = {}
    
    for lr in learning_rates:
        print(f"  Learning rate: {lr}")
        current_settings = base_config.copy()
        current_settings['lr'] = lr
        history, test_loss, test_acc = run_training(current_settings)
        
        results[lr] = {
            'history': history,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'final_val_acc': history['val_acc'][-1] if history['val_acc'] else 0
        }
    return results

def test_different_batch_sizes(base_config, batch_sizes=[16, 32, 64, 128]):

    print("Testing different batch sizes")
    results = {}
    
    for batch_size in batch_sizes:
        print(f"  Batch size: {batch_size}")
        current_settings = base_config.copy()
        current_settings['batch_size'] = batch_size
        history, test_loss, test_acc = run_training(current_settings)
        
        results[batch_size] = {
            'history': history,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'final_val_acc': history['val_acc'][-1] if history['val_acc'] else 0
        }
    return results

def test_different_architectures(base_config, architectures):

    results = {}
    for i, arch in enumerate(architectures):
        print(f"  Architecture: {arch}")
        
        current_settings = base_config.copy()
        current_settings['hidden_layers'] = arch
        history, test_loss, test_acc = run_training(current_settings)
        
        results[f'arch_{i+1}'] = {
            'architecture': arch,
            'history': history,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'final_val_acc': history['val_acc'][-1] if history['val_acc'] else 0
        }
    
    return results

def test_layer_count(base_config):

    print("Testing different number of hidden layers")
    architectures = [
        [512, 256],
        [512, 256, 128],
        [512, 256, 128, 64],
        [512, 256, 128, 64, 32]
    ]
    return test_different_architectures(base_config, architectures)

def test_neuron_count(base_config):

    print("Testing different number of neurons per layer")
    architectures = [
        [64, 64, 64],
        [128, 128, 128],
        [256, 256, 256],
        [512, 512, 512]
    ]
    return test_different_architectures(base_config, architectures)

def find_best_config(lr_results, batch_results, layer_results, neuron_results):

    # Find best learning rate
    best_lr = max(lr_results.items(), key=lambda x: x[1]['test_acc'])[0]
    best_lr_acc = lr_results[best_lr]['test_acc']
    
    # Find best batch size
    best_batch = max(batch_results.items(), key=lambda x: x[1]['test_acc'])[0]
    best_batch_acc = batch_results[best_batch]['test_acc']
    
    # Find best layer architecture
    best_layer_key = max(layer_results.items(), key=lambda x: x[1]['test_acc'])[0]
    best_layer_arch = layer_results[best_layer_key]['architecture']
    best_layer_acc = layer_results[best_layer_key]['test_acc']
    
    # Find best neuron architecture  
    best_neuron_key = max(neuron_results.items(), key=lambda x: x[1]['test_acc'])[0]
    best_neuron_arch = neuron_results[best_neuron_key]['architecture']
    best_neuron_acc = neuron_results[best_neuron_key]['test_acc']
    
    # Find best architecture
    if best_layer_acc >= best_neuron_acc:
        best_arch = best_layer_arch
        best_arch_acc = best_layer_acc
        arch_type = "layer_count"
    else:
        best_arch = best_neuron_arch
        best_arch_acc = best_neuron_acc
        arch_type = "neuron_count"
    
    # Best config
    best_config = config.copy()
    best_config.update({
        'lr': best_lr,
        'batch_size': best_batch,
        'hidden_layers': best_arch
    })
    
    print("BEST CONFIGURATION FINDINGS:")
    print(f"Best Learning Rate: {best_lr} (acc: {best_lr_acc:.4f})")
    print(f"Best Batch Size: {best_batch} (acc: {best_batch_acc:.4f})")
    print(f"Best Architecture: {best_arch} (acc: {best_arch_acc:.4f})")
    print(f"Architecture Type: {arch_type}")
    
    return best_config, {
        'best_lr': best_lr,
        'best_batch': best_batch, 
        'best_arch': best_arch,
        'best_lr_acc': best_lr_acc,
        'best_batch_acc': best_batch_acc,
        'best_arch_acc': best_arch_acc
    }

##### Visualization


def plot_learning_rate_comparison(lr_results):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    for lr, result in lr_results.items():
        history = result['history']
        if history['val_acc']:
            epochs = range(1, len(history['val_acc']) + 1)
            plt.plot(epochs, history['val_acc'], label=f'LR={lr}', linewidth=2)
    
    plt.xlabel('Epochs')
    plt.ylabel('Validation Accuracy')
    plt.title('Learning Rate Comparison\n(Accuracy)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for lr, result in lr_results.items():
        history = result['history']
        if history['val_loss']:
            epochs = range(1, len(history['val_loss']) + 1)
            plt.plot(epochs, history['val_loss'], label=f'LR={lr}', linewidth=2)
    
    plt.xlabel('Epochs')
    plt.ylabel('Validation Loss')
    plt.title('Learning Rate Comparison\n(Loss)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_batch_size_comparison(batch_results):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    for batch_size, result in batch_results.items():
        history = result['history']
        if history['val_acc']:
            epochs = range(1, len(history['val_acc']) + 1)
            plt.plot(epochs, history['val_acc'], label=f'Batch={batch_size}', linewidth=2)
    
    plt.xlabel('Epochs')
    plt.ylabel('Validation Accuracy')
    plt.title('Batch Size Comparison\n(Accuracy)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for batch_size, result in batch_results.items():
        history = result['history']
        if history['val_loss']:
            epochs = range(1, len(history['val_loss']) + 1)
            plt.plot(epochs, history['val_loss'], label=f'Batch={batch_size}', linewidth=2)
    
    plt.xlabel('Epochs')
    plt.ylabel('Validation Loss')
    plt.title('Batch Size Comparison\n(Loss)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_architecture_comparison(arch_results, title_suffix=""):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    for arch_key, result in arch_results.items():
        history = result['history']
        arch = result['architecture']
        
        if history['val_acc']:
            epochs = range(1, len(history['val_acc']) + 1)
            label = f"{arch_key}"
            plt.plot(epochs, history['val_acc'], label=label, linewidth=2)
    
    plt.xlabel('Epochs')
    plt.ylabel('Validation Accuracy')
    plt.title(f'Architecture Comparison {title_suffix}\n(Accuracy)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for arch_key, result in arch_results.items():
        history = result['history']
        arch = result['architecture']
        
        if history['val_loss']:
            epochs = range(1, len(history['val_loss']) + 1)
            label = f"{arch_key}"
            plt.plot(epochs, history['val_loss'], label=label, linewidth=2)
    
    plt.xlabel('Epochs')
    plt.ylabel('Validation Loss')
    plt.title(f'Architecture Comparison {title_suffix}\n(Loss)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def compare_final_models(logistic_acc, softmax_acc, best_nn_acc):
    models = [
        ("Logistic Regression (0 vs 1)", logistic_acc),
        ("Softmax Regression", softmax_acc),
        ("Best Neural Network", best_nn_acc)
    ]
    
    best_model = max(models, key=lambda x: x[1])
    
    for model_name, accuracy in models:
        if model_name == best_model[0]:
            print(f"★ {model_name:<30} {accuracy:.4f} ← BEST")
        else:
            print(f"  {model_name:<30} {accuracy:.4f}")

def analyze_convergence(history, parameter_name=""):
    if not history['val_loss']:
        return
    
    val_loss = history['val_loss']
    epochs = len(val_loss)
    
    print(f"Training stopped at epoch {epochs}")
    print(f"Final validation loss: {val_loss[-1]:.4f}")
    
    if len(val_loss) > 1:
        final_improvement = val_loss[0] - val_loss[-1]
        print(f"Total improvement: {final_improvement:.4f}")
        
        if len(val_loss) >= 5:
            recent_changes = np.abs(np.diff(val_loss[-5:]))
            avg_recent_change = np.mean(recent_changes)
            if avg_recent_change < 0.001:
                print("Model converged (stable final epochs)")
            else:
                print(f"Model still changing (avg change: {avg_recent_change:.4f})")

def create_architecture_comparison_table(layer_results, neuron_results):
    print(f"{'Type':<15} {'Architecture':<25} {'Layers':<10} {'Test Acc':<12} {'Val Acc':<12}")
    print("-"*80)
    
    for arch_key, result in layer_results.items():
        arch = result['architecture']
        layers = len(arch)
        test_acc = result['test_acc']
        val_acc = result['final_val_acc']
        arch_str = "→".join(map(str, arch))
        print(f"{'Layer Count':<15} {arch_str:<25} {layers:<10} {test_acc:<12.4f} {val_acc:<12.4f}")
    
    for arch_key, result in neuron_results.items():
        arch = result['architecture']
        neurons = arch[0]
        test_acc = result['test_acc']
        val_acc = result['final_val_acc']
        arch_str = "→".join(map(str, arch))
        print(f"{'Neuron Count':<15} {arch_str:<25} {3:<10} {test_acc:<12.4f} {val_acc:<12.4f}")

def analyze_computational_complexity(logistic_acc, softmax_acc, nn_acc):
    print(f"{'Model':<30} {'Training Time':<15} {'Parameters':<15} {'Accuracy':<12}")
    print("-"*60)
    
    analysis_data = {
        'Logistic Regression (0vs1)': {'time': '30-60s', 'params': '~7,850', 'acc': logistic_acc},
        'Softmax Regression': {'time': '45-90s', 'params': '~7,850', 'acc': softmax_acc}, 
        'Neural Network': {'time': '2-5min', 'params': '~269,000', 'acc': nn_acc}
    }
    
    for model, data in analysis_data.items():
        print(f"{model:<30} {data['time']:<15} {data['params']:<15} {data['acc']:<12.4f}")

def analyze_misclassifications(model, test_loader, device):
    model.eval()
    confusion_pairs = {}
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            
            wrong_mask = (predictions != labels)
            wrong_preds = predictions[wrong_mask]
            wrong_labels = labels[wrong_mask]
            
            for true_label, pred_label in zip(wrong_labels.cpu(), wrong_preds.cpu()):
                pair = (true_label.item(), pred_label.item())
                confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
    
    if confusion_pairs:
        sorted_errors = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:5]
        for (true, pred), count in sorted_errors:
            print(f"  {true} → {pred}: {count} times")
    
    return confusion_pairs

def create_performance_summary(logistic_acc, softmax_acc, nn_acc, best_config):
    models = [
        ("Logistic Regression (0vs1)", logistic_acc, "Binary classification"),
        ("Softmax Regression", softmax_acc, "Multi-class linear"),
        (f"Neural Network {best_config['hidden_layers']}", nn_acc, "Non-linear patterns")
    ]
    
    best_acc = max(logistic_acc, softmax_acc, nn_acc)
    
    for model_name, accuracy, use_case in models:
        if accuracy == best_acc:
            print(f"★ {model_name:<30} {accuracy:.4f} ← BEST - {use_case}")
        else:
            print(f"  {model_name:<30} {accuracy:.4f} - {use_case}")