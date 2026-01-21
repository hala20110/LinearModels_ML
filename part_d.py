import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from part_b import run_training, config
import numpy as np

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        x = x.view(-1, 1, 28, 28)
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

class RegularizedNet(nn.Module):
    def __init__(self, input_dim, hidden_layers, num_classes, dropout_rate=0.5):
        super().__init__()
        layers = []
        dims = [input_dim] + hidden_layers + [num_classes]
        
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.append(nn.BatchNorm1d(dims[i+1]))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout_rate))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        if x.dim() == 4: 
            x = x.view(x.size(0), -1)
        elif x.dim() == 3 and x.shape[1] == 1 and x.shape[2] == 28:
            x = x.view(x.size(0), -1)
        return self.net(x)
def train_cnn_comparison(base_config):
    print("=== D1: CNN vs Fully Connected Network ===")
    
    # Train CNN
    print("Training CNN...")
    cnn_model = SimpleCNN()
    cnn_history, cnn_test_loss, cnn_acc = run_training(base_config, cnn_model)
    
    # Train regular network for comparison
    print("Training Fully Connected Network...")
    regular_config = base_config.copy()
    regular_config['hidden_layers'] = [256, 128]
    regular_history, regular_test_loss, regular_acc = run_training(regular_config)
    
    improvement = cnn_acc - regular_acc
    
    print(f"\nCNN Accuracy: {cnn_acc:.4f}")
    print(f"FC Network Accuracy: {regular_acc:.4f}")
    print(f"Improvement: {improvement:.4f}")
    
    return {
        'cnn_accuracy': cnn_acc,
        'regular_accuracy': regular_acc,
        'improvement': improvement,
        'cnn_history': cnn_history,
        'regular_history': regular_history
    }

def test_dropout_rates(base_config, dropout_rates=[0.1, 0.3, 0.5, 0.7]):
    print("=== D2: Dropout Analysis ===")
    results = {}
    
    for dropout_rate in dropout_rates:
        print(f"Testing dropout rate: {dropout_rate}")
        
        # Create regularized model with specific dropout rate
        model = RegularizedNet(
            input_dim=base_config['input_size'],
            hidden_layers=base_config['hidden_layers'],
            num_classes=base_config['num_classes'], 
            dropout_rate=dropout_rate
        )
        
        history, test_loss, test_acc = run_training(base_config, model)
        
        # Calculate overfitting gap
        overfitting_gap = history['train_acc'][-1] - history['val_acc'][-1]
        
        results[dropout_rate] = {
            'test_acc': test_acc,
            'final_val_acc': history['val_acc'][-1],
            'final_train_acc': history['train_acc'][-1],
            'overfitting_gap': overfitting_gap,
            'history': history
        }
    return results

def test_batch_normalization(base_config):
    print("=== D2: Batch Normalization Analysis ===")
    
    # Without batch norm
    print("Training without batch normalization...")
    regular_history, regular_test_loss, regular_acc = run_training(base_config)
    
    # With batch norm
    print("Training with batch normalization...")
    bn_model = RegularizedNet(
        input_dim=base_config['input_size'],
        hidden_layers=base_config['hidden_layers'],
        num_classes=base_config['num_classes'],
        dropout_rate=0.0  # No dropout, just batch norm
    )
    bn_history, bn_test_loss, bn_acc = run_training(base_config, bn_model)
    
    # 1. Compare convergence speed - use final accuracy as reference
    def analyze_convergence(history):
        """Simple convergence analysis"""
        val_acc = history['val_acc']
        final_acc = val_acc[-1]
        # Find first epoch where accuracy is within 1% of final
        target = final_acc * 0.99
        for epoch, acc in enumerate(val_acc):
            if acc >= target:
                return epoch + 1
        return len(val_acc)
    
    regular_convergence = analyze_convergence(regular_history)
    bn_convergence = analyze_convergence(bn_history)
    
    # 2. Compare training stability (less fluctuation in loss)
    def analyze_stability(history):
        val_loss = history['val_loss']
        if len(val_loss) < 2:
            return 0
        changes = [abs(val_loss[i] - val_loss[i-1]) for i in range(1, len(val_loss))]
        return np.mean(changes)  # Lower = more stable
    
    regular_stability = analyze_stability(regular_history)
    bn_stability = analyze_stability(bn_history)
    
    # Results
    convergence_comparison = "faster" if bn_convergence < regular_convergence else "slower"
    stability_comparison = "more stable" if bn_stability < regular_stability else "less stable"
    
    print(f"\nBatch Normalization Analysis:")
    print(f"Accuracy - Regular: {regular_acc:.4f}, With BN: {bn_acc:.4f}")
    print(f"Convergence - BN was {convergence_comparison} (epoch {bn_convergence} vs {regular_convergence})")
    print(f"Stability - BN was {stability_comparison}")
    
    return {
        'without_bn_acc': regular_acc,
        'with_bn_acc': bn_acc,
        'accuracy_improvement': bn_acc - regular_acc,
        'convergence_speed': f"BN converged {convergence_comparison}",
        'training_stability': f"BN was {stability_comparison}"
    }


##### Visualization

def plot_dropout_comparison(dropout_results):
    rates = list(dropout_results.keys())
    train_accs = [dropout_results[r]['final_train_acc'] for r in rates]
    val_accs = [dropout_results[r]['final_val_acc'] for r in rates]
    gaps = [dropout_results[r]['overfitting_gap'] for r in rates]
    
    plt.figure(figsize=(15, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(rates, train_accs, 'o-', label='Training Accuracy', linewidth=2, markersize=8)
    plt.xlabel('Dropout Rate')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy vs Dropout Rate')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(rates, val_accs, 'o-', label='Validation Accuracy', color='orange', linewidth=2, markersize=8)
    plt.xlabel('Dropout Rate')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy vs Dropout Rate')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    plt.plot(rates, gaps, 'o-', label='Overfitting Gap', color='red', linewidth=2, markersize=8)
    plt.xlabel('Dropout Rate')
    plt.ylabel('Accuracy Gap')
    plt.title('Overfitting Reduction vs Dropout Rate')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_cnn_comparison(cnn_results):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    cnn_val_acc = cnn_results['cnn_history']['val_acc']
    regular_val_acc = cnn_results['regular_history']['val_acc']
    
    epochs = range(1, len(cnn_val_acc) + 1)
    plt.plot(epochs, cnn_val_acc, label='CNN', linewidth=2)
    plt.plot(epochs, regular_val_acc, label='Fully Connected', linewidth=2)
    plt.xlabel('Epochs')
    plt.ylabel('Validation Accuracy')
    plt.title('CNN vs Fully Connected Network\n(Learning Curves)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    models = ['Fully Connected', 'CNN']
    accuracies = [cnn_results['regular_accuracy'], cnn_results['cnn_accuracy']]
    colors = ['lightblue', 'lightgreen']
    
    bars = plt.bar(models, accuracies, color=colors, alpha=0.7)
    plt.ylabel('Test Accuracy')
    plt.title('Final Performance Comparison')
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{acc:.4f}', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_advanced_techniques_analysis(base_config):
    print("RUNNING PART D: ADVANCED TECHNIQUES")
    print("="*60)
    
    # D1: CNN Comparison
    cnn_results = train_cnn_comparison(base_config)
    plot_cnn_comparison(cnn_results)
    
    # D2: Regularization Analysis
    dropout_results = test_dropout_rates(base_config)
    bn_results = test_batch_normalization(base_config)
    
    # Plot dropout results
    plot_dropout_comparison(dropout_results)
    
    # Print summary
    print("\n" + "="*60)
    print("PART D SUMMARY")
    print("="*60)
    
    print(f"\nD1 - CNN vs Fully Connected:")
    print(f"  CNN Improvement: {cnn_results['improvement']:.4f}")
    print(f"  Spatial feature learning benefit: Better pattern recognition")
    
    print(f"\nD2 - Regularization Techniques:")
    best_dropout = max(dropout_results.items(), key=lambda x: x[1]['test_acc'])
    print(f"  Best dropout rate: {best_dropout[0]} (acc: {best_dropout[1]['test_acc']:.4f})")
    print(f"  Batch Norm improvement: {bn_results['accuracy_improvement']:.4f}")
    print(f"  Convergence: {bn_results['convergence_speed']}")
    
    print(f"\nCombined Insights:")
    print(f"  • CNNs excel at spatial feature learning")
    print(f"  • Dropout reduces overfitting, optimal around 0.3-0.5")
    print(f"  • Batch normalization stabilizes training")
    print(f"  • These techniques are essential for modern deep learning")
    
    return {
        'cnn_results': cnn_results,
        'dropout_results': dropout_results,
        'bn_results': bn_results
    }