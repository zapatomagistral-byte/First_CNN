import torch
import torchvision
import numpy as np
import torch.nn.functional as F
import time

# Download CIFAR-10 dataset (first time only) and load as arrays
train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
test_set  = torchvision.datasets.CIFAR10(root='./data', train=False, download=True)

# Convert images to normalized float tensors [0, 1]
X_train = torch.tensor(train_set.data, dtype=torch.float32) / 255.0
y_train = torch.tensor(train_set.targets, dtype=torch.long)

X_test  = torch.tensor(test_set.data,  dtype=torch.float32) / 255.0
y_test  = torch.tensor(test_set.targets, dtype=torch.long)

# Permute dimensions to match PyTorch format (N, C, H, W)
X_train = X_train.permute(0, 3, 1, 2)
X_test  = X_test.permute(0, 3, 1, 2)

# ── Hyperparameters and Configuration ──────────────────────────────────────────
# Convolutional Blocks
num_blocks = 2
filters = [16, 32]  # len(filters) == num_blocks
kernel_size = 3

# Fully Connected (Dense) Layers
num_fc_layers = 1
neurons = 128

# Training parameters
batch_size = 64
initial_lr = 0.01
epochs = 30
print_every = 5

lr = initial_lr

# ── Parameter Initialization ──────────────────────────────────────────────────
conv_weights = []
conv_biases = []

# Batch Normalization parameters
gammas = []
betas = []
running_means = []
running_vars = []

# Initialize Convolutional layers using He (Kaiming) initialization
in_channels = 3
for out_channels in filters:
    # He initialization for weights: standard normal scaled by sqrt(2 / fan_in)
    W = torch.randn(out_channels, in_channels, kernel_size, kernel_size) * (2.0 / (in_channels * kernel_size * kernel_size)) ** 0.5
    B = torch.zeros(out_channels)
    gamma = torch.ones(out_channels)
    beta = torch.zeros(out_channels)
    running_mean = torch.zeros(out_channels)
    running_var = torch.ones(out_channels)
    
    # Enable gradient tracking for learnable parameters
    W.requires_grad_(True)
    B.requires_grad_(True)
    gamma.requires_grad_(True)
    beta.requires_grad_(True)
    
    conv_weights.append(W)
    conv_biases.append(B)
    gammas.append(gamma)
    betas.append(beta)
    running_means.append(running_mean)
    running_vars.append(running_var)
    
    in_channels = out_channels

# Calculate flattened spatial size after pooling operations
final_channels = filters[-1]
final_size = 32 // (2 ** num_blocks)
flattened_size = final_channels * final_size * final_size

# Initialize Fully Connected (Dense) layer parameters
fc_weights = []
fc_biases = []
fc_gammas = []
fc_betas = []
fc_running_means = []
fc_running_vars = []

in_features = flattened_size
for i in range(num_fc_layers):
    W = torch.randn(in_features, neurons) * (2.0 / in_features) ** 0.5
    B = torch.zeros(neurons)
    gamma = torch.ones(neurons)
    beta = torch.zeros(neurons)
    running_mean = torch.zeros(neurons)
    running_var = torch.ones(neurons)
    
    W.requires_grad_(True)
    B.requires_grad_(True)
    gamma.requires_grad_(True)
    beta.requires_grad_(True)
    
    fc_weights.append(W)
    fc_biases.append(B)
    fc_gammas.append(gamma)
    fc_betas.append(beta)
    fc_running_means.append(running_mean)
    fc_running_vars.append(running_var)
    
    in_features = neurons
    
# Initialize output classification layer
W_out = torch.randn(neurons, 10) * (2.0 / neurons) ** 0.5
B_out = torch.zeros(10)
W_out.requires_grad_(True)
B_out.requires_grad_(True)
fc_weights.append(W_out)
fc_biases.append(B_out)

# ── Forward Pass ──────────────────────────────────────────────────────────────
def forward(X, training=True):
    """Perform forward pass procedurally through conv blocks, flatten, FC layer, and projection."""
    out = X
    
    # Process through convolutional blocks
    for i, (W, b) in enumerate(zip(conv_weights, conv_biases)):
        out = F.conv2d(out, W, b, stride=1, padding=1)
        out = F.batch_norm(out, running_means[i], running_vars[i], weight=gammas[i], bias=betas[i], training=training)
        out = F.relu(out)
        out = F.max_pool2d(out, 2)
        out = F.dropout2d(out, p=0.1, training=training)
        
    # Flatten spatial dimensions (N, C, H, W) -> (N, C * H * W)
    out = out.reshape(out.shape[0], -1)
    
    # Process through hidden fully connected layers
    for i in range(len(fc_weights) - 1):
        out = out @ fc_weights[i] + fc_biases[i]
        out = F.batch_norm(out, fc_running_means[i], fc_running_vars[i], weight=fc_gammas[i], bias=fc_betas[i], training=training)
        out = F.relu(out)
        out = F.dropout(out, p=0.5, training=training)

    # Output projection to logits
    out = out @ fc_weights[-1] + fc_biases[-1]
        
    return out

# Consolidate all parameters for gradient descent updates
params = conv_weights + conv_biases + fc_weights + fc_biases + gammas + betas + fc_gammas + fc_betas

def accuracy(X, y):
    """Evaluate accuracy over a dataset split."""
    with torch.no_grad():
        logits = forward(X, training=False)
        preds = torch.argmax(logits, dim=1)
        return (preds == y).float().mean().item()

# ── Training Loop ─────────────────────────────────────────────────────────────
for epoch in range(epochs):
    t0 = time.time()
    
    # Shuffle training dataset every epoch
    perm = torch.randperm(X_train.shape[0])
    X_train = X_train[perm]
    y_train = y_train[perm]

    # Process batches
    for i in range(0, X_train.shape[0], batch_size):
        X_batch = X_train[i:i+batch_size]
        y_batch = y_train[i:i+batch_size]

        logits = forward(X_batch)
        loss = F.cross_entropy(logits, y_batch)
        loss.backward()
        
        # Manual gradient descent update
        with torch.no_grad():
            for p in params:
                p -= lr * p.grad
                p.grad = None
                
    # Linear learning rate decay
    lr = initial_lr * (1 - epoch / epochs)
    
    # Evaluate and print logs periodically
    if (epoch + 1) % print_every == 0 or epoch == 0:
        train_acc = accuracy(X_train[:5000], y_train[:5000])
        test_acc  = accuracy(X_test, y_test)
        elapsed = time.time() - t0
        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f} | Train Acc: {train_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}% | Time: {elapsed:.1f}s")