# Standard library imports
import os
import sys
import random

# Third-party scientific computing and deep learning libraries
import numpy as np
import pandas as pd
import torch
import torch.nn as nn                                    # Neural network layers and loss functions
import torch.optim as optim                              # Optimizers (Adam, SGD, etc.)
from torch.utils.data import Dataset, DataLoader, random_split  # Dataset abstraction and batching utilities

# -----------------------------------------------------
# Ensure reproducible results by setting global seeds
# All random number generators (Python, NumPy, PyTorch CPU/GPU)
# are seeded so that experiments produce identical outputs
# across different runs, which is critical for fair model comparison.
# -----------------------------------------------------
SEED = 42
random.seed(SEED)              # Python built-in RNG
np.random.seed(SEED)           # NumPy RNG (used in data generation)
torch.manual_seed(SEED)        # PyTorch CPU RNG (weight initialization, dropout, etc.)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)  # PyTorch GPU RNG for all CUDA devices

# -----------------------------------------------------
# Utility for selecting the computation device (GPU if available)
# -----------------------------------------------------
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------------------------------
# Custom Dataset wrapper for sequence data
# -----------------------------------------------------
class SequenceDataset(Dataset):
    """PyTorch Dataset wrapper that pairs input sequences (X) with their labels (y).
    Required by DataLoader to enable batching, shuffling, and parallel loading."""
    def __init__(self, X, y):
        self.X = X  # Tensor of shape (num_samples, seq_length, input_size)
        self.y = y  # Tensor of shape (num_samples,) containing integer class labels

    def __len__(self):
        return len(self.X)  # Total number of samples in the dataset

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]  # Returns a single (input_sequence, label) pair

# -----------------------------------------------------
# Synthetic dataset generation: random sequences and labels
# -----------------------------------------------------
def load_synthetic(seq_length, input_size=4, num_classes=3, num_samples=200):
    # Generate random sequences drawn from a standard normal distribution N(0,1).
    # Shape: (num_samples, seq_length, input_size) — each sample is a time series
    X = np.random.randn(num_samples, seq_length, input_size).astype(np.float32)
    # Assign random class labels uniformly from [0, num_classes)
    # This creates a baseline dataset where no true pattern exists,
    # useful for sanity-checking model behavior under random inputs.
    y = np.random.randint(0, num_classes, size=(num_samples,), dtype=np.int64)
    return torch.from_numpy(X), torch.from_numpy(y)

# -----------------------------------------------------
# Iris dataset loader: reads CSV, maps string labels to integers
# Reshapes features to (samples, 1, 4) for sequence compatibility
# -----------------------------------------------------
def load_iris(data_dir):
    path = os.path.join(data_dir, 'iris.data')
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Iris data not found at {path}")

    records, labels = [], []
    with open(path) as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) != 5:       # Skip malformed or empty lines
                continue
            records.append(list(map(float, parts[:4])))  # 4 numeric features (sepal/petal length & width)
            labels.append(parts[4])                       # Species name string

    # Reshape to (N, 1, 4): each sample becomes a sequence of length 1
    # with 4 features, making it compatible with the RNN input format
    X_np = np.array(records, dtype=np.float32).reshape(-1, 1, 4)
    # Map species strings to integer labels alphabetically (e.g., setosa=0, versicolor=1, virginica=2)
    mapping = {u: i for i, u in enumerate(sorted(set(labels)))}
    y_np = np.array([mapping[l] for l in labels], dtype=np.int64)
    return torch.from_numpy(X_np), torch.from_numpy(y_np)

# -----------------------------------------------------
# General-purpose ARFF loader for time-series datasets
# Extracts data after the @data marker, encodes labels, and
# reshapes into sequences of specified length
# -----------------------------------------------------
def load_arff(path, seq_length=1):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ARFF file not found at {path}")

    data_lines = []
    header_done = False
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):  # Skip empty lines and ARFF comments
                continue
            if line.lower().startswith('@data'):  # Marker indicating start of actual data rows
                header_done = True
                continue
            if header_done:                       # Collect only the data rows (after @data)
                data_lines.append([p.strip() for p in line.split(',')])

    arr = np.array(data_lines)
    X_vals = arr[:, :-1].astype(np.float32)  # All columns except last → features
    y_vals = arr[:, -1]                       # Last column → class label (string)
    # Encode string labels to integers (sorted alphabetically for consistency)
    unique = np.unique(y_vals)
    mapping = {v: i for i, v in enumerate(unique)}
    y_enc = np.array([mapping[v] for v in y_vals], dtype=np.int64)
    # Reshape flat feature vector into (samples, seq_length, features_per_step)
    # e.g., 100 features with seq_length=1 → shape (N, 1, 100)
    X_seq = X_vals.reshape(len(X_vals), seq_length, X_vals.shape[1] // seq_length)
    return torch.from_numpy(X_seq), torch.from_numpy(y_enc)

# -----------------------------------------------------
# Gesture phase segmentation loader:
# Reads CSV files, slides window to build sequences,
# normalizes features, and encodes phase labels
# -----------------------------------------------------
def load_gesture(data_dir, seq_length=32):
    # Only load raw sensor CSV files (filenames ending with '_raw.csv')
    files = [f for f in os.listdir(data_dir) if f.endswith('_raw.csv')]
    if not files:
        raise FileNotFoundError(f"No gesture CSV files found in {data_dir}")

    seqs, labels = [], []
    for fn in files:
        df = pd.read_csv(os.path.join(data_dir, fn))
        feats = df.iloc[:, :-2].values   # All columns except last two → sensor features
        phases = df['phase'].values       # 'phase' column → gesture phase labels
        # Sliding window approach: extract overlapping subsequences of length seq_length.
        # Each window's label is the phase at the *last* timestep of that window.
        for i in range(len(df) - seq_length + 1):
            seqs.append(feats[i:i + seq_length])
            labels.append(phases[i + seq_length - 1])

    # Encode string phase labels to integer class indices
    mapping = {u: i for i, u in enumerate(sorted(set(labels)))}
    X_np = np.stack(seqs).astype(np.float32)
    y_np = np.array([mapping[l] for l in labels], dtype=np.int64)

    # Z-score normalization across all samples and timesteps per feature channel.
    # Adding 1e-6 to std prevents division by zero for constant features.
    mu, std = X_np.mean((0, 1), keepdims=True), X_np.std((0, 1), keepdims=True) + 1e-6
    X_np = (X_np - mu) / std
    return torch.from_numpy(X_np), torch.from_numpy(y_np)

# -----------------------------------------------------
# Occupancy estimation loader:
# Reads room occupancy CSV, builds sequences,
# binary labels (occupied vs. empty), and normalizes data
# -----------------------------------------------------
def load_occupancy(data_dir, seq_length=32):
    path = os.path.join(data_dir, 'room+occupancy+estimation', 'Occupancy_Estimation.csv')
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Occupancy CSV not found at {path}")

    df = pd.read_csv(path)
    # Drop non-numeric and target columns; keep only sensor readings as features
    feats = df.drop(columns=['Date', 'Time', 'Room_Occupancy_Count']).values
    # Convert occupancy count to binary: 0 = empty, 1 = occupied (any count > 0)
    labs = (df['Room_Occupancy_Count'].values > 0).astype(int)
    # Build sequences using sliding window; label = occupancy at the last timestep
    seqs, labels = [], []
    for i in range(len(df) - seq_length + 1):
        seqs.append(feats[i:i + seq_length])
        labels.append(labs[i + seq_length - 1])

    X_np = np.stack(seqs).astype(np.float32)
    y_np = np.array(labels, dtype=np.int64)

    # Z-score normalization per feature channel (mean=0, std=1)
    # Computed globally across all samples and timesteps
    mu, std = X_np.mean((0, 1), keepdims=True), X_np.std((0, 1), keepdims=True) + 1e-6
    X_np = (X_np - mu) / std
    return torch.from_numpy(X_np), torch.from_numpy(y_np)

# -----------------------------------------------------
# Configuration parameters for experiments
# -----------------------------------------------------
SEQ_LENGTH       = 32            # Number of timesteps in each input sequence
BATCH_SIZE       = 32            # Mini-batch size for gradient updates
HIDDEN_SIZES     = [32, 64]      # Candidate hidden layer sizes (index [1]=64 is used below)
LEARNING_RATE    = 1e-3          # Initial Adam learning rate
L2_DECAY         = 1e-5          # L2 weight regularization to prevent overfitting
NUM_EPOCHS       = 30            # Maximum training epochs per experiment
PATIENCE         = 5             # Early stopping: stop if val loss doesn't improve for this many epochs
NOISE_LEVELS     = [0.0, 0.1, 0.2]  # Gaussian noise std devs injected during training for robustness testing

# File/directory paths for each dataset (expected to be in or near the working directory)
IRIS_DIR         = './iris'
GESTURE_DIR      = './gesture+phase+segmentation'
SCENE_ARFF       = os.path.join(os.getcwd(), 'phpuZu33P.arff')       # Scene classification ARFF
HILL_VALLEY_ARFF = os.path.join(os.getcwd(), 'php3isjYz.arff')       # Hill-Valley binary classification ARFF
OCCUPANCY_DIR    = os.getcwd()

# -----------------------------------------------------
# Model implementations: LSTM, Bidirectional LSTM,
# vanilla RNN, and ReLU-based RNN as a placeholder for LNN
# -----------------------------------------------------
class LSTMModel(nn.Module):
    """Standard LSTM: uses input, forget, and output gates to control information flow,
    mitigating the vanishing gradient problem common in vanilla RNNs."""
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, num_classes)  # Maps last hidden state → class logits

    def forward(self, x):
        # Initialize hidden state (h0) and cell state (c0) to zeros
        h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size, device=x.device)
        c0 = torch.zeros_like(h0)
        out, _ = self.lstm(x, (h0, c0))   # out shape: (batch, seq_len, hidden_size)
        return self.fc(out[:, -1, :])      # Use only the last timestep's output for classification

class BiLSTMModel(nn.Module):
    """Bidirectional LSTM: processes the sequence both forward and backward,
    capturing both past and future context. Output size is 2x hidden_size
    because forward and backward hidden states are concatenated."""
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.fc   = nn.Linear(hidden_size * 2, num_classes)  # *2 for bidirectional concatenation

    def forward(self, x):
        # num_layers * 2 directions for both h0 and c0
        h0 = torch.zeros(self.lstm.num_layers * 2, x.size(0), self.lstm.hidden_size, device=x.device)
        c0 = torch.zeros_like(h0)
        out, _ = self.lstm(x, (h0, c0))   # out shape: (batch, seq_len, hidden_size * 2)
        return self.fc(out[:, -1, :])      # Last timestep contains both forward and backward info

class VanillaRNNModel(nn.Module):
    """Basic Elman RNN with tanh activation. Simplest recurrent architecture;
    prone to vanishing gradients on long sequences but serves as a baseline."""
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, nonlinearity='tanh', batch_first=True)
        self.fc  = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # RNN only has hidden state h0 (no cell state unlike LSTM)
        h0 = torch.zeros(self.rnn.num_layers, x.size(0), self.rnn.hidden_size, device=x.device)
        out, _ = self.rnn(x, h0)
        return self.fc(out[:, -1, :])

class LNNModel(nn.Module):
    """ReLU-based RNN used as a simplified proxy for Liquid Neural Networks (LNN).
    ReLU activation allows unbounded positive outputs, which can help with gradient
    flow but may cause exploding activations without careful initialization."""
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, nonlinearity='relu', batch_first=True)
        self.fc  = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.rnn.num_layers, x.size(0), self.rnn.hidden_size, device=x.device)
        out, _ = self.rnn(x, h0)
        return self.fc(out[:, -1, :])

# -----------------------------------------------------
# Training loop with Gaussian noise injection for robustness
# -----------------------------------------------------
def train_model(model, opt, loader, device, crit, noise_std=0.0):
    model.train()  # Enable training mode (activates dropout, batch norm updates, etc.)
    loss_sum = correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        # Inject Gaussian noise into inputs as a data augmentation / robustness technique.
        # This simulates noisy sensor data and acts as a regularizer.
        if noise_std > 0:
            xb = xb + torch.randn_like(xb) * noise_std
        opt.zero_grad()               # Clear accumulated gradients from previous batch
        preds = model(xb)             # Forward pass: produces class logits
        loss  = crit(preds, yb)       # Compute cross-entropy loss
        loss.backward()               # Backpropagation: compute gradients
        opt.step()                    # Update model weights using Adam
        loss_sum += loss.item() * xb.size(0)                # Accumulate weighted loss
        correct  += (preds.argmax(1) == yb).sum().item()    # Count correct predictions
        total    += xb.size(0)                              # Count total samples
    # Return average loss and accuracy over the entire epoch
    return loss_sum / total, correct / total

# -----------------------------------------------------
# Evaluation loop (no noise added)
# -----------------------------------------------------
def eval_model(model, loader, device, crit):
    model.eval()  # Disable training-specific behavior (dropout off, batch norm frozen)
    loss_sum = correct = total = 0
    with torch.no_grad():  # Disable gradient computation for faster inference and lower memory usage
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            loss  = crit(preds, yb)
            loss_sum += loss.item() * xb.size(0)
            correct  += (preds.argmax(1) == yb).sum().item()
            total    += xb.size(0)
    return loss_sum / total, correct / total

# -----------------------------------------------------
# Main routine: runs experiments across models and noise levels
# -----------------------------------------------------
if __name__ == '__main__':
    device = get_device()

    # Accept dataset name from command line or interactive prompt
    choice = sys.argv[1].strip().lower() if len(sys.argv) > 1 else input("Dataset: ").strip().lower()

    def run_experiment(X, y, label_suffix=""):
        """Runs the full training/evaluation pipeline for all model types and noise levels
        on a given dataset (X, y). Splits data into train/val/test, trains each model,
        applies early stopping, and reports final test accuracy."""
        input_size  = X.size(2)              # Number of features per timestep
        num_classes = len(torch.unique(y))   # Number of distinct class labels
        ds = SequenceDataset(X, y)
        total_samples = len(ds)
        # Split: 75% train, 10% validation (for early stopping), 15% test
        n_tr = int(0.75 * total_samples)
        n_val= int(0.10 * total_samples)
        n_te = total_samples - n_tr - n_val
        tr, val, te = random_split(ds, [n_tr, n_val, n_te])
        tr_lo  = DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True)   # Shuffle training data each epoch
        val_lo = DataLoader(val, batch_size=BATCH_SIZE)
        te_lo  = DataLoader(te, batch_size=BATCH_SIZE)

        # Iterate over all noise levels × all model architectures (full grid search)
        for sigma in NOISE_LEVELS:
            print(f"\n>>> Training with Gaussian noise σ={sigma} on {label_suffix}")
            for name, ModelClass in {'LSTM': LSTMModel, 'BiLSTM': BiLSTMModel, 'RNN': VanillaRNNModel, 'LNN': LNNModel}.items():
                print(f"\n=== Experiment: {name} | Dataset={label_suffix} | σ={sigma} ===")
                # Create model with hidden_size=64 (HIDDEN_SIZES[1]) and a single recurrent layer
                model = ModelClass(input_size, HIDDEN_SIZES[1], num_layers=1, num_classes=num_classes).to(device)
                # Adam optimizer with L2 weight decay for regularization
                opt   = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=L2_DECAY)
                # Halve learning rate if validation loss plateaus for 3 consecutive epochs
                sched = optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
                crit  = nn.CrossEntropyLoss()  # Standard loss for multi-class classification

                best_val_loss, wait = float('inf'), 0
                for ep in range(1, NUM_EPOCHS + 1):
                    tr_l, tr_a   = train_model(model, opt, tr_lo, device, crit, noise_std=sigma)
                    val_l, val_a = eval_model(model, val_lo, device, crit)
                    sched.step(val_l)  # Adjust LR based on validation loss

                    print(f"Epoch {ep:02d}/{NUM_EPOCHS} | Train Loss: {tr_l:.4f} | Train Acc: {tr_a*100:5.2f}% | Val Loss: {val_l:.4f} | Val Acc: {val_a*100:5.2f}%")

                    # Early stopping: save best model and stop if no improvement
                    if val_l < best_val_loss:
                        best_val_loss, wait = val_l, 0
                        torch.save(model.state_dict(), f'best_{name}_{label_suffix}_sigma{sigma}.pt')
                    else:
                        wait += 1
                        if wait >= PATIENCE:
                            print(f"--> Early stopping at epoch {ep:02d}\n")
                            break

                # Reload the best checkpoint (lowest val loss) and evaluate on held-out test set
                model.load_state_dict(torch.load(f'best_{name}_{label_suffix}_sigma{sigma}.pt'))
                te_l, te_a = eval_model(model, te_lo, device, crit)
                print(f"*** {name} Test (σ={sigma}) *** | Test Loss: {te_l:.4f} | Test Acc: {te_a*100:5.2f}%\n")

    # Dataset dispatch: load the chosen dataset and run the full experiment grid.
    # 'synthetic' runs multiple sample sizes to study how dataset size affects performance.
    if choice == 'synthetic':
        for ns in [20, 80, 100, 200, 1000, 5000]:
            X, y = load_synthetic(SEQ_LENGTH, input_size=4, num_classes=3, num_samples=ns)
            run_experiment(X, y, label_suffix=f"synthetic_{ns}")
    elif choice == 'iris':
        X, y = load_iris(IRIS_DIR)
        run_experiment(X, y, label_suffix="iris")
    elif choice == 'scene':
        X, y = load_arff(SCENE_ARFF)
        run_experiment(X, y, label_suffix="scene")
    elif choice == 'gesture':
        X, y = load_gesture(GESTURE_DIR, seq_length=SEQ_LENGTH)
        run_experiment(X, y, label_suffix="gesture")
    elif choice == 'hill-valley':
        X, y = load_arff(HILL_VALLEY_ARFF)
        run_experiment(X, y, label_suffix="hill_valley")
    elif choice == 'occupancy':
        X, y = load_occupancy(OCCUPANCY_DIR, seq_length=SEQ_LENGTH)
        run_experiment(X, y, label_suffix="occupancy")
    else:
        raise ValueError("Invalid dataset choice: choose from synthetic, iris, scene, gesture, hill-valley, occupancy")
