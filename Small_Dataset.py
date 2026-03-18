import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import seaborn as sns
import os
import pandas as pd
from sklearn.metrics import confusion_matrix

digital_learning_rate = 0.05

const = 5.0
forming_learning_rate_pos = 0.009537 * const
forming_learning_rate_neg = 0.01153 * const
forming_r2_pos = 0.993
forming_r2_neg = 0.945

epochs_num = 15
noise_std = 0.01
OUT_DIR = 'outputs/small_dataset'

# Simulate device noise by adding Gaussian noise to the learning rate
class DeviceNoisySGD(tf.keras.optimizers.SGD):
    def __init__(self, learning_rate=0.01, learning_rate_negative=None, 
                 target_r_squared_pos=0.5, target_r_squared_neg=None,
                 name="DeviceNoisySGD", **kwargs):
        super().__init__(learning_rate=learning_rate, name=name, **kwargs)
        self.learning_rate_negative = learning_rate_negative if learning_rate_negative is not None else learning_rate
        self.target_r_squared = target_r_squared_pos
        self.target_r_squared_negative = target_r_squared_neg if target_r_squared_neg is not None else target_r_squared_pos
    
    def _resource_apply_dense(self, grad, var):
        lr_positive = self._get_hyper("learning_rate")
        lr_negative = tf.convert_to_tensor(self.learning_rate_negative, dtype=tf.float32)
        positive_mask = tf.cast(grad < 0, grad.dtype)
        negative_mask = tf.cast(grad > 0, grad.dtype)
        effective_lr = positive_mask * lr_positive + negative_mask * lr_negative
        base_update = effective_lr * grad
        effective_r_squared = positive_mask * self.target_r_squared + negative_mask * self.target_r_squared_negative
        noise_std = tf.sqrt(1.0 - effective_r_squared) * tf.abs(base_update)
        noise = tf.random.normal(tf.shape(grad), mean=0.0, stddev=noise_std)
        noisy_update = base_update + noise
        var.assign_sub(noisy_update)


# 1. Load Small Dataset
print("Loading Small Dataset...")

# Try different small datasets from sklearn
try:
    # Try to load from a provided CSV file first
    csv_path = "small_dataset.csv"
    if os.path.exists(csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        X = df.drop(columns=['target', 'label']).values if 'target' in df.columns else df.iloc[:, :-1].values
        y = df['target'].values if 'target' in df.columns else df.iloc[:, -1].values
        print(f"Loaded from {csv_path}")
    else:
        # Use sklearn's small datasets (e.g., Wine, Digits)
        from sklearn.datasets import load_wine, load_digits
        
        # Load Wine dataset as example small dataset (178 samples, 13 features, 3 classes)
        data = load_wine()
        X, y = data.data, data.target
        print("Loaded Wine dataset as Small Dataset")
        print("Classes: Cultivar 1, Cultivar 2, Cultivar 3")
        
except Exception as e:
    print(f"Failed to load small dataset: {e}")
    print("Creating synthetic small dataset for demonstration...")
    
    np.random.seed(42)
    n_samples = 300
    n_features = 15
    n_classes = 3
    
    X = np.random.randn(n_samples, n_features) * 10 + np.random.randint(0, 50, (n_samples, n_features))
    y = np.random.randint(0, n_classes, n_samples)

# Convert to numeric if needed
if isinstance(y[0], str):
    unique_classes = np.unique(y)
    class_mapping = {cls: idx for idx, cls in enumerate(unique_classes)}
    y = np.array([class_mapping[label] for label in y])

print(f"Dataset shape: {X.shape}")
print(f"Features: {X.shape[1]}")
print(f"Classes: {len(np.unique(y))}")

# Split into train and test sets
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {x_train.shape}")
print(f"Test set size: {x_test.shape}")

# 2. Normalize data using StandardScaler
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

n_features = x_train.shape[1]
n_classes = len(np.unique(y))


def train_small_model(learning_rate, learning_rate_negative=None, epochs=5, R2_pos=1, R2_neg=None):
    print(f"\nTraining set size: {x_train.shape}")
    print(f"Test set size: {x_test.shape}")

    # 3. Build neural network model (smaller for small dataset)
    model = Sequential([
        Input(shape=(n_features,)),
        Dense(units=32, activation="relu"),
        Dense(units=16, activation="relu"),
        Dense(units=n_classes, activation="softmax")
    ])

    # 4. Compile model
    if learning_rate == digital_learning_rate:
        model.compile(
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            optimizer=tf.keras.optimizers.SGD(learning_rate=learning_rate),
            metrics=['accuracy']
        )
    else:
        model.compile(
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            optimizer=DeviceNoisySGD(
                learning_rate=learning_rate,           
                learning_rate_negative=learning_rate_negative,  
                target_r_squared_pos=R2_pos,
                target_r_squared_neg=R2_neg
            ),
            metrics=['accuracy']
        )

    # evaluate untrained model (epoch = 0)
    _, untrained_accuracy = model.evaluate(x_test, y_test, verbose=0)

    # 5. Train model
    print("\nStarting training...")
    history = model.fit(
        x_train, 
        y_train, 
        epochs=epochs,
        validation_split=0.2,
        verbose=1
    )

    # 6. Evaluate model
    print("\nEvaluating model on test set:")
    test_loss, test_accuracy = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {test_accuracy*100:.2f}%")

    return model, history, test_accuracy, untrained_accuracy


# Train models
model_after, history_after, test_accuracy_after, untrained_after = train_small_model(
    learning_rate=forming_learning_rate_pos, 
    learning_rate_negative=forming_learning_rate_neg, 
    epochs=epochs_num, 
    R2_pos=forming_r2_pos, 
    R2_neg=forming_r2_neg
)

model_digital, history_digital, test_accuracy_digital, untrained_digital = train_small_model(
    learning_rate=digital_learning_rate, 
    epochs=epochs_num
)


# Generate diagrams

# Plot training accuracy curves
def _get_val_acc(hist):
    for k in ('val_accuracy', 'val_acc', 'accuracy', 'acc'):
        if k in hist.history:
            return hist.history[k]
    return []

val_after = _get_val_acc(history_after)
val_digital = _get_val_acc(history_digital)

os.makedirs(OUT_DIR, exist_ok=True)
plt.figure(figsize=(10, 6))

max_epochs = max(len(val_after), len(val_digital), 1)

# Plot each run including an epoch=0 point for the untrained model
if len(val_after) > 0:
    xs = list(range(0, len(val_after) + 1))
    ys = [untrained_after * 100] + [v * 100 for v in val_after]
    plt.plot(xs, ys, '-o', label=f'Device (test {test_accuracy_after*100:.2f}%)')

if len(val_digital) > 0:
    xs = list(range(0, len(val_digital) + 1))
    ys = [untrained_digital * 100] + [v * 100 for v in val_digital]
    plt.plot(xs, ys, '-^', label=f'Digital (test {test_accuracy_digital*100:.2f}%)')

plt.xlim(0, max_epochs)
plt.ylim(0, 100)

# Adjust x-axis ticks based on epoch count
if max_epochs <= 20:
    plt.xticks(range(0, max_epochs + 1, 2))
elif max_epochs <= 50:
    plt.xticks(range(0, max_epochs + 1, 5))
else:
    plt.xticks(range(0, max_epochs + 1, 10))

plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Validation Accuracy Comparison on Wine Dataset', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/training_accuracy.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n=== Small Dataset Training Summary ===")
print(f"Device Model - Final validation: {val_after[-1]*100:.2f}%, Test: {test_accuracy_after*100:.2f}%")
print(f"Digital Model - Final validation: {val_digital[-1]*100:.2f}%, Test: {test_accuracy_digital*100:.2f}%")

# Save per-epoch validation accuracy to CSV
max_epochs = max(len(val_after), len(val_digital))
epochs_list = list(range(1, max_epochs + 1))
df_acc = pd.DataFrame({
    'epoch': epochs_list,
    'device_val_accuracy': val_after[:max_epochs],
    'digital_val_accuracy': val_digital[:max_epochs]
})
df_acc.to_csv(f"{OUT_DIR}/accuracy_per_epoch.csv", index=False)

# Weight visualizations and CSVs for each Dense layer
def _save_weight_heatmap(W, title, outfile):
    plt.figure(figsize=(9, 5))
    vmax = np.max(np.abs(W)) if W.size else 1.0
    plt.imshow(W, aspect='auto', cmap='viridis', vmin=-vmax, vmax=vmax)
    cbar = plt.colorbar()
    cbar.ax.tick_params(labelsize=14)
    plt.title(title, fontsize=18, fontweight='bold')
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()

def _save_weight_csv(W, outfile):
    pd.DataFrame(W).to_csv(outfile, index=False)

def save_model_weights(model, tag):
    dense_layers = [ly for ly in model.layers if isinstance(ly, Dense)]
    for idx, ly in enumerate(dense_layers, start=1):
        W, _b = ly.get_weights()
        title = f"{tag} Layer {idx} Weights"
        _save_weight_heatmap(W, title, f"{OUT_DIR}/{tag}_layer{idx}_heatmap.png")
        _save_weight_csv(W, f"{OUT_DIR}/{tag}_layer{idx}_weights.csv")

save_model_weights(model_after, tag='device')
save_model_weights(model_digital, tag='digital')

# Confusion matrices for device and digital models
def _save_confusion_matrix(model, x_te, y_te, outfile, title):
    y_pred = np.argmax(model.predict(x_te), axis=1)
    cm = confusion_matrix(y_te, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Reds',
        cbar_kws={'label': 'Count'},
        square=True,
        linewidths=0.8,
        linecolor='white',
        annot_kws={'size': 22, 'weight': 'bold', 'color': 'black'}
    )
    cbar = plt.gca().collections[0].colorbar
    cbar.ax.yaxis.label.set_size(22)
    cbar.ax.yaxis.label.set_weight('bold')
    cbar.ax.tick_params(labelsize=22)
    plt.xlabel('Predicted Label', fontsize=20, fontweight='bold')
    plt.ylabel('True Label', fontsize=20, fontweight='bold')
    plt.title(title, fontsize=22, fontweight='bold', pad=16)
    n = cm.shape[0]
    plt.xticks(np.arange(n) + 0.5, range(n), fontsize=22)
    plt.yticks(np.arange(n) + 0.5, range(n), fontsize=22, rotation=0)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()

_save_confusion_matrix(model_after, x_test, y_test, f"{OUT_DIR}/device_confusion_matrix.png", 'Device Confusion Matrix')
_save_confusion_matrix(model_digital, x_test, y_test, f"{OUT_DIR}/digital_confusion_matrix.png", 'Digital Confusion Matrix')
