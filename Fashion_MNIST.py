import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os

digital_learning_rate = 0.01

const = 1.0  
forming_learning_rate_pos = 0.009537 * const
forming_learning_rate_neg = 0.01153 * const
forming_r2_pos = 0.993
forming_r2_neg = 0.945

epochs_num = 10
noise_std = 0.1  # Adjust this value to control noise intensity (0-0.5 recommended)
OUT_DIR = 'outputs/fashion_mnist'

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


# 1. Load Fashion MNIST dataset
fashion_mnist = tf.keras.datasets.fashion_mnist
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

print(f"Training set size: {x_train.shape}")  # (60000, 28, 28)
print(f"Test set size: {x_test.shape}")       # (10000, 28, 28)

# 2. Normalize data and add Gaussian noise
def normalize_and_add_gaussian_noise(x, noise_std=0.1):
    # Normalize to [0, 1]
    x = x / 255.0
    
    # Add Gaussian noise
    noise = np.random.normal(0, noise_std, x.shape)
    x = x + noise
    
    # Clip to [0, 1] to keep valid pixel range
    x = np.clip(x, 0, 1)
    
    return x

# Apply normalization and noise
x_train = normalize_and_add_gaussian_noise(x_train, noise_std=noise_std)
x_test = normalize_and_add_gaussian_noise(x_test, noise_std=noise_std)

# Or no noise
# x_train = x_train / 255.0
# x_test = x_test / 255.0

# Class names for Fashion MNIST
fashion_classes = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]


def train_fashion_model(learning_rate, learning_rate_negative=None, epochs=5, R2_pos=1, R2_neg=None):
    print(f"\nTraining set size: {x_train.shape}")  # (60000, 28, 28)
    print(f"Test set size: {x_test.shape}")         # (10000, 28, 28)

    # 3. Build neural network model
    model = Sequential([
        Input(shape=(28, 28)),        
        Flatten(),                            # Flatten 28x28 images into 784 pixels
        Dense(units=300, activation="relu"),  # First layer: 300 neurons
        Dense(units=10, activation="softmax") # Output layer: 10 classes (clothing types)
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
        epochs=epochs,             # Train for specified number of epochs
        validation_split=0.1,      # Use 10% of training data for validation
        verbose=1
    )

    # 6. Evaluate model
    print("\nEvaluating model on test set:")
    test_loss, test_accuracy = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {test_accuracy*100:.2f}%")

    return model, history, test_accuracy, untrained_accuracy


# Train models
model_after, history_after, test_accuracy_after, untrained_after = train_fashion_model(
    learning_rate=forming_learning_rate_pos, 
    learning_rate_negative=forming_learning_rate_neg, 
    epochs=epochs_num, 
    R2_pos=forming_r2_pos, 
    R2_neg=forming_r2_neg
)

model_digital, history_digital, test_accuracy_digital, untrained_digital = train_fashion_model(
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
plt.xticks(range(0, max_epochs + 1, 1))
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Validation Accuracy Comparison on Fashion MNIST', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/training_accuracy.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n=== Fashion MNIST Training Summary ===")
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
        # For consistent orientation: show as [rows x cols]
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
