import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pandas as pd

digital_learning_rate = 0.01

forming_learning_rate_pos = 0.009537
forming_learning_rate_neg = 0.01153
forming_r2_pos = 0.993
forming_r2_neg = 0.945

#not used 
before_learning_rate_pos = 0.00817131
before_r2_pos = 0.9458

epochs_num = 15
noise_std = 0.1  # Adjust this value to control noise intensity (0-0.5 recommended)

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
        # Use stored learning_rate_negative directly as float, not via _get_hyper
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



# 1. Load MNIST dataset
with np.load('mnist.npz') as f:
    x_train, y_train = f['x_train'], f['y_train']
    x_test, y_test = f['x_test'], f['y_test']

# 2. Normalize data and add Gaussian blur noise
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
x_train_noisy = normalize_and_add_gaussian_noise(x_train, noise_std=noise_std)
x_test_noisy = normalize_and_add_gaussian_noise(x_test, noise_std=noise_std)

# Clean data (no noise)
x_train_clean = x_train / 255.0
x_test_clean = x_test / 255.0

def train_mnist_model(x_tr, y_tr, x_te, y_te, learning_rate, learning_rate_negative=None, epochs=5, R2_pos=1, R2_neg=None):
    print(f"Training set size: {x_tr.shape}")  # (60000, 28, 28)
    print(f"Test set size: {x_te.shape}")       # (10000, 28, 28)

    # 3. Build neural network model
    model = Sequential([
        Input(shape=(28, 28)),        
        Flatten(),                            # Flatten 28x28 images into 784 pixels
        Dense(units=300, activation="relu"),  # First layer: 300 neurons
        Dense(units=10, activation="softmax") # Output layer: 10 neurons (corresponding to digits 0-9)
    ])

    # 4. Compile model
    if learning_rate == digital_learning_rate:
        model.compile(
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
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
    _, untrained_accuracy = model.evaluate(x_te, y_te, verbose=0)

    # 5. Train model
    print("\nStarting training...")
    history = model.fit(
        x_tr, 
        y_tr, 
        epochs=epochs,             # Train for specified number of epochs
        validation_split=0.1  # Use 10% of training data for validation
    )

    # 6. Evaluate model
    print("\nEvaluating model on test set:")
    test_loss, test_accuracy = model.evaluate(x_te, y_te)
    print(f"Test accuracy: {test_accuracy*100:.2f}%")

    # 7. Save model
    # model.save('mnist_model.keras')

    return model, history, test_accuracy, untrained_accuracy

# Train 4 models: clean/noisy × device/digital
print("=" * 50)
print("Training on CLEAN data (no noise)")
print("=" * 50)
model_device_clean, history_device_clean, test_acc_device_clean, untrained_device_clean = train_mnist_model(
    x_train_clean, y_train, x_test_clean, y_test,
    learning_rate=forming_learning_rate_pos, 
    learning_rate_negative=forming_learning_rate_neg, 
    epochs=epochs_num, 
    R2_pos=forming_r2_pos, 
    R2_neg=forming_r2_neg
)

model_digital_clean, history_digital_clean, test_acc_digital_clean, untrained_digital_clean = train_mnist_model(
    x_train_clean, y_train, x_test_clean, y_test,
    learning_rate=digital_learning_rate, 
    epochs=epochs_num
)

print("\n" + "=" * 50)
print("Training on NOISY data")
print("=" * 50)
model_device_noisy, history_device_noisy, test_acc_device_noisy, untrained_device_noisy = train_mnist_model(
    x_train_noisy, y_train, x_test_noisy, y_test,
    learning_rate=forming_learning_rate_pos, 
    learning_rate_negative=forming_learning_rate_neg, 
    epochs=epochs_num, 
    R2_pos=forming_r2_pos, 
    R2_neg=forming_r2_neg
)

model_digital_noisy, history_digital_noisy, test_acc_digital_noisy, untrained_digital_noisy = train_mnist_model(
    x_train_noisy, y_train, x_test_noisy, y_test,
    learning_rate=digital_learning_rate, 
    epochs=epochs_num
)


"""
Generate and save two confusion matrices for the device model:
1) Clean input
2) Noisy input
"""

# Device on CLEAN input
y_pred_clean = model_device_clean.predict(x_test_clean)
y_pred_classes_clean = np.argmax(y_pred_clean, axis=1)
cm_clean = confusion_matrix(y_test, y_pred_classes_clean)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm_clean,
    annot=True,
    fmt='d',
    cmap='Reds',
    cbar_kws={'label': 'Count'},
    square=True,
    linewidths=0.8,
    linecolor='white',
    annot_kws={'size': 22, 'weight': 'bold', 'color': 'black'}
)
# Enlarge colorbar label and ticks
cbar_clean = plt.gca().collections[0].colorbar
cbar_clean.ax.yaxis.label.set_size(22)
cbar_clean.ax.yaxis.label.set_weight('bold')
cbar_clean.ax.tick_params(labelsize=22)
plt.xlabel('Predicted Label', fontsize=20, fontweight='bold')
plt.ylabel('True Label', fontsize=20, fontweight='bold')
plt.title('Device Confusion Matrix (Clean Input)', fontsize=22, fontweight='bold', pad=16)
plt.xticks(np.arange(10) + 0.5, range(10), fontsize=22)
plt.yticks(np.arange(10) + 0.5, range(10), fontsize=22, rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix_device_clean.png', dpi=300, bbox_inches='tight')
plt.show()

# Device on NOISY input
y_pred_noisy = model_device_noisy.predict(x_test_noisy)
y_pred_classes_noisy = np.argmax(y_pred_noisy, axis=1)
cm_noisy = confusion_matrix(y_test, y_pred_classes_noisy)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm_noisy,
    annot=True,
    fmt='d',
    cmap='Reds',
    cbar_kws={'label': 'Count'},
    square=True,
    linewidths=0.8,
    linecolor='white',
    annot_kws={'size': 22, 'weight': 'bold', 'color': 'black'}
)
# Enlarge colorbar label and ticks
cbar_noisy = plt.gca().collections[0].colorbar
cbar_noisy.ax.yaxis.label.set_size(22)
cbar_noisy.ax.yaxis.label.set_weight('bold')
cbar_noisy.ax.tick_params(labelsize=22)
plt.xlabel('Predicted Label', fontsize=20, fontweight='bold')
plt.ylabel('True Label', fontsize=20, fontweight='bold')
plt.title('Device Confusion Matrix (Noisy Input)', fontsize=22, fontweight='bold', pad=16)
plt.xticks(np.arange(10) + 0.5, range(10), fontsize=22)
plt.yticks(np.arange(10) + 0.5, range(10), fontsize=22, rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix_device_noisy.png', dpi=300, bbox_inches='tight')
plt.show()


# ---------------------------------------------
# Weight matrix visualizations (two layers × four models)
# Generates eight images:
# 1) device_clean_layer1.png  (Input → Hidden)
# 2) device_clean_layer2.png  (Hidden → Output)
# 3) device_noisy_layer1.png  (Input → Hidden)
# 4) device_noisy_layer2.png  (Hidden → Output)
# 5) digital_clean_layer1.png (Input → Hidden)
# 6) digital_clean_layer2.png (Hidden → Output)
# 7) digital_noisy_layer1.png (Input → Hidden)
# 8) digital_noisy_layer2.png (Hidden → Output)
# ---------------------------------------------

def save_model_weight_tables(model, tag):
    # Extract Dense layers (Flatten has no weights)
    dense_layers = [ly for ly in model.layers if isinstance(ly, Dense)]
    if len(dense_layers) < 2:
        print(f"Warning: expected 2 Dense layers, got {len(dense_layers)} for {tag}")
        return

    # Layer 1: Input(784) → Hidden(300)
    W1, _b1 = dense_layers[0].get_weights()
    # Layer 2: Hidden(300) → Output(10)
    W2, _b2 = dense_layers[1].get_weights()

    # Create combined figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 14), gridspec_kw={'height_ratios': [3, 1]})
    
    # Layer 1
    vmax1 = np.max(np.abs(W1.T)) if W1.T.size else 1.0
    im1 = ax1.imshow(W1.T, aspect='auto', cmap='viridis', vmin=-vmax1, vmax=vmax1)
    ax1.set_title('Layer 1 Weights (Input → Hidden)', fontsize=18, fontweight='bold')
    ax1.set_xlabel('Input Neurons', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Hidden Neurons', fontsize=16, fontweight='bold')
    ax1.set_xticks(np.linspace(0, 783, 9))
    ax1.set_xticklabels(['0', '100', '200', '300', '400', '500', '600', '700', '784'], fontsize=14)
    ax1.tick_params(axis='y', labelsize=14)
    cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.05, pad=0.02)
    cbar1.ax.tick_params(labelsize=14)
    
    # Layer 2
    vmax2 = np.max(np.abs(W2.T)) if W2.T.size else 1.0
    im2 = ax2.imshow(W2.T, aspect='auto', cmap='viridis', vmin=-vmax2, vmax=vmax2)
    ax2.set_title('Layer 2 Weights (Hidden → Output)', fontsize=18, fontweight='bold')
    ax2.set_xlabel('Hidden Neurons', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Output Neurons', fontsize=16, fontweight='bold')
    ax2.set_xticks(np.linspace(0, 299, 7))
    ax2.set_xticklabels(['0', '50', '100', '150', '200', '250', '300'], fontsize=14)
    ax2.set_yticks([0, 5])
    ax2.set_yticklabels(['0', '5'], fontsize=14)
    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.05, pad=0.02)
    cbar2.ax.tick_params(labelsize=14)

    
    plt.tight_layout()
    plt.savefig(f'{tag}_layers_combined.png', dpi=300, bbox_inches='tight')
    plt.close()


# Save four images for the two trained models
save_model_weight_tables(model_device_clean, tag='device_clean')
save_model_weight_tables(model_device_noisy, tag='device_noisy')
save_model_weight_tables(model_digital_clean, tag='digital_clean')
save_model_weight_tables(model_digital_noisy, tag='digital_noisy')



# # Accuracy curves and CSV saving are not needed now; keeping code below commented for later reuse.
# def _get_val_acc(hist):
#     for k in ('val_accuracy', 'val_acc', 'accuracy', 'acc'):
#         if k in hist.history:
#             return hist.history[k]
#     return []

# val_device_clean = _get_val_acc(history_device_clean)
# val_digital_clean = _get_val_acc(history_digital_clean)
# val_device_noisy = _get_val_acc(history_device_noisy)
# val_digital_noisy = _get_val_acc(history_digital_noisy)

# max_epochs = max(len(val_device_clean), len(val_digital_clean), 
#                  len(val_device_noisy), len(val_digital_noisy), 1)

# epochs_list = list(range(0, max_epochs + 1))
# data = {
#     'Epoch': epochs_list,
#     'Device_Clean': [untrained_device_clean] + list(val_device_clean) + [np.nan] * (max_epochs - len(val_device_clean)),
#     'Digital_Clean': [untrained_digital_clean] + list(val_digital_clean) + [np.nan] * (max_epochs - len(val_digital_clean)),
#     'Device_Noisy': [untrained_device_noisy] + list(val_device_noisy) + [np.nan] * (max_epochs - len(val_device_noisy)),
#     'Digital_Noisy': [untrained_digital_noisy] + list(val_digital_noisy) + [np.nan] * (max_epochs - len(val_digital_noisy))
# }
# pd.DataFrame(data).to_csv('training_accuracy_results.csv', index=False)
# print("\nSaved accuracy data to: training_accuracy_results.csv")

# plt.figure(figsize=(12, 7))
# if len(val_device_clean) > 0:
#     xs = list(range(0, len(val_device_clean) + 1))
#     ys = [untrained_device_clean] + list(val_device_clean)
#     plt.plot(xs, ys, '-o', label=f'Device Clean (test {test_acc_device_clean*100:.2f}%)', linewidth=2.5, markersize=8, color='#2E86AB')
# if len(val_digital_clean) > 0:
#     xs = list(range(0, len(val_digital_clean) + 1))
#     ys = [untrained_digital_clean] + list(val_digital_clean)
#     plt.plot(xs, ys, '-s', label=f'Digital Clean (test {test_acc_digital_clean*100:.2f}%)', linewidth=2.5, markersize=8, color='#A23B72')
# if len(val_device_noisy) > 0:
#     xs = list(range(0, len(val_device_noisy) + 1))
#     ys = [untrained_device_noisy] + list(val_device_noisy)
#     plt.plot(xs, ys, '--^', label=f'Device Noisy (test {test_acc_device_noisy*100:.2f}%)', linewidth=2.5, markersize=9, color='#2E86AB')
# if len(val_digital_noisy) > 0:
#     xs = list(range(0, len(val_digital_noisy) + 1))
#     ys = [untrained_digital_noisy] + list(val_digital_noisy)
#     plt.plot(xs, ys, '--D', label=f'Digital Noisy (test {test_acc_digital_noisy*100:.2f}%)', linewidth=2.5, markersize=7, color='#A23B72')
# plt.xlim(0, max_epochs)
# plt.ylim(0.8, 1)
# plt.xticks(range(0, max_epochs + 1, 1))
# plt.xlabel('Epoch', fontsize=13, fontweight='bold')
# plt.ylabel('Accuracy', fontsize=13, fontweight='bold')
# plt.title('Validation Accuracy Comparison: Clean vs Noisy Input', fontsize=15, fontweight='bold')
# plt.legend(fontsize=11, loc='lower right', framealpha=0.9)
# plt.grid(True, alpha=0.3, linestyle='--')
# plt.tight_layout()
# plt.savefig('combined_training_accuracy.png', dpi=300, bbox_inches='tight')
# plt.show()

