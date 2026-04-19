import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import json

print("\n" + "="*80)
print("🎯 TRANSFER LEARNING TRAINING (EfficientNetB0)")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_DIR = 'dataset'
IMG_HEIGHT, IMG_WIDTH = 224, 224   # EfficientNetB0 standard input size
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15                 # Freeze base, train classifier head
EPOCHS_PHASE2 = 35                 # Unfreeze top layers, fine-tune
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

DISEASE_CLASSES = ['Acne', 'Carcinoma', 'Eczema', 'Keratosis', 'Milia', 'Rosacea']
NUM_CLASSES = len(DISEASE_CLASSES)

os.makedirs('models', exist_ok=True)
os.makedirs('training_logs', exist_ok=True)

print(f"\n📊 Configuration:")
print(f"   Image Size  : {IMG_HEIGHT}x{IMG_WIDTH}")
print(f"   Batch Size  : {BATCH_SIZE}")
print(f"   Phase 1     : {EPOCHS_PHASE1} epochs (frozen base)")
print(f"   Phase 2     : {EPOCHS_PHASE2} epochs (fine-tuning)")
print(f"   Base Model  : EfficientNetB0 (ImageNet weights)")

# ============================================================================
# DATA AUGMENTATION
# ============================================================================

print(f"\n🔄 Setting up data generators...")

# EfficientNetB0 expects pixel values in [0, 255] — preprocess_input handles it internally
# We still apply augmentation on raw [0,255] images
train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=False,
    shear_range=0.1,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=VALIDATION_SPLIT
)

val_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
    validation_split=VALIDATION_SPLIT
)

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    seed=RANDOM_SEED,
    shuffle=True
)

validation_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    seed=RANDOM_SEED,
    shuffle=False
)

print(f"   ✓ Training  : {train_generator.samples} images")
print(f"   ✓ Validation: {validation_generator.samples} images")

# ============================================================================
# CLASS WEIGHTS (handle any imbalance)
# ============================================================================

total = train_generator.samples
class_counts = np.bincount(train_generator.classes)
class_weights = {i: total / (NUM_CLASSES * count) for i, count in enumerate(class_counts)}
print(f"\n⚖️  Class weights computed: {class_weights}")

# ============================================================================
# BUILD MODEL — EfficientNetB0 + Custom Head
# ============================================================================

print(f"\n🧠 Building transfer learning model...")

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
)

# Phase 1: freeze entire base
base_model.trainable = False

inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

model = keras.Model(inputs, outputs)
print(f"✓ Model built")
print(f"   Total params     : {model.count_params():,}")
print(f"   Trainable params : {sum([tf.size(w).numpy() for w in model.trainable_weights]):,} (classifier head only)")

# ============================================================================
# PHASE 1 — Train classifier head only (base frozen)
# ============================================================================

print(f"\n" + "="*80)
print(f"🚀 PHASE 1: Training classifier head (base model frozen)")
print(f"="*80 + "\n")

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_phase1 = [
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint('models/best_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
]

history1 = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE,
    epochs=EPOCHS_PHASE1,
    callbacks=callbacks_phase1,
    class_weight=class_weights,
    verbose=1
)

val_loss1, val_acc1 = model.evaluate(validation_generator, verbose=0)
print(f"\n✅ Phase 1 done — Val Accuracy: {val_acc1*100:.2f}%")

# ============================================================================
# PHASE 2 — Fine-tune top layers of EfficientNetB0
# ============================================================================

print(f"\n" + "="*80)
print(f"🔧 PHASE 2: Fine-tuning top layers of EfficientNetB0")
print(f"="*80 + "\n")

# Unfreeze the top 30 layers of EfficientNetB0
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

trainable_count = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"   Unfreezing top 30 base layers")
print(f"   Trainable params now: {trainable_count:,}")

# Much lower LR for fine-tuning to avoid destroying pre-trained weights
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_phase2 = [
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=1),
    ModelCheckpoint('models/best_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=4, min_lr=1e-7, verbose=1)
]

# Reset generators for phase 2
train_generator.reset()
validation_generator.reset()

history2 = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE,
    epochs=EPOCHS_PHASE2,
    callbacks=callbacks_phase2,
    class_weight=class_weights,
    verbose=1
)

# ============================================================================
# FINAL EVALUATION
# ============================================================================

print(f"\n" + "="*80)
print("📊 FINAL EVALUATION")
print("="*80)

val_loss, val_accuracy = model.evaluate(validation_generator, verbose=0)
print(f"\n✓ Final Val Accuracy : {val_accuracy*100:.2f}%")
print(f"✓ Final Val Loss     : {val_loss:.4f}")

if val_accuracy >= 0.85:
    print(f"\n🎉 EXCELLENT! Accuracy ≥ 85%")
elif val_accuracy >= 0.75:
    print(f"\n✅ GOOD! Accuracy ≥ 75%")
elif val_accuracy >= 0.65:
    print(f"\n⚠️  OK. Accuracy ≥ 65% (can improve further)")
else:
    print(f"\n⚠️  Accuracy below 65% — consider more data or augmentation")

# ============================================================================
# SAVE MODEL
# ============================================================================

print(f"\n💾 SAVING MODEL")
print("="*80)

model.save('models/skin_model.h5')
print(f"✓ Saved: models/skin_model.h5")

model_info = {
    'classes': DISEASE_CLASSES,
    'image_size': [IMG_HEIGHT, IMG_WIDTH],
    'num_classes': NUM_CLASSES,
    'val_accuracy': float(val_accuracy),
    'val_loss': float(val_loss),
    'base_model': 'EfficientNetB0',
    'training_date': datetime.now().isoformat()
}

with open('models/model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)

print(f"✓ Saved: models/model_info.json")

# ============================================================================
# TRAINING VISUALIZATION
# ============================================================================

print(f"\n📈 Saving training graphs...")

# Combine both phases
acc  = history1.history['accuracy']      + history2.history['accuracy']
val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss = history1.history['loss']          + history2.history['loss']
val_loss_hist = history1.history['val_loss'] + history2.history['val_loss']

epochs_range = range(len(acc))
phase1_end = len(history1.history['accuracy'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(epochs_range, acc, 'b-o', linewidth=2, label='Train Accuracy', markersize=4)
ax1.plot(epochs_range, val_acc, 'r-s', linewidth=2, label='Val Accuracy', markersize=4)
ax1.axvline(x=phase1_end, color='gray', linestyle='--', label='Fine-tune start')
ax1.set_title('Model Accuracy (Both Phases)', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_ylim([0, 1])

ax2.plot(epochs_range, loss, 'b-o', linewidth=2, label='Train Loss', markersize=4)
ax2.plot(epochs_range, val_loss_hist, 'r-s', linewidth=2, label='Val Loss', markersize=4)
ax2.axvline(x=phase1_end, color='gray', linestyle='--', label='Fine-tune start')
ax2.set_title('Model Loss (Both Phases)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_logs/training_history.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: training_logs/training_history.png")

# ============================================================================
# DONE
# ============================================================================

print(f"\n" + "="*80)
print(f"✅ TRAINING COMPLETE!")
print(f"="*80)
print(f"\n📊 FINAL RESULTS:")
print(f"   Phase 1 Val Accuracy : {val_acc1*100:.2f}%")
print(f"   Final Val Accuracy   : {val_accuracy*100:.2f}%")
print(f"   Base Model           : EfficientNetB0 (ImageNet)")
print(f"\n📁 FILES SAVED:")
print(f"   ✓ models/skin_model.h5")
print(f"   ✓ models/best_model.h5")
print(f"   ✓ models/model_info.json")
print(f"   ✓ training_logs/training_history.png")
print(f"\n🔧 NEXT STEP: Run  python app.py")
print("="*80 + "\n")
