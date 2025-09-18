#1.define the problem to be solved: detecting credit card fraud using tensorflow

#load necessary packages
import os
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Data preprocessing (your original approach)
df = pd.read_csv("creditcard.csv")
df.info()
df.describe()

# Imbalance of classes
legit, fraud = np.bincount(df['Class'])
total = fraud + legit
print('legit:', legit, '\n', 'Fraud:', fraud)
print('Fraud%:', (fraud/total)*100, '\n', 'Not Fraud%:', (legit/total)*100)

# Drop time and amount (your original approach)
df_clean = df.drop('Time', axis=1)

# Convert Amount to log scale
e = 0.001 
df_clean['Log Amount'] = np.log(df_clean.pop('Amount') + e)

# Splitting dataset
train_df, test_df = train_test_split(df_clean, test_size=0.2, random_state=42)
train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42)

train_labels = np.array(train_df.pop('Class')).reshape(-1, 1)
bool_train_labels = train_labels[:, 0] != 0
val_labels = np.array(val_df.pop('Class')).reshape(-1, 1)
test_labels = np.array(test_df.pop('Class')).reshape(-1, 1)

train_features = np.array(train_df)
val_features = np.array(val_df)
test_features = np.array(test_df)

# Normalize features
scaler = StandardScaler()
train_features = scaler.fit_transform(train_features)
val_features = scaler.transform(val_features)
test_features = scaler.transform(test_features)

# Class weights (your original calculation - this was actually fine)
weight_fraud = (1/fraud) * total / 2
weight_legit = (1/legit) * total / 2
class_weight = {0: weight_legit, 1: weight_fraud}
print("Class weights:", class_weight)

# FIX 1: Corrected bias initialization
initial_bias = np.log(fraud / legit) 

# model architecture
model = keras.Sequential([
    keras.layers.Dense(
        500, activation="relu", input_shape=(train_features.shape[-1],)
    ),
    # no input shape in second layer
    keras.layers.Dense(500, activation="relu"),  
    keras.layers.Dropout(0.2),
    keras.layers.Dense(1, activation="sigmoid", 
                      bias_initializer=keras.initializers.Constant(initial_bias)),
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.BinaryCrossentropy(),
    metrics=[
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc"),
        keras.metrics.AUC(name="prc", curve='PR'),
        keras.metrics.TruePositives(name='tp'),
        keras.metrics.FalsePositives(name='fp'),
        keras.metrics.TrueNegatives(name='tn'),
        keras.metrics.FalseNegatives(name='fn'),
        keras.metrics.BinaryAccuracy(name='accuracy'),
    ]
)

model.summary()

#hyperparams
b_s = 2048 
ep = 50     

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_prc", 
    verbose=1, 
    patience=10, 
    mode="max", 
    restore_best_weights=True
)

lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_prc',
    factor=0.5,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

training_history = model.fit(
    train_features,
    train_labels,
    batch_size=b_s,
    epochs=ep,
    callbacks=[early_stopping, lr_scheduler],
    validation_data=(val_features, val_labels),
    class_weight=class_weight,
)

#classifiction thresholds-adjust based on number of false positives predicted
ct=0.75


# Predictions
train_predictions = model.predict(train_features, batch_size=b_s)
test_predictions = model.predict(test_features, batch_size=b_s)

# Convert probabilities to binary predictions using threshold
train_pred_binary = (train_predictions > ct).astype(int)
test_pred_binary = (test_predictions > ct).astype(int)

# Evaluation with adjustable threshold
print("\n=== MODEL PERFORMANCE ===")
print(f"Classification Threshold: {ct}")
print(f"Training set - Fraud predictions (>{ct}): {train_pred_binary.sum()}")
print(f"Training set - Actual fraud: {train_labels.sum()}")
print(f"Test set - Fraud predictions (>{ct}): {test_pred_binary.sum()}")
print(f"Test set - Actual fraud: {test_labels.sum()}")

# Evaluation
print("\n=== MODEL PERFORMANCE ===")
print(f"Training set - Fraud predictions (>0.5): {(train_predictions > 0.5).sum()}")
print(f"Training set - Actual fraud: {train_labels.sum()}")
print(f"Test set - Fraud predictions (>0.5): {(test_predictions > 0.5).sum()}")
print(f"Test set - Actual fraud: {test_labels.sum()}")

predictions_df = pd.DataFrame({
    "Prediction": train_predictions.ravel(), 
    "Label": train_labels.ravel()
})

print(f"\nPredictions by class:")
print(predictions_df.groupby('Label')['Prediction'].describe())

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
import matplotlib.pyplot as plt


print("=== FRAUD DETECTION MODEL EVALUATION ===\n")

# Get validation predictions
val_predictions = model.predict(val_features, batch_size=b_s)
val_pred_binary = (val_predictions > ct).astype(int)

# Calculate training confusion matrix from actual predictions
train_cm = confusion_matrix(train_labels.ravel(), train_pred_binary.ravel())
train_tn, train_fp, train_fn, train_tp = train_cm.ravel()
train_total = train_tp + train_fp + train_tn + train_fn
train_fraud_actual = train_tp + train_fn

# Calculate validation confusion matrix from actual predictions  
val_cm = confusion_matrix(val_labels.ravel(), val_pred_binary.ravel())
val_tn, val_fp, val_fn, val_tp = val_cm.ravel()
val_total = val_tp + val_fp + val_tn + val_fn
val_fraud_actual = val_tp + val_fn

print("=== TRAINING SET PERFORMANCE ===")
print(f"Total samples: {train_total:,}")
print(f"Actual fraud cases: {train_fraud_actual} ({train_fraud_actual/train_total*100:.3f}%)")
print(f"Predicted fraud cases: {train_tp + train_fp}")
print()
print("Confusion Matrix:")
print(f"                 Predicted")
print(f"Actual     Legit    Fraud")
print(f"Legit   {train_tn:7,} {train_fp:7,}")
print(f"Fraud   {train_fn:7,} {train_tp:7,}")
print()

train_precision = train_tp / (train_tp + train_fp)
train_recall = train_tp / (train_tp + train_fn)
train_f1 = 2 * (train_precision * train_recall) / (train_precision + train_recall)
train_accuracy = (train_tp + train_tn) / train_total

print(f"Precision: {train_precision:.3f} ({train_tp}/{train_tp + train_fp})")
print(f"Recall:    {train_recall:.3f} ({train_tp}/{train_tp + train_fn})")
print(f"F1-Score:  {train_f1:.3f}")
print(f"Accuracy:  {train_accuracy:.4f}")

print(f"\n=== VALIDATION SET PERFORMANCE ===")
print(f"Total samples: {val_total:,}")
print(f"Actual fraud cases: {val_fraud_actual} ({val_fraud_actual/val_total*100:.3f}%)")
print(f"Predicted fraud cases: {val_tp + val_fp}")
print()
print("Confusion Matrix:")
print(f"                 Predicted")
print(f"Actual     Legit    Fraud")
print(f"Legit   {val_tn:7,} {val_fp:7,}")
print(f"Fraud   {val_fn:7,} {val_tp:7,}")
print()

val_precision = val_tp / (val_tp + val_fp)
val_recall = val_tp / (val_tp + val_fn)
val_f1 = 2 * (val_precision * val_recall) / (val_precision + val_recall)
val_accuracy = (val_tp + val_tn) / val_total

print(f"Precision: {val_precision:.3f} ({val_tp}/{val_tp + val_fp})")
print(f"Recall:    {val_recall:.3f} ({val_tp}/{val_tp + val_fn})")
print(f"F1-Score:  {val_f1:.3f}")
print(f"Accuracy:  {val_accuracy:.4f}")

#at threshold 0.75:reduced by 64%. From 168 to 61 legitimate transactions flagged per 45k. Still catching 55/64 fraud cases (85.9%)