# fraud_detection
Neural network approach to credit card fraud detection on a highly imbalanced dataset.

Dataset: Credit Card Fraud Detection (Kaggle)

This project explores a binary classification problem where fraudulent transactions make up only a small fraction of the data. To address the class imbalance, I applied:

- Class weights to emphasize minority (fraud) cases
- Threshold tuning to reduce false positives and improve detection performance (found that higher threshold values improved precision while still maintaining high recall)
