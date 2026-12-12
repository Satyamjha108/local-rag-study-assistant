# Machine Learning Fundamentals

## Bias-Variance Tradeoff
Generalization error decomposes into bias squared, variance, and irreducible noise. High-bias models underfit training data, whereas high-variance models memorize noise and overfit. Regularization (L1 Lasso, L2 Ridge) and cross-validation balance this tradeoff.

## Gradient Descent & Optimization
Mini-batch SGD updates parameters using small batches of size 32-256. Adam combines momentum (first moment) with RMSProp (second moment) adaptive learning rates, making it the default optimizer for deep neural networks.

## Evaluation Metrics
For imbalanced binary classification, Accuracy is misleading. Precision measures true positives over predicted positives, Recall measures true positives over actual positives, and F1-Score is their harmonic mean. ROC-AUC and PR-AUC summarize threshold-independent ranking quality.
