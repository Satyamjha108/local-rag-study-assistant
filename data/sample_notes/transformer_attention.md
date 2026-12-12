# Transformer Attention & Scaling

## Scaled Dot-Product Attention
Given queries Q, keys K, and values V of dimension d_k, attention weights are computed as:
Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V.
Dividing by sqrt(d_k) prevents dot products from growing large in magnitude and pushing softmax into regions with vanishing gradients.

## Multi-Head Attention & KV Cache
Multi-head attention projects Q, K, V into h subspaces so the model attends to syntactic and semantic relationships simultaneously. During autoregressive decoding, caching past K and V tensors reduces per-token complexity from O(n^2) to O(n).
