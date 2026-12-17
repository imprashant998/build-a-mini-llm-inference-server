"""
Build a Mini LLM Inference Server

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - stable_softmax
def stable_softmax(logits):
    # TODO: compute a numerically stable softmax over the last axis of logits.
    shifted_logits = logits - np.max(logits,axis = -1,keepdims = True)
    exp_shifted_logits = np.exp(shifted_logits)
    return exp_shifted_logits / np.sum(exp_shifted_logits, axis = -1, keepdims = True)

# Step 2 - apply_temperature
def apply_temperature(logits, temperature):
    # TODO: scale logits by 1 / temperature; if temperature <= 0, return logits unchanged (greedy).
    if temperature <= 0:
        return logits
    return logits/temperature

# Step 3 - top_k_filter
import numpy as np

def top_k_filter(logits, k):
    """Mask logits outside the top-k per row to -inf."""
    # TODO: keep only the k largest logits along the last axis, set the rest to -inf
    if k <=0 or k >= logits.shape[-1]:
        return logits.copy()
        # why copy() because, in numpy the tensors are passed by reference and we would not like the logits to be mutated in-place
    k_th_max = np.partition(logits, -k, axis = -1)[...,-k,None] # if we don't put None, we loose one dimension and that would make comparision fail
    mask = logits >= k_th_max
    return np.where(mask, logits, -np.inf)

