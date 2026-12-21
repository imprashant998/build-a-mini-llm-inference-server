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

# Step 4 - top_p_filter
def top_p_filter(logits, p):
    # TODO: keep smallest set of tokens whose cumulative prob >= p, mask the rest to -inf.
    # convert to softmax
    shifted_logits = logits - np.max(logits, axis = -1, keepdims = True)
    exp_shifted_logits = np.exp(shifted_logits)
    probs = exp_shifted_logits/np.sum(exp_shifted_logits, axis = -1, keepdims = True)

    sorted_index = np.argsort(-probs, axis = -1) # we get the descending order of the vocab index
    sorted_probs = np.take_along_axis(probs, sorted_index, axis = -1) # I mean, we could have rudementally, sorted probs, but that is a waste of compute, given that we have argsort
                                                                        # hence, better to use np.tak_along_axis
    cummulative_probs = np.cumsum(sorted_probs, axis = -1)
    # we can drop the terms after the cum sum exceeds p
    
    sorted_keep = np.ones_like(sorted_probs, dtype = bool)
    sorted_keep[...,1:] = cummulative_probs[...,:-1] < p # not <= because, we strictly need to be within p

    # Scatter mask back to original vocab order and mask logits to -inf
    keep_mask = np.zeros_like(probs, dtype=bool)
    np.put_along_axis(keep_mask, sorted_index, sorted_keep, axis=-1)
    return np.where(keep_mask, logits, -np.inf)

# Step 5 - sample_from_probs
def sample_from_probs(probs, rng):
    # TODO: draw a single token id from the categorical distribution probs using rng
    choice = rng.choice(len(probs),p=probs)
    return int(choice)

# Step 6 - greedy_select
def greedy_select(logits):
    # TODO: return the index of the maximum logit (ties -> lowest index).
    return np.argmax(logits,axis = -1)

# Step 7 - build_vocab
def build_vocab(corpus, special_tokens):
    # TODO: build a character-level vocab; specials get the lowest ids, then sorted unique chars.
    unique_char = sorted(set(''.join(corpus)))
    id_to_token = special_tokens + unique_char
    # the id is the index of the list and we can get the token in O(1) lookup; simple !!
    # need a dict for token_to_id
    token_to_id = {token:i for i,token in enumerate(id_to_token)}
    return {'token_to_id':token_to_id,
            'id_to_token':id_to_token}

# Step 8 - encode_prompt
def encode_prompt(text, vocab, add_bos=True):
    # TODO: encode text into token ids using vocab, optionally prepending <bos>.
    token_to_id = vocab['token_to_id']
    encoded = [token_to_id['<bos>']] if add_bos else []
    for token in text:
        if token not in token_to_id:
            token_id = token_to_id['<unk>']
        else:
            token_id = token_to_id[token]
        encoded.append(token_id)
    return encoded

# Step 9 - decode_tokens
def decode_tokens(token_ids, vocab, skip_special=True):
    # TODO: convert token ids back into a string using vocab['id_to_token'], optionally skipping specials.
    id_to_token = vocab['id_to_token']
    decoded = ""
    for token_id in token_ids:
        token = id_to_token[token_id]
        if skip_special and len(token)>=2 and token[0] == '<' and token[-1] == '>':
            continue
        else:
            decoded += token
    return decoded

# Step 10 - embed_tokens
import numpy as np

def embed_tokens(token_ids, embedding_matrix):
    # TODO: return the (T, D) embedding rows for each token id in token_ids
    token_ids = np.asarray(token_ids,dtype = int) # (T,)
    # embedding_matrix is (V,D), each row i represent a vocabulary for token id i 
    token_embeddings = embedding_matrix[token_ids] # T,D
    return token_embeddings

# Step 11 - linear_projection
def linear_projection(x, weight, bias=None):
    # TODO: Apply y = x @ weight + bias, with bias optional and broadcasting over leading axes.

    return x @ weight + bias if bias is not None else x @ weight

# Step 12 - init_kv_cache
import numpy as np

def init_kv_cache(max_seq_len, d_model):
    # TODO: allocate empty K and V buffers and a length counter for a single sequence
    K = np.zeros((max_seq_len, d_model), dtype = np.float32)
    V = np.zeros((max_seq_len, d_model), dtype = np.float32)
    cache = dict()
    length = 0
    cache['K'] = K 
    cache['V'] = V
    cache['length'] = length
    return cache

# Step 13 - append_kv
import numpy as np

def append_kv(cache, k_new, v_new):
    # TODO: write k_new and v_new into the cache starting at cache['length'] and bump length.
    L = cache['length']
    t = k_new.shape[0]
    # Do not allocate a new K/V array via np.concatenate -- that defeats the purpose of preallocation and is much slower.
    # hence, we pre-allocated the maximum KV caches up-front in init_kv_cache(max_seq_len, d_model)
    cache['K'][L:L+t] = k_new
    cache['V'][L:L+t] = v_new
    cache['length'] = L + t
    # t is the "prompt length" during pre-fill ; which is why it is cheaper; compute bound
    # t is 1 during decode; expensive, as it becomes memory-bandwidth bound
    return cache

# Step 14 - causal_attention
import numpy as np

def causal_attention(q, k, v, is_causal=True):
    # TODO: scaled dot-product attention with optional causal mask, returns (Tq, D)
    d = q.shape[-1]
    score = q @ k.mT / (np.sqrt(d)) # .mT for batch matrix transpose, equivalent to .transpose(-1,2) in pytorch
    # score is of shape (Tq , Tk) , for chunked pre-fill or decode only, it is no longer a square matrix, like it is for training
    # so, we need to design the mask using offset, k = 1 + (Tk - Tq)
    mask = np.triu(
        np.ones( (score.shape[-2],score.shape[-1]) , dtype = bool),
        k = 1 + k.shape[-2] - q.shape[-2]
    ) # this mask will help to set -np.inf to the upper triangular positions in score
    if is_causal:
        score[mask] = -np.inf
    return stable_softmax(score) @ v

# Step 15 - model_prefill
def model_prefill(token_ids, params):
    # TODO: embed tokens, project Q/K/V, fill the KV cache, run causal attention, return last-position logits.
    # params refers to the model having weights Wq, Wk, Wv, embeddings
    Wq = params['Wq']
    Wk = params['Wk']
    Wv = params['Wv']
    embeddings = params['embedding']
    D = embeddings.shape[-1]
    max_seq_len = params['max_seq_len']


    x = embed_tokens(token_ids, embeddings)
    Q, K, V = linear_projection(x,Wq) , linear_projection(x,Wk), linear_projection(x,Wv)
    cache = init_kv_cache(max_seq_len, D)
    cache = append_kv(cache, K, V) 
    attention = causal_attention(Q, K, V) # T,D
    Wo = params['Wo'] # in each attention block to mix the information coming out of attention ; mixing happens in the attention formula, but that happens between each token
    # with Wo , we are lettign the dimensions to interact with each other. 
    W_out = params['W_out'] # the the very end of the network
    head =  linear_projection(attention, Wo)
    logits = linear_projection(head[-1] , W_out)
    return logits, cache

# Step 16 - model_decode_step
def model_decode_step(token_id, cache, params):
    """Advance generation by one token using the existing KV cache."""
    # TODO: advance generation by one token using the existing KV cache and return next-token logits
    # first thing first, token_id is a single fucking token (1,)
    # get the embeddings
    token_id = np.atleast_1d(token_id)
    x = embed_tokens(token_id, params['embedding']) # (1,D)
    q = linear_projection(x, params['Wq']) # (1,D)
    k_new = linear_projection(x, params['Wk']) # (1,D)
    v_new = linear_projection(x, params['Wv']) # (1,D)

    # to get attention, we need the old K,V as well
    cache = append_kv(cache, k_new, v_new)
    length = cache['length']
    # once, cache is updated , compute the attention
    A = causal_attention(q, cache['K'][:length], cache['V'][:length]) # the computation itself shall happen all over again , sciling to :length is important because cache is pre-allcated
                                                                    # (1,D) (length, D).T  (length, D) --> (1,D) 
    H = linear_projection(A, params['Wo']) #  1,D
    logits = linear_projection(H, params['W_out']) # (1,D) (D,V) --> (1,V)
    return logits[0], cache # (V,) cache

# Step 17 - blocks_needed
def blocks_needed(num_tokens, block_size):
    # TODO: return the number of fixed-size blocks needed to store num_tokens tokens.
    blocks_needed = (num_tokens + block_size - 1) // block_size
    return blocks_needed

# Step 18 - init_block_allocator
def init_block_allocator(num_blocks, block_size, d_model):
    # TODO: build the paged KV allocator dict with K_blocks, V_blocks, free_list, seq_tables, and config.
    K_blocks = np.zeros((num_blocks,block_size,d_model), dtype = np.float32)
    V_blocks = np.zeros((num_blocks,block_size,d_model), dtype = np.float32)

    # unused page indices
    free_list = list(range(num_blocks)) # as we use the list, we can simply pop from the 
    seq_tables = dict()
    return {
        'K_blocks':K_blocks,
        'V_blocks':V_blocks,
        'free_list':free_list,
        'seq_tables':seq_tables,
        'num_blocks':num_blocks,
        'block_size':block_size,
        'd_model':d_model
    }

# Step 19 - allocate_block
def allocate_block(allocator, seq_id):
    # TODO: pop one free block id and append it to allocator['seq_tables'][seq_id]; raise RuntimeError if OOM.
    if len(allocator['free_list']) == 0:
        raise RuntimeError("Out of memory !! Please re-schedule")
    block_id = allocator['free_list'].pop()
    if seq_id not in allocator['seq_tables']:
        allocator['seq_tables'][seq_id] = []
    allocator['seq_tables'][seq_id].append(block_id)
    return block_id

