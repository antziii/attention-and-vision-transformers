import numpy as np
import json
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path

# Sentences
eng_words = ["Maria","isn't","here"]
gr_words = ["Δεν","είναι","εδώ","η","Μαρία"]

folder = "part_1_matrices"
if Path(folder).is_dir():
    # Load files
    E = np.load(folder + "/E.npy")

    Wq_self = np.load(folder + "/W_Q_self.npy")
    Wk_self = np.load(folder + "/W_K_self.npy")
    Wv_self = np.load(folder + "/W_V_self.npy")
    Wq_cross = np.load(folder + "/W_Q_cross.npy")
    Wk_cross = np.load(folder + "/W_K_cross.npy")
    Wv_cross = np.load(folder + "/W_V_cross.npy")

    with open(folder + "/vocab.json", "r", encoding="utf-8") as file:
        vocab = json.load(file)

else:
    print("DEMO: synthetic embeddings and projections (seed 42).")
    rng = np.random.default_rng(42)
    vocab = {word: i for i, word in enumerate(eng_words + gr_words)}
    E = rng.standard_normal((len(vocab), 8))
    Wq_self, Wk_self, Wv_self, Wq_cross, Wk_cross, Wv_cross = rng.normal(
        scale=1 / np.sqrt(8), size=(6, 8, 8)
    )

# Convert words to numbers
eng_ids = [vocab[word] for word in eng_words]
gr_ids = [vocab[word] for word in gr_words]

# Get embeddings
eng = E[eng_ids]
gr = E[gr_ids]
print("English sentence shape:", eng.shape)
print("Greek sentence shape:", gr.shape)

# Softmax per row
def softmax(x):
    x= x-np.max(x,axis=1,keepdims=True)
    e= np.exp(x)
    return e/np.sum(e,axis=1,keepdims=True)

# Attention function
def scaled_dot_product_attention(Q, K, V):
    dk = K.shape[1]
    scores = Q @ K.T
    scores = scores / np.sqrt(dk)
    A = softmax(scores)
    Y = A @ V
    return A, Y
# Self-attention
q1 = eng @ Wq_self
k1 = eng @ Wk_self
v1 = eng @ Wv_self

a1, y1 = scaled_dot_product_attention(q1, k1, v1)

print("Self attention")
print("q:", q1.shape)
print("k:", k1.shape)
print("v:", v1.shape)
print("a:", a1.shape)
print("y:", y1.shape)


# Cross-attention
q2 = gr @ Wq_cross
k2 = eng @ Wk_cross
v2 = eng @ Wv_cross

a2, y2 = scaled_dot_product_attention(q2, k2, v2)

print("Cross attention")
print("q:", q2.shape)
print("k:", k2.shape)
print("v:", v2.shape)
print("a:", a2.shape)
print("y:", y2.shape)


# Check result with PyTorch
def torch_check(q, k, v, y_numpy):
    dk = k.shape[1]

    q_t = torch.tensor(q, dtype=torch.float32)
    k_t = torch.tensor(k, dtype=torch.float32)
    v_t = torch.tensor(v, dtype=torch.float32)
    y_torch= F.scaled_dot_product_attention(
        q_t,k_t,v_t, scale=1.0/np.sqrt(dk)
    )
    return np.allclose(y_numpy,y_torch.numpy(), atol=1e-5)

check1 = torch_check(q1, k1, v1, y1)
check2 = torch_check(q2, k2, v2, y2)
print("Self same as PyTorch:", check1)
print("Cross same as PyTorch:", check2)

#function for attention heatmap
def show_heatmap(a,x_words,y_words,title,filename):
    plt.figure()
    plt.imshow(a)

    plt.xticks(range(len(x_words)), x_words)
    plt.yticks(range(len(y_words)), y_words)

    plt.colorbar()
    plt.title(title)
    plt.xlabel("Keys")
    plt.ylabel("Queries")

    plt.savefig(filename, bbox_inches="tight")
    plt.show()

# Heatmap for self-attention
show_heatmap(
    a1,
    eng_words,
    eng_words,
    "Self-attention",
    "self_attention.png"
)

# Heatmap for cross-attention
show_heatmap(
    a2,
    eng_words,
    gr_words,
    "Cross-attention",
    "cross_attention.png"
)

# Attention without scaling
def attention_no_scale(q, k, v):
    scores= q @ k.T
    a= softmax(scores)
    y= a @ v
    return a,y

# Self-attention without scaling
a1_no,y1_no= attention_no_scale(q1,k1,v1)

# Cross-attention without scaling
a2_no,y2_no= attention_no_scale(q2,k2,v2)

print("Self-attention without scale:")
print(np.round(a1_no,3))

print("Cross attention without scale:")
print(np.round(a2_no,3))

# Heatmap for self-attention without scaling
show_heatmap(
    a1_no,
    eng_words,
    eng_words,
    "Self-attention without scale",
    "self_attention_no_scale.png"
)

# Heatmap for cross-attention without scaling
show_heatmap(
    a2_no,
    eng_words,
    gr_words,
    "Cross-attention without scale",
    "cross_attention_no_scale.png"
)
