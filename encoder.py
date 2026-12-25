import torch
import torch.nn as nn
# Basic model settings
d_model= 64
n_heads= 4
d_ff= 128
n_layers= 2
vocab_size= 1000
max_seq_len= 32
n_classes= 10


# Small Transformer Encoder model
class SmallTransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Token embeddings
        self.token_emb= nn.Embedding(vocab_size,d_model)

        # Position embeddings
        self.pos_emb= nn.Embedding(max_seq_len,d_model)

        # One encoder layer
        layer= nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            batch_first=True,
            norm_first=False
        )
        # Stack of encoder layers
        self.encoder= nn.TransformerEncoder(
            layer,
            num_layers=n_layers
        )
        # Final output layer
        self.fc_out= nn.Linear(d_model,n_classes)

    def forward(self, x):
        # Create position numbers
        positions= torch.arange(x.size(1),device=x.device)
        # Add token and position embeddings
        h= self.token_emb(x)+self.pos_emb(positions)
        # Pass through transformer encoder
        h= self.encoder(h)
        # Use first token for classification
        out= self.fc_out(h[:,0,:])
        return out


# Create model
model= SmallTransformerEncoder()

# Print all parameters
for name, param in model.named_parameters():
    print(name,tuple(param.shape),"numel =",param.numel())

# Print total number of parameters
total= sum(p.numel() for p in model.parameters())
print("Number of parameters:",total)