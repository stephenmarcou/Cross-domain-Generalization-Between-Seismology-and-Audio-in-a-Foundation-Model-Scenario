from peft import PeftModel
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Config

# saves making a class

def random_mask(latents, mask_prob=0.4):
    ## masking function on latent representations
    """
    latents: (B, T, C)
    Returns: masked_latents, mask_indices
    """
    B, T, C = latents.shape
    mask = torch.rand(B, T, device=latents.device) < mask_prob
    masked = latents.clone()
    masked[mask] = 0.0
    return masked, mask

class Wav2Vec2MAEPEFT(nn.Module):
    ### masked autoencoder with Wav2Vec2 encoder
    def __init__(self):
        ## Initialize the Wav2Vec2 MAE model
        super().__init__()

        # Load encoder-only Wav2Vec2
        config = Wav2Vec2Config()
        self.encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")

        embed_dim = config.hidden_size

        # Small transformer decoder for reconstruction
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=1024,
            batch_first=True
        )
        ## two layers
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=2)

        # q * w + b
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, input_values=None, **kwargs):
        # Get latent features from Wav2Vec2 encoder
        input_values = kwargs.get("input_ids", input_values)
        outputs = self.encoder(input_values=input_values)
        latents = outputs.last_hidden_state  # (B, T, C)

        # Mask default 0.4 probability
        masked_latents, mask_indices = random_mask(latents)

        # Run decoder
        decoded = self.decoder(masked_latents)
        recon = self.proj(decoded)

        # Reconstruction loss only on masked patches
        loss = ((recon - latents) ** 2)[mask_indices].mean()

        return loss, recon

# Setup and load fine-tuned PEFT model
model = Wav2Vec2MAEPEFT()
model = PeftModel.from_pretrained(model, "/Users/mabelwylie/Documents/EQ-AUDIO-DSL/model_weights/modelweights_N")
model.merge_and_unload()  # merge adapters (optional, recommended)

# Extract encoder only
encoder_only = model.encoder

# Save encoder
torch.save(encoder_only.state_dict(), "/Users/mabelwylie/Documents/EQ-AUDIO-DSL/model_weights/extracted/N_encoder_only_fixed.pt")

# Usage elsewhere:
# from transformers import Wav2Vec2Model
# model = Wav2Vec2Model.from_pretrained("/work/courses/dslab/team3/model_weights/encoder_only")


