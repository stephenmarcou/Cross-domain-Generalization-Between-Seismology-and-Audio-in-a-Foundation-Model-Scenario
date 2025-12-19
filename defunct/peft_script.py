from peft import get_peft_model, LoraConfig, TaskType
from torch.utils.data import Dataset, DataLoader, Subset
import torchaudio
import seisbench.data as sbd
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Config
import os
import datetime
import random

SAVE_DIR = "/work/courses/dslab/team3/model_weights/E_complete"
os.makedirs(SAVE_DIR, exist_ok=True)

CHANNEL_INDEX = {"Z": 0, "N": 1, "E": 2}
CHANNEL = "E"
LR = 1e-4
BATCH_SIZE = 64
R = 64
LORA_ALPHA = 32
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


lora_config = LoraConfig(
    r=R,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.FEATURE_EXTRACTION,
)


def preprocess_function(trace, idx):
    """Normalize and select a single channel without resampling or added noise."""
    single_channel = trace[CHANNEL_INDEX[CHANNEL], :]

    x = torch.tensor(single_channel, dtype=torch.float32)

    eps = 1e-8
    x = x - x.mean()  # remove bias
    x = x / (x.abs().max() + eps)  # normalize with eps
    # only for testing purposes, no resampling in practice
    # x = torchaudio.transforms.Resample(orig_freq=100, new_freq=600)(x)
    y = torch.tensor(idx, dtype=torch.long)
    return x, y

class SeisbenchTorchDataset(Dataset):
    # class for lazy loading of seisbench datasets
    def __init__(self, seisbench_dataset, transform=None):
        self.dataset = seisbench_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        trace = self.dataset.get_waveforms(idx)
        if self.transform:
            x, y = self.transform(trace, idx)
        else:
            x, y = trace, idx
        return {"input_values": x, "labels": y}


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
        self.encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")

        embed_dim = self.encoder.config.hidden_size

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
        masked_latents, mask_indices = random_mask(latents,0.4)

        # Run decoder
        decoded = self.decoder(masked_latents)
        recon = self.proj(decoded)

        # Reconstruction loss only on masked patches
        loss = ((recon - latents) ** 2)[mask_indices].mean()

        return loss, recon



def test_train_peft(test_mode=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Training Channel: {CHANNEL}")


    model = Wav2Vec2MAEPEFT().to(device)
    model = get_peft_model(model, lora_config)

    for param in model.decoder.parameters():
                if not param.requires_grad:
                    param.requires_grad = True

    for param in model.proj.parameters():
                if not param.requires_grad:
                    param.requires_grad = True
    # optimizer (with weight decay)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=0.01,
    )

    # load datasets
    print("Loading SeisBench STEAD dataset...")
    data = sbd.STEAD(component_order="ZNE")
    mask = (data.metadata["trace_category"] == "earthquake_local")
    data.filter(mask)

    train_data = data.train()
    val_data = data.test()

    train_dataset = SeisbenchTorchDataset(train_data, transform=preprocess_function)
    val_dataset = SeisbenchTorchDataset(val_data, transform=preprocess_function)

    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)


    print(f"Starting training loop at time  {datetime.datetime.now()}...")
    model.print_trainable_parameters()

    best_loss = float("inf")
    for epoch in range(5):
        model.train()
        fraction = 0.001 if test_mode else 0.1
        train_loss = 0
        num_samples = int(len(train_dataset) * fraction)
        indices = random.sample(range(len(train_dataset)), num_samples)
        train_subset = Subset(train_dataset, indices)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
        print(len(train_loader), "train batches in this epoch.")
        ## Training Loop
        for batch_data in train_loader:
            batch = batch_data["input_values"].to(device)
            loss, _ = model(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss = train_loss / len(train_loader)

        val_loss = 0
        print(len(val_loader), "validation batches (all of validation each time).")
        model.eval()
        ## Validation Loop
        with torch.no_grad():
            for batch_data in val_loader:
                batch = batch_data["input_values"].to(device)

                loss, _ = model(batch)
                val_loss += loss.item()

        val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.7f} | Val Loss: {val_loss:.7f}| DT: {datetime.datetime.now()}", flush=True)


        if val_loss < best_loss:
            best_loss = val_loss
            print("Better model found, saving...")
            model.save_pretrained(SAVE_DIR)

    
    merged_model = model.merge_and_unload()
    merged_encoder = merged_model.encoder
    torch.save(merged_encoder.state_dict(), os.path.join(SAVE_DIR, f"{CHANNEL}_encoder_only_peft_merged.pt"))

    print("Training complete.")

if __name__ == "__main__":
    test_train_peft(False)