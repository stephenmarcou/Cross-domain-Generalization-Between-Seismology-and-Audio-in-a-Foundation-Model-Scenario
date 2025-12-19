import os
import sys
import random
import inspect
import types
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

import seisbench.data as sbd
from transformers import Wav2Vec2Model
from peft import get_peft_model, LoraConfig, TaskType

# -------------------------
# COMMAND-LINE CHANNEL
# -------------------------
if len(sys.argv) != 2 or sys.argv[1] not in ["E", "N", "Z"]:
    print("Usage: python train_mae_fixed2.py [E|N|Z]")
    sys.exit(1)

CHANNEL = sys.argv[1]
CHANNEL_INDEX = {"Z": 0, "N": 1, "E": 2}

# -------------------------
# CONSTANTS
# -------------------------
SAVE_DIR = "/work/courses/dslab/team3/model_weights/unfrozen"
os.makedirs(SAVE_DIR, exist_ok=True)

LR = 1e-4
BATCH_SIZE = 64
R = 64
LORA_ALPHA = 32

torch.manual_seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# -------------------------
# LORA CONFIG (valid args only)
# -------------------------
lora_config = LoraConfig(
    r=R,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.FEATURE_EXTRACTION,
)

# -------------------------
# PREPROCESSING
# -------------------------
def preprocess(trace, idx):
    x = torch.tensor(trace[CHANNEL_INDEX[CHANNEL]], dtype=torch.float32)
    x = x - x.mean()
    x = x / (x.abs().max() + 1e-8)
    y = torch.tensor(idx, dtype=torch.long)
    return x, y

class SeisbenchTorchDataset(Dataset):
    def __init__(self, sb_dataset):
        self.dataset = sb_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        trace = self.dataset.get_waveforms(idx)
        x, y = preprocess(trace, idx)
        return {"input_values": x, "labels": y}

# -------------------------
# MAE MODEL (encoder passed in)
# -------------------------
class Wav2Vec2MAE(nn.Module):
    def __init__(self, encoder, unfreeze_feature_encoder=True):
        super().__init__()
        #self.encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.encoder = encoder

        # Unfreeze CNN feature extractor
        if unfreeze_feature_encoder:
            for param in self.encoder.feature_extractor.parameters():
                param.requires_grad = True
            # Also unfreeze feature projection layer
            for param in self.encoder.feature_projection.parameters():
                param.requires_grad = True
        
        embed_dim = self.encoder.config.hidden_size
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=1024,
            batch_first=True
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=2)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, input_values):
        # Wav2Vec2 expects raw audio shaped (B, T)
        outputs = self.encoder(input_values=input_values)
        latents = outputs.last_hidden_state  # (B, T, C)

        B, T, C = latents.shape
        mask = torch.rand(B, T, device=latents.device) < 0.4

        masked_latents = latents.clone()
        masked_latents[mask] = 0.0

        decoded = self.decoder(masked_latents)
        recon = self.proj(decoded)

        loss = ((recon - latents) ** 2)[mask].mean()
        return loss, recon

# -------------------------
# Robust monkey-patch: map input_ids -> input_values and filter kwargs
# -------------------------
def patch_wav2vec_forward_accept_input_ids_and_filter(model: Wav2Vec2Model):
    """
    Wraps model.forward to:
      - map 'input_ids' -> 'input_values' when present
      - filter kwargs to only those accepted by the original forward signature
    This prevents TypeError when wrappers pass unexpected kwargs.
    """
    orig_forward = model.forward
    sig = inspect.signature(orig_forward)
    allowed_kw = set(sig.parameters.keys())

    def forward_wrapper(self, *args, **kwargs):
        # map input_ids -> input_values
        if "input_ids" in kwargs and "input_values" not in kwargs:
            kwargs["input_values"] = kwargs.pop("input_ids")

        # filter kwargs to only allowed parameter names
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in allowed_kw}

        # Call original forward with positional args unchanged and filtered kwargs
        return orig_forward(*args, **filtered_kwargs)

    model.forward = types.MethodType(forward_wrapper, model)

# -------------------------
# TRAINING
# -------------------------
def train_peft(test_mode=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # -------------------------
    # Load base Wav2Vec2Model
    # -------------------------
    print("Loading base Wav2Vec2 encoder...")
    base_encoder = Wav2Vec2Model.from_pretrained(
        "facebook/wav2vec2-base",
        gradient_checkpointing=False  # don't enable model GC here
    )
    base_encoder.config.gradient_checkpointing = False

    # patch forward to be robust to wrappers passing input_ids or extra kwargs
    patch_wav2vec_forward_accept_input_ids_and_filter(base_encoder)

    # -------------------------
    # Apply PEFT (LoRA) to encoder
    # -------------------------
    base_encoder = get_peft_model(base_encoder, lora_config)
  
    # Ensure CNN layers remain trainable after PEFT wrapping
    for name, param in base_encoder.named_parameters():
        if 'feature_extractor' in name or 'feature_projection' in name:
            param.requires_grad = True
    

    try:
        base_encoder.print_trainable_parameters()
    except Exception:
        pass

    model = Wav2Vec2MAE(base_encoder).to(device)

    # Ensure decoder/proj trainable
    for p in model.decoder.parameters():
        p.requires_grad = True
    for p in model.proj.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=0.01,
    )

    # -------------------------
    # Load STEAD
    # -------------------------
    print("Loading STEAD dataset...")
    data = sbd.STEAD(component_order="ZNE")
    mask = (data.metadata["trace_category"] == "earthquake_local")
    data.filter(mask)

    train_dataset = SeisbenchTorchDataset(data.train())
    val_dataset = SeisbenchTorchDataset(data.test())
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # -------------------------
    # Training loop
    # -------------------------
    print("Starting training on channel:", CHANNEL)
    best_val = float("inf")

    for epoch in range(5):
        model.train()
        fraction = 0.001 if test_mode else 0.1
        subset_size = max(1, int(len(train_dataset) * fraction))
        idxs = random.sample(range(len(train_dataset)), subset_size)
        train_subset = Subset(train_dataset, idxs)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

        train_loss = 0.0
        for batch in train_loader:
            x = batch["input_values"]
            if isinstance(x, list):
                x = torch.stack(x, dim=0)
            x = x.to(device)

            loss, _ = model(x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else float("nan")

        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["input_values"]
                if isinstance(x, list):
                    x = torch.stack(x, dim=0)
                x = x.to(device)

                l, _ = model(x)
                val_loss += l.item()
                val_batches += 1

        val_loss = val_loss / val_batches if val_batches > 0 else float("nan")

        print(f"[{CHANNEL}] Epoch {epoch+1} | Train {train_loss:.6f} | Val {val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            print("New best — saving checkpoint...")
            
            # CHANGED: Save state_dict only. Do NOT merge yet.
            # This saves the Base + LoRA + Decoder weights safely.
            save_path = os.path.join(SAVE_DIR, f"{CHANNEL}_best_checkpoint.pt")
            torch.save(model.state_dict(), save_path)
            print(f"Saved model state_dict to: {save_path}")
            print(f"Saved merged encoder state_dict to: {save_path}")

    print(f"Training completed for channel {CHANNEL}.")
    # Load the best weights back into the model
    model.load_state_dict(torch.load(os.path.join(SAVE_DIR, f"{CHANNEL}_best_checkpoint.pt")))
    
    # Now it is safe to merge because training is over
    print("Merging LoRA...")
    model.encoder.merge_and_unload()
    
    # Save the standalone encoder
    final_path = os.path.join(SAVE_DIR, f"{CHANNEL}_encoder_final.pt")
    torch.save(model.encoder.state_dict(), final_path)
    print(f"Saved final merged encoder to {final_path}")

if __name__ == "__main__":
    train_peft(False)