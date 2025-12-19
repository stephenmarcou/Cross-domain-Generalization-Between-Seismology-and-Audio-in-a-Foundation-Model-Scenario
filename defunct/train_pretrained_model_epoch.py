import torch
import random
import numpy as np
import seisbench.data as sbd
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import Wav2Vec2ForPreTraining
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    _compute_mask_indices, 
    _sample_negative_indices
)
import os
import torchaudio
import sys

torch.manual_seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

if len(sys.argv) != 2 or sys.argv[1] not in ["E", "N", "Z"]:
    print("Usage: python train_mae_fixed2.py [E|N|Z]")
    sys.exit(1)

CHANNEL = sys.argv[1]
CHANNEL_INDEX = {"Z": 0, "N": 1, "E": 2}
BATCH_SIZE = 128

SAVE_DIR = "/work/courses/dslab/team3/model_weights/pretrained_epochs"
SAVE_DIR = os.path.join(SAVE_DIR, f"{CHANNEL}_seismic_wav2vec2_encoder")
os.makedirs(SAVE_DIR, exist_ok=True)

# -------------------------------------------------------
# 1. Dataset Wrapper (keep your normalization as-is)
# -------------------------------------------------------
class SeisbenchTorchDataset(Dataset):
    def __init__(self, sb_dataset):
        self.dataset = sb_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        trace = self.dataset.get_waveforms(idx)
        wave = torch.tensor(trace[CHANNEL_INDEX[CHANNEL], :], dtype=torch.float32)

        wave = (wave - wave.mean()) / (wave.abs().max() + 1e-8)

        return {"input_values": wave}

def compute_safe_mask_indices(batch_size, seq_len, mask_prob, mask_length):
    """
    Ensures each sample has at least ONE masked span.
    """
    masks = _compute_mask_indices(
        shape=(batch_size, seq_len),
        mask_prob=mask_prob,
        mask_length=mask_length
    )

    masks = np.array(masks, dtype=bool)

    # Guarantee at least one masked index per sample
    for b in range(batch_size):
        if not masks[b].any():  # no mask at all → force one
            start = np.random.randint(0, max(1, seq_len - mask_length + 1))
            end = min(start + mask_length, seq_len)
            masks[b, start:end] = True

    return masks

def run_fine_tuning():
    print("SAVE DIR:", SAVE_DIR)    
    # -------------------------------------------------------
    # 2. Load filtered STEAD
    # -------------------------------------------------------
    print("Loading STEAD...")
    data = sbd.STEAD(component_order="ZNE")
    print("Metadata:", len(data))

    mask = (data.metadata["trace_category"] == "earthquake_local")
    data.filter(mask)
    print("Filtered:", len(data))

    dataset_full = SeisbenchTorchDataset(data.train())

    subset_fraction = 0.05
    subset_size = max(1, int(len(dataset_full) * subset_fraction))

    print(f"Training on {subset_size} samples ({subset_fraction*100}%).")


    # -------------------------------------------------------
    # 3. Load Wav2Vec2 Model
    # -------------------------------------------------------
    model = Wav2Vec2ForPreTraining.from_pretrained("facebook/wav2vec2-base")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)


    # ---- Much safer learning rate ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

    val_dataset = SeisbenchTorchDataset(data.test())
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("Model loaded. Starting training...")

    best_val_loss = float("inf")
    # -------------------------------------------------------
    # 4. Training Loop
    # -------------------------------------------------------
    EPOCHS = 10

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        indices = random.sample(range(len(dataset_full)), subset_size)

        train_subset = Subset(dataset_full, indices)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

        num_train_batches = 0
        for step, batch in enumerate(train_loader):
            input_values = batch["input_values"].to(device)

            batch_size, raw_seq_len = input_values.shape

            # Compute post-convolution sequence length
            seq_len = model._get_feat_extract_output_lengths(raw_seq_len).item()

            # BETTER MASKING VALUES FOR SEISMIC
            # --- SAFE MASKING ---
            mask_time_indices = compute_safe_mask_indices(
                batch_size=batch_size,
                seq_len=seq_len,
                mask_prob=0.08,
                mask_length=2
            )

            sampled_negatives = _sample_negative_indices(
                features_shape=(batch_size, seq_len),
                num_negatives=model.config.num_negatives,
                mask_time_indices=mask_time_indices
            )

            mask_time_indices = torch.tensor(mask_time_indices, device=device, dtype=torch.long)
            sampled_negatives = torch.tensor(sampled_negatives, device=device, dtype=torch.long)

            outputs = model(
                input_values,
                mask_time_indices=mask_time_indices,
                sampled_negative_indices=sampled_negatives
            )

            loss = outputs.loss
            running_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            num_train_batches += 1

        avg_loss = running_loss / num_train_batches
        print(f"Epoch {epoch+1} Train Batch Avg Loss: {avg_loss:.4f}")

        # -------------------------------------------------------
        # Validation (not for tuning; just sanity check)
        # -------------------------------------------------------
        #
        print("Starting Validation Loop...")
        model.eval() # Switch to evaluation mode (disables Dropout, etc.)
        val_loss = 0.0
        val_accuracy = 0.0
        num_val_batches = 0
        
        # We use no_grad to save memory and stop the model from learning during validation
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                input_values = batch["input_values"].to(device)

                batch_size, raw_seq_len = input_values.shape

                # Compute post-convolution sequence length
                seq_len = model._get_feat_extract_output_lengths(raw_seq_len).item()

                # BETTER MASKING VALUES FOR SEISMIC
                # --- SAFE MASKING ---
                mask_time_indices = compute_safe_mask_indices(
                    batch_size=batch_size,
                    seq_len=seq_len,
                    mask_prob=0.08,
                    mask_length=2
                )

                sampled_negatives = _sample_negative_indices(
                    features_shape=(batch_size, seq_len),
                    num_negatives=model.config.num_negatives,
                    mask_time_indices=mask_time_indices
                )

                mask_time_indices = torch.tensor(mask_time_indices, device=device, dtype=torch.long)
                sampled_negatives = torch.tensor(sampled_negatives, device=device, dtype=torch.long)
                                
                # 5. Forward Pass
                outputs = model(
                    input_values,
                    mask_time_indices=mask_time_indices,
                    sampled_negative_indices=sampled_negatives
                )
                
                # --- Metrics ---
                # A. Accumulate Loss
                val_loss += outputs.loss.item()
                
                # B. Calculate Contrastive Accuracy (Cosine Similarity)
                # This checks: Did the model guess the masked part correctly among the negatives?
                # projected_states: (batch, seq_len, feature_dim)
                # projected_quantized_states: (batch, seq_len, feature_dim)

                cosine_sim = torch.cosine_similarity(
                    outputs.projected_states,
                    outputs.projected_quantized_states,
                    dim=-1    # collapse feature dimension
                )
                # cosine_sim shape -> (batch, seq_len)

                mask_bool = mask_time_indices.bool()

                current_acc = cosine_sim[mask_bool].mean().item()

                val_accuracy += current_acc
        
                num_val_batches += 1
        
        # Average out the metrics
        avg_val_loss = val_loss / num_val_batches
        avg_val_acc = val_accuracy / num_val_batches
        
        print(f"Epoch {epoch+1} Validation Complete | Batch Avg Loss: {avg_val_loss:.4f} | Batch Avg Cosine Sim Accuracy: {avg_val_acc:.4f}")

        # -------------------------------------------------------
        # SAVE CHECKPOINT FOR THIS EPOCH
        # -------------------------------------------------------
        # Create a specific folder for this epoch
        epoch_dir = os.path.join(SAVE_DIR, f"checkpoint_epoch_{epoch+1}")
        os.makedirs(epoch_dir, exist_ok=True)
        
        print(f"Saving checkpoint to {epoch_dir}...")
        model.save_pretrained(epoch_dir)


if __name__ == "__main__":
    run_fine_tuning() 