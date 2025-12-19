import os
import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2ForPreTraining
from transformers.models.wav2vec2.modeling_wav2vec2 import _compute_mask_indices, _sample_negative_indices
import torchaudio
from torch.utils.data import Dataset
import seisbench.data as sbd

# ===========================================================
# CONFIG
# ===========================================================
SAVE_DIR = "/work/courses/dslab/team3/model_weights/Z"  # fixed path
os.makedirs(SAVE_DIR, exist_ok=True)
CHANNEL_INDEX = {"Z": 0, "N": 1, "E": 2}
CHANNEL = "Z"

# ===========================================================
# 1. Preprocess function
# ===========================================================
def preprocess_function(trace, idx):
    """Normalize, select channel, and resample trace to 16kHz."""
    single_channel = trace[CHANNEL_INDEX[CHANNEL], :]
    x = torch.tensor(single_channel, dtype=torch.float32)
    x_max = x.abs().max()
    x_norm = x / x_max if x_max > 0 else x
    x_resampled = torchaudio.transforms.Resample(orig_freq=1200, new_freq=16000)(x_norm)
    y = torch.tensor(idx, dtype=torch.long)
    return x_resampled, y


# ===========================================================
# 2. Dataset class
# ===========================================================
class SeisbenchTorchDataset(Dataset):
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


# ===========================================================
# 3. Training Function
# ===========================================================
def train(test_mode=False):
    """
    Train or test Wav2Vec2 on SeisBench STEAD.
    test_mode=True -> run only 2 batches to verify everything works.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -----------------------------
    # Load SeisBench data & Split
    # -----------------------------
    print("Loading SeisBench STEAD dataset...")
    data = sbd.STEAD(component_order="ZNE")

    mask = (data.metadata["trace_category"] == "earthquake_local")
    data.filter(mask)

    # Get train and validation splits from SeisBench
    train_data = data.train()
    validation_data = data.test() # <--- NEW: Get validation split

    # Create full datasets
    train_dataset = SeisbenchTorchDataset(train_data, transform=preprocess_function)
    validation_dataset = SeisbenchTorchDataset(validation_data, transform=preprocess_function) # <--- NEW

    # --- Configuration for Data Loaders ---
    batch_size = 4 if test_mode else 64
    max_test_samples = 128
    
    # Apply subset logic for fast test_mode run
    if test_mode:
        print(f"Test mode active: Limiting train/val to {max_test_samples} samples.")
        train_dataset = torch.utils.data.Subset(train_dataset, range(max_test_samples))
        validation_dataset = torch.utils.data.Subset(validation_dataset, range(max_test_samples)) # <--- NEW: Limit validation set

    # Create DataLoaders
    train_dataloader = DataLoader(train_dataset, 
                                  batch_size=batch_size,
                                  shuffle=True, num_workers=2, pin_memory=True)
    
    validation_dataloader = DataLoader(validation_dataset, 
                                       batch_size=batch_size,
                                       shuffle=False, num_workers=2, pin_memory=False) # <--- NEW: Validation DataLoader

    # -----------------------------
    # Load model
    # -----------------------------
    print("Loading Wav2Vec2 model...")
    model = Wav2Vec2ForPreTraining.from_pretrained("facebook/wav2vec2-base")
    model.to(device)

    # Freeze feature extractor and lower encoder layers
    for param in model.wav2vec2.feature_extractor.parameters():
        param.requires_grad = False

    num_layers = len(model.wav2vec2.encoder.layers)
    for i, layer in enumerate(model.wav2vec2.encoder.layers):
        if i < num_layers - 3:
            for param in layer.parameters():
                param.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=1e-5, weight_decay=0.01)

    # -----------------------------
    # Training loop
    # -----------------------------
    min_epochs = 10
    max_epochs = 15
    patience = 2
    best_loss = float('inf')
    wait = 0
    
    print(f"Starting training loop (test_mode={test_mode})...")
    for epoch in range(max_epochs):
        # --- TRAINING PHASE ---
        model.train()
        train_loss = 0.0
        total_train_samples = 0

        for step, batch in enumerate(train_dataloader):
            # ... (Your existing training steps: get batch, compute mask, forward, backward, step)
            x = batch["input_values"].to(device)
            batch_size, raw_len = x.shape
            total_train_samples += batch_size

            with torch.no_grad():
                seq_len = model._get_feat_extract_output_lengths(raw_len).item()

            mask_time_indices = _compute_mask_indices(
                (batch_size, seq_len), mask_prob=0.065, mask_length=10
            )
            sampled_negatives = _sample_negative_indices(
                features_shape=(batch_size, seq_len),
                num_negatives=model.config.num_negatives,
                mask_time_indices=mask_time_indices,
            )

            mask_time_indices = torch.tensor(mask_time_indices, device=device, dtype=torch.long)
            sampled_negatives = torch.tensor(sampled_negatives, device=device, dtype=torch.long)

            outputs = model(
                x,
                mask_time_indices=mask_time_indices,
                sampled_negative_indices=sampled_negatives,
            )

            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_size

            if test_mode and step >= 1:  # only 2 batches
                print("Test mode: finished 2 training batches.")
                break

        avg_train_loss = train_loss / total_train_samples if total_train_samples > 0 else 0
        
        # --- VALIDATION PHASE ---
        model.eval() # <--- Set model to evaluation mode
        val_loss = 0.0
        total_val_samples = 0

        with torch.no_grad(): # <--- Disable gradient calculations to save memory/speed
            for step, batch in enumerate(validation_dataloader):
                x = batch["input_values"].to(device)
                batch_size, raw_len = x.shape
                total_val_samples += batch_size
                
                # Compute mask indices and negatives (still needed for Wav2Vec2 forward pass)
                seq_len = model._get_feat_extract_output_lengths(raw_len).item()
                mask_time_indices = _compute_mask_indices(
                    (batch_size, seq_len), mask_prob=0.065, mask_length=10
                )
                sampled_negatives = _sample_negative_indices(
                    features_shape=(batch_size, seq_len),
                    num_negatives=model.config.num_negatives,
                    mask_time_indices=mask_time_indices,
                )
                mask_time_indices = torch.tensor(mask_time_indices, device=device, dtype=torch.long)
                sampled_negatives = torch.tensor(sampled_negatives, device=device, dtype=torch.long)
                
                # Forward pass
                outputs = model(
                    x,
                    mask_time_indices=mask_time_indices,
                    sampled_negative_indices=sampled_negatives,
                )
                loss = outputs.loss
                val_loss += loss.item() * batch_size

                if test_mode and step >= 1:  # only 2 batches
                    print("Test mode: finished 2 validation batches.")
                    break
            
            avg_val_loss = val_loss / total_val_samples if total_val_samples > 0 else 0


        # --- LOGGING AND CHECKPOINTING ---
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}") # <--- NEW: Print both losses

        # Save checkpoint
        # Use the validation loss for early stopping logic
        current_loss = avg_val_loss
        
        # Save only the best model based on validation loss
        if current_loss < best_loss:
            best_loss = current_loss
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "wav2vec2_pretrain_stead_best.pt"))
            print(f"-> Saved new best model with Val Loss: {best_loss:.4f}")


        # Early stopping for full runs
        if not test_mode:
            if epoch + 1 >= min_epochs:
                # Use current_loss (validation loss) for early stopping check
                if current_loss < best_loss - 1e-4: 
                    best_loss = current_loss
                    wait = 0
                else:
                    wait += 1
                if wait >= patience or epoch + 1 == max_epochs:
                    print(f"Early stopping at epoch {epoch+1} due to no improvement in Val Loss.")
                    break

    print("Training completed successfully!")


# ===========================================================
# 4. Entry Point
# ===========================================================
if __name__ == "__main__":
    # Set this to True for quick test run
    train(test_mode=True)

    # Once test passes, switch to:
    # train(test_mode=False)