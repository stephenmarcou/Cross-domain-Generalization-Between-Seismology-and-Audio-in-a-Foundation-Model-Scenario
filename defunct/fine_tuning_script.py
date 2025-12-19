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
SAVE_DIR = "/work/courses/dslab/team3/model_weights/Z"  # fixed (removed leading space)
os.makedirs(SAVE_DIR, exist_ok=True)
CHANNEL_INDEX = {"Z": 0, "N": 1, "E": 2}
CHANNEL = "Z"
BATCH_SIZE = 32

# ===========================================================
# 1. Preprocess function
# ===========================================================
def preprocess_function(trace, idx):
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
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -----------------------------
    # Load SeisBench data
    # -----------------------------
    data = sbd.STEAD(component_order="ZNE")
    mask = (data.metadata["trace_category"] == "earthquake_local")
    data.filter(mask)
    train_data = data.train()
    validation_data = data.test()

    print("Loading dataset...")
    #dataset = SeisbenchTorchDataset(train, transform=preprocess_function)
    #dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    # Create DataLoaders
    train_dataset = SeisbenchTorchDataset(train_data, transform=preprocess_function)
    train_dataloader = DataLoader(train_dataset, 
                              batch_size=32, # Use the smaller batch size
                              shuffle=True, 
                              num_workers=2, 
                              pin_memory=True)

    # New: Validation Dataloader (no shuffle needed, use a consistent batch size)
    validation_dataset = SeisbenchTorchDataset(validation_data, transform=preprocess_function)
    validation_dataloader = DataLoader(validation_dataset, 
                                   batch_size=32, # Use small batch for memory
                                   shuffle=False, 
                                   num_workers=2, 
                                   pin_memory=False) # No need for pin_memory on validation

    # -----------------------------
    # Load model
    # -----------------------------
    print("Loading model...")
    model = Wav2Vec2ForPreTraining.from_pretrained("facebook/wav2vec2-base")
    model.to(device)

    # Freeze feature extractor and lower encoder layers
    for param in model.wav2vec2.feature_extractor.parameters():
        param.requires_grad = False

    num_layers = len(model.wav2vec2.encoder.layers)
    for i, layer in enumerate(model.wav2vec2.encoder.layers):
        if i < num_layers - 3:  # Freeze 0–8, train 9–11
            for param in layer.parameters():
                param.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5, weight_decay=0.01)

    # -----------------------------
    # Training loop
    # -----------------------------
    min_epochs = 10
    max_epochs = 15
    patience = 2
    best_loss = float('inf')
    wait = 0

    for epoch in range(max_epochs):
        print(f"\n=== Epoch {epoch+1}/{max_epochs} ===")
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in dataloader:
            x = batch["input_values"].to(device)
            batch_size, raw_len = x.shape
            total_samples += batch_size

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

            total_loss += loss.item() * batch_size

        avg_loss = total_loss / total_samples
        print(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")

        torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"wav2vec2_pretrain_stead_epoch{epoch+1}.pt"))

        # Early stopping
        if epoch + 1 >= min_epochs:
            if avg_loss < best_loss - 1e-4:
                best_loss = avg_loss
                wait = 0
            else:
                wait += 1
            if wait >= patience or epoch + 1 == max_epochs:
                print(f"Early stopping at epoch {epoch+1}")
                break


# ===========================================================
# 4. Entry Point
# ===========================================================
if __name__ == "__main__":
    train()
