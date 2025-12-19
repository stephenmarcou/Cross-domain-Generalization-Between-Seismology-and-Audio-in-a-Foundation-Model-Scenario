import os
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import Wav2Vec2ForPreTraining
from transformers.models.wav2vec2.modeling_wav2vec2 import _compute_mask_indices, _sample_negative_indices
import torchaudio
import seisbench.data as sbd
from peft import get_peft_model, LoraConfig, TaskType

# ===========================================================
# CONFIG
# ===========================================================
SAVE_DIR = "/work/courses/dslab/team3/model_weights/Z"
os.makedirs(SAVE_DIR, exist_ok=True)
CHANNEL_INDEX = {"Z": 0, "N": 1, "E": 2}
CHANNEL = "Z"

# LoRA config: SEQ_CLS avoids missing embedding/generation errors
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.FEATURE_EXTRACTION,
)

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -----------------------------
    # Load SeisBench data & Split
    # -----------------------------
    print("Loading SeisBench DummyDataset...")
    data = sbd.DummyDataset(component_order="ZNE", force=True)
    train_data = data.train()
    val_data = data.test()

    train_dataset = SeisbenchTorchDataset(train_data, transform=preprocess_function)
    val_dataset = SeisbenchTorchDataset(val_data, transform=preprocess_function)

    batch_size = 4 if test_mode else 32
    max_test_samples = 16

    if test_mode:
        print("Test mode active: limiting dataset size.")
        train_dataset = torch.utils.data.Subset(train_dataset, range(max_test_samples))
        val_dataset = torch.utils.data.Subset(val_dataset, range(max_test_samples))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # -----------------------------
    # Load model
    # -----------------------------
    print("Loading Wav2Vec2 model...")
    model = Wav2Vec2ForPreTraining.from_pretrained("facebook/wav2vec2-base")
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    model = get_peft_model(model, lora_config)
    # --- PATCH: Make PEFT wrapper audio-friendly ---
    def patched_forward(self, input_values=None, **kwargs):
        return self.base_model(
            input_values=input_values,
            **kwargs
        )
    model.forward = patched_forward.__get__(model, type(model))
    model.to(device)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=1e-5, weight_decay=0.01)

    print(f"Starting training loop (test_mode={test_mode})...")
    for epoch in range(25):
        model.train()
        train_loss = 0.0
        for step, batch in enumerate(train_loader):
            x = batch["input_values"].to(device)
            batch_size, raw_len = x.shape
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
                    input_values=x,
                    mask_time_indices=mask_time_indices,
                    sampled_negative_indices=sampled_negatives,
                )
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            if test_mode and step >= 1:
                print("Test mode: finished 2 training batches.")
                break

        print(f"Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f}")

    print("✅ Training loop executed successfully!")


# ===========================================================
# 4. Entry Point
# ===========================================================
if __name__ == "__main__":
    train(test_mode=True)

