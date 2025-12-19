# %%
import pandas as pd
import os
import torch, torchaudio
import numpy as np
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import seaborn as sns
from datetime import datetime
import random





# %% [markdown]
# ## PreprocessData

# %%
df_pre = pd.read_pickle("dataframe_pre_NRCA.csv")

df_post = pd.read_pickle("dataframe_post_NRCA.csv")

print(df_pre.shape)
print(df_post.shape)
print(df_pre.shape[0] + df_pre.shape[0])

# %%
df_pre.head()

# %%
import numpy as np
import pandas as pd
from datetime import datetime
import random
import os
import torch

# -----------------------------
# Reproducibility
# -----------------------------
def seed_everything(seed: int = 123):
    print(f"Setting seeds to {seed}")
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -----------------------------
# Norcia mainshock time
# -----------------------------
NORCIA_TIME_STR = "2016-10-30T07:40:17.000000Z"
NORCIA_DATETIME = datetime.strptime(NORCIA_TIME_STR, "%Y-%m-%dT%H:%M:%S.%fZ")


# -----------------------------
# Add Time To Failure (TTF) column
# -----------------------------
def add_TTF_in_sec(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a TTF column (time to failure, in seconds) with respect to the Norcia mainshock.
    Assumes df['source_origin_time'] is a pandas datetime64 column.
    """
    df = df.copy()
    # If it's a string, convert to datetime
    if df['source_origin_time'].dtype == 'O':
        df['source_origin_time'] = df['source_origin_time'].apply(lambda x: datetime.strptime(x, '%Y-%m-%dT%H:%M:%S'))

    df['TTF'] = (df['source_origin_time'] - NORCIA_DATETIME).dt.total_seconds()
    return df





# -----------------------------
# Build a balanced 2-class dataset for Norcia
# -----------------------------
def make_balanced_pre_post_2class(
    df_pre: pd.DataFrame,
    df_post: pd.DataFrame,
    shuffle: bool = True,
    random_state: int = 123,
):
    """
    From a full catalog df, create a balanced 2-class dataset (pre/post Norcia).

    Output:
      df_all_2class: concatenated, balanced df with 'label' as one-hot [1,0] (pre) or [0,1] (post)
      df_pre_2class: balanced pre events
      df_post_2class: balanced post events
    """


    print(f"Total pre events:  {len(df_pre)}")
    print(f"Total post events: {len(df_post)}")

    if shuffle:
        df_pre = df_pre.sample(frac=1, random_state=random_state).reset_index(drop=True)
        df_post = df_post.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # 2) Balance the two classes
    n_balanced = min(len(df_pre), len(df_post))
    df_pre = df_pre.iloc[:n_balanced].copy()
    df_post = df_post.iloc[:n_balanced].copy()

    print(f"Using {n_balanced} events for pre and {n_balanced} events for post (balanced).")

    # 3) Assign 2-class one-hot labels:
    #    pre  -> [1, 0]
    #    post -> [0, 1]
    df_pre['label'] = [[1, 0]] * len(df_pre)
    df_post['label'] = [[0, 1]] * len(df_post)

    # 4) Concatenate
    df_all_2class = pd.concat([df_pre, df_post], ignore_index=True)

    return df_all_2class, df_pre, df_post


# %%
seed_everything()

# %%
df_pre['trace_start_time'] = df_pre['trace_start_time'].apply(lambda x: datetime.strptime(x, '%Y-%m-%dT%H:%M:%S.%fZ'))
df_post['trace_start_time'] = df_post['trace_start_time'].apply(lambda x: datetime.strptime(x, '%Y-%m-%dT%H:%M:%S.%fZ'))
df, df_pre, df_post = make_balanced_pre_post_2class(df_pre, df_post)

df['source_origin_time'] = df['source_origin_time'].apply(lambda x: datetime.strptime(x, '%Y-%m-%dT%H:%M:%S'))
# Time to impact
df = add_TTF_in_sec(df)
print(df.shape)


# %%
print("first event in pre is on ",df_pre['trace_start_time'].min()," last event in pre is on ",df_pre['trace_start_time'].max())
print("first event in post is on ",df_post['trace_start_time'].min()," last event in post is on ",df_post['trace_start_time'].max())

plt.figure(figsize=(11,7))
plt.hist(df_pre['trace_start_time'], label='pre', bins=20)
plt.hist(df_post['trace_start_time'], label='post', bins=20)
plt.legend(loc='upper right')
plt.show()

# %%
print(df_pre["E_channel"][0].shape)
print(df_pre.columns)

# %%
def train_val_test_split(df, train_percentage=0.70, val_percentage=0.10, test_percentage=0.20, force_in_test=[], split_random=True, plot_hist=True):
  """It takes the given df and it splits it in train,val,test and each one is further splitted in X (features: channels), y (label: [1,0]=pre or [0,1]=post), index to
  easily find the sample in the given df).

  Args:
  ----------
  df : pandas.core.frame.DataFrame
        Input DataFrame to be splitted
  train_percentage : float 0<=train_percentage<=1 (Default=0.7)
        Percentage of df length to use as training data.
  val_percentage : float 0<=val_percentage<=1 (Default=0.1)
        Percentage of df length to use as validation data.
  test_percentage : float 0<=test_percentage<=1 (Default=0.2)
        Percentage of df length to use as testing data.
        Note: train_percentage+val_percentage+test_percentage must be <1 and should be =1.
  force_in_test : list
        traces to be forced in test set
  plot_hist : Bool (Default=True)
        If true it plots the hist for classes
  split_random : Bool (Default=True)
        If true it splits the dataset randomly, otherwise it divides the classes setting val and test in the middle of the class, based on trace_start_time

  Returns:
  ----------
  numpy.ndarray
        split in train,val,test and each one is further splitted in X (features: channels), y (label: [1,0]=pre or [0,1]=post), index to
        easily find the sample in the given df).

  """

  if (train_percentage+val_percentage+test_percentage)>1:
      print("WARNING: train_percentage+val_percentage+test_percentage cannot be grater than 1")
  if split_random:
      # this is to avoid having the same event in train and val/test.
      # If the dataset comes from a single station, this does nothing but shuffling data.

      # old version source_id_array=df.groupby(['source_id']).unique() # we can do the same with df['source_id'].sum()
      # source_id_array=source_id_array.index.to_numpy()

      source_id_array=list(df.groupby(['source_id']).groups.keys())
      source_id_array=np.array(source_id_array)
      #np.random.seed(123)
      source_id_test=[]
      for i in force_in_test:
            if i not in df['trace_name'].values:
                  print("WARNING: ", i," not in df. This will cause an error.")
            source_id_test.append(df.loc[df['trace_name'] == i]['source_id'].values[0])
      source_id_test=np.array(source_id_test)
      source_id_array = np.setdiff1d(source_id_array,source_id_test) # remove indexes that contains traces for testing
      np.random.shuffle(source_id_array)
      source_id_array = np.append(source_id_array, source_id_test, axis=0) # add indexes that contains traces for testing, so that we ensure they ends up in test set

      source_id_train=source_id_array[:int(len(source_id_array)*train_percentage)]
      source_id_val=source_id_array[int(len(source_id_array)*train_percentage):int(len(source_id_array)*(train_percentage+val_percentage))]
      source_id_test=source_id_array[int(len(source_id_array)*(train_percentage+val_percentage)):]
  else:
      # in this way we add a column with the corresponding label
      label_df = pd.DataFrame(columns=['label_index','trace_name'])
      for index, row in df.iterrows():
            label_df.at[index, "label_index"] = row['label'].index(max(row['label'])) # index of the class
            label_df.at[index, "trace_name"] = row['trace_name']
      df = pd.merge(df,label_df, on=['trace_name'])

      frames_class = [ df[df['label_index'] ==i] for i in range(len(df.iloc[0]['label']))]

      # this is to avoid having the same event in train and val/test.
      # If the dataset comes from a single station, this does nothing but shuffling data.
      source_id_train=[]
      source_id_val=[]
      source_id_test=[]
      for df_frame in frames_class:
            df_frame=df_frame.sort_values(by=['trace_start_time'])
            source_id_array=df_frame['source_id'].unique() # we can do the same with df.groupby(['source_id']).sum() and then source_id_array=source_id_array.index.to_numpy()

            source_id_test_forced=[]
            for i in force_in_test:
                  if i not in df_frame['trace_name'].values:
                        print("WARNING: ", i," not in df_frame. This will cause an error.")
                  source_id_test_forced.append(df_frame.loc[df_frame['trace_name'] == i]['source_id'].values[0])
            source_id_test_forced=np.array(source_id_test_forced)
            source_id_array = [i for i in source_id_array if i not in source_id_test_forced] # remove indexes that contains traces for testing. The following does the same, but sorting elements:
                                                                                                # source_id_array = np.setdiff1d(source_id_array,source_id_test_forced)
            n_traces_train=int(len(source_id_array)*(train_percentage))
            n_traces_val=int(len(source_id_array)*(val_percentage))
            n_traces_test=int(len(source_id_array)*(test_percentage))

            source_id_train_start=source_id_array[:int(n_traces_train/2)]
            source_id_train_end=source_id_array[len(source_id_array)-int(n_traces_train/2):]
            source_id_train_frame = np.append(source_id_train_start, source_id_train_end, axis=0)
            source_id_val_frame=source_id_array[int(n_traces_train/2):int(n_traces_train/2)+n_traces_val]
            source_id_test_frame=source_id_array[int(n_traces_train/2)+n_traces_val:int(n_traces_train/2)+n_traces_val+n_traces_test]
            source_id_test_frame = np.append(source_id_test_frame, source_id_test_forced, axis=0)

            source_id_train = np.append(source_id_train, source_id_train_frame, axis=0).astype(int)
            source_id_val = np.append(source_id_val, source_id_val_frame, axis=0).astype(int)
            source_id_test = np.append(source_id_test, source_id_test_frame, axis=0).astype(int)

  print("Events in train dataset: ",len(source_id_train))
  print("Events in validation dataset: ",len(source_id_val))
  print("Events in test dataset: ",len(source_id_test))
  train_df=df.loc[df['source_id'].isin(source_id_train)]
  train_df = train_df.sample(frac=1).reset_index(drop=True)
  val_df=df.loc[df['source_id'].isin(source_id_val)]
  val_df = val_df.sample(frac=1).reset_index(drop=True)
  test_df=df.loc[df['source_id'].isin(source_id_test)]
  test_df = test_df.sample(frac=1).reset_index()
  df=pd.concat([train_df, val_df])
  df=pd.concat([df, test_df])
  df=df.reset_index(drop=True)

  train_size = len(train_df) #int(len(df) * train_percentage)
  val_size = len(val_df) #int(len(df) * val_percentage)
  test_size = len(test_df) #int(len(df) * test_percentage)

  df_E_channel_norm=pd.DataFrame(df["E_channel"].to_list())
  dataset_trainE = df_E_channel_norm[0:train_size]
  training_setE = dataset_trainE.iloc[:, 0:dataset_trainE.shape[1]].to_numpy(na_value=0)
  training_setE = np.expand_dims(training_setE, axis=2)
  dataset_valE = df_E_channel_norm[train_size:train_size+val_size]
  val_setE = dataset_valE.iloc[:, 0:dataset_valE.shape[1]].to_numpy(na_value=0)
  val_setE = np.expand_dims(val_setE, axis=2)
  dataset_testE = df_E_channel_norm[train_size+val_size:train_size+val_size+test_size]
  test_setE = dataset_testE.iloc[:, 0:dataset_testE.shape[1]].to_numpy(na_value=0)
  test_setE = np.expand_dims(test_setE, axis=2)

  df_N_channel_norm=pd.DataFrame(df["N_channel"].to_list())
  dataset_trainN = df_N_channel_norm[0:train_size]
  training_setN = dataset_trainN.iloc[:, 0:dataset_trainN.shape[1]].to_numpy(na_value=0)
  training_setN = np.expand_dims(training_setN, axis=2)
  dataset_valN = df_N_channel_norm[train_size:train_size+val_size]
  val_setN = dataset_valN.iloc[:, 0:dataset_valN.shape[1]].to_numpy(na_value=0)
  val_setN = np.expand_dims(val_setN, axis=2)
  dataset_testN = df_N_channel_norm[train_size+val_size:train_size+val_size+test_size]
  test_setN = dataset_testN.iloc[:, 0:dataset_testN.shape[1]].to_numpy(na_value=0)
  test_setN = np.expand_dims(test_setN, axis=2)

  df_Z_channel_norm=pd.DataFrame(df["Z_channel"].to_list())
  dataset_trainZ = df_Z_channel_norm[0:train_size]
  training_setZ = dataset_trainZ.iloc[:, 0:dataset_trainZ.shape[1]].to_numpy(na_value=0)
  training_setZ = np.expand_dims(training_setZ, axis=2)
  dataset_valZ = df_Z_channel_norm[train_size:train_size+val_size]
  val_setZ = dataset_valZ.iloc[:, 0:dataset_valZ.shape[1]].to_numpy(na_value=0)
  val_setZ = np.expand_dims(val_setZ, axis=2)
  dataset_testZ = df_Z_channel_norm[train_size+val_size:train_size+val_size+test_size]
  test_setZ = dataset_testZ.iloc[:, 0:dataset_testZ.shape[1]].to_numpy(na_value=0)
  test_setZ = np.expand_dims(test_setZ, axis=2)

  df_label=pd.DataFrame(df["label"].to_list())
  dataset_trainlabel = df_label[0:train_size]
  y_train = dataset_trainlabel.iloc[:, 0:dataset_trainlabel.shape[1]].to_numpy(na_value=0)
  dataset_vallabel = df_label[train_size:train_size+val_size]
  y_val = dataset_vallabel.iloc[:, 0:dataset_vallabel.shape[1]].to_numpy(na_value=0)
  dataset_testlabel = df_label[train_size+val_size:train_size+val_size+test_size]
  y_test = dataset_testlabel.iloc[:, 0:dataset_testlabel.shape[1]].to_numpy(na_value=0)

  df_index=pd.DataFrame(df.index.to_list())
  dataset_trainindex = df_index[0:train_size]
  index_train = dataset_trainindex.iloc[:, 0:dataset_trainindex.shape[1]].to_numpy(na_value=0)
  dataset_valindex = df_index[train_size:train_size+val_size]
  index_val = dataset_valindex.iloc[:, 0:dataset_valindex.shape[1]].to_numpy(na_value=0)
  dataset_testindex = df_index[train_size+val_size:train_size+val_size+test_size]
  index_test = dataset_testindex.iloc[:, 0:dataset_testindex.shape[1]].to_numpy(na_value=0)

  X_train=np.append(training_setE,training_setN, axis=2)
  X_train=np.append(X_train, training_setZ, axis=2)
  print("X_train.shape: ",X_train.shape)
  print("y_train.shape: ",y_train.shape)
  print("index_train.shape: ",index_train.shape)
  X_val=np.append(val_setE,val_setN, axis=2)
  X_val=np.append(X_val, val_setZ, axis=2)
  print("X_val.shape: ",X_val.shape)
  print("y_val.shape: ",y_val.shape)
  print("index_val.shape: ",index_val.shape)
  X_test=np.append(test_setE,test_setN, axis=2)
  X_test=np.append(X_test, test_setZ, axis=2)
  print("X_test.shape: ",X_test.shape)
  print("y_test.shape: ",y_test.shape)
  print("index_test.shape: ",index_test.shape)

  return df, X_train, y_train, index_train, X_val, y_val, index_val, X_test, y_test, index_test


# %%
def normalize_all(traces):
    """
    traces shape: (5079, 2500, 3)
    returns normalized traces of same shape
    """
    x = torch.tensor(traces, dtype=torch.float32)  # [5079, 2500, 3]

    # Zero-mean per trace, per channel
    x = x - x.mean(dim=1, keepdim=True)

    # Max-abs per trace, per channel
    eps = 1e-8
    x = x / (x.abs().max(dim=1, keepdim=True).values + eps)
    x = x.numpy()
    return x

# %%
def create_dataloader(X, y, index, target_dataset, batch_size = 32):
  """It takes the given numpy.ndarrays and it changes torch.utils.data.DataLoader, making data suitable for the model training.

  Args:
  ----------
  X : numpy.ndarray
        Model features: channels
  y : numpy.ndarray
        Model label: [post,pre]
  index : numpy.ndarray
        indexes: to easily find the sample in the given df
  batch_size : int (Default=32)
        Size of the batch used during the training of the model.
  target_dataset: string
        "train_dataset" or "val_dataset" or "test_dataset". This choice is to correctly select "shuffle"
        and "drop_last" parameters in torch.utils.data.DataLoader function

  Returns:
  ----------
  dl : torch.utils.data.DataLoader made of X,y,index

  """
  src, lab, idx = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(index)
  #src=torch.nn.functional.normalize(src) # <- it normalizes using torch function

  dataset = TensorDataset(src, lab, idx)
  if target_dataset=="train_dataset":
    dl = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
  elif target_dataset=="val_dataset":
    dl= torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
  elif target_dataset=="test_dataset":
    dl= torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=True)
  else:
    print("target_dataset not valid.")
  return dl

# %%
print(df.shape)

# %%
# train, val, test split
df, X_train, y_train, index_train, X_val, y_val, index_val, X_test, y_test, index_test = train_val_test_split(df, train_percentage=0.70, val_percentage=0.10, test_percentage=0.20, split_random=123)

# 5079 + 725 + 1452 = 7256


# %%
# normalize the data with Mabel's normalization function
X_train = normalize_all(X_train)
X_val = normalize_all(X_val)
X_test = normalize_all(X_test)


# %% [markdown]
# # Model
# 

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Conv1d: input shape is (batch, 2304, 7)
        self.conv1 = nn.Conv1d(
            in_channels=2304,
            out_channels=128,
            kernel_size=3,
            padding=1        # keeps sequence length = 7
        )

        # After conv: (batch, 128, 7)
        self.fc = nn.Linear(128 * 7, 2)

    def forward(self, x, softmax=False):
        x = self.conv1(x)             # (B, 128, 7)
        x = x.view(x.size(0), -1)     # (B, 128*7)
        logits = self.fc(x)           # (B, 2)

        if softmax:
            return F.softmax(logits, dim=1)

        return logits



class SimpleCNNLightweight(nn.Module):
    def __init__(self):
        super().__init__()

        # Depthwise convolution (minimal params)
        self.depthwise = nn.Conv1d(
            in_channels=2304,
            out_channels=2304,
            kernel_size=3,
            padding=1,
            groups=2304
        )

        # Strong bottleneck (2304 → 16 instead of 128)
        self.pointwise = nn.Conv1d(
            in_channels=2304,
            out_channels=16,
            kernel_size=1
        )

        # Final linear layer (very small)
        self.fc = nn.Linear(16 * 7, 2)

    def forward(self, x, softmax=False):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = x.view(x.size(0), -1)
        logits = self.fc(x)
        return F.softmax(logits, dim=1) if softmax else logits


class SimpleHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2304, 2)

    def forward(self, x, softmax=False):
        # x: (B, 2304, 7)
        x = x.mean(dim=2)          # (B, 2304)
        logits = self.fc(x)        # (B, 2)

        if softmax:
            return F.softmax(logits, dim=1)
        return logits




# %%
simpleCNN = SimpleCNN()
simpleCNNlightweight = SimpleCNNLightweight()
simpleHead = SimpleHead()


simpleCNN_param = sum(p.numel() for p in simpleCNN.parameters())
simpleCNNlightweight_param = sum(p.numel() for p in simpleCNNlightweight.parameters())
simpleHead_param = sum(p.numel() for p in simpleHead.parameters())


print(f"Number parameters simple CNN: {simpleCNN_param}")
print(f"Number parameters simple CNN lightweight: {simpleCNNlightweight_param}")
print(f"Number parameters simple head: {simpleHead_param}")

# %% [markdown]
# ## Encoding waveforms through wave2vec

# %%
if torch.cuda.is_available():
  device = "cuda"
else:
  device = "cpu"

# %%
from transformers import Wav2Vec2Model
import torch
from torch.utils.data import TensorDataset, DataLoader


def load_model(epoch_number):
    if torch.cuda.is_available():
      device = "cuda"
    else:
      device = "cpu"
    
    
    model_name = "facebook/wav2vec2-base"
    
    
    # load finetuned models
    E_model_path = "/work/courses/dslab/team3/model_weights/10_pretrained_epochs/E_seismic_wav2vec2_encoder/checkpoint_epoch_"
    Z_model_path = "/work/courses/dslab/team3/model_weights/10_pretrained_epochs/Z_seismic_wav2vec2_encoder/checkpoint_epoch_"
    N_model_path = "/work/courses/dslab/team3/model_weights/10_pretrained_epochs/N_seismic_wav2vec2_encoder/checkpoint_epoch_"

    E_model_path = E_model_path + str(epoch_number)
    Z_model_path = Z_model_path + str(epoch_number)
    N_model_path = N_model_path + str(epoch_number)
    
    netE = Wav2Vec2Model.from_pretrained(E_model_path)
    netN = Wav2Vec2Model.from_pretrained(Z_model_path)
    netZ = Wav2Vec2Model.from_pretrained(N_model_path)
    
    
    netE = netE.to(device)
    netN = netN.to(device)
    netZ = netZ.to(device)
    
    
    
    # freeze encoder params
    for net in (netE, netN, netZ):
        net.eval()
        for p in net.parameters():
            p.requires_grad = False
    return netE, netN, netZ


# %%
def encode_with_wav2vec(dl, netE, netN, netZ, batch_size):
    
    enc_X = []
    enc_y = []
    enc_index = []

    with torch.no_grad():
        for idx, batch in enumerate(dl):
            # batch[0]: (B, T, 3)
            """
            if idx%10 == 0:
              print(idx)
            """
            x = batch[0].float().to(device)
            y = batch[1]
            index = batch[2]

            # split channels (B, T)
            E_b = x[:, :, 0]
            N_b = x[:, :, 1]
            Z_b = x[:, :, 2]

            # Wav2Vec2 expects (B, T)
            out_E = netE(E_b).last_hidden_state      # (B, T_feat, D)
            out_N = netN(N_b).last_hidden_state
            out_Z = netZ(Z_b).last_hidden_state

            # make them (B, D, T_feat) like conv feature maps
            out_E = out_E.transpose(1, 2)  # (B, D, T_feat)
            out_N = out_N.transpose(1, 2)
            out_Z = out_Z.transpose(1, 2)

            # concat along "channel" dimension
            out_chs = torch.cat((out_E, out_N, out_Z), dim=1)  # (B, 3D, T_feat)

            enc_X.append(out_chs.cpu())
            enc_y.append(y.cpu())
            enc_index.append(index.cpu())

    # concatenate all batches
    enc_X = torch.cat(enc_X, dim=0)      # (N, 3D, T_feat)
    enc_y = torch.cat(enc_y, dim=0)      # (N, ...)
    enc_index = torch.cat(enc_index, dim=0)
    """
    print(
        "enc_X.shape", enc_X.shape,
        "enc_y.shape", enc_y.shape,
        "enc_index.shape", enc_index.shape
    )
    """
    dataset = TensorDataset(enc_X, enc_y, enc_index)
    new_dl = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, drop_last=True
    )
    return new_dl





# %% [markdown]
# ## Training Loop

# %%
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm


# %%
# Store the accuracies

accuracies = {}

# %%


number_runs = 10

for run in range(number_runs):
    print(f"Run {run}")

    # convert numpy arrays to torch.utils.data.DataLoader
    batch_size = 128
    tr_dl = create_dataloader(X=X_train, y=y_train, index=index_train,target_dataset="train_dataset", batch_size=batch_size) # normalizatoin needed??+
    val_dl = create_dataloader(X=X_val, y=y_val, index=index_val,target_dataset="val_dataset", batch_size=batch_size)
    test_dl = create_dataloader(X=X_test, y=y_test, index=index_test,target_dataset="test_dataset", batch_size=batch_size)

    epochs_wav2vec = [i for i in range(1,11)]
    
    for epoch_num in epochs_wav2vec:
        print(f"Epoch Model Running {epoch_num}\n")
        netE, netN, netZ = load_model(epoch_num)
    
        #print("Train:")
        tr_dl_encoded = encode_with_wav2vec(tr_dl, netE, netN, netZ, batch_size)
        
        #print("Val:")
        val_dl_encoded = encode_with_wav2vec(val_dl, netE, netN, netZ, batch_size)
        
        #print("Test:")
        test_dl_encoded = encode_with_wav2vec(test_dl, netE, netN, netZ, batch_size)
        
        # sanity check: frozen params
        pytorch_total_params = sum(p.numel() for p in netE.parameters())
        pytorch_total_trainable_params = sum(p.numel() for p in netE.parameters() if p.requires_grad)
        """
        print(
            "Frozen Wav2Vec2 encoder: pytorch_total_params:",
            pytorch_total_params,
            ", pytorch_total_trainable_params:",
            pytorch_total_trainable_params,
        )
    
    
        """
    
        if torch.cuda.is_available():
          dev = "cuda"
        else:
          dev = "cpu"
    
        CLASSIFICATION_HEAD = 1 #1) simple lightweight CNN, 2) Simple CNN, 3) Simple Head
        
        learning_rates = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2] # <-- grid of LRs to try
        num_epochs = 20
        
        inp_size = X_train.shape[1]
        out_size = y_train.shape[1]
        s_max = False
        
        loss_function = nn.CrossEntropyLoss()
        
        # To track the best across ALL learning rates
        best_overall_val_loss = np.inf
        best_overall_state_dict = None
        best_overall_lr = None
        
        for lr in learning_rates:
            print("\n" + "="*60)
            print(f"Training with learning rate = {lr}")
            print("="*60)
        
            # New model + optimizer for this LR
            if CLASSIFICATION_HEAD == 1:
              model = SimpleCNNLightweight().to(device)
                
            elif CLASSIFICATION_HEAD == 2:
              model = SimpleCNN().to(device)
            else:
              model = SimpleHead().to(device)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.001)
        
            # Track best model for THIS LR (by validation loss)
            best_model_lr = type(model)().to(device)
            min_val_loss_lr = np.inf
        
            loss_history_tr = []
            loss_history_val = []
            acc_history_tr = []
            acc_history_val = []
        
            for epoch in range(num_epochs):
                # ------------------ TRAIN ------------------
                model.train()
                sum_loss_tr = 0.0
                sum_acc_tr = 0.0
        
                for idx, batch in tqdm(enumerate(tr_dl_encoded), total=len(tr_dl_encoded), leave=False):
                    model.zero_grad()
                    inp = batch[0].to(device)
                    label = batch[1].to(device)
        
                    output = model(inp, softmax=s_max)
                    label = torch.argmax(label, dim=1)  # one-hot -> class index
        
                    current_loss = F.cross_entropy(output, label)
                    current_loss.backward()
                    optimizer.step()
        
                    sum_loss_tr += current_loss.item() * inp.size(0)  # batch_size
                    confusion_matrix = torch.zeros(out_size, out_size, device=device)
                    _, preds = torch.max(output, 1)
                    classes = label
        
                    for t, p in zip(classes, preds.view(-1)):
                        confusion_matrix[t.long(), p.long()] += 1
                    curr_avg_accuracy = (
                        torch.mean(confusion_matrix.diag() / confusion_matrix.sum(1)).item()
                        * 100
                    )
                    sum_acc_tr += curr_avg_accuracy
        
                curr_tr_loss = sum_loss_tr / len(tr_dl)
                loss_history_tr.append(curr_tr_loss)
                curr_tr_acc = sum_acc_tr / len(tr_dl)
                acc_history_tr.append(curr_tr_acc)
        
                # ------------------ VALID ------------------
                model.eval()
                with torch.no_grad():
                    sum_loss_val = 0.0
                    sum_acc_val = 0.0
        
                    for idx, batch in tqdm(enumerate(val_dl_encoded), total=len(val_dl_encoded), leave=False):
                        inp = batch[0].to(device)
                        label = batch[1].to(device)
        
                        output = model(inp, softmax=s_max)
                        label = torch.argmax(label, dim=1)
        
                        sum_loss_val += F.cross_entropy(output, label).item() * inp.size(0)
                        confusion_matrix = torch.zeros(out_size, out_size, device=device)
                        _, preds = torch.max(output, 1)
                        classes = label
        
                        for t, p in zip(classes, preds.view(-1)):
                            confusion_matrix[t.long(), p.long()] += 1
                        curr_avg_accuracy = (
                            torch.mean(confusion_matrix.diag() / confusion_matrix.sum(1)).item()
                            * 100
                        )
                        sum_acc_val += curr_avg_accuracy
        
                    curr_val_loss = sum_loss_val / len(val_dl)
                    loss_history_val.append(curr_val_loss)
                    curr_val_acc = sum_acc_val / len(val_dl)
                    acc_history_val.append(curr_val_acc)
        
                    # Track best model for THIS LR
                    if curr_val_loss < min_val_loss_lr:
                        min_val_loss_lr = curr_val_loss
                        best_model_lr.load_state_dict(model.state_dict())
                        #print(f"  [LR {lr}] New best epoch: {epoch+1}, val_loss={curr_val_loss:.4f}")
                """
                print(
                    f"[LR {lr}] Epoch {epoch+1:03d} "
                    f"Train Loss: {curr_tr_loss:.4f}, Val Loss: {curr_val_loss:.4f}, "
                    f"Train Acc: {curr_tr_acc:.2f}, Val Acc: {curr_val_acc:.2f}"
                )
                """
            # ------------------ Compare this LR to overall best ------------------
            #print(f"Best val loss for LR {lr}: {min_val_loss_lr:.4f}")
            if min_val_loss_lr < best_overall_val_loss:
                best_overall_val_loss = min_val_loss_lr
                best_overall_state_dict = copy.deepcopy(best_model_lr.state_dict())
                best_overall_lr = lr
        
        print("\n" + "#"*60)
        print(f"BEST LR: {best_overall_lr} with val_loss={best_overall_val_loss:.4f}")
        print("#"*60)
        
        # ------------------ Rebuild best model and run TEST ------------------
        if CLASSIFICATION_HEAD == 1:
          best_model = SimpleCNNLightweight().to(device)
        elif CLASSIFICATION_HEAD == 2:
          best_model = SimpleCNN().to(device)
        else:
          best_model = SimpleHead().to(device)
            
        
        best_model.load_state_dict(best_overall_state_dict)
        best_model.eval()
        
        inputte = []
        labeltte = []
        outputte = []
        indexte = []
        confusion_matrix = torch.zeros(out_size, out_size)
        
        with torch.no_grad():
            sum_loss_te = 0.0
            for idx, batch in tqdm(enumerate(test_dl_encoded), total=len(test_dl_encoded)):
                inp = batch[0].to(device)
                inputte.append(inp)
                label = batch[1].to(device)
                label = torch.argmax(label, dim=1)
                labeltte.append(label)
                indexte.append(batch[2].to(device))
        
                output = best_model(inp, softmax=s_max)
                _, preds = torch.max(output, 1)
                classes = label
                for t, p in zip(classes, preds.view(-1)):
                    confusion_matrix[t.long(), p.long()] += 1
                outputte.append(output)
                sum_loss_te += loss_function(output, label).item() * inp.size(0)
        
            curr_te_loss = sum_loss_te / len(test_dl)
            print("curr_te_loss: ", curr_te_loss)
        
        print("confusion_matrix", confusion_matrix)
        print(
            "per-class accuracy: ",
            [float("{:.2f}".format((t.item()) * 100)) for t in confusion_matrix.diag() / confusion_matrix.sum(1)],
        )
        avg_accuracy = (torch.mean(confusion_matrix.diag() / confusion_matrix.sum(1)).item()) * 100
        print("Average accuracy: ", "{:.2f}".format(avg_accuracy), "%")
    
        # ADDED save accuracy for this model
        epoch_num_str = str(epoch_num)
        if epoch_num_str not in accuracies.keys():
            accuracies[epoch_num_str] = [avg_accuracy]
        else:
            accuracies[epoch_num_str].append(avg_accuracy)
  

# %%
print(accuracies)

# %%
import numpy as np
accuarcies_std = {i: float(np.std(j)) for i,j in accuracies.items()}
accuarcies_mean = {i: float(np.mean(j)) for i,j in accuracies.items()}
print(accuarcies_std)
print(accuarcies_mean)

# %%
epochs  = [i for i in range(1,11)]
accuracy_df = pd.DataFrame({"Model": epochs, "Accuracy Mean": accuarcies_mean.values(), "Accuracy STD": accuarcies_std.values()})
accuracy_df.to_csv("10Model_epoch1to10_accuracy_full.csv") # CHANGE FILE NAME 

# %%
import matplotlib.pyplot as plt
"""
# Example data
epochs = list(range(1, 11))


plt.figure(figsize=(8, 5))
plt.plot(epochs, accuracies, marker='o')
plt.title("Accuracy per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()
"""

# %%
"""
import pandas as pd
accuracy_df = pd.DataFrame({"Model": epochs, "Accuracy": accuracies})
accuracy_df.to_csv("Accuracy_1_to_10_epochs.csv")
"""




