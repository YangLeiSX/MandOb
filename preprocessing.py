import numpy as np
import torch


def load_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    img_seq = data['data']
    return img_seq


def preprocess_frames(frames, img_size=(88, 88), mean=0.421, std=0.165):
    # frames shape: (T, H, W) or (T, H, W, C)
    if frames.ndim == 4:
        # Convert RGB to grayscale using standard luminance formula
        frames = 0.2989 * frames[:, :, :, 0] + 0.5870 * frames[:, :, :, 1] + 0.1140 * frames[:, :, :, 2]

    frames = frames.astype(np.float32)
    frames = frames / 255.0

    n_frames, height, width = frames.shape
    tgt_h, tgt_w = img_size
    delta_h = (height - tgt_h) // 2
    delta_w = (width - tgt_w) // 2
    frames = frames[:, delta_h:delta_h+tgt_h, delta_w:delta_w+tgt_w]

    frames = (frames - mean) / std

    frames_tensor = torch.tensor(frames, dtype=torch.float32).unsqueeze(0)

    return frames_tensor


def prepare_batch(frames_tensor):
    seq_len = frames_tensor.shape[1]
    frames_lens = torch.tensor([seq_len], dtype=torch.long)
    return frames_tensor.unsqueeze(0), frames_lens
