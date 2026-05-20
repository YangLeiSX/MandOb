import os
import time
import torch
from preprocessing import load_npz, preprocess_frames, prepare_batch
from datasets.tokenizer_v2 import CharacterVocab
from models.lipreading_model import LipReadingMandOb


class LipReadingInference:
    def __init__(self, ckpt_path, device='cpu', decode_mode='greedy', beam_size=12):
        self.device = device
        self.decode_mode = decode_mode
        self.beam_size = beam_size

        self.ch_tokenizer = CharacterVocab()
        vocab_size = self.ch_tokenizer.vocab_size

        self.model = LipReadingMandOb(
            d_model=512,
            vocab_size=vocab_size,
            py_vocab_size=40,
            vi_vocab_size=20,
        )

        state_dict = torch.load(ckpt_path, map_location='cpu')
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']

        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('model.'):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v

        self.model.load_state_dict(new_state_dict, strict=True)

        self.model.to(self.device)
        self.model.eval()

        print(f"Model loaded from {ckpt_path}")
        print(f"Running on {self.device}")
        print(f"Decode mode: {self.decode_mode}")

    def infer(self, npz_path):
        frames = load_npz(npz_path)
        frames_tensor = preprocess_frames(frames)
        batch_frames, batch_lens = prepare_batch(frames_tensor)

        batch_frames = batch_frames.to(self.device)
        batch_lens = batch_lens.to(self.device)

        start_time = time.time()
        with torch.no_grad():
            if self.decode_mode == 'greedy':
                preds, pred_lens = self.model.predict(
                    frames=batch_frames,
                    frames_lens=batch_lens,
                    max_seq_len=48,
                )
            else:
                preds, pred_lens = self.model.beam_search(
                    frames=batch_frames,
                    frames_lens=batch_lens,
                    beam_size=self.beam_size,
                    max_seq_len=48,
                    temporature=0.8
                )
        elapsed = time.time() - start_time

        pred_seq = preds[0, :pred_lens[0].item()].tolist()
        pred_str = self.ch_tokenizer.decode(pred_seq)

        return pred_str, elapsed
