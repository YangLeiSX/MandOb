import torch
from torch import nn

from models.video_cnn import VideoCNN
from models.conformer import Conformer, ConformerEncoderOnly, SwinGLU
from models.ctc_head import CTCHead
from models.greedy_decode import batch_greedy_decoder
from models.beam_decode import batch_beam_decoder
from models.contras_loss import SemanticLocalContrastiveLoss


class LipReadingMandOb(nn.Module):
    def __init__(self, d_model, vocab_size=3951, py_vocab_size=40, vi_vocab_size=20):
        super().__init__()

        self.visual_frontend = VideoCNN(d_model=d_model, with_se=True, gray_input=True)

        self.m_transformer = Conformer(
            prefeat_dim=d_model, d_model=d_model,
            num_encoder_layers=6, num_decoder_layers=3,
            decoder_vocab_size=vocab_size, dropout=0.1
        )

        self.vi_enc = ConformerEncoderOnly(
            prefeat_dim=d_model, d_model=d_model,
            num_encoder_layers=3, dropout=0.1
        )
        self.vi_ctc_head = CTCHead(vi_vocab_size, d_model)

        self.py_enc = ConformerEncoderOnly(
            prefeat_dim=d_model, d_model=d_model,
            num_encoder_layers=3, dropout=0.1
        )
        self.py_ctc_head = CTCHead(py_vocab_size, d_model)

        self.fusion = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            SwinGLU(d_model), nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

        self.ctc_head = CTCHead(vocab_size, d_model)

        self.build_v2p_mapping()
        self.align_loss = SemanticLocalContrastiveLoss(
            self.v2p_mapping_with_helper,
            num_viseme_classes=vi_vocab_size,
            num_phoneme_classes=py_vocab_size,
            window_size=13, temperature=0.07
        )

    def build_v2p_mapping(self):
        self.v2p_mapping_with_helper = {
            0: [0, 1, 2, 3, 4], 1: [0, 1, 2, 3, 4], 2: [0, 1, 2, 3, 4],
            3: [0, 1, 2, 3, 4], 4: [0, 1, 2, 3, 4],
            5: [5], 6: [6, 17, 15], 7: [9], 8: [8, 21, 16, 14],
            9: [10, 13, 11, 39], 10: [12, 18, 22], 11: [26, 25, 27, 19],
            12: [24, 7, 20], 13: [28], 14: [30, 29, 30, 38],
            15: [31, 31, 31, 23], 16: [32], 17: [33], 18: [34, 35],
            19: [36, 37]
        }

    @torch.no_grad()
    def predict(self, frames, frames_lens, max_seq_len=48):
        frames_feat = self.visual_frontend(frames)
        vi_feat = self.vi_enc.encoding(frames_feat, frames_lens)
        py_feat = self.py_enc.encoding(frames_feat, frames_lens)
        fusion_feat = self.fusion(torch.cat([frames_feat, vi_feat, py_feat], dim=-1)) + frames_feat
        memory = self.m_transformer.encoding(fusion_feat, frames_lens)
        return batch_greedy_decoder(self.m_transformer, memory=memory, memory_lens=frames_lens, max_seq_len=max_seq_len)

    @torch.no_grad()
    def beam_search(self, frames, frames_lens, beam_size=12, max_seq_len=256, temporature=1.0):
        frames_feat = self.visual_frontend(frames)
        vi_feat = self.vi_enc.encoding(frames_feat, frames_lens)
        py_feat = self.py_enc.encoding(frames_feat, frames_lens)
        fusion_feat = self.fusion(torch.cat([frames_feat, vi_feat, py_feat], dim=-1)) + frames_feat
        memory = self.m_transformer.encoding(fusion_feat, frames_lens)
        return batch_beam_decoder(self.m_transformer, memory=memory, memory_lens=frames_lens, beam_size=beam_size, max_seq_len=max_seq_len, temporature=temporature)
