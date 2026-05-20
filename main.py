#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import LipReadingInference


def main():
    parser = argparse.ArgumentParser(description='MandOb Lip Reading Inference')
    parser.add_argument('npz_path', type=str, help='Path to the npz file containing 96x96 mouth region frames')
    parser.add_argument('--ckpt', type=str, default=None, help='Path to model checkpoint (default: app/checkpoints/CMLR-CER-0.1980.ckpt)')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device to run inference on')
    parser.add_argument('--decode_mode', type=str, default='greedy', choices=['greedy', 'beam'], help='Decoding mode')
    parser.add_argument('--beam_size', type=int, default=12, help='Beam size for beam search decoding')

    args = parser.parse_args()

    if args.ckpt is None:
        args.ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'CMLR-CER-0.1980.ckpt')

    if not os.path.exists(args.npz_path):
        print(f"Error: npz file not found: {args.npz_path}")
        sys.exit(1)

    if not os.path.exists(args.ckpt):
        print(f"Error: checkpoint file not found: {args.ckpt}")
        sys.exit(1)

    inferencer = LipReadingInference(
        ckpt_path=args.ckpt,
        device=args.device,
        decode_mode=args.decode_mode,
        beam_size=args.beam_size
    )

    pred_str, elapsed = inferencer.infer(args.npz_path)

    print(f"Recognition Result: {pred_str}")
    print(f"Inference Time: {elapsed:.4f} seconds")


if __name__ == '__main__':
    main()
