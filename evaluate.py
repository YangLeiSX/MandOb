#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate MandOb lip reading model on CMLR test set."""

import argparse
import csv
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import editdistance
from inference import LipReadingInference


def parse_sample_path(raw_path):
    """Convert 's4/20110304_section_4_002.92_004.59' to 's4/20110304/section_4_002.92_004.59'."""
    match = re.match(r'^(s\d+)/(\d{8})_(section_.+)$', raw_path)
    if match:
        speaker, date, section = match.groups()
        return os.path.join(speaker, date, section)
    return raw_path


def read_label(text_path):
    """Read ground truth from label file (first line)."""
    with open(text_path, 'r', encoding='utf-8') as f:
        return f.readline().strip()


def compute_cer(pred_str, gt_str):
    """Compute Character Error Rate without capping at 1.0."""
    if len(gt_str) == 0:
        return 0.0 if len(pred_str) == 0 else float('inf')
    return editdistance.eval(pred_str, gt_str) / len(gt_str)


def main():
    parser = argparse.ArgumentParser(description='Evaluate MandOb on CMLR test set')
    parser.add_argument('--test_csv', type=str, default=None,
                        help='Path to test.csv listing samples')
    parser.add_argument('--npz_dir', type=str, default=None,
                        help='Directory containing npz files')
    parser.add_argument('--text_dir', type=str, default=None,
                        help='Directory containing ground truth text files')
    parser.add_argument('--ckpt', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'], help='Device for inference')
    parser.add_argument('--decode_mode', type=str, default='greedy',
                        choices=['greedy', 'beam'], help='Decoding mode')
    parser.add_argument('--beam_size', type=int, default=12,
                        help='Beam size for beam search')
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV file for results')

    args = parser.parse_args()

    app_dir = os.path.dirname(os.path.abspath(__file__))

    if args.test_csv is None:
        args.test_csv = os.path.join(app_dir, '..', 'metadata', 'cmlr', 'cmlr_unseen_full', 'test_data.csv')
        if not os.path.exists(args.test_csv):
            print(f"Error: test.csv not found at default path: {args.test_csv}")
            sys.exit(1)

    if args.npz_dir is None:
        args.npz_dir = '/data/users/leiyang/dataset/CMLR/mouth_96'

    if args.text_dir is None:
        args.text_dir = '/data/users/leiyang/dataset/CMLRdataset/text'

    if args.ckpt is None:
        args.ckpt = os.path.join(app_dir, 'checkpoints', 'CMLR-CER-0.1980.ckpt')

    if args.output is None:
        args.output = os.path.join(app_dir, 'eval_results.csv')

    if not os.path.exists(args.test_csv):
        print(f"Error: test_csv not found: {args.test_csv}")
        sys.exit(1)

    if not os.path.exists(args.ckpt):
        print(f"Error: checkpoint not found: {args.ckpt}")
        sys.exit(1)

    inferencer = LipReadingInference(
        ckpt_path=args.ckpt,
        device=args.device,
        decode_mode=args.decode_mode,
        beam_size=args.beam_size
    )

    with open(args.test_csv, 'r') as f:
        sample_paths = [line.strip() for line in f if line.strip()]

    total_samples = len(sample_paths)
    print(f"\nEvaluating {total_samples} samples...")
    print(f"NPZ dir:   {args.npz_dir}")
    print(f"Text dir:  {args.text_dir}")
    print(f"Output:    {args.output}\n")

    total_cer = 0.0
    valid_count = 0
    error_count = 0
    skipped_count = 0

    with open(args.output, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['ch_cer', 'gt_str', 'pred_str', 'sample_path'])

        for idx, raw_path in enumerate(sample_paths):
            sample_path = parse_sample_path(raw_path)
            npz_path = os.path.join(args.npz_dir, sample_path + '.npz')
            text_path = os.path.join(args.text_dir, sample_path + '.txt')

            if not os.path.exists(npz_path):
                print(f"  [SKIP] npz not found: {npz_path}")
                skipped_count += 1
                continue

            if not os.path.exists(text_path):
                print(f"  [SKIP] text not found: {text_path}")
                skipped_count += 1
                continue

            gt_str = read_label(text_path)

            try:
                pred_str, _ = inferencer.infer(npz_path)
            except Exception as e:
                print(f"  [ERROR] inference failed for {sample_path}: {e}")
                error_count += 1
                writer.writerow(['ERROR', gt_str, '', sample_path])
                continue

            cer = compute_cer(pred_str, gt_str)
            total_cer += cer
            valid_count += 1

            writer.writerow([f'{cer:.4f}', gt_str, pred_str, sample_path])

            if (idx + 1) % 100 == 0:
                running_cer = total_cer / valid_count if valid_count > 0 else 0
                print(f"  [{idx+1}/{total_samples}] running CER: {running_cer:.4f}")

    final_cer = total_cer / valid_count if valid_count > 0 else 0

    print(f"\n{'='*50}")
    print(f"Evaluation Complete")
    print(f"{'='*50}")
    print(f"Total samples:    {total_samples}")
    print(f"Evaluated:        {valid_count}")
    print(f"Skipped:          {skipped_count}")
    print(f"Errors:           {error_count}")
    print(f"CER:              {final_cer:.4f}")
    print(f"Results saved to: {args.output}")


if __name__ == '__main__':
    main()
