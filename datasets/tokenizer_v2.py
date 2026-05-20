#! /usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in
import json
from itertools import groupby

# Third-Party
import numpy as np
from pypinyin import lazy_pinyin

# User-Define
from datasets.const import (
    helper_vocab,
    phoneme_vocab,
    CHARACTER_VOCAB_PATH,
)

import os
_DATASET_DIR = os.path.dirname(os.path.abspath(__file__))

PHONEME_SEP_PATH = os.path.join(_DATASET_DIR, 'phoneme_sep.json')
VISEME_GROUP_PATH = os.path.join(_DATASET_DIR, 'ph_vi_group.json')

class PhonemeVocab:
    """
    声母和韵母的拼音分词器
    """
    def __init__(self) -> None:
        self.helper_token = helper_vocab

        self.total_vocab = (
            helper_vocab + phoneme_vocab
        )

        self.vocab_size = len(self.total_vocab)

        self.rev_vocab = {}
        for idx, item in enumerate(self.total_vocab):
            self.rev_vocab[item] = idx

        with open(PHONEME_SEP_PATH, 'r', encoding='utf-8') as fin:
            self.sep_table = json.load(fin)

    def generate_phoneme(self, textline):
        syllable_list = lazy_pinyin(textline)

        phoneme_list = []
        for item_py in syllable_list:

            seps = self.sep_table[item_py]

            phoneme_list.extend(
                [sep for sep in seps if sep != '']
            )

        return phoneme_list

    def tokenize(self, textline):
        """ tokenize """
        if isinstance(textline, list):
            textline = ''.join(textline)

        phoneme_list = self.generate_phoneme(textline)

        token_list = [self.rev_vocab[item] for item in phoneme_list]

        return token_list

    def decode(self, tokens):
        """ decode """
        strip_tokens = [
            token
            for token in tokens
            if token >= len(self.helper_token)
        ]

        return "".join([
            self.total_vocab[token_idx]
            for token_idx in strip_tokens
        ])

    def decode_ctc(self, tokens: list, pad_idx=0):
        """ ctc decode """
        # ctc结果首先进行归并
        tokens = np.array([x[0] for x in groupby(tokens)])
        tokens = list(tokens[tokens != pad_idx])

        return self.decode(tokens)

class VisemeVocabV2:
    """
    VisemeVocabV2 基于语言学研究的视位映射
    """
    def __init__(self, py_vocab) -> None:
        # 需要传入一个拼音词典
        assert isinstance(py_vocab, PhonemeVocab)

        self.py_vocab = py_vocab

        self.helper_token = helper_vocab

        with open(VISEME_GROUP_PATH, 'r', encoding='utf-8') as fin:
            self.viseme_group_dict = json.load(fin)

        self.rev_vocab = {}
        for group in self.viseme_group_dict.values():
            for item in group['pinyin']:
                self.rev_vocab[item] = group['label_id'] + len(self.helper_token)

        self.vocab_size = len(self.helper_token) + len(self.viseme_group_dict)

    def tokenize(self, textline):
        """ tokenize """
        if isinstance(textline, list):
            textline = ''.join(textline)

        phoneme_list = self.py_vocab.generate_phoneme(textline)

        vi_token = [self.rev_vocab[item] for item in phoneme_list]
        return vi_token

    def decode(self, tokens):
        """ decode """
        strip_tokens = [
            token
            for token in tokens
            if token >= len(self.helper_token)
        ]

        return ''.join([
            self.viseme_group_dict[token_idx-len(self.helper_token)]['pinyin'][0]
            for token_idx in strip_tokens
        ])

    def decode_ctc(self, tokens, pad_idx=0):
        """ ctc decode """
        # ctc结果首先进行归并然后再去掉silence token
        tokens = np.array([x[0] for x in groupby(tokens)])
        tokens = list(tokens[tokens != pad_idx])

        return self.decode(tokens)

class CharacterVocab:
    """ 单字级别token """
    def __init__(self) -> None:
        with open(CHARACTER_VOCAB_PATH, 'r', encoding='utf-8') as fin:
            character_list = [line.strip() for line in fin.readlines()]

        self.helper_vocab = helper_vocab
        self.total_vocab = (
            helper_vocab + character_list
        )
        self.vocab_size = len(self.total_vocab)

        self.rev_vocab = {}
        for idx, item in enumerate(self.total_vocab):
            self.rev_vocab[item] = idx

    def tokenize(self, text_line):
        """ tokenized """
        token_list = []
        for char in text_line:
            if char not in self.rev_vocab.keys():
                char = '<UNK>'

            token_list.append(self.rev_vocab[char])
        return token_list

    def decode(self, tokens):
        """ decode """
        strip_tokens = [
            token
            for token in tokens
            if token >= len(self.helper_vocab)
        ]

        return ''.join([
            self.total_vocab[token_idx]
            for token_idx in strip_tokens
        ])

    def decode_ctc(self, tokens, pad_idx=0):
        """
        ctc decode
        """
        tokens = np.array([x[0] for x in groupby(tokens)])
        tokens = list(tokens[tokens != pad_idx])

        return self.decode(tokens)
