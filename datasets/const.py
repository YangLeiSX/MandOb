import os
_DATASET_DIR = os.path.dirname(os.path.abspath(__file__))

PINYIN_SEP_TABLE_PATH = os.path.join(_DATASET_DIR, 'pinyin_sep_table.json')

CHARACTER_VOCAB_PATH = os.path.join(_DATASET_DIR, "character.vocab")

WORD_VOCAB_PATH = os.path.join(_DATASET_DIR, "word_vocab.txt")

helper_vocab = ["<PAD>", "<BOS>", "<EOS>", "<SPACE>", "<UNK>"]
PAD = 0
BOS = 1
EOS = 2
SPACE = 3
UNK = 4

pinyin_initial_vocab = [
    "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "q", "r",
    "s", "t", "w", "x", "y", "z", "ch", "zh", "sh"
]

pinyin_final_vocab = [
    "a", "e", "o", "i", "u", "v",
    "er", "ou", "ua", "iao", "ie", "uo", "uai", "ve",
    "ao", "ia", "ing", "in", "an", "ang", "en", "eng",
    "ai", "ei", "uan", "ong", "iu", "ue", "ian", "ui", "un",
    "iang", "iong", "uang"
]

pinyin_easy_final_vocab = [
    'a', 'o', 'e', 'i', 'u', 'v',
    'ai', 'ei', 'ui',
    'ao', 'ou', 'iu',
    'ie', 've', 'er',
    'an', 'en', 'in', 'un',
    'ang', 'eng', 'ing', 'ong',
]

pinyin_complex_final_vocab = [
    'ia', 'ian', 'iao', 'iang','iong',
    'ua', 'uai', 'uo','uan', 'uang',
    'ue',
]

phoneme_vocab = [
    " ",
    "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "q", "r",
    "s", "t", "x", "y", "z", "ch", "zh", "sh", 
    "a", "o", "e", "i", "u", "v",
    "ai", "ei", "ao", "ou", "er", "ng",
]

viseme_dict = {
    # 开口呼
    0: ['b', 'p', 'm'],
    1: ['f'],
    2: ['d', 't', 'n'],
    3: ['l'],
    4: ['g', 'k', 'h'],
    5: ['j', 'q', 'x'],
    6: ['zh', 'ch', 'sh', 'r'],
    7: ['z', 'c', 's'],
    # 闭口呼
    8: ['B', 'P', 'M'],
    9: ['F'],
    10: ['D', 'T', 'N'],
    11: ['L'],
    12: ['G', 'K', 'H'],
    13: ['J', 'Q', 'X'],
    14: ['ZH', 'CH', 'SH', 'R'],
    15: ['Z', 'C', 'S'],
    # 韵母
    16: ['a', 'ang'],
    17: ['ai', 'an'],
    18: ['ao'],
    19: ['o'],
    20: ['ou'],
    21: ['e', 'eng'],
    22: ['ei', 'en'],
    23: ['er'],
    24: ['i'],
    25: ['u'],
    26: ['v'],
    # ['i1'], ['i2']
    27: ['zi', 'ci', 'si'], # ['i1']'
    28: ['zhi', 'chi', 'shi', 'ri'], # ['i2']
    29: [''] # ['_'] 表示暂停,空白,无声
}

viseme_complex_parse_dict = {
    'ia': ['i', 'a'],
    'ie': ['i', 'e'],
    'in': ['i', 'ei'],
    'ing': ['i', 'eng'],
    'iao': ['i', 'ao'],
    'iou': ['i', 'ou'],
    'ian': ['i', 'an'],
    'iang': ['i', 'ang'],
    'iu': ['i', 'u'],
    'ui': ['u', 'i'],
    'ua': ['u', 'a'],
    'uo': ['u', 'o'],
    'uai': ['u', 'ai'],
    'uei': ['u', 'ei'],
    'uan': ['u', 'an'],
    'van': ['v','an'],
    'un': ['u', 'en'],
    'uang': ['u', 'ang'],
    'ueng': ['u', 'eng'],
    'uen': ['u', 'en'],
    'ong': ['u', 'eng'],
    'iuan': ['v', 'an'],
    'iue': ['v', 'e'],
    've': ['v', 'e'],
    'ue': ['v', 'e'],
    'vn':['v','en'],
    'iun': ['v', 'en'],
    'iong': ['v', 'eng'],
    # 不知道为什么pypinyin里面"哟"会被解析成'yo'和'io'
    'io': ['i', 'o'],
}

viseme_dict_display = {
    # 开口呼
    0: 'p',
    1: 'f',
    2: 'd',
    3: 'l',
    4: 'g',
    5: 'q',
    6: 'r',
    7: 'z',
    # 闭口呼
    8: 'P',
    9: 'F',
    10: 'D',
    11: 'L',
    12: 'G',
    13: 'Q',
    14: 'R',
    15: 'Z',
    # 韵母
    16: 'a',
    17: 'ai',
    18: 'ao',
    19: 'o',
    20: 'ou',
    21: 'e',
    22: 'ei',
    23: 'er',
    24: 'i',
    25: 'u',
    26: 'v',
    27: 'i1',
    28: 'i2',
    29: '', # ['_'] 表示暂停,空白,无声
}
