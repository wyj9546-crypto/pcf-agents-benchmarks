"""Spelling/stem equivalence for recall; catalogue strings are never rewritten."""
from functools import lru_cache
from pathlib import Path
import re
import sqlite3
import unicodedata


SPELLINGS = {
    'aluminium': 'aluminum', 'fibre': 'fiber', 'fibres': 'fibers',
    'sulphur': 'sulfur', 'sulphate': 'sulfate', 'sulphates': 'sulfates',
    'sulphide': 'sulfide', 'mould': 'mold', 'moulding': 'molding',
    'colour': 'color', 'favour': 'favor', 'behaviour': 'behavior',
    'neighbour': 'neighbor', 'labour': 'labor', 'honour': 'honor',
    'odour': 'odor', 'rumour': 'rumor', 'harbour': 'harbor',
}


def tokens(text):
    return re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', str(text or '')).casefold())


def canonical(word):
    word = unicodedata.normalize('NFKC', word).casefold()
    word = SPELLINGS.get(word, word)
    # Productive British/American suffixes, not arbitrary substring matching.
    word = re.sub(r'is(er|ers|ed|ing|ation|ations|e|es)$', r'iz\1', word)
    word = re.sub(r'ys(e|es|ed|ing)$', r'yz\1', word)
    if len(word) > 4 and word.isalpha():
        if word.endswith('ies'):
            word = word[:-3] + 'y'
        elif word.endswith(('sses', 'ches', 'shes', 'xes', 'zes')):
            word = word[:-2]
        elif word.endswith('s') and not word.endswith(('ss', 'us', 'is')):
            word = word[:-1]
        if len(word) > 6 and word.endswith('ing'):
            word = word[:-3]
        elif len(word) > 5 and word.endswith('ed'):
            word = word[:-2]
    return SPELLINGS.get(word, word)


@lru_cache(maxsize=8)
def _vocabulary(path, mtime, size):
    connection = sqlite3.connect(Path(path).as_uri() + '?mode=ro', uri=True)
    try:
        vocabulary = {}
        for row in connection.execute('SELECT name,product,geography FROM records'):
            for value in row:
                for word in tokens(value):
                    vocabulary.setdefault(canonical(word), set()).add(word)
        return {key: tuple(sorted(value)) for key, value in vocabulary.items()}
    finally:
        connection.close()


def vocabulary(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _vocabulary(str(path), stat.st_mtime_ns, stat.st_size)


def fts_query(text, vocab, *, operator='AND'):
    groups = []
    for word in dict.fromkeys(tokens(text)):
        variants = set(vocab.get(canonical(word), ())) | {word}
        groups.append('(' + ' OR '.join('"' + w.replace('"', '""') + '"'
                                       for w in sorted(variants)) + ')')
    return (' ' + operator + ' ').join(groups)


def word_set(text):
    return {canonical(w) for w in tokens(text)}
