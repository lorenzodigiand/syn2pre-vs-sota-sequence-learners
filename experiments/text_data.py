"""Character corpus: the English prose of the Python language reference (pydoc_data.topics),
shipped with CPython (no download). Lower-cased; whitespace collapsed; rare symbols -> '#'."""
import re
from pydoc_data.topics import topics
KEEP = set("abcdefghijklmnopqrstuvwxyz0123456789 .,;:'\"()_-=")


def corpus():
    t = '\n'.join(topics[k] for k in sorted(topics)).lower()
    t = re.sub(r'\s+', ' ', t)
    t = ''.join(c if c in KEEP else '#' for c in t)
    return t


def splits():
    t = corpus(); n = len(t)
    train, val, test = t[:int(.85 * n)], t[int(.85 * n):int(.90 * n)], t[int(.90 * n):]
    vocab = sorted(set(t))
    return train, val, test, vocab
