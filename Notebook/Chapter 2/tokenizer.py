import re


class NaiveTokenizer:
    def __init__(self, vocab):
        self.text_map = vocab
        self.id_map = {i: s for s, i in vocab.items()}
        self.regex = r'([,.:;?_!"()\']|--|\s)'

    def encode(self, text):
        preprocessed = re.split(self.regex, text)
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        preprocessed = [item if item in self.text_map
                       else "<|unk|>" for item in preprocessed]

        ids = [self.text_map[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.id_map[i] for i in ids])

        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text
