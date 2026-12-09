from pathlib import Path

import pandas as pd
import pytest
from transformers import BertTokenizerFast
from transformers.models.bert.tokenization_bert import BasicTokenizer


@pytest.fixture
def local_tokenizer(tmp_path, monkeypatch):
    captions_file = Path(__file__).resolve().parents[1] / "data/sample/captions.csv"
    basic_tokenizer = BasicTokenizer()
    captions = pd.read_csv(captions_file)["caption"]
    words = {
        token for caption in captions for token in basic_tokenizer.tokenize(caption)
    }

    special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text("\n".join(special_tokens + sorted(words)) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocabulary))
    monkeypatch.setattr(
        "miniclip.data.dataset.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: tokenizer,
    )
    return tokenizer
