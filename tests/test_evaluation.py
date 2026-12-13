import math

import pytest
import torch

from miniclip.evaluation import RetrievalEvaluator


@pytest.fixture
def retrieval_inputs():
    return {
        "image_embeddings": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "text_embeddings": torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.8, 0.6]]),
        "image_ids": ["A", "B"],
        "caption_image_ids": ["A", "A", "B"],
    }


@pytest.fixture
def evaluator():
    return RetrievalEvaluator(ks=(1, 2), ndcg_ks=(2,))


def test_image_to_text_metrics(retrieval_inputs, evaluator):
    result = evaluator.evaluate(**retrieval_inputs)["image_to_text"]

    rank_2_discount = 1 / math.log2(3)

    # Image A candidates relevancy: [1, 0]
    dcg_a = 1
    ideal_dcg_a = 1 + rank_2_discount
    ndcg_a = dcg_a / ideal_dcg_a

    # Image B candidates relevancy: [0, 1]
    dcg_b = rank_2_discount
    ideal_dcg_b = 1
    ndcg_b = dcg_b / ideal_dcg_b

    expected_ndcg = (ndcg_a + ndcg_b) / 2
    recall_at_1 = (1 / 2 + 0) / 2
    recall_at_2 = (1 / 2 + 1) / 2
    assert result["metrics"] == pytest.approx(
        {"r@1": recall_at_1, "r@2": recall_at_2, "mrr": 0.75, "ndcg@2": expected_ndcg}
    )
    assert result["num_queries"] == 2
    assert result["gallery_size"] == 3


def test_text_to_image_metrics(retrieval_inputs, evaluator):
    result = evaluator.evaluate(**retrieval_inputs)["text_to_image"]

    assert result["metrics"] == pytest.approx({"r@1": 1 / 3, "r@2": 1.0, "mrr": 2 / 3})
    assert result["num_queries"] == 3
    assert result["gallery_size"] == 2
