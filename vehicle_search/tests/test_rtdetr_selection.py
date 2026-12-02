"""RT-DETR post-processing with the query index kept: the result is the output of transformers'
post_process_object_detection, restricted to vehicle labels, minus the second label of a query whose box appears twice.
Synthetic logits; CPU only, imports torch and transformers."""
import types

import numpy as np
import pytest


def test_one_vehicle_label_per_query():
    torch = pytest.importorskip("torch")
    from transformers import RTDetrImageProcessor

    from vehicle_search.detect import select_queries

    Q, C = 8, 8
    logits = torch.full((1, Q, C), -10.0)
    logits[0, 0, 2], logits[0, 0, 7] = 3.0, 1.0   # query 0: car and truck pass -> car only
    logits[0, 1, 7], logits[0, 1, 2] = 2.0, 0.5   # query 1: truck and car pass -> truck only
    logits[0, 2, 0] = 4.0                         # query 2: person only -> removed by the label filter
    logits[0, 3, 5] = -3.0                        # query 3: bus below the score threshold (0.047)
    logits[0, 4, 0], logits[0, 4, 5] = 5.0, 0.0   # query 4: person and bus (0.5) -> bus
    boxes = torch.rand(1, Q, 4, generator=torch.Generator().manual_seed(0)) * 0.5 + 0.25
    keep, sizes = torch.tensor([2, 5, 7]), [(100, 200)]

    s, lab, b, q = select_queries(logits, boxes, sizes, 0.1, keep)[0]
    assert q.tolist() == [0, 1, 4] and lab.tolist() == [2, 7, 5]
    assert np.allclose(s.numpy(), torch.sigmoid(torch.tensor([3.0, 2.0, 0.0])).numpy())

    lib = RTDetrImageProcessor().post_process_object_detection(types.SimpleNamespace(logits=logits, pred_boxes=boxes),
                                                               threshold=0.1, target_sizes=sizes)[0]
    m = torch.isin(lib["labels"], keep)
    lib_rows = [(float(x), tuple(y.tolist())) for x, y in zip(lib["scores"][m], lib["boxes"][m])]
    kept = [(float(x), tuple(y.tolist())) for x, y in zip(s, b)]
    assert all(r in lib_rows for r in kept)  # every kept row is a library row (same score, same box)
    dropped = [r for r in lib_rows if r not in kept]
    assert len(dropped) == 2 and {box for _, box in dropped} <= {box for _, box in kept}  # same-query duplicates only
