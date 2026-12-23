"""Per-width training-loss log of train_elastic.ElasticTrainer (no model needed)."""
import random

from delvlm.train_elastic import ElasticTrainer


def _trainer():
    t = ElasticTrainer.__new__(ElasticTrainer)
    t._by_point = {}
    return t


def test_means_per_width_and_level_then_reset():
    t = _trainer()
    t._record([(576, 0.5)] * 8, 1.0, 2.0)
    t._record([(36, 0.5)] * 8, 3.0, 4.0)
    t._record([(36, 1.0)] * 8, 5.0, 6.0)
    d = t._point_logs()
    assert (d["ce_w0.5"], d["kd_w0.5"], d["n_w0.5"]) == (2.0, 3.0, 2)
    assert (d["ce_w1.0"], d["n_w1.0"]) == (5.0, 1)
    assert (d["ce_N36"], d["kd_N36"], d["n_N36"]) == (4.0, 5.0, 2)
    assert "ce_w0.25" not in d
    assert t._point_logs() == {}


def test_mixed_batches_are_not_attributed():
    t = _trainer()
    t._record([(576, 1.0), (36, 0.25)], 1.0, 1.0)
    assert t._point_logs() == {}


def test_logging_does_not_touch_the_sampling_rng():
    random.seed(0); a = [random.random() for _ in range(3)]
    random.seed(0); t = _trainer(); b = []
    for _ in range(3):
        b.append(random.random()); t._record([(36, 0.5)], 1.0, 1.0); t._point_logs()
    assert a == b  # a run with the log draws the same operating points as one without
