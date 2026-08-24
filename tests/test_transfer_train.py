import importlib


def test_tf_flag_present():
    m = importlib.import_module('train_transfer')
    assert hasattr(m, 'TF_AVAILABLE')
    assert isinstance(m.TF_AVAILABLE, bool)
