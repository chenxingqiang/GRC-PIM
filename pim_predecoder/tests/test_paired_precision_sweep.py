"""The sweep's in-memory legacy quantiser is the V1 ROM, byte for byte."""
import numpy as np
import torch

from pim_predecoder.core.gemv_calibrator import GEMVResidualCalibrator
from pim_predecoder.hw.legacy_int8 import LegacyGemvMlpHw as GemvMlpHw
from pim_predecoder.scripts import paired_precision_diagnostic as diag
from pim_predecoder.scripts.paired_precision_sweep import quantised_hw


def test_quantised_hw_matches_released_rom():
    model = GEMVResidualCalibrator()
    model.load_state_dict(torch.load(diag.REPO / diag.CHECKPOINT, weights_only=True,
                                     map_location="cpu"))
    mem, rom = quantised_hw(model), GemvMlpHw.from_weights_dir()
    for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "gate_w", "gate_b"):
        np.testing.assert_array_equal(getattr(mem, name), getattr(rom, name))
    x = np.arange(-6, 7, dtype=np.int8)
    a = np.array([3, 1, -2], np.int8)
    assert mem.forward(x, a)[0].tolist() == rom.forward(x, a)[0].tolist()
    assert mem.forward(x, a)[1] == rom.forward(x, a)[1]
