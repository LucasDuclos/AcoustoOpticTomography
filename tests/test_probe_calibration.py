"""Tests for per-element probe calibration and calibrated grid mapping."""

import importlib
import inspect
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from AOT_biomaps.AOT_Acoustic.AcousticTools import (
    apply_probe_calibration,
    finalize_calibrated_emission,
    load_probe_calibration,
    save_probe_calibration,
    select_calibration_condition,
)

structured_module = importlib.import_module(
    "AOT_biomaps.AOT_Acoustic.StructuredWave"
)
focused_module = importlib.import_module("AOT_biomaps.AOT_Acoustic.FocusedWave")
main_module = importlib.import_module("AOT_biomaps.AOT_Acoustic._mainAcoustic")


def make_acoustic_params(focused=False):
    """Build minimal acoustic parameters for source-setup tests.

    Args:
        focused: Whether to include the focused-wave focal depth.

    Returns:
        SimpleNamespace containing the minimal params.acoustic dictionary.
    """
    emission = {
        "num_cycles": 1,
        "voltage": 1.0,
        "sensitivity": 1.0,
    }
    if focused:
        emission["Foc"] = 0.001
    return SimpleNamespace(acoustic={
        "probe": {
            "num_elements": 8,
            "element_width": 0.0002,
            "element_kerf": 0.00002,
        },
        "f_US": 6e6,
        "emission": emission,
        "useApod": False,
    })


def make_medium():
    """Build a minimal simulation grid for source-setup tests.

    Returns:
        SimpleNamespace describing an eight-element-compatible 2-D grid.
    """
    return SimpleNamespace(
        Nx_reshaped=128,
        dx_reshaped=0.00005,
        kgrid=SimpleNamespace(dt=1e-8),
        c_mean=1500.0,
    )


def make_source():
    """Build a minimal k-Wave-like source.

    Returns:
        SimpleNamespace with an empty p_mask and no pressure samples.
    """
    return SimpleNamespace(p_mask=np.zeros((128, 1), dtype=bool), p=None)


def make_structured_field(cross_talk):
    """Build a StructuredWave without running its heavy constructor.

    Args:
        cross_talk: Calibration matrix with shape (8, 8).

    Returns:
        StructuredWave instance ready for _set_up_source.
    """
    field = structured_module.StructuredWave.__new__(
        structured_module.StructuredWave
    )
    field.params = make_acoustic_params()
    field.medium = make_medium()
    field.pattern = SimpleNamespace(activeList="80")
    field.angle = 0.0
    field.sensitivity_map = np.ones(8)
    field.cross_talk_matrix = cross_talk
    field.delayedSignal = None
    return field


def make_focused_field(cross_talk):
    """Build a FocusedWave without running its heavy constructor.

    Args:
        cross_talk: Calibration matrix with shape (8, 8).

    Returns:
        FocusedWave instance ready for _set_up_source.
    """
    field = focused_module.FocusedWave.__new__(focused_module.FocusedWave)
    field.params = make_acoustic_params(focused=True)
    field.medium = make_medium()
    field.focal_line = 128 * 0.00005 / 2
    field.sensitivity_map = np.ones(8)
    field.cross_talk_matrix = cross_talk
    field.delayedSignal = None
    return field


def capture_mapping(module, captured):
    """Wrap a module grid mapper and record its active_list argument.

    Args:
        module: Module containing get_piezo_to_grid_mapping.
        captured: Dictionary receiving the captured boolean mask.

    Returns:
        Replacement mapping function.
    """
    real_mapping = module.get_piezo_to_grid_mapping

    def capturing_mapping(*args, **kwargs):
        """Capture active_list and delegate to the real grid mapper."""
        captured["active_list"] = np.asarray(kwargs["active_list"]).copy()
        return real_mapping(*args, **kwargs)

    return capturing_mapping


class ProbeCalibrationTest(unittest.TestCase):
    """Verify calibrated emission, dead-element silence and NPZ compatibility."""

    def test_structured_off_element_emits_and_is_mapped(self):
        """An OFF element coupled to an ON source must enter the grid mapping."""
        cross_talk = np.eye(8)
        cross_talk[1, 0] = 0.25
        field = make_structured_field(cross_talk)
        captured = {}
        with patch.object(
            structured_module,
            "get_piezo_to_grid_mapping",
            capture_mapping(structured_module, captured),
        ):
            source = field._set_up_source(make_source(), burst=np.ones(16))
        np.testing.assert_array_equal(
            captured["active_list"],
            np.array([1, 1, 0, 0, 0, 0, 0, 0]),
        )
        self.assertTrue(np.any(source.p != 0))

    def test_structured_dead_element_remains_silent(self):
        """Cross-talk must not reintroduce emission on a requested dead element."""
        cross_talk = np.eye(8)
        cross_talk[1, 0] = 0.25
        field = make_structured_field(cross_talk)
        captured = {}
        with patch.object(
            structured_module,
            "get_piezo_to_grid_mapping",
            capture_mapping(structured_module, captured),
        ):
            field._set_up_source(
                make_source(), dead_piezo=[1], burst=np.ones(16)
            )
        self.assertEqual(captured["active_list"][1], 0)

    def test_zero_sensitivity_remains_silent_after_crosstalk(self):
        """A measured dead element must stay silent after matrix multiplication."""
        signals = np.array([[1.0, 1.0], [0.25, 0.25], [0.0, 0.0]])
        calibrated, emission_mask = finalize_calibrated_emission(
            signals, sensitivity_map=np.array([1.0, 0.0, 1.0])
        )
        np.testing.assert_array_equal(calibrated[1], np.zeros(2))
        np.testing.assert_array_equal(emission_mask, [True, False, False])

    def test_focused_off_element_emits_and_is_mapped(self):
        """Focused waves must retain calibrated outputs outside the initial aperture."""
        cross_talk = np.eye(8)
        cross_talk[0, 3] = 0.25
        field = make_focused_field(cross_talk)
        captured = {}
        with patch.object(
            focused_module,
            "get_piezo_to_grid_mapping",
            capture_mapping(focused_module, captured),
        ):
            field._set_up_source(make_source(), burst=np.ones(16))
        self.assertEqual(captured["active_list"][0], 1)
        self.assertEqual(captured["active_list"][1], 0)

    def test_source_signatures_accept_dead_piezo(self):
        """The base and focused source interfaces must accept dead_piezo."""
        base_parameters = inspect.signature(
            main_module.AcousticField._set_up_source
        ).parameters
        focused_parameters = inspect.signature(
            focused_module.FocusedWave._set_up_source
        ).parameters
        self.assertIn("dead_piezo", base_parameters)
        self.assertIn("dead_piezo", focused_parameters)

    def test_calibration_round_trip(self):
        """The NPZ writer and reader must preserve arrays and metadata."""
        sensitivity = np.ones((1, 1, 3))
        cross_talk = np.eye(3)[None, None, :, :]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "calibration.npz")
            save_probe_calibration(
                path,
                sensitivity,
                cross_talk,
                frequencies_hz=[6e6],
                voltages_v=[50],
                probe={"num_elements": 3, "pitch": 0.00022},
                meta={"n_hemicycles": 6},
            )
            calibration = load_probe_calibration(path)
            selected_sensitivity, selected_cross_talk = select_calibration_condition(
                calibration, 6e6, 50
            )
        np.testing.assert_array_equal(selected_sensitivity, sensitivity[0, 0])
        np.testing.assert_array_equal(selected_cross_talk, cross_talk[0, 0])
        self.assertEqual(calibration["meta"]["n_hemicycles"], 6)

    def test_invalid_calibration_values_are_rejected(self):
        """Non-finite matrices and negative sensitivities must raise ValueError."""
        signals = np.ones((3, 4))
        with self.assertRaises(ValueError):
            apply_probe_calibration(
                signals,
                sensitivity_map=np.array([1.0, -1.0, 1.0]),
            )
        with self.assertRaises(ValueError):
            apply_probe_calibration(
                signals,
                cross_talk_matrix=np.full((3, 3), np.nan),
            )


if __name__ == "__main__":
    unittest.main()
