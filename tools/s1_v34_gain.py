"""Isolate HuBERT input gain; not full training frontend parity."""
import math

GAIN_ARMS = ("raw", "oracle", "oracle_gain")
V33_MANIFEST = "c7751e2cec9105633c6429a1ba08af205d2f2adc8819402c8f51be4b8f8451e7"


def training_style_gain(peak):
    """Use the training script's scalar formula, evaluated at the 16 kHz peak."""
    if not math.isfinite(peak) or not 1e-8 <= peak <= 2.2:
        raise ValueError("Invalid HuBERT input peak")
    return 1145.14 * (.475 / peak + .5)


def confirm_panel(panel):
    if panel.get("manifest_sha256") != V33_MANIFEST or len(panel.get("cases", [])) != 16:
        raise ValueError("V34 did not reconstruct the locked V33 panel")
