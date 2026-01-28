"""Runner registrations."""

from .train import UltralyticsTrainRunner  # noqa: F401
from .predict import UltralyticsPredictRunner, OnnxPredictRunner  # noqa: F401
from .export_onnx import ExportOnnxRunner  # noqa: F401
from .calib import SaveCalibDataRunner  # noqa: F401
from .consistency import FloatQuantConsistencyRunner  # noqa: F401
from .pseudo_label import SAM2PseudoLabelRunner  # noqa: F401
