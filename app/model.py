
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


MODEL_NAME = os.getenv("MODEL_NAME", "mobilenetv3-small")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")


class MobileNetV3Classifier:
    def __init__(self):
        default_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "mobilenetv3_small.onnx"
        )

        self.model_path = Path(
            os.getenv("MODEL_PATH", str(default_path))
        )

        self.session = None
        self.input_name = "input"
        self.output_name = "scores"

    @property
    def ready(self):
        return self.session is not None

    def load(self):
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found at {self.model_path}"
            )

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        if not inputs:
            raise RuntimeError("ONNX model has no inputs")

        if not outputs:
            raise RuntimeError("ONNX model has no outputs")

        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def predict(self, images: np.ndarray) -> np.ndarray:
        if not self.ready:
            raise RuntimeError("Model is not loaded")

        images = np.asarray(images, dtype=np.float32)

        result = self.session.run(
            [self.output_name],
            {self.input_name: images},
        )

        return result[0]


classifier = MobileNetV3Classifier()


def _shape_to_kserve(shape):
    return [
        dim if isinstance(dim, int) else -1
        for dim in shape
    ]



def model_metadata():
    if not classifier.ready or classifier.session is None:
        return {
            "name": MODEL_NAME,
            "versions": [MODEL_VERSION],
            "platform": "onnx_onnxv1",
            "inputs": [
                {
                    "name": "input",
                    "datatype": "FP32",
                    "shape": [-1, 3, 224, 224],
                }
            ],
            "outputs": [
                {
                    "name": "scores",
                    "datatype": "FP32",
                    "shape": [-1, 1000],
                }
            ],
        }

    inputs = classifier.session.get_inputs()
    outputs = classifier.session.get_outputs()

    return {
        "name": MODEL_NAME,
        "versions": [MODEL_VERSION],
        "platform": "onnx_onnxv1",
        "inputs": [
            {
                "name": item.name,
                "datatype": "FP32",
                "shape": _shape_to_kserve(item.shape),
            }
            for item in inputs
        ],
        "outputs": [
            {
                "name": item.name,
                "datatype": "FP32",
                "shape": _shape_to_kserve(item.shape),
            }
            for item in outputs
        ],
    }
