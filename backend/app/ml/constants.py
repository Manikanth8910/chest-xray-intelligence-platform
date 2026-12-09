"""Shared constants, pathology labels, and clinical disclaimers."""

from __future__ import annotations

CXR_LABELS: list[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

INPUT_IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

AI_CLINICAL_DISCLAIMER: str = (
    "AI-assisted clinical decision support output only. This result is NOT an autonomous "
    "medical diagnosis and must be interpreted and verified by a qualified healthcare professional."
)

INTEGRATION_TEST_WARNING: str = (
    "INTEGRATION TEST MODE (CONTROLLED TEST DOUBLE): Generated with deterministic un-trained "
    "weights solely for software verification. Do NOT interpret as real clinical probabilities."
)

GRADCAM_DISCLAIMER: str = (
    "Grad-CAM visualizes regions contributing to model class activation for explainability. "
    "It is an approximate spatial attribution aid and NOT precise anatomical lesion segmentation."
)


def default_thresholds(value: float = 0.5) -> dict[str, float]:
    """Return a per-class probability threshold map initialized to `value`."""
    return {label: value for label in CXR_LABELS}
