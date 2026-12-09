"""Unit tests for Stanford CheXpert CSV manifest preparation."""

from __future__ import annotations

import csv
from pathlib import Path

from ml.prepare_chexpert import CHEXPERT_LABELS, convert_chexpert_csv


def test_convert_chexpert_csv_handles_uncertainty_and_frontal_filter(tmp_path: Path) -> None:
    ds_root = tmp_path / "chexpert"
    img_frontal = ds_root / "CheXpert-v1.0-small" / "train" / "patient00001" / "study1" / "view1_frontal.jpg"
    img_lateral = ds_root / "CheXpert-v1.0-small" / "train" / "patient00001" / "study1" / "view2_lateral.jpg"
    img_frontal.parent.mkdir(parents=True, exist_ok=True)
    img_frontal.write_bytes(b"stub")
    img_lateral.write_bytes(b"stub")

    in_csv = tmp_path / "train.csv"
    fieldnames = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", *CHEXPERT_LABELS]
    with in_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "Path": "CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg",
                "Sex": "Female",
                "Age": "62",
                "Frontal/Lateral": "Frontal",
                "AP/PA": "AP",
                "Cardiomegaly": "-1.0",
                "Pneumonia": "-1.0",
                "Pleural Effusion": "1.0",
                "Atelectasis": "0.0",
            }
        )
        writer.writerow(
            {
                "Path": "CheXpert-v1.0-small/train/patient00001/study1/view2_lateral.jpg",
                "Sex": "Female",
                "Age": "62",
                "Frontal/Lateral": "Lateral",
                "AP/PA": "",
                "Cardiomegaly": "1.0",
            }
        )

    out_csv = tmp_path / "manifest_chexpert14.csv"
    count = convert_chexpert_csv(
        input_csv=in_csv,
        output_csv=out_csv,
        dataset_root=ds_root,
        label_schema="chexpert14",
        uncertainty_policy="u-mixed",
        frontal_only=True,
    )
    assert count == 1

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["image_path"] == str(img_frontal.resolve())
    # u-mixed maps Cardiomegaly (-1) -> 1, Pneumonia (-1) -> 0, Pleural Effusion (1) -> 1
    assert rows[0]["Cardiomegaly"] == "1"
    assert rows[0]["Pneumonia"] == "0"
    assert rows[0]["Pleural Effusion"] == "1"

    out_nih = tmp_path / "manifest_nih.csv"
    count_nih = convert_chexpert_csv(
        input_csv=in_csv,
        output_csv=out_nih,
        dataset_root=ds_root,
        label_schema="nih14_compat",
        uncertainty_policy="u-ones",
        frontal_only=False,
    )
    assert count_nih == 2
    with out_nih.open("r", encoding="utf-8", newline="") as handle:
        nih_rows = list(csv.DictReader(handle))
    assert nih_rows[0]["Effusion"] == "1"
    assert nih_rows[0]["Pneumonia"] == "1"
