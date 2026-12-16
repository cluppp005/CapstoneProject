"""Shared fixture: a complete, synthetic demo bundle (no real images, plots or yields)."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from PIL import Image
from sklearn.linear_model import LinearRegression

from agrifusion.app.bundle import write_manifest
from agrifusion.evaluation.metrics import metrics_table

SITES = ("A", "B")
RUNS = [
    ("uav", "ridge"), ("pleiades", "ridge"), ("uav+pleiades", "ridge"),
    ("uav+pleiades", "naive_median"), ("none", "hybrid_mean"), ("uav+pleiades", "ridge_hybrid"),
    ("uav", "xgboost"), ("pleiades", "xgboost"), ("uav+pleiades", "xgboost"),
]  # fmt: skip


@pytest.fixture
def root(tmp_path):
    """Two sites of four plots with input f = 0..3.

    The model that held out A adds 1000, the other adds 2000. Measured yields run opposite to the
    predictions at A (ranking fails) and along with them at B (ranking works).
    """
    rows = [
        {"plot_id": f"{loc}-e-{i}-1", "location": loc, "experiment_norm": "e", "range": i,
         "row": 1, "f": float(i)}
        for loc in SITES for i in range(4)
    ]  # fmt: skip
    df = pd.DataFrame(rows)
    day = pd.Timestamp("2022-08-10")
    df = df.assign(
        genotype="X1 X Y2", plantingDate=pd.Timestamp("2022-05-20"), nitrogenTreatment="Low",
        poundsOfNitrogenPerAcre=75, cutoff_date=pd.Timestamp("2022-08-12"),
        uav_reliable=df["location"] == "B", uav_source_date=day, uav_source_dap=82,
        sat_source_date=day, sat_source_dap=82, solar_panel=df["plot_id"] == "A-e-0-1",
        y=df["f"].where(df["location"] == "B", -df["f"]),
    )  # fmt: skip
    df.drop(columns=["f", "y"]).iloc[::-1].to_parquet(tmp_path / "plots.parquet", index=False)
    df[["plot_id", "location", "f"]].to_parquet(tmp_path / "features.parquet")
    df.rename(columns={"y": "yield_measured"})[
        ["plot_id", "location", "yield_measured"]
    ].to_parquet(tmp_path / "ground_truth.parquet")

    (tmp_path / "models").mkdir()
    folds = {}
    for k, loc in enumerate(SITES):
        level = 1000.0 * (k + 1)
        model = LinearRegression().fit([[0.0], [1.0]], [level, level + 1])
        joblib.dump(model, tmp_path / "models" / f"fold_{k}.joblib")
        folds[str(k)] = {"test_location": loc, "file": f"fold_{k}.joblib"}
    info = {
        "model": "ridge", "site_set": "all", "modality": "uav+pleiades", "features": ["f"],
        "folds": folds, "inputs": {"data/splits/lolo.csv": "abc123"},
        "versions": {"scikit-learn": sklearn.__version__},
    }  # fmt: skip
    (tmp_path / "models" / "model_info.json").write_text(json.dumps(info), encoding="utf-8")

    results = tmp_path / "results"
    results.mkdir()
    preds = pd.concat(
        df.assign(
            site_set=s, modality=m, model=k, y_true=df["y"],
            y_pred=1.0 if k == "naive_median" else df["f"],
        )
        for s in ("all", "no_scottsbluff") for m, k in RUNS
    )  # fmt: skip
    metrics_table(preds, by=["site_set", "modality", "model"]).to_csv(
        results / "metrics.csv", index=False
    )
    summary = {"label": ["UAV", "Satellite"], "r": [0.2, 0.3], "lo": [0.1, 0.2], "hi": [0.3, 0.4]}
    diff = {"run": ["UAV"], "minus": ["Satellite"], "difference": [-0.1], "lo": [-0.2], "hi": [0.1]}
    for name, table in (("site_mean_r_bootstrap", summary), ("paired_differences", diff)):
        pd.concat(pd.DataFrame(table).assign(site_set=s) for s in ("all", "no_scottsbluff")).to_csv(
            results / f"{name}.csv", index=False
        )
    pd.DataFrame(
        {"location": SITES, "mean_yield": [40.0, 150.0], "mean_prediction": [100.0, 140.0]}
    ).to_csv(results / "error_decomposition.csv", index=False)

    for plot_id in df["plot_id"]:
        folder = tmp_path / "images" / plot_id
        folder.mkdir(parents=True)
        for name in ("uav", "satellite_true_color", "satellite_false_color"):
            Image.fromarray(np.zeros((8, 4, 3), np.uint8)).save(folder / f"{name}.png")
    write_manifest(tmp_path, {"cutoff": "mid", "cutoff_date": "2022-08-12", "selection": "all"})
    return tmp_path
