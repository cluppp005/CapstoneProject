"""Render images for, write and read the self-contained demo bundle.

Layout (default data/processed/demo/):
  bundle.json            provenance, selection rule, SHA-256 of every file
  plots.parquet          the selectable plots: metadata and image dates, no yield
  features.parquet       model inputs of every modelling plot (needed to rank a plot in its site)
  ground_truth.parquet   measured yields; read only by `DemoBundle.reveal`
  models/                one fitted model per held-out site + model_info.json
  results/               M5 result tables shown on the comparison page
  images/<plot_id>/      uav.png, satellite_true_color.png, satellite_false_color.png
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from agrifusion.data.archive import sha256_of
from agrifusion.imagery.preview import stretch_limits, to_display
from agrifusion.imagery.readers import PlotImage

NOTICE = (
    "Contains renderings of Pleiades Neo images, (c) Airbus DS 2022. "
    "Local use only: do not commit, upload or publish this folder."
)


def enlarge(rgb: np.ndarray, min_height: int) -> np.ndarray:
    """Repeat pixels by a whole factor, so satellite pixels stay sharp squares."""
    factor = max(1, int(np.ceil(min_height / rgb.shape[0])))
    return rgb.repeat(factor, axis=0).repeat(factor, axis=1)


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    return np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def render_uav(image: PlotImage) -> np.ndarray:
    """Original UAV colours without any stretch, so colour casts stay visible."""
    limits = {b: (0.0, 255.0) for b in image.bands}
    return to_uint8(to_display(image, image.bands, limits))


def render_satellite(
    images: Sequence[PlotImage], bands: Sequence[str], linked: bool, min_height: int
) -> list[np.ndarray]:
    """Render several plots with one shared stretch, so they can be compared by eye."""
    limits = stretch_limits(images, bands, linked=linked)
    return [enlarge(to_uint8(to_display(im, bands, limits)), min_height) for im in images]


def write_manifest(root: Path, info: dict) -> None:
    """Write bundle.json with the hash of every other file in the bundle."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "bundle.json")
    payload = {
        "notice": NOTICE,
        **info,
        "files": {p.relative_to(root).as_posix(): sha256_of(p) for p in files},
    }
    (root / "bundle.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def verify_files(root: Path, manifest: dict) -> list[str]:
    """Names of bundle files that are missing or differ from bundle.json."""
    return [
        name
        for name, digest in manifest["files"].items()
        if not (root / name).is_file() or sha256_of(root / name) != digest
    ]


@dataclass(frozen=True)
class Prediction:
    plot_id: str
    location: str
    y_pred: float
    rank: int  # 1 = highest predicted yield in the site
    n_site: int
    model_file: str
    held_out_site: str

    @property
    def top_percent(self) -> float:
        return 100 * self.rank / self.n_site


@dataclass(frozen=True)
class Truth:
    y_true: float
    rank: int
    n_site: int


def descending_rank(values: pd.Series, key: str) -> int:
    """Rank of `key`, 1 = highest; ties share the best rank."""
    return int((values > values.loc[key]).sum()) + 1


class DemoBundle:
    """Read-only access to a bundle. Predictions and measured yields are separate on purpose."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        path = self.root / "bundle.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run scripts/build_demo_bundle.py first.")
        self.manifest = json.loads(path.read_text(encoding="utf-8"))
        bad = verify_files(self.root, self.manifest)
        if bad:
            raise ValueError(f"demo bundle is damaged or incomplete, rebuild it: {bad[:5]}")
        self.model_info = json.loads((self.root / "models/model_info.json").read_text("utf-8"))
        self.plots = pd.read_parquet(self.root / "plots.parquet").set_index("plot_id")
        self._features = pd.read_parquet(self.root / "features.parquet").set_index("plot_id")

    @property
    def locations(self) -> list[str]:
        return sorted(self.plots["location"].unique())

    @property
    def n_modelling_plots(self) -> int:
        return len(self._features)

    def plot_ids(self, location: str) -> list[str]:
        """Selectable plots of a site in plot order, so the list does not hint at the yield."""
        sub = self.plots[self.plots["location"] == location]
        return sub.sort_values(["experiment_norm", "range", "row"]).index.tolist()

    def image_path(self, plot_id: str, name: str) -> Path:
        return self.root / "images" / plot_id / f"{name}.png"

    def version_problem(self) -> str | None:
        """Message if the installed scikit-learn differs from the one that fitted the models."""
        import sklearn

        fitted = self.model_info["versions"]["scikit-learn"]
        if sklearn.__version__ == fitted:
            return None
        return (
            f"Models were fitted with scikit-learn {fitted}, installed is {sklearn.__version__}."
            " Run `uv sync`."
        )

    def _fold_for(self, location: str) -> dict:
        """The one fold whose model never saw `location`."""
        folds = [f for f in self.model_info["folds"].values() if f["test_location"] == location]
        if len(folds) != 1:
            raise ValueError(f"expected one model that held out {location}, found {len(folds)}")
        return folds[0]

    def predict_site(self, location: str) -> pd.Series:
        """Predict every modelling plot of a site with the model that held that site out."""
        import joblib

        fold = self._fold_for(location)
        rows = self._features[self._features["location"] == location]
        model = joblib.load(self.root / "models" / fold["file"])
        y = model.predict(rows[self.model_info["features"]].to_numpy(dtype=float))
        return pd.Series(y, index=rows.index, name="y_pred")

    def predict(self, plot_id: str) -> Prediction:
        location = self._features.loc[plot_id, "location"]
        fold = self._fold_for(location)
        site = self.predict_site(location)
        return Prediction(
            plot_id=plot_id,
            location=location,
            y_pred=float(site.loc[plot_id]),
            rank=descending_rank(site, plot_id),
            n_site=len(site),
            model_file=fold["file"],
            held_out_site=fold["test_location"],
        )

    def reveal(self, plot_id: str) -> Truth:
        """Measured yield and its rank in the site. Call only after predicting."""
        truth = pd.read_parquet(self.root / "ground_truth.parquet").set_index("plot_id")
        site = truth.loc[truth["location"] == truth.loc[plot_id, "location"], "yield_measured"]
        return Truth(float(site.loc[plot_id]), descending_rank(site, plot_id), len(site))

    def reveal_site(self, location: str) -> pd.DataFrame:
        """Predicted and measured yield of every plot of a site. Call only after predicting."""
        truth = pd.read_parquet(self.root / "ground_truth.parquet").set_index("plot_id")
        pred = self.predict_site(location)
        return pd.DataFrame({"y_pred": pred, "y_true": truth.loc[pred.index, "yield_measured"]})

    def result(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.root / "results" / f"{name}.csv")
