"""All records of a plot stay in one split; LOLO/genotype folds hold out whole groups."""

import json
from pathlib import Path

import pandas as pd
import pytest

from agrifusion.evaluation.splits import (
    exclude_locations,
    genotype_folds,
    lolo_folds,
    plot_ids_digest,
    random_folds,
    read_split,
    split_to_csv_bytes,
    train_test_masks,
    validate_folds,
)

N_FOLDS, SEED = 5, 42
SPLIT_DIR = Path("data/splits")


def _plots(locations=("A", "B", "C"), n_genotypes=12, reps=(2, 3), check_reps=9):
    """Synthetic plots: every genotype at every location, plus one heavily repeated check."""
    rows = []
    for loc in locations:
        for g in range(n_genotypes):
            for r in range(reps[g % len(reps)]):
                rows.append({"plot_id": f"{loc}-e-{g}-{r}", "location": loc, "genotype": f"G{g}"})
        for r in range(check_reps):
            rows.append({"plot_id": f"{loc}-e-check-{r}", "location": loc, "genotype": "CHECK"})
    return pd.DataFrame(rows).sample(frac=1, random_state=0)  # input order must not matter


@pytest.fixture
def plots():
    return _plots()


def test_lolo_holds_out_one_location_per_fold(plots):
    folds = lolo_folds(plots)
    validate_folds(folds, plots["plot_id"], "lolo")
    assert folds["fold"].nunique() == plots["location"].nunique()
    for k in folds["fold"].unique():
        train, test = train_test_masks(folds, "lolo", k)
        test_locs = set(folds.loc[test, "location"])
        assert len(test_locs) == 1
        assert test_locs.isdisjoint(folds.loc[train, "location"])
        assert set(folds.loc[train | test, "plot_id"]) == set(plots["plot_id"])


def test_genotype_folds_keep_each_hybrid_in_one_fold_per_location(plots):
    folds = genotype_folds(plots, N_FOLDS, SEED)
    validate_folds(folds, plots["plot_id"], "genotype_kfold", N_FOLDS)
    for loc in folds["location"].unique():
        for k in range(N_FOLDS):
            train, test = train_test_masks(folds, "genotype_kfold", k, loc)
            assert set(folds.loc[train, "location"]) == {loc} == set(folds.loc[test, "location"])
            assert set(folds.loc[train, "genotype"]).isdisjoint(folds.loc[test, "genotype"])


def test_genotype_folds_are_balanced_despite_repeated_check(plots):
    sizes = genotype_folds(plots, N_FOLDS, SEED).groupby(["location", "fold"]).size()
    per_loc = sizes.groupby(level=0)
    assert (per_loc.max() - per_loc.min()).max() <= 3


def test_random_folds_cover_each_location(plots):
    folds = random_folds(plots, N_FOLDS, SEED)
    validate_folds(folds, plots["plot_id"], "random_kfold", N_FOLDS)
    sizes = folds.groupby(["location", "fold"]).size().groupby(level=0)
    assert (sizes.max() - sizes.min()).max() <= 1


@pytest.mark.parametrize("make", [lolo_folds, genotype_folds, random_folds])
def test_folds_are_deterministic_and_order_independent(plots, make):
    kwargs = {} if make is lolo_folds else {"n_folds": N_FOLDS, "seed": SEED}
    a = split_to_csv_bytes(make(plots, **kwargs))
    b = split_to_csv_bytes(make(plots.sample(frac=1, random_state=7), **kwargs))
    assert a == b
    assert b"\r\n" not in a


def test_seed_changes_genotype_assignment(plots):
    a = genotype_folds(plots, N_FOLDS, 1).set_index("plot_id")["fold"]
    b = genotype_folds(plots, N_FOLDS, 2).set_index("plot_id")["fold"]
    assert not a.equals(b.loc[a.index])


def test_validate_folds_catches_leaks(plots):
    folds = genotype_folds(plots, N_FOLDS, SEED)
    leaked = folds.copy()
    i = leaked.index[leaked["genotype"] == "G0"][0]
    leaked.loc[i, "fold"] = (leaked.loc[i, "fold"] + 1) % N_FOLDS
    with pytest.raises(ValueError, match="several folds"):
        validate_folds(leaked, plots["plot_id"], "genotype_kfold", N_FOLDS)
    with pytest.raises(ValueError, match="more than one fold"):
        validate_folds(pd.concat([folds, folds.head(1)]), plots["plot_id"], "genotype_kfold")
    with pytest.raises(ValueError, match="missing"):
        validate_folds(folds.iloc[1:], plots["plot_id"], "genotype_kfold")
    lolo = lolo_folds(plots)
    lolo.loc[lolo.index[0], "fold"] = (lolo.loc[lolo.index[0], "fold"] + 1) % 3
    with pytest.raises(ValueError, match="lolo"):
        validate_folds(lolo, plots["plot_id"], "lolo")


def test_duplicate_plot_ids_rejected(plots):
    with pytest.raises(ValueError, match="unique"):
        lolo_folds(pd.concat([plots, plots.head(1)]))


def test_exclude_locations_removes_site_from_train_and_test(plots):
    folds = exclude_locations(lolo_folds(plots), ["B"])
    assert "B" not in set(folds["location"])
    validate_folds(folds, plots.loc[plots["location"] != "B", "plot_id"], "lolo")


# --- Checks on the real frozen split (skipped until scripts/build_splits.py has run) -----------


def _real(name):
    path = SPLIT_DIR / name
    if not path.is_file():
        pytest.skip(f"{path} not built")
    return path


def test_real_split_files_match_manifest():
    import hashlib

    manifest = json.loads(_real("split_manifest.json").read_text(encoding="utf-8"))
    for name, info in manifest["files"].items():
        assert hashlib.sha256(_real(name).read_bytes()).hexdigest() == info["sha256"], name


@pytest.mark.parametrize("scheme", ["lolo", "genotype_kfold", "random_kfold"])
def test_real_split_obeys_leakage_rules(scheme):
    folds = read_split(_real(f"{scheme}.csv"))
    plots_path = Path("data/interim/manifests/plots.parquet")
    if not plots_path.is_file():
        pytest.skip("plots.parquet not built")
    plots = pd.read_parquet(plots_path, columns=["plot_id", "model_ready"])
    expected = plots.loc[plots["model_ready"], "plot_id"]
    manifest = json.loads(_real("split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["plot_ids_sha256"] == plot_ids_digest(expected)
    validate_folds(folds, expected, scheme, None if scheme == "lolo" else manifest["n_folds"])
