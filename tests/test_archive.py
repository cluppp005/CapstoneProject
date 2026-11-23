from agrifusion.data.archive import parse_member

ROOT = "DataPublication_final"


def test_parses_uav_plot_image():
    m = parse_member(f"{ROOT}/UAV/MOValley/TP3/MOValley-TP3-Hybrids_29_7.PNG", 10)
    assert m.is_plot_image
    assert (m.modality, m.location, m.timepoint) == ("uav", "MOValley", 3)
    assert (m.experiment, m.range, m.row) == ("Hybrids", 29, 7)
    assert m.extension == "png"
    assert m.parse_issue is None


def test_parses_satellite_plot_image():
    m = parse_member(f"{ROOT}/Satellite/Lincoln/TP2/Lincoln-TP2-hybrids_6_9.TIF")
    assert m.is_plot_image
    assert (m.modality, m.location, m.timepoint, m.range, m.row) == ("pleiades", "Lincoln", 2, 6, 9)


def test_numeric_experiment_label():
    m = parse_member(f"{ROOT}/UAV/Crawfordsville/TP1/Crawfordsville-TP1-4351_3_15.PNG")
    assert m.is_plot_image and m.experiment == "4351"


def test_flags_folder_mismatch():
    m = parse_member(f"{ROOT}/UAV/Ames/TP2/Ames-TP1-hybrids_1_1.PNG")
    assert m.is_plot_image
    assert m.parse_issue == "timepoint_mismatch_with_folder"


def test_field_level_images_are_not_plot_images():
    m = parse_member(f"{ROOT}/Satellite/FieldLevelImages/Lincoln-TP1-hybrids.PNG")
    assert m.modality == "pleiades" and not m.is_plot_image


def test_directories_and_other_files():
    assert parse_member(f"{ROOT}/UAV/Ames/").is_dir
    gt = parse_member(f"{ROOT}/GroundTruth/HYBRID_HIPS_V3.5_ALLPLOTS.csv")
    assert gt.top_dir == "GroundTruth" and gt.modality is None
