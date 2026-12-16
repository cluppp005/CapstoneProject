"""AgriFusion offline demo (M6): pick a held-out plot, predict its yield, then check the truth.

Reads only the local bundle built by scripts/build_demo_bundle.py. Start it with
`uv run python scripts/run_demo.py`.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from PIL import Image

from agrifusion.app import views
from agrifusion.app.bundle import DemoBundle

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(os.environ.get("AGRIFUSION_DEMO_DIR", ROOT / "data/processed/demo"))
IMAGE_HEIGHT, IMAGE_WIDTH = 400, 420
SITE_SETS = {"All five sites": "all", "Without Scottsbluff": "no_scottsbluff"}

st.set_page_config(page_title="AgriFusion", page_icon="🌽", layout="wide")


@st.cache_resource(show_spinner="Checking the demo files…")
def load_bundle(path: str) -> DemoBundle:
    return DemoBundle(path)


def show_image(path: Path, title: str, caption: str) -> None:
    """Show an image inside a fixed box, whatever its shape, without distorting it."""
    with Image.open(path) as im:
        width, height = im.size
    st.markdown(f"**{title}**")
    st.image(str(path), width=int(min(IMAGE_WIDTH, IMAGE_HEIGHT * width / height)))
    st.caption(caption)


def plot_explorer(bundle: DemoBundle) -> None:
    left, right = st.columns(2)
    location = left.selectbox("Site", bundle.locations, key="site")
    plot_id = right.selectbox("Plot", bundle.plot_ids(location), key=f"plot_{location}")
    plot = bundle.plots.loc[plot_id]

    facts = {
        "Hybrid": plot["genotype"],
        "Planted": f"{plot['plantingDate']:%d %b %Y}",
        "Nitrogen": f"{plot['poundsOfNitrogenPerAcre']} lb/acre",
        "Prediction date": f"{plot['cutoff_date']:%d %b %Y}",
    }
    for col, (name, value) in zip(st.columns(len(facts)), facts.items(), strict=True):
        col.markdown(f"{name}  \n**{value}**")

    st.subheader("What the model sees")
    if not plot["uav_reliable"]:
        st.warning(
            f"UAV images from {location} have a colour cast, so their features are unreliable.",
            icon="⚠️",
        )
    if plot["solar_panel"]:
        st.warning("A solar panel stands in this plot and distorts its images.", icon="⚠️")
    uav_when = f"{plot['uav_source_date']:%d %b %Y}, {plot['uav_source_dap']} days after planting"
    sat_when = f"{plot['sat_source_date']:%d %b %Y}, {plot['sat_source_dap']} days after planting"
    a, b, c = st.columns(3)
    with a:
        show_image(bundle.image_path(plot_id, "uav"), "UAV (drone)", uav_when)
    with b:
        show_image(
            bundle.image_path(plot_id, "satellite_true_color"),
            "Satellite, natural colour",
            sat_when,
        )
    with c:
        show_image(
            bundle.image_path(plot_id, "satellite_false_color"),
            "Satellite, near-infrared",
            f"{sat_when}. Dense green canopy looks red.",
        )
    st.caption("Satellite images: Pléiades Neo © Airbus DS 2022. Each square is one pixel.")

    st.subheader("Prediction")
    if st.button("Predict yield", type="primary", key="predict"):
        st.session_state["predicted"] = plot_id
        st.session_state.pop("revealed", None)
    if st.session_state.get("predicted") != plot_id:
        st.caption(f"The model for {location} was trained on the other sites only.")
        return

    pred = bundle.predict(plot_id)
    one, two, three = st.columns(3)
    one.metric("Predicted yield", f"{round(pred.y_pred)} bu/acre", border=True, height="stretch")
    two.metric(
        f"Predicted rank in {location}",
        views.describe_rank(pred.rank, pred.n_site),
        f"{pred.rank} of {pred.n_site} plots",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    three.metric(
        "Model",
        views.MODEL_NAMES.get(bundle.model_info["model"], bundle.model_info["model"]),
        f"never saw {pred.held_out_site}",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    r = views.site_r(bundle.result("metrics"), bundle.model_info, location)
    verdict = views.ranking_verdict(location, r)
    (st.success if verdict.useful else st.error)(
        verdict.text, icon="✅" if verdict.useful else "⛔"
    )
    advice = "Look at the rank first. " if verdict.useful else ""
    st.caption(
        f"{advice}The bu/acre value is unreliable at any new site, because the model cannot know "
        "how good that site's season was."
    )

    if st.button("Reveal measured yield", key="reveal"):
        st.session_state["revealed"] = plot_id
    if st.session_state.get("revealed") != plot_id:
        return
    truth = bundle.reveal(plot_id)
    error = round(pred.y_pred) - round(truth.y_true)  # matches the two numbers on screen
    site = bundle.reveal_site(location)
    shift = (site["y_pred"] - site["y_true"]).mean()
    one, two, three = st.columns(3)
    one.metric("Measured yield", f"{round(truth.y_true)} bu/acre", border=True, height="stretch")
    two.metric(
        f"Measured rank in {location}",
        views.describe_rank(truth.rank, truth.n_site),
        f"{truth.rank} of {truth.n_site} plots",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    three.metric(
        "Prediction error",
        f"{abs(error)} bu/acre",
        "too high" if error > 0 else "too low" if error < 0 else "exact",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    st.markdown(
        f"**All {len(site)} plots at {location}.** On average the model is {abs(shift):.0f} "
        f"bu/acre too {'high' if shift > 0 else 'low'} here. A plot on the dashed line would be "
        "predicted exactly."
    )
    st.altair_chart(views.site_scatter(site, plot_id), width="content")


def model_comparison(bundle: DemoBundle) -> None:
    metrics, info = bundle.result("metrics"), bundle.model_info
    st.markdown(
        "Each site was held out in turn: the models were trained on the other sites and tested on "
        "one they had never seen. Every input is tested on the same plots."
    )
    choice = st.segmented_control(
        "Sites", list(SITE_SETS), default=next(iter(SITE_SETS)), required=True, key="site_set"
    )
    site_set = SITE_SETS[choice]
    if site_set != "all":
        st.caption(
            "Scottsbluff is left out of both training and testing, because its UAV images have a "
            "colour cast."
        )

    st.subheader("Which input ranks plots best?")
    st.altair_chart(
        views.ranking_chart(bundle.result("site_mean_r_bootstrap"), site_set), width="stretch"
    )
    st.caption(
        "Lines are 95% intervals from resampling hybrids. “Hybrid only” uses no images: it "
        "predicts a plot from how its hybrid did at the other sites."
    )
    differences = bundle.result("paired_differences")
    for _, row in differences[differences["site_set"] == site_set].iterrows():
        st.markdown("- " + views.difference_statement(row))

    st.subheader("Results per held-out site")
    name = st.segmented_control(
        "Measure",
        list(views.METRICS),
        default=next(iter(views.METRICS)),
        required=True,
        key="metric",
    )
    column, fmt = views.METRICS[name]
    table = views.comparison_table(metrics, site_set, column, info["model"])
    config = {c: st.column_config.NumberColumn(format=fmt) for c in table}
    st.dataframe(table, column_config=config, width="stretch")
    st.caption(
        "In brackets: number of test plots. “None” means undefined, because a constant "
        "prediction cannot rank plots. R² below 0 is worse than predicting the site's own average."
    )
    with st.expander("Other model types"):
        types = views.model_type_table(metrics, site_set, column)
        config = {c: st.column_config.NumberColumn(format=fmt) for c in types}
        st.dataframe(types, column_config=config, width="stretch")
        st.caption(
            f"Means of the held-out sites. {views.MODEL_NAMES[info['model']]} is the demo model "
            "because it had the lowest error when tuning on the training sites, not because of "
            "the results shown here."
        )

    st.subheader("Why bu/acre is unreliable at a new site")
    st.markdown(
        "The demo model misjudges how good a whole site's season was, so all plots of the site "
        "shift together. The order of the plots can still be informative."
    )
    st.altair_chart(views.level_chart(bundle.result("error_decomposition")), width="stretch")
    st.caption("Demo model (UAV + satellite), trained on all sites except the one shown.")


def about(bundle: DemoBundle) -> None:
    info, manifest = bundle.model_info, bundle.manifest
    split = next((v for k, v in info.get("inputs", {}).items() if k.endswith("lolo.csv")), "")
    with st.expander("About this demo"):
        st.markdown(
            f"""
- **Data:** Shrestha et al. (2024), Dryad, https://doi.org/10.5061/dryad.905qftttm. Five US
  maize sites, season 2022.
- **Plots shown:** {len(bundle.plots)} of {bundle.n_modelling_plots}; {manifest["selection"]}.
- **Images used by the model:** the latest on or before {manifest["cutoff_date"]}.
- **Model:** {info["model"]}, {len(info["features"])} image features, one model per held-out site.
- **Split version:** leave-one-location-out, `{split[:12]}`.
- **Satellite images © Airbus DS 2022.** Local use only, not for publication.
"""
        )


st.title("AgriFusion")
st.markdown("Can drone and satellite images from August predict maize yield at a site never seen?")
try:
    demo = load_bundle(str(DEMO_DIR))
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc), icon="⛔")
    st.stop()
if problem := demo.version_problem():
    st.warning(problem, icon="⚠️")

explorer, comparison = st.tabs(["Plot explorer", "Model comparison"])
with explorer:
    plot_explorer(demo)
with comparison:
    model_comparison(demo)
about(demo)
