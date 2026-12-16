# Demo Runbook

_Milestones M6–M7._ How to set up and start the offline demo, what to say while showing it, and
what to do if something fails.

## Rules
- **Local only.** The demo shows satellite images that are © Airbus DS (2022), and permission to
  share them is still pending. Do not deploy the app, upload the bundle, or post screenshots or
  recordings of the Plot explorer.
- The app accepts connections from its own computer only, and needs no internet.

## Set up a laptop (once)
1. Clone the repository and run `uv sync` (this step needs internet).
2. Get the demo bundle, the folder `data/processed/demo/` (about 42 MB):
   - on the laptop that has the full data: `uv run python scripts/build_demo_bundle.py`;
   - on the other laptop: copy the folder to the same place, for example with a USB stick. The
     3.2 GB zip and `.env` are not needed.
3. Run `uv run pytest`. On a laptop without the full data, 6 tests are skipped. That is expected.

Copy the folder again whenever the models or the bundle are rebuilt.

## Start and stop
```bash
uv run python scripts/run_demo.py
```
The browser opens at http://localhost:8501. If it does not, open that address yourself. If the port
is busy, add `--port 8502`. Stop the demo with Ctrl+C in the terminal.

## Before presenting
- [ ] Start the app with Wi-Fi off and go through the whole flow once.
- [ ] Full-screen the browser (F11) and check that the text is readable on the projector.
- [ ] Reload the page (F5), so that no prediction or measured yield is already showing.
- [ ] Have the fallback ready (see below), and the second laptop running if possible.

## 6-minute flow
| Time | Show | Say |
|---|---|---|
| 0:00–0:45 | Title | Can August images predict the yield of a plot at a site the model has never seen? |
| 0:45–1:45 | Plot explorer, Lincoln, `Lincoln-hybrids-3-2`: the three images | The drone sees leaves. The satellite sees a few hundred pixels, but also near-infrared light. |
| 1:45–2:45 | **Predict yield** | This model was trained on the four other sites. It predicts 117 bu/acre and places the plot in the top 20% of Lincoln. |
| 2:45–3:45 | **Reveal measured yield** | The rank was right (top 19%), but the yield was 62, not 117. The scatter shows why: the whole site is predicted about 61 too high, because Lincoln had weeds and drought. |
| 3:45–5:00 | Model comparison | Satellite ranks plots better than the drone. Adding the drone to the satellite gives no clear gain. Knowing only the hybrid does as well as or better than images. |
| 5:00–6:00 | "Why bu/acre is unreliable", then close | The model can rank plots at three of five sites. It cannot give bu/acre at a new site. Next semester works on that gap. |

## Plots worth showing
These were picked by hand because they illustrate a point. **Say so when you use them**, or let
someone in the audience choose a plot: every plot in the app works.

| Plot | Predicted | Measured | What it shows |
|---|---|---|---|
| `Lincoln-hybrids-3-2` | 117 bu/acre, rank 103 of 504 | 62 bu/acre, rank 98 | Good rank, yield far too high |
| `MOValley-hybrids-23-35` | 130 bu/acre, rank 1 of 163 | 194 bu/acre, rank 9 | Good rank, yield far too low |
| `Crawfordsville-4353-12-44` | 194 bu/acre, rank 378 of 488 | 194 bu/acre, rank 48 | An exact yield by luck: the rank is wrong, and the model does not work at this site |
| `Scottsbluff-n225-22-23` | 69 bu/acre, rank 473 of 489 | 84 bu/acre, rank 465 | Image problems: a colour cast and a solar panel in the plot |

## Likely questions
- **Why is the error so large?** It is mostly one shift for the whole site: 90% of the squared error
  at Lincoln. A model that has never seen a site cannot know how good its season was.
- **So is the model useful?** For ranking plots at Ames, Lincoln and Missouri Valley, yes (r 0.54 to
  0.61). At Crawfordsville and Scottsbluff, no (r 0.10 and −0.08).
- **Is fusion better?** Better than the drone alone, but not clearly better than the satellite alone
  (difference in r 0.01, 95% interval −0.03 to 0.04).
- **Why use images if the hybrid alone does as well?** The hybrid baseline needs results for the same
  hybrid at other sites. Images do not, so they could be used for a new hybrid. We have not tested
  that yet.
- **Did you choose the plots that look good?** The 100 plots in the app were chosen by a fixed rule:
  20 per site, evenly spread from low to high yield. Ranks use every plot of the site.
- **Is the prediction live?** Yes. The app loads the saved model for that site and computes the
  prediction from the plot's image features, which were extracted beforehand.
- **How does the app know the ranking works at Lincoln?** From our test there, which uses the
  measured yields. At a truly new site nobody would know in advance whether the ranking works.

## If something fails
| Problem | Do this |
|---|---|
| "No demo bundle in …" | Copy or rebuild `data/processed/demo/` (see set-up) |
| A yellow message about library versions | Run `uv sync` and restart |
| A red message about the demo files | The copy is incomplete or damaged: copy the folder again |
| Page frozen or strange | Reload with F5; if needed, Ctrl+C and start again |
| The laptop fails | Use the second laptop |
| Nothing works | Show the charts in `outputs/figures/m5/` (no satellite images) and tell the same story |
