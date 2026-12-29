# Three editorial structures for MDX

[Evidence inventory](README.md) · [GPS study](gps.md) · [Data contracts and sizes](browser.md)

These are alternative reading paths. Headings are working labels. Every interaction below is proposed for React. Existing labs, results and generated data are listed separately. No new model result is assumed.

## Reference decisions

* [Forecasting Floats](https://forecasting-floats.pages.dev/) lets the reader make a prediction, explains scoring, isolates a case, then revisits distribution shift and uncertainty. Borrow the sequence for A. Ski reconstruction knows a future endpoint. Draw that endpoint from the very first frame so the analogy never turns interpolation into forecasting.
* [The Trillium Company](https://thetrilliumcompany.com/) gives the outcome early, explains the agent's permissions and infrastructure, then makes traces and a run ledger available. Borrow the disclosure and audit trail for B. In this project the relevant permissions are what the agent can sense and which decisions a controller can replace.
* [Kevin Thomas on Prime Agent](https://www.kevinjosethomas.com/work/prime-intellect#prime-agent) separates the system diagram from individual mechanisms and evaluates the assembled system. Use that hierarchy for the skier. Put the neural network, terrain logic, tracker, physics and renderer in distinct boxes. State the skier's decisions, agent-assisted implementation and external data sources explicitly.
* [Kevin Thomas on v0 at Vercel](https://www.kevinjosethomas.com/work/vercel) compresses a sequence of prototypes into engineering constraints, discarded approaches and the shipped design. Use that cadence in C. A small interactive figure can replace a paragraph of tuning history. Keep the grid behind a disclosure.

Reference review covers the page content and structure. No assets, source components or wording need to be copied.

## A · Can I recover the missing second of a ski turn?

**Best independent technical article.** One question, a controlled failure, a repair and a measured trade-off. Choose this if the reader should remember how to design a useful ML experiment. Use the same numbered seven-point strip whenever the sampling setup changes.

|Section heading|Reader action and figure|Available evidence|
|---|---|---|
|1. Where was I between these two fixes?|Place a dot and drag a velocity arrow. Reveal the recorded midpoint on separate metre and m/s scales. Include a skip button.|First direct-model validation clips in `replay.json`. The reference is noisy GPS.|
|2. What did the logger keep?|Switch dense history to sparse history. Show which points are visible, hidden or scored. Split the timeline by day before revealing masked windows.|Sampling lab, training pattern counts. The seven-point strip is schematic.|
|3. The turn that slows down on paper|Drag the angle between equal-speed arrows. Compare the chord and arc midpoint, then show the ≥30° validation subset.|Analytic SVG plus first polar comparison. Use one equation, the cosine factor.|
|4. What should the network correct?|Switch direct and residual predictions in a pipeline diagram. Expand the normalized loss and matched context table on demand.|Controlled ablations and context experiment. The replay contains only the first direct fit.|
|5. Move the neighbors by one second|Lock the target and endpoints. Toggle neighbor spacing, predict which method wins, then add mixed training. Leave the endpoint control visible.|The 2,410-window paired experiment in `spacing.json`. This is the centerpiece.|
|6. Which model won?|Switch position, velocity, speed and heading. Filter by day **or** mask. Explain why Cubic Hermite's $O(T^4)$ midpoint symmetry sits at the GPS noise floor while the network crushes velocity.|Locked deterministic results in `holdout.json` and validation-only `grid.json`. Keep units visible.|
|7. Heavy tails, symmetry, and calibration|Drag nominal coverage along a diagonal reliability plot. Toggle Gaussian (87.5% at nominal 95%) versus Mirror-Equivariant Student-t + 5-seed Ensemble (96.3% at nominal 95%, test NLL 1.942 → 1.500, top-20% risk share 70.9% → 80.5%).|Gaussian validation in `risk.json` and locked 3-day Student-t comparison in `student_t.json`.|
|8. What did we get back?|Toggle observed and assisted arcs, then reveal the adaptive Slopes sampling bias (1 Hz fast runs at 12.35 m/s vs 0.5 Hz technical terrain at 9.80 m/s) and how restoring 0.5 Hz windows drove downstream skier gains.|Frozen review cases (`cases.json`), aggregate coverage, and cross-link to Article B's downstream skier evidence.|

**Cut for length** — keep sections 1, 3, 5 and 7 interactive. Use static evidence for 2, 4, 6 and 8. Put full covariance algebra, all 48 deterministic fits and mask details in the appendix.

## B · How much of this descent did the network ski?

**Best portfolio project landing page.** Start with the attribution honesty check — then show how we actually earned pure neural-network skiing through better perception, mirror symmetry, and KL-regularized PPO directly in 500 Hz MuJoCo. Works seamlessly alongside A.

|Section heading|Reader action and figure|Available evidence|
|---|---|---|
|1. The filmed descent — and the zero-network control|Start a short excerpt of the filmed Black Mountain run, then flip a toggle to **zero out the neural network** (`terrain_only`: 76/104 clear, 7/12 BM — beating the filmed 75/104, 5/12 hybrid!) and strip the guards (`v1_pure_nn`: 19/104 clear, 0/24 clear descents).|Existing 60 fps movie, `trials.json`, and full causal ablation in `attribution_rl.json`.|
|2. Why Slopes hid the hard skiing|Compare 1 Hz measured-only windows (12.35 m/s) with 0.5 Hz reconstructed windows (9.80 m/s). Show how adding all 3,718 reconstructed windows finally pushed v1 above `terrain_only` (86/104 clear, 8/12 BM, zero regressions).|Reconstructed retraining study (`assisted-skier.md`) and `attribution_rl.json`. Link out to Article A.|
|3. Teaching the network to see the mountain|Freeze a descent. Compare v1's blind 11-float observation against v2's 35 skier-centric ray features (obstacle distance, elevation drop, corridor clearance, on-trail fraction) + exact mirror symmetry + 5 Hz continuous Gaussian `[yaw_rate, target_speed]`.|v2 BC ablation ladder in `attribution_rl.json` (`19 → 56/104` pure-NN clear, `−65%` guarded overrides, zero `screen()`).|
|4. Closing the loop with KL-regularized PPO in MuJoCo|Step through the 5-term physical reward (downhill drop, 7 m clearance margin, on-trail, human speed band, hit/stop penalties), critic warmup, symmetry loss, and KL penalty to frozen `π_BC`. Scrub the KL slider (`∞ → 0.50 → 0.15 → 0.03 → 0.01 → 0.00`) across 3 seeds.|Multi-seed RL curves and KL Pareto table in `attribution_rl.json` (`kl=0.01`: 78.7±4.6/104 pure-NN, 69.3/84 unseen starts, 3.3× lower seed variance than `kl=0.00`; up to 88/104 pure-NN and 90.7/104 guarded with 4.9% overrides).|
|5. Side-by-side: Old hybrid v1 vs Final RL skier|Scrub the **same Black Mountain launch** (`2024-03-17-10-2037`) comparing `film.json` (77 overrides / 17.6% + `screen()`) against `rl_descent.json` (`ppo_v2_kl001_s2028` with the light 4 m safety backup: **only 2 overrides / 0.37%, zero `screen()`, 0 flags, 9 linked turns**, plus pure-NN `0`-override summary alongside).|Synchronized 5 Hz local traces (`film.json` and `rl_descent.json`) plus new 1080p60 render of the final run.|
|6. Building the mountain underneath it|Crossfade a crop of bare ground, canopy, obstacle mask and rendered mesh. Explain why Strachan's 10 m necks caused `Planner` to brake to 0 m/s while pure-NN RL skied through on 6–8/12 launches (still clipping upper tree margins).|Saved survey layers, coverage report, and Strachan diagnostics. Crop and attribute before deployment.|
|7. Does it ski like me?|Compare recorded openings (12.24 m/s, 64 m radius) against v1, v2 BC (10.31 m/s, 133 m — mean-averaging!), and KL-PPO (11.1–11.6 m/s, 81–101 m). Keep style fidelity honest.|Matched-opening style metrics in `attribution_rl.json`.|
|8. Inspect every attempt|Select policy and mountain, sort by elapsed time or drop. Show the 4 upper-flat Black Mountain dead ends and Strachan's remaining tree-edge flags alongside the 8/8 viable zero-flag BM descents.|Manifest summaries in `trials.json` and `attribution_rl.json`.|

**Cut for length** — combine sections 1–2 and 4–5 into two core interactive stories: *The Attribution Ladder* and *Hybrid vs Pure-NN Side-by-Side Scrubber*.

## C · Why a good ski forecast went the wrong way

**Best single learning retrospective.** Follow the full hands-on ML → RL arc from noisy GPS and covariate shift to heavy-tailed probabilistic reconstruction and closed-loop MuJoCo PPO.

|Section heading|Reader action and figure|Available evidence|
|---|---|---|
|1. The same skier turns left and right|Pause run 5 at two seconds, choose the next direction, reveal the two plans from identical weights.|The recorded-history and self-history branches in `feedback.json`.|
|2. What counts as a turn?|Mark peaks on the phone trace, reveal GPS reversals, then shift the marks in time. Toggle signed versus absolute swing.|Existing Run 3 lab, circular-shift control and Run 2 curvature lab.|
|3. Recovering the missing seconds (and fixing heavy tails)|Move a vertical decision cursor to contrast interpolation with forecasting; flip Gaussian vs Mirror-Equivariant Student-t (`student_t.json`) and see why Slopes's adaptive sampling made reconstruction essential downstream.|`spacing.json`, `student_t.json`, and adaptive sampling breakdown.|
|4. How much history is enough?|Switch speed, constant curvature and five ordered velocity pairs for the same forecast window.|`history.json` validation comparison and failed initialization trace.|
|5. Close the loop — and audit who is actually steering|Replay the opening fork (`feedback.json`), then show the Cypress hybrid skier alongside the zero-network `terrain_only` control (`76/104` vs `75/104`) and raw `v1_pure_nn` (`19/104`).|`feedback.json`, `film.json`, and `attribution_rl.json`.|
|6. Fix perception and symmetry first (BC v2)|Toggle v1 (11 dims) → v2 (35 skier-centric ray features + mirror symmetry + 1 s continuous Gaussian) and watch pure-NN clear triple (`19 → 56/104`) with zero `screen()`.|Track 1 BC sweep in `attribution_rl.json`.|
|7. Learn recovery in physics (KL-regularized PPO)|Explore the KL tradeoff across 3 seeds in 500 Hz MuJoCo (`kl=0.00` high variance vs `kl=0.01` stable 78.7±4.6/104 pure-NN and 92/104 with the light 4 m backup) and scrub the final `2024-03-17-10-2037` RL descent (2 overrides / 0.37%, 0 flags, 9 turns) next to the old film (77 overrides + `screen()`).|`attribution_rl.json`, `rl_descent.json`, and `film.json`.|
|8. What worked, and what stayed hard|Close honestly on clean Strachan navigation, personal carving rhythm, and independent ground-truth limits.|Multi-seed RL summary and honest publication boundary.|

**Cut for length** — feature the feedback fork and attribution ladder as the two structural pillars, moving signal processing, physics coefficients, and hyperparameter sweeps to expandable notes.

## Recommendation

For a pair, publish **B as the portfolio entry and A as its technical companion**. B can link to A from the data contract. A can link back where measured-only policy training begins. If there is room for just one broad article, choose C. If there is room for only one deep experiment, choose A. These are editorial choices, independent of future experiments.
