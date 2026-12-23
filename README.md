# PCB Inventory Assistant

> Inventory, shortage checking, demand forecasting and LLM-powered part matching for a small electronics assembly shop.

<!-- TODO: demo GIF here (docs/demo.gif) -->

## 1. Problem

Small PCB assembly shops often track parts in spreadsheets or on paper. Three things go wrong:

- **Messy part names.** The same 10kΩ 0603 resistor gets written as "10K res", "RC0603FR-0710KL" and "resistor 10k 0603", so stock is split across "different" parts.
- **Late shortage discovery.** Nobody knows a build is short on parts until the line is already waiting.
- **Reorder by guesswork.** Reorder points are fixed numbers that ignore trends, seasonality and supplier lead times.

This project tackles each one with the simplest tool that works: rules where rules are enough, ML for forecasting, an LLM for messy text.

## 2. Features

| Feature | Approach | Why this approach | Status |
| --- | --- | --- | --- |
| Parts inventory + locations | FastAPI + SQLite | Single source of truth | ✅ |
| Stock movements (receive / consume / adjust) | Append-only movement log | `on_hand` always equals the sum of movements | ✅ |
| BOM management | Relational tables | One BOM per board revision | ✅ |
| Build shortage check | Deterministic rules (`need − available`) | Plain arithmetic, no AI needed | ✅ |
| Multi-build plan check + open-order reservation | Same rules, summed requirements | Builds compete for the same stock | ✅ |
| Demand forecasting | Baseline vs Prophet vs XGBoost, rolling-origin backtest | Pick the model that beats the baseline | ✅ |
| Reorder suggestions | Forecast over lead time + safety stock | Turns the forecast into a decision | ✅ |
| Reorder policy simulation | Replay 26 weeks of demand against each policy | Checks the decision, not just the forecast | ✅ |
| App for everyday use | Streamlit, talking only to the API; starts with a double-click | One page per job in plain words; the technical pages are behind a switch | ✅ |
| Part matching from messy input | Fuzzy retrieval + rules, Claude for unsure lines, human review | Turns invoice and BOM lines into our Part #s, and receives them into stock | ✅ |
| Plain-language questions | Claude Managed Agents with 9 read-only tools over the same services | "Can we build 50 RF-AMP-100 next week?" answered from live stock, BOMs and forecasts | ✅ |

## 3. Architecture

<!-- TODO: docs/architecture.png -->

```
Streamlit UI ──► FastAPI ──► SQLite
                   │
                   ├── services/   shortage + stock (+ reorder) logic (rules)
                   ├── ml/         forecasting models + backtests
                   ├── llm/        part matching (structured output)
                   └── agent/      assistant: Managed Agents session ◄─► our read-only tools
```

The assistant's loop runs on Anthropic's side (a Managed Agents session). When Claude calls a tool, the event comes back to the API, which runs it against SQLite and sends the result back. The tools only read, so nothing the assistant says can change stock.

### API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/parts?category=&q=&low_stock_below=` | List / search parts |
| POST, GET, PATCH | `/parts`, `/parts/{pn}` | Create, read, edit a part |
| POST, GET | `/parts/{pn}/movements` | Receive / consume / adjust stock; movement history |
| GET, POST | `/boards`, `/boards/{id}` | Board revisions with their BOMs |
| PUT | `/boards/{id}/lines` | Replace a BOM |
| POST | `/builds/check` | Shortage report for one build (`include_open_orders` reserves stock for planned orders) |
| POST | `/builds/check-plan` | Shortage report for several builds sharing stock |
| GET, POST | `/builds/orders` | Build orders |
| POST | `/builds/orders/{id}/complete` | Consume the BOM from stock and record the build for forecasting; refused with 409 if anything is short |
| POST | `/builds/orders/{id}/cancel` | Cancel a planned order |
| GET | `/forecast/models` | Available models, the default, and the latest backtest summary |
| GET | `/forecast/boards/{id}?weeks=8&model=` | Weekly build forecast for a board, with recent actuals |
| GET | `/forecast/reorder?model=&z=1.65&sigma=model&abc=true&only_reorder=true` | What to order now, most urgent first |
| POST | `/match` | Messy invoice / BOM lines → matched Part #s |
| POST | `/agent/chat` | Ask the assistant (`message`, optional `session_id` to continue a chat); returns the reply, tools used, cost and a Console trace link |

`model` defaults to the backtest winner (from `eval/results/forecast_backtest.json`), or the naive baseline if no backtest has been run. Fits are cached until new build history arrives. With `sigma=model` (the default), the first reorder call per model also backtests that model to measure its error: about 20 s for XGBoost and 1 min for Prophet, then cached.

A shortage report has one line per part: `required`, `on_hand`, `reserved`, `available`, `shortage`, `lead_time_days`, plus `can_build`, `max_buildable` and the longest lead time among short parts (the earliest the build can be fully kitted).

## 4. Data

All data is **synthetic** and generated by `data/generate_synthetic.py` (seeded, so `--seed 42` always gives the same world):

- **150 parts across 12 categories**: 30 resistors, 28 capacitors, 10 inductors, 10 diodes, 8 LEDs, 12 transistors, 8 MCUs, 12 power ICs, 8 RF ICs, 12 connectors, 6 crystals, 6 mechanical. Each has a standard Part # (`RES-0603-10K`, `CAP-0603-100N-50V`), an MPN, a bin location, unit cost and lead time.
- **Lead times by category**: passives 5–14 days, discretes 10–30, power ICs 21–56, MCUs 30–60, RF ICs 35–60. Long-lead ICs are what make late shortage discovery expensive.
- **6 boards with BOMs** (RF-AMP-100, MCU-CTRL-200, PWR-SUP-300, LED-DRV-400, SENS-NODE-500, USB-BRIDGE-600), 27–36 lines each. Each board draws from a category mix that fits its function, and two common parts (10K 0603, 100nF 0603) appear on every board, as they would in a real shop.
- **2 years of daily build quantities per board** (2024-12-01 to 2026-11-30): base level 3–15/day × linear trend (−10% to +40%/year) × weekday pattern (no Sunday builds, light Saturdays) × yearly seasonality (±15–35%) × 4–6 promo spikes per year (×1.6–2.8 for 3–10 days) × negative-binomial noise, plus 1% line-down days.
- **Starting stock** = recent daily usage × 20–90 days of cover, except ~12% of used parts set to 2–10 days, so some builds are short out of the box.
- **Messy-name test set** (`eval/matching_testset.csv`, 300 rows): value-style ("10K res", "0.1uF cap 50V"), EIA codes ("104 0603 ceramic"), RKM ("R 4K7 0603"), MPNs with and without suffixes, quantity prefixes, case noise and 20% typos. Rows that omit the package when another part shares the value are flagged `ambiguous` (these *should* go to human review). Each row is labelled easy / medium / hard.

## 5. Results

Reproduce with `python -m ml.backtest` and `python -m ml.simulate_reorder`. Full outputs land in `eval/results/`.

### Forecasting (weekly board builds, rolling-origin backtest)

13 forecast origins, each forecasting the next 8 weeks (test weeks 2026-07-19 to 2026-11-29), 6 boards.

| Model | Weekly MAPE | Weekly WAPE | Weekly MAE | **8-week total WAPE** | 8-week total MAE | Fit time (all origins) |
| --- | --- | --- | --- | --- | --- | --- |
| Naive (last 4-week avg) | 34.6% | 32.7% | 24.2 | 24.3% | 143.8 | 0.1 s |
| Prophet | 33.3% | 33.2% | 24.6 | 18.3% | 108.7 | ~40 s |
| XGBoost (lag features, global) | 37.5% | 31.5% | 23.4 | **17.9%** | 105.9 | ~8 s |

- **Week by week, nothing beats the naive baseline by much.** Weekly build counts are dominated by noise and promo spikes that no model can see coming.
- **On total demand over 8 weeks, which is what a reorder decision uses, both models cut the error by about a quarter.** Errors cancel over the horizon, and what remains is level, trend and seasonality, which the models do capture. XGBoost wins and becomes the API default.
- XGBoost is best for the first few weeks; Prophet degrades least with horizon (week-8 WAPE 35.5% vs 39–41%).
- WAPE (total error ÷ total demand) is the headline metric because MAPE over-weights small weeks.

### Reorder policy (simulated, 26 weeks, 106 parts)

Every policy starts from the same stock and faces the same actual daily demand (builds × BOM). Orders are reviewed every Monday and arrive after the part's lead time. Each policy runs at several settings, so they are compared as trade-off curves rather than at one arbitrary setting. Cost = stock value × 25%/year holding cost + $25 per purchase order. Both are assumptions; change them with `--holding-rate` and `--order-cost`.

| Policy | Setting | Stockout part-days (A/B/C) | Avg stock value | Orders | Cost (26 wk) |
| --- | --- | --- | --- | --- | --- |
| Fixed reorder point: avg use × (lead time + N days) | N = 28 | 71 (57/14/0) | $34,662 | 565 | $18,458 |
| | N = 35 | 21 (17/4/0) | $41,701 | 596 | $20,113 |
| | N = 42 | 3 (3/0/0) | $47,177 | 607 | $21,072 |
| Forecast, one z for all parts, naive-error safety stock | XGBoost z = 1.65 | 91 (11/4/76) | $43,998 | 550 | $19,250 |
| Forecast, one z, model-error safety stock | XGBoost z = 1.65 | 69 (10/6/53) | $42,048 | 557 | $19,181 |
| **Forecast + model-error safety stock + ABC** | **XGBoost z = 1.65** | **10 (10/0/0)** | $45,113 | 383 | **$15,214** |
| | XGBoost z = 2.33 | **1** (1/0/0) | $49,321 | 388 | $15,865 |
| | Prophet z = 2.33 | 36 (32/4/0) | $42,834 | 440 | $16,354 |
| | Naive baseline z = 2.33 | 15 (13/1/1) | $46,625 | 424 | $16,428 |

ABC classes come from annual usage value: 24 A, 27 B and 55 C parts. A parts get the chosen z, B parts z + 0.5, and C parts 99.9% (z = 3) with a quarter's supply per order. The fixed rule gets the same C-part lot size so order counts compare fairly. Full sweep: `eval/results/reorder_simulation.json`.

**Result: forecast-based reordering with ABC service levels has fewer stockouts *and* costs about 25% less than the best fixed rule.** XGBoost at z = 2.33 has 1 stockout part-day against 3 for fixed +42d, at $15.9k against $21.1k. Getting there took three steps, each found by looking at *where* the stockouts were:

1. **Safety stock from risk-period errors, not σ × √weeks.** Errors persist for weeks (seasonality, multi-day promos), so the textbook formula gave about half the buffer needed.
2. **Safety stock from the model's own walk-forward errors** (`ml/error_model.py`), so a more accurate model earns a smaller buffer. On its own this changed little: 91 → 69 stockouts at slightly less stock.
3. **ABC service levels.** This was the big one. With one z for every part, the forecast policy protected $5 ICs perfectly while 0.3¢ resistors ran out, which accounted for 76 of the 91 stockouts. A missing resistor stops a build just like a missing MCU, and buffering cheap parts costs almost nothing.

Caveats:
- **The win comes mostly from fewer purchase orders** (35% fewer than the fixed rule). It holds from about $5 per order upward. If ordering were free, the fixed rule's stock would be slightly cheaper ($5.9k against $6.2k holding cost) for 3 stockouts against 1.
- **A-part stockouts are where the models differ,** and XGBoost > baseline > Prophet there, matching the backtest ranking. So the forecast does matter, but only once safety stock is spent in the right places.
- **The fixed rule's N and the forecast policy's ABC settings were both chosen while looking at this test period.** A cleaner comparison would tune on one period and report on another.

### Part matching

300 messy lines (`eval/matching_testset.csv`), `python -m eval.eval_matching --mode rules|hybrid`:

| Metric | Rules only (no LLM) | Rules + Claude (`claude-opus-5-5`, low effort) |
| --- | --- | --- |
| Right part proposed (top-1) | 92.0% | 93.0% |
| Right part among the 8 candidates | 99.0% | (same retrieval) |
| Accepted without a person | 248 (82.7%) | 249 (83.0%) |
| Accuracy on accepted lines | 100% | 100% |
| Ambiguous lines sent to review | 100% (30 of 30) | 100% (30 of 30) |
| Review lines with one right answer: suggestion shown is right | 64% (14 of 22) | 76% (16 of 21), plus 1 accepted |
| Claude calls | 0 | 52 (one per review line, cached) |

- **Rules settle 83% of lines on their own**, with no wrong auto-accepts: exact or near-exact MPNs, values in any style (4K7, 104, 0.1uF) plus package, and values that only one stocked part has.
- **What's left is typos and genuinely ambiguous lines.** Of the 52 lines sent to review, 30 are ambiguous on purpose ("10K res" with three 10K resistors in stock): a person should decide those, and the eval counts that as correct. 20 have typos ("1120" for 120R, "4.7Fu") and 2 are clean lines the rules couldn't separate.
- **What Claude adds.** On the 30 ambiguous lines it said "can't tell" every time, often naming what's missing ("no package; it exists in 0603 and 0805"). On the 22 others it picked 17 parts, all correct (1 high confidence, 16 medium), and declined 5 that really are unclear ("4.7 0805" with no unit). Medium picks are shown pre-filled with status "confirm", so the reviewer ticks a box instead of searching. The rules' top guess was already right on 14 of those 22 lines, so the gain is 3 more right suggestions, plus a reason on every line.
- **Caveat:** the rules were tuned while looking at this test set, so 100% on accepted lines is optimistic. Real invoices will have formats the generator doesn't produce. Claude's 17 of 17 is a small sample too, which is why medium still goes past a person.

### Plain-language assistant

10 questions (`python -m eval.eval_agent`), graded by code, not by another model. The expected numbers are computed from the database at run time, and each question checks that the right tool ran with the right arguments and that every expected fact appears in the reply.

| Metric | Result |
| --- | --- |
| Questions passed | **10 / 10** |
| Right tool chosen | 10 / 10 |
| Tool calls per question | 1.3 |
| Cost, all 10 (`claude-opus-5-5`, medium effort) | $0.17 |

The questions cover a build check ("Can we build 50 RF-AMP-100 next week?" → 25 of 50, three short parts, longest lead 23 days), a stock lookup from a vague name, the reorder list and its total, a two-board plan, out-of-stock parts, planned orders, a 4-week forecast, where-used, a request to book stock in (it declines and points to the dashboard), and a board that doesn't exist (it lists the real ones). Caveat: 10 questions written alongside the prompt is a smoke test, not a benchmark.

## 6. Quick start

### Without any commands (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/) and tick **Add python.exe to PATH** on the first screen.
2. On GitHub, choose **Code → Download ZIP**, then right-click the file and choose **Extract All**.
3. In the extracted folder, double-click **Start PCB Inventory**. If Windows asks whether to run it, choose **Run**.

The first start installs what it needs (a few minutes, once) and creates sample data. After that it opens in the browser in about 15 seconds. Keep the black window open while you work, and close it to stop. On Mac or Linux, run `python3 start.py` instead.

### With commands

```bash
git clone https://github.com/CrezC/pcb-inventory-assistant
cd pcb-inventory-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/generate_synthetic.py   # writes CSVs and loads data/inventory.db
python -m ml.backtest               # ~1 min: compare models, pick the default
python -m ml.simulate_reorder       # ~2 min: compare reorder policies
uvicorn app.main:app --reload       # API at http://localhost:8000/docs
pytest
```

Try it:

```bash
curl -X POST localhost:8000/builds/check -H "Content-Type: application/json" \
     -d '{"board_id": 4, "quantity": 50}'
curl "localhost:8000/forecast/reorder"            # what to order now
curl "localhost:8000/forecast/boards/1?weeks=8"   # RF-AMP-100 forecast
```

On Windows, if `pytest` or `uvicorn` is "not recognized", either activate the venv or run them as `python -m pytest` and `python -m uvicorn ...`.

Then open the app, in a second terminal while the API is running (`python start.py` does both at once):

```bash
python -m streamlit run ui/streamlit_app.py   # http://localhost:8501
```

| Page | What you can do |
| --- | --- |
| Home | Pick a job; see what's out of stock, overdue or due for ordering, and how many of each board you could build |
| Ask a question | Type a question in plain language |
| A delivery arrived | Paste a packing slip; sure matches are ticked, you check the rest, then add them to stock |
| Parts | Find a part and its shelf, record stock that arrived or was used, correct a count, add a new part |
| What to order | The shopping list, most urgent first; download it for Excel |
| Can we build it? | Yes or no, what's missing, and when it could arrive; for one board or several together |
| Builds | Plan builds, mark them as built (takes the parts out of stock, after a confirmation) or cancel them |
| Boards | See a board's parts and cost; add a board, or a new version copied from an old one |

**Show advanced pages** in the sidebar adds the forecast chart, reorder settings (model, safety factor, ABC) and model test results.

Set `API_URL` if the API isn't at `http://127.0.0.1:8000`.

### Claude features use your own Anthropic account

Everything above runs with no Anthropic account and no API key. Two features use Claude, and both are optional:

| Without an account | With your own account |
| --- | --- |
| Part matching uses the rules alone; unsure lines go to review | Claude also looks at the unsure lines |
| The "Ask a question" page says it isn't set up | The assistant answers, in your own Console |

The repo holds no credentials and no agent IDs. Calls are billed to whoever runs the code, under their own sign-in. If you deploy a public demo, don't give it a key unless you're happy to pay for strangers' questions.

### Claude for part matching (optional)

Part matching works without an LLM: unsure lines simply go to review. To let Claude look at those lines, sign in once with the Anthropic CLI (a Claude Console account, separate from claude.ai), or put a key in `.env` (copy `.env.example`):

```bash
ant auth login                                 # or set ANTHROPIC_API_KEY
python -m eval.eval_matching --mode hybrid     # score it; answers are cached
```

It uses `claude-opus-5-5` at low effort (set `LLM_MODEL` / `LLM_EFFORT` to change), and only for lines the rules can't settle: about 50 calls for the 300-line test set.

### Plain-language assistant (optional)

The assistant runs on Claude Managed Agents (beta). Create the agent and its environment once, from the files in `agents/` and `environments/`:

```bash
ant auth login                                                  # or set ANTHROPIC_API_KEY
ant apply agents/pcb-inventory.md environments/pcb-inventory.yaml   # writes claude-lock.json
python -m eval.eval_agent                                       # 10 questions, about $0.20
```

This creates the agent in *your* Console. `claude-lock.json` is git-ignored, so everyone who clones the repo creates their own. The API reads the IDs from `claude-lock.json` (or `PCB_AGENT_ID` / `PCB_ENVIRONMENT_ID`). After changing a tool or `agent/prompt.md`, run `python -m agent.render` and `ant apply` again; a test fails if the agent file is out of date. Each chat is capped at $1 list price (`AGENT_BUDGET_CENTS`). Managed Agents bills session runtime on top of tokens and keeps chats in your Console until you delete them.

## 7. Project structure

```
pcb-inventory-assistant/
├── README.md
├── Start PCB Inventory.bat        # double-click to start (Windows)
├── start.py                       # first-time setup, then API + app + browser
├── requirements.txt
├── .env.example
├── data/
│   ├── generate_synthetic.py      # parts, BOMs, build history, messy names
│   └── seed/                      # generated CSVs (git-ignored except samples)
├── app/
│   ├── main.py                    # FastAPI entry
│   ├── db.py                      # SQLite connection
│   ├── models.py                  # Part, Board, BOMLine, StockMovement, Order, BuildHistory, CompletedBuild
│   ├── schemas.py                 # Pydantic request/response models
│   ├── seed.py                    # load seed CSVs into SQLite
│   ├── routers/
│   │   ├── parts.py               # parts + stock movements
│   │   ├── boms.py                # boards + BOMs
│   │   ├── builds.py              # shortage checks + build orders
│   │   ├── forecast.py            # forecast + reorder suggestion endpoints
│   │   └── match.py               # messy lines → matched parts (POST /match)
│   └── services/
│       ├── shortage.py            # need − available (rules)
│       ├── stock.py               # the only place on_hand changes
│       ├── forecasting.py         # DB history -> cached forecasts -> reorder report
│       └── reorder.py             # lead-time demand + safety stock (pure math)
├── ml/
│   ├── features.py                # weekly aggregation, lags, rolling means, calendar features
│   ├── models/
│   │   ├── baseline.py            # mean of last 4 weeks
│   │   ├── prophet_model.py       # one Prophet per board, yearly seasonality
│   │   └── xgb_model.py           # one global XGBoost, per-board scaling, recursive
│   ├── backtest.py                # rolling-origin evaluation
│   ├── error_model.py             # walk-forward forecast errors -> safety stock sigma
│   └── simulate_reorder.py        # replay demand against reorder policies
├── llm/
│   ├── retrieval.py               # parse values/packages, fuzzy-score every part, rule decision
│   ├── matcher.py                 # rules first, Claude for unsure lines, final accept/review
│   ├── schemas.py                 # Pydantic structured output (part #, confidence, reason)
│   └── prompts/match_system.md
├── agent/
│   ├── tools.py                   # 9 read-only tools wrapping the services
│   ├── prompt.md                  # system prompt
│   ├── render.py                  # writes agents/pcb-inventory.md from tools + prompt
│   └── runner.py                  # one chat turn: session events, run each tool call once
├── agents/pcb-inventory.md        # agent definition (generated), applied with `ant apply`
├── environments/pcb-inventory.yaml
├── claude-lock.json               # your Console IDs from `ant apply` (git-ignored)
├── eval/
│   ├── matching_testset.csv       # generated
│   ├── eval_matching.py           # scores matching: rules only, or rules + Claude
│   ├── eval_agent.py              # 10 assistant questions graded against the DB
│   └── results/                   # forecast_backtest.{csv,json}, reorder_simulation.json
├── ui/
│   ├── streamlit_app.py           # menu; all data comes from the API
│   ├── friendly.py                # the everyday pages
│   ├── advanced.py                # forecast chart, reorder settings, model results
│   └── common.py                  # API calls, plain-language names
├── .streamlit/config.toml         # theme; usage statistics off
├── tests/
│   ├── test_shortage.py           # pure arithmetic
│   ├── test_api.py                # endpoints against a temp DB
│   ├── test_forecasting.py        # features, models, no-leakage backtest
│   ├── test_reorder.py            # reorder arithmetic
│   ├── test_build_history.py      # completed orders -> forecast history
│   ├── test_ui.py                 # drives the everyday pages like a person would
│   ├── test_error_model.py        # model-error sigma (no look-ahead), ABC classes
│   ├── test_matching.py           # parsing, retrieval, accept / review policy
│   ├── test_agent.py              # tools, session event loop with a fake client
│   └── test_generator.py          # synthetic data sanity checks
└── docs/
    ├── architecture.png
    └── demo.gif
```

## 8. Design decisions

- **Why the everyday pages hide the models:** someone receiving a delivery shouldn't have to know what a safety factor is. Pages are named after jobs, stock corrections ask "how many are on the shelf?" instead of for a signed adjustment, and anything hard to undo asks first. The settings are one switch away.
- **Why the dashboard only talks to the API:** one source of truth. The dashboard can't compute a different shortage or reorder number than the API does, and anything it can do, a script can do through the API too.
- **Why rules for shortages, not ML:** it's exact arithmetic, and a model would only add error.
- **Why a stock movement log instead of editing `on_hand`:** every change has a reason and a reference (`order:12`, `initial-count`), so a wrong count can be traced. Stock can never go negative; a build that would make it negative is refused.
- **Why check plans, not just single builds:** two builds that each pass on their own can fail together. `/builds/check-plan` sums requirements first; `include_open_orders` reserves stock for planned orders.
- **Why one BOM per board revision:** a design change gets a new revision so old builds still explain what they consumed.
- **Why a naive baseline:** a forecast only matters if it beats "same as last month".
- **Why forecast weekly board builds, not daily part demand:** 6 series instead of 106. Part demand is board demand × BOM, exactly. Daily data is mostly the weekday pattern plus noise, and reorders are reviewed weekly anyway.
- **Why completed builds are stored apart from imported history:** in the import, a missing day means "no data". Once orders are completed in the app, a day without one is a real zero. Weeks between the two are left out instead of being read as a collapse in demand, and a week only counts once it's over.
- **Why new boards start on the baseline:** XGBoost and Prophet can't learn from a few weeks, so a board gets its recent average until it has more than 13 weeks of history.
- **Why score total demand over the horizon:** a reorder decision depends on demand summed over the lead time, not on any single week. Judged week by week, the models look no better than naive; judged on what the decision uses, they clearly are.
- **Why one global XGBoost:** 6 boards × ~100 weeks is too little data for one model per board. Scaling each board by its recent level lets one model learn shared shape (seasonality, momentum).
- **Why safety stock from risk-period errors, not σ × √weeks:** the textbook formula assumes weekly errors are independent. Seasonality and multi-day promos keep a forecast wrong in the same direction for weeks, and in simulation the textbook buffer was about half what was needed.
- **Why safety stock from the model's own errors:** a forecast that's 25% more accurate should need less buffer. Errors are measured walk-forward, and the simulator only uses errors whose actuals were known on the review day, so there's no look-ahead.
- **Why ABC service levels:** one service level for every part spends stock in the wrong place. Cheap parts get 99.9% and big lots because a missing resistor stops a build as surely as a missing MCU, and holding resistors costs almost nothing.
- **Why simulate the policy:** better forecast accuracy didn't turn into fewer stockouts per dollar until safety stock was sized and allocated properly. The simulation is what showed where the stockouts were (see Results).
- **Why retrieve candidates before the LLM:** limits the LLM to real Part #s and cuts hallucinations and cost. A pick that isn't one of the candidates is thrown away.
- **Why rules first, LLM second:** most lines are easy (an exact MPN, or a value plus a package), and rules settle them instantly, for free and with no wrong answers on the test set. Claude only sees the lines rules can't settle.
- **Why only "high" confidence is accepted:** Claude rates its own confidence as high, medium or low, and only high is taken without a person checking. Medium usually means a typo that points at one part: it's shown pre-filled as "confirm" so the reviewer only ticks it. Low keeps the rules' best guess as the suggestion, with Claude's reason for doubting it.
- **Why the assistant only has read-only tools:** a sentence like "we got 500 of those resistors" is easy to misread. Changing stock stays on the dashboard, where a person sees exactly what will be booked. The assistant says so when asked.
- **Why the assistant calls the same services as the API:** its numbers can't drift from the dashboard's. It reports what the tools return instead of doing its own arithmetic, and the eval checks its numbers against the database.
- **Why Managed Agents:** Anthropic runs the agent loop and keeps the conversation, so the API only has to run tool calls. The agent is a versioned file in the repo, applied with `ant apply`. The tools run in our process, so the database never leaves the machine except as tool results. Each tool call runs exactly once even if the event stream drops (events are replayed and de-duplicated by ID), and each chat has a spending cap.
- **Why the dashboard ticks boxes instead of receiving automatically:** matching never writes to the database. A person sees every line, fixes the ones marked "check", then receives.
- **Why human review for low confidence:** a wrong match corrupts stock counts silently. The test set flags genuinely ambiguous rows so "sent to review" can be scored as correct behaviour, not a miss.

## 9. Limitations

- Synthetic data; real demand may be lumpier.
- Single-user SQLite; no auth.
- No attrition / scrap allowance in shortage checks yet (real lines lose a few % of passives to pick-and-place).
- `python -m ml.backtest` and the reorder simulation score the generated CSV history, not builds completed in the app. Live forecasts and safety stock use both.
- The forecast assumes every build goes through a completed order. If builds happen without one, demand looks lower than it is.
- Open purchase orders aren't tracked, so the reorder report doesn't know what is already on order (the simulator does).
- Model-error safety stock needs about 30 weeks of history per model. With less, parts fall back to naive-error safety stock (`sigma_source` in the report says which).
- ABC classes use unit cost × last year's usage, so a new part with no history is classed C.
- No minimum order quantities, price breaks or pack sizes.
- The assistant can't change anything (by design), and needs a Claude Console account; each chat is a new Managed Agents session.
- Part matching reads one line of text at a time; it doesn't read PDFs or images of invoices yet.
- The simulation treats parts independently: a part shortage doesn't block the rest of a build's consumption.

## 10. Roadmap

- [x] Phase 1: core inventory, BOMs, shortage check, synthetic data
- [x] Phase 2: forecasting + backtest + reorder suggestions
- [x] Streamlit dashboard
- [x] Phase 3: part matching + evaluation set (rules and Claude both scored)
- [x] Phase 4: plain-language assistant (Managed Agents, read-only tools, 10-question eval)
- [ ] Deploy demo (Render / Hugging Face Spaces)
