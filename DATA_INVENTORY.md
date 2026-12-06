# Data Inventory

This file records findings and exclusions for the current raw-data snapshot.
Raw and generated datasets remain in Git-ignored `data/` directories.

## Inspection

Run from the project root:

```sh
python scripts/inspect_raw_data.py
```

### Transcripts

- Path: `data/raw/transcripts/transcripts_raw.parquet`
- Rows: 33,362
- Unique symbols: 685
- Date range: 2005-10-13 14:45:00 through 2025-05-15 16:30:00
- Missing symbols: 0
- Invalid timestamps: 0
- Duplicate `(symbol, date)` rows beyond the first: 0
- Blank transcripts: 1

### Adjusted prices

- Path: `data/raw/prices/prices_yfinance_adjusted.parquet`
- Rows: 2,891
- Date range: 2013-12-02 through 2025-05-30
- Ticker columns: 686
- `RSP` is present.
- Every transcript symbol has a price-file column.
- 92 ticker columns had no close-price data in the original snapshot; 91 in the 2026-11-25 rebuild, which recovered `SHW`.

## Event labels

Run from the project root (see `README.md` for the full order):

```sh
python scripts/download_eps.py
python scripts/prepare_event_labels.py
python scripts/validate_event_labels.py
```

The validation script successfully checked all 21,135 candidate events.

These counts come from a rebuild of the raw data on 2026-11-25. That price
download recovered `SHW`, and Yahoo returned negative prices for one `PARA`
event, which `nonpositive_price` excluded.

### Timestamp corrections

Some transcript timestamps are not real call times. For example, `ABT` calls
are stamped around 23:00 while Yahoo dates the release 07:00 the next morning,
and weekend timestamps are usually publication dates after a weekday call.
Calls stamped 21:00–05:59 ET or on a non-trading day use the nearest Yahoo
earnings release time for the same ticker within 7 days instead.

| Call time source | Candidate events |
| --- | ---: |
| Transcript timestamp | 20,302 |
| Yahoo earnings release time | 651 |
| None found (excluded or already excluded) | 182 |

Of the 651 corrected events, 598 are eligible.

### Final counts

| Result | Count |
| --- | ---: |
| Candidate events from 2015 through 2025 | 21,135 |
| Eligible events | 12,539 |
| Excluded events | 8,596 |
| Eligible `UP` labels | 6,357 |
| Eligible `DOWN` labels | 6,182 |

| Split | Eligible | `UP` | `DOWN` |
| --- | ---: | ---: | ---: |
| Train, 2015–2022 | 9,261 | 4,699 | 4,562 |
| Validation, 2023 | 1,258 | 645 | 613 |
| Test, 2024–2025 | 2,020 | 1,013 | 1,007 |

## Exclusions

Each excluded event has one primary reason, checked in the order listed in
`prepare_event_labels.py`. `missing_stock_price_history` takes priority over
timing reasons, so these counts should not be read as independent timing
totals.

| Reason | Events | Meaning |
| --- | ---: | --- |
| `during_market_hours` | 6,673 | The call began at or after the session open and before the actual session close. |
| `missing_stock_price_history` | 1,786 | The ticker has no close-price data anywhere in the raw price snapshot (list below). Its events are excluded without retrying or remapping the ticker. |
| `missing_stock_previous_close` | 98 | A partially covered ticker lacks prices for the required event interval. All 98 events lack both the previous-session and event-session closes. Renaming this reason to `missing_stock_prices_for_event_interval` is deferred. |
| `suspicious_call_timestamp` | 37 | The transcript time is implausible and no Yahoo release time was found within 7 days. |
| `blank_transcript` | 1 | The transcript content is null, empty, or whitespace-only. |
| `nonpositive_price` | 1 | At least one required stock or RSP close is zero or negative. |
| `missing_stock_event_close` | 0 | The stock has a previous-session close but no event-session close. |
| `missing_rsp_previous_close` | 0 | RSP has no close for the previous trading session. |
| `missing_rsp_event_close` | 0 | RSP has no close for the event trading session. |

### Tickers without close-price data

`ABMD`, `ADS`, `AKS`, `ALTR`, `ALXN`, `AMBC`, `ANSS`, `AT`, `ATGE`,
`ATVI`, `AVB`, `BBBY`, `BF.B`, `BIG`, `BK`, `CBH`, `CERN`, `CHIR`, `CIT`,
`CMA`, `COOP`, `CTLT`, `CTRA`, `CXO`, `DAY`, `DFS`, `DISCK`, `DISH`, `DNB`,
`DO`, `DRE`, `EA`, `ENDP`, `EQR`, `ETFC`, `FI`, `FL`, `FLIR`, `FRC`, `HBI`,
`HES`, `HFC`, `HOLX`, `IAC`, `IGT`, `IPG`, `JNPR`, `JWN`, `K`, `KSU`,
`KVUE`, `LEG`, `LIFE`, `LM`, `LSI`, `MDP`, `MMC`, `MNK`, `MRO`, `MXIM`,
`NBL`, `NLSN`, `ODP`, `PBCT`, `PDCO`, `PLL`, `POM`, `PXD`, `QEP`, `QRVO`,
`RRD`, `SAF`, `SEE`, `SIVB`, `SNV`, `SRCL`, `TGNA`, `TIF`, `TSS`,
`TWTR`, `VAR`, `VIAB`, `WBA`, `WBD`, `WCG`, `WPX`, `WRK`, `WYND`, `X`,
`XEC`, `XLNX`

## EPS coverage

```sh
python scripts/download_eps.py
python scripts/match_eps_to_events.py
```

- Tickers requested: all 685 transcript tickers. 634 returned EPS rows
  (54,872 rows); 51 returned none, almost all delisted.
- `limit=100` reaches back to the early 2000s, covering the 2015–2025 study window.
- Match rule: same ticker, EPS date on the call date (after any timestamp
  correction) or up to 3 days before it. EPS dated after the call is never used.

| Match status | Eligible events | Meaning |
| --- | ---: | --- |
| `matched` | 12,305 | One EPS row falls inside the window. |
| `no_eps_row_near_call` | 232 | The ticker has EPS history, but no row falls inside the window. |
| `ambiguous_eps_match` | 2 | Two different rows share the closest date; neither is used. |

| Split | Share with estimate | Share with reported EPS | Share with surprise |
| --- | ---: | ---: | ---: |
| Train, 2015–2022 | 97.6% | 97.7% | 97.7% |
| Validation, 2023 | 98.9% | 98.9% | 98.9% |
| Test, 2024–2025 | 99.1% | 99.1% | 99.0% |

Yearly surprise coverage ranges from 96.6% (2015, 2019) to 99.2% (2025).

### EPS model input

`eps_surprise_feature` is yfinance `Surprise(%)` capped at ±100%, with missing
values set to 0 (met expectations). `eps_surprise_missing` records which events
were filled.

- Surprise values capped: 368 (median surprise is +4.9%; the 1st and 99th
  percentiles are −88% and +221%).
- Missing surprise set to 0: 250 eligible events (2.0%).

## Transcript sections

```sh
python scripts/split_transcript_sections.py
```

Output: `data/interim/transcript_sections.parquet`, one row per transcript
(33,362), with the three section texts, segment and word counts, `split_note`,
and `unknown_speaker_segments`. The split rule is described in `HANDOFF.md` §4.

| Split note | Transcripts | Eligible events | Meaning |
| --- | ---: | ---: | --- |
| none (fully split) | 32,220 | 12,099 | All three sections are non-empty. |
| `no_qa_found` | 611 | 183 | No Q&A start found; the whole call is prepared remarks. |
| `no_analyst_segments` | 374 | 241 | Q&A found, but no speaker was identified as an analyst. |
| `no_speech_segments` | 128 | 1 | `structured_content` is empty or contains only lists. |
| `no_management_answers` | 29 | 15 | Q&A found, but no management answers. |

- Q&A segments from unknown speakers treated as management: 79,352 in 10,827
  calls. A sample shows these are mostly executives who only join for Q&A; a
  few are analysts whose name the operator wrote differently (e.g. `TimNollen`).
- Median words in fully split calls: prepared remarks 3,127, analyst questions
  1,422, management answers 3,790.
- Hand-check: 20 random calls were reviewed. Roles were correct in 18. Two
  have minor issues: `L` 2022 (a call with no operator) shows no analysts, and
  one `PPL` 2019 speaker named `,` is counted as management.

## FinBERT features

```sh
python scripts/finbert_features.py
```

- Scored calls: 15,401 (every eligible event plus up to 4 previous calls for
  the same ticker). Chunks: 1,480,404, median 113 tokens (max 126 plus
  `[CLS]`/`[SEP]`). Median chunks per call: prepared remarks 36, analyst
  questions 15, management answers 44.
- Runtime: about 6 hours on an Apple M3 GPU (`mps`), 45–95 chunks/s depending
  on power mode and heat.
- FinBERT label order confirmed: `{0: positive, 1: negative, 2: neutral}`.
- Output: `data/interim/finbert_features.parquet`, one row per scored call,
  joined to events by `transcript_row`. All 12,539 eligible events have
  features (train 9,261, validation 1,258, test 2,020).
- Empty sections set to 0: 457 eligible events (3.6%) have at least one
  (analyst questions 439, management answers 204, prepared remarks 14).
- Previous calls available for eligible events: 4 for 12,099; 3 for 114; 2 for
  108; 1 for 111; none for 107. Events with shorter histories are kept and
  zero-padded at the oldest GRU-window steps, as described in `HANDOFF.md` §5.3.
- Checks: every chunk's probabilities sum to 1; all features lie in [0, 1]; no
  missing values or duplicate chunks.
- Hand-check: FinBERT reads mild hedging as negative. For example, the most
  negative `AMGN` 2021 answer chunk (0.51 negative) is cautious about guidance
  but not bad news.

## Model datasets

```sh
python scripts/build_model_datasets.py
```

- `data/processed/model_inputs.parquet`: one row per eligible event (12,539)
  with the 16 inputs (15 FinBERT features plus `eps_surprise_feature`),
  `tone_change`, `has_previous_call`, `eps_surprise_missing`, label and split.
- `data/processed/windows_{train,validation,test}.npz`: `X (n, 4, 16)` with the
  oldest call first and the event's call last, `mask (n, 4)`, `y` (1 = `UP`),
  `event_id` and `feature_names`.

| Split | Events | `UP` | `DOWN` | Padded windows | No previous call | EPS missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 9,261 | 4,699 | 4,562 | 300 | 97 | 216 |
| Validation | 1,258 | 645 | 613 | 12 | 6 | 14 |
| Test | 2,020 | 1,013 | 1,007 | 14 | 4 | 20 |

- Previous calls in the window: 3 for 12,213 events, 2 for 108, 1 for 111,
  none for 107.
- 2,333 previous calls are not eligible events. EPS is matched to them with
  the same rule; 128 (5.5%) have no EPS row near the call and get 0.
- Tone change (train): mean 0.001, standard deviation 0.123.
- Checks: unique events, no missing inputs, padded steps are 0, each window's
  last step equals the event's inputs, and every previous call is timed before
  the event's call. Three events were hand-checked.

## Known limitation

Excluding companies without price history may introduce survivorship bias. The
number of excluded events must be reported alongside model results.

Ticker symbols can also be renamed or reused by unrelated companies. Matching a
transcript and price series by ticker and date alone does not prove that they
belong to the same company. Requiring prices on the event date and previous
trading date prevents many bad matches, but it cannot detect every case of
ticker reuse. Suspicious ticker histories should be checked manually, and this
identity limitation should be reported with the results.

Some transcripts are filed under the wrong company. For example, three `CMI`
(Cummins) transcripts from 2017–2018 are Meritor calls. One of them, stamped
2018-05-06, was moved to Cummins' 2018-05-01 release time by the timestamp
correction. Ordering calls by corrected time keeps windows free of look-ahead,
but mislabelled transcripts still add noise.
