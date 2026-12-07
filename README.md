# BuffNLP at SemEval-2027 Task 3: Hypothesis-Driven Change Detection

Code, data and results for our CSCI 5832 (Fall 2026, CU Boulder) SemEval project.
Team: Ramu Kambala, Chushmitha Battula.

## Task
SemEval-2027 Task 3, Subtask 2 (Hypothesis-Driven Change Detection): for each usage of a target word
(sentence + character offsets + time period) and one sense definition of that word, predict `1` if the usage
expresses that sense, otherwise `0`.
Official metric: macro-F1 per target word, averaged over words.
Task page: https://www.changeiskey.org/event/2027-semeval/ · Official scorer: https://github.com/ChangeIsKey/semeval2027-task3

## Main results (Swedish development set, official scorer)
| System | Macro-F1 | 95% CI |
|---|---|---|
| Floor (predict 0 everywhere) | 0.361 | [0.354, 0.368] |
| A: multilingual-e5 cosine + per-word Otsu threshold (zero-shot) | 0.491 | [0.469, 0.511] |
| B: logistic regression on e5 features (trained on our data) | 0.523 | [0.490, 0.547] |
| LLM judge: Claude Sonnet 5.5, zero-shot | **0.756** | [0.725, 0.778] |

## Repository contents
| Path | What it is |
|---|---|
| `SemEval2027_Task3_Subtask2_TrainingData.ipynb` | The only notebook. All code, with a markdown explanation above every code cell and all outputs saved. |
| `semeval2027_t3_st2_data.zip` | Our training/validation data (`train.jsonl` 72,490 rows, `val.jsonl` 8,030 rows, `summary.csv`), built in notebook cells 1–8. |
| `claude_cache.json` | Every LLM judge reply, keyed by prompt. With this file, the LLM results are reproduced exactly and no API calls are made. |
| `results/` | Every results table and figure used in the paper (CSV, LaTeX, PDF, PNG) and all Swedish dev predictions. |

### `results/` folder
- `main_results_sv.csv/.tex`: official score + 95% CI for every system on Swedish dev (paper Table 2)
- `val_by_language.csv/.tex`: word-averaged macro-F1 per language on our validation sample (Table 3)
- `ablation_baselineB.csv/.tex`: feature and training-language ablations of Baseline B (Table 4)
- `per_word_sv.csv/.tex/.pdf/.png`: per-word results (Figure 1, Table 5)
- `by_period_sv.csv/.pdf/.png`: per-period results (Figure 2, Table 6)
- `sv_predictions_all_methods.csv`: every Swedish dev prediction from every system

## Data
| Data | Source | Used for |
|---|---|---|
| Swedish dev set (10 words, 1,983 usages) | Official task release (not redistributed here; download it from the task's Codabench page) | **Test only**, never used for training or tuning |
| Our training/validation data (EN, RU, ES, IT, NL) | WordNet examples, SemCor, WiC-TSV (EN); AXOLOTL-24 (RU); native Wiktionary via kaikki.org/Wiktextract (ES, IT, NL) | Training (`train.jsonl`) and tuning (`val.jsonl`) |

Each example sentence gives one positive row (its own sense definition) and one hard negative row (another sense of
the same word). Train and validation are word-disjoint, balanced to the same number of rows per language
(14,498 train / 1,606 val), at most 20 usages per word, random seed 13.

## Notebook map
| Cells | Content |
|---|---|
| 1–8 | Build the multilingual training/validation data |
| 9 | Mount Google Drive, load the Swedish dev set, official scorer wrapper, all-zero floor |
| 10–11 | Baseline A: zero-shot `intfloat/multilingual-e5-base` cosine similarity + per-word threshold (Otsu / GMM) |
| 12–14 | Baseline B: e5 features `[u*d, |u-d|, cos]` + logistic regression (15,000 training rows); scaling, C and threshold tuned on validation |
| 15 | Ablations of Baseline B: feature groups, single training language, leave-one-language-out |
| 16–17 | LLM judge: Claude Sonnet 5.5 (`claude-sonnet-5-5`), zero-shot, short reasoning + `ANSWER: 0/1` |
| 18 | All systems on the multilingual validation sample (300 rows per language) |
| 19 | Main results table with bootstrap 95% confidence intervals, per-word chart |
| 20 | Error analysis: time period, error types, agreement between systems, sentence length, examples |
| 21 | Export all results |

## Reproducing
1. Open the notebook in Google Colab with a **CPU** runtime (High-RAM recommended). No GPU is needed.
2. In Google Drive, create the folder `MyDrive/SemEval2027_T3_ST2/` and put the official Swedish dev zip in it as `dev (1).zip`.
3. To reproduce the LLM judge without API calls, copy `claude_cache.json` from this repo into that Drive folder.
   (Without the cache, add an Anthropic API key to Colab Secrets as `ANTHROPIC_API_KEY`; new calls may differ slightly.)
4. Run all cells. e5 embeddings are cached on Drive (`e5_cache.npy`) after the first run.

Approximate CPU run times on a first run: data building about 10 min, Baseline A about 2 min,
Baseline B embeddings about 20 min. With the cache, the LLM judge cells finish in seconds.

## Main libraries
sentence-transformers, scikit-learn, scikit-image, pandas, numpy, nltk, simplemma, pymorphy3, anthropic, bcubed (official scorer).
