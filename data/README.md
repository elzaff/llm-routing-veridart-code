# RouteLLM benchmark sample

`routellm_sample.csv` contains 1,000 battles sampled from the official Hugging Face `routellm/gpt4_judge_battles` dataset. The file keeps prompts and pairwise judge outcomes; model responses are omitted because the offline router uses only the recorded preference labels.

## Source and license

- Dataset: [RouteLLM `gpt4_judge_battles`](https://huggingface.co/datasets/routellm/gpt4_judge_battles)
- Source card declares Apache-2.0; full license text is in [`ROUTELLM_LICENSE.txt`](ROUTELLM_LICENSE.txt).
- Dataset API: [Hugging Face datasets-server rows](https://datasets-server.huggingface.co/rows?dataset=routellm%2Fgpt4_judge_battles&config=default&split=train&offset=0&length=100)
- Upstream has 109,101 battles and stores a single `train` split. The downloader takes evenly spaced pages over upstream row order and derives an 80/20 split from battle IDs. This deterministic sample is not guaranteed to be statistically representative.

## Schema and score meaning

The compact CSV stores one row per battle: `query_id`, `query`, `model_a`, `model_b`, `winner_model_a`, `winner_model_b`, `winner_tie`, and `split`. `data_loader.load_benchmark()` expands each battle into two canonical query/model rows:

| Winner flags | Model A score | Model B score |
|---|---:|---:|
| A wins | 1 | 0 |
| B wins | 0 | 1 |
| tie | 0.5 | 0.5 |

These scores are pairwise preferences from GPT-4 judging, not independent absolute quality ratings. `split` is a deterministic approximate 80/20 train/test partition derived from the upstream battle ID; upstream does not provide a held-out split. The sample contains one fixed model pair, so each query has comparable labels for both candidates. The source provides no measured inference cost; no `cost` column is included.

## Re-download

```powershell
rtk proxy python data/download_routellm_sample.py --battles 1000
```

Use a smaller `--battles` value for a faster download. The downloader uses Python standard library only.
