# AM4SRec

Code for AM4SRec, a multi-modal sequential recommender built on RecBole 1.2.1.

## Setup

Run everything from the folder that contains `run_am4srec.py`, and keep the directory layout of this repository. Use a fresh Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
```

The reference environment is Python 3.11.17, PyTorch 2.11.0 with CUDA 12.8, and RecBole 1.2.1. The launcher loads the model file directly and uses the installed RecBole package, so RecBole needs no registration or other changes.

## Data

The interaction data, feature arrays and model weights are not included in this repository.

Put each interaction file at `dataset/art/art.inter`, `dataset/electronics/electronics.inter` or `dataset/office/office.inter`. Each line holds one interaction, and the first line is a tab-separated header:

```text
user_id:token	item_id:token	rating:float	timestamp:float
```

Each user has 5 to 20 interactions. RecBole orders every history by time and holds out the last two interactions for validation and testing.

Put the four feature arrays (`.npy`) next to the interaction file, using the four file names given at the end of the corresponding `am4srec_<dataset>.yaml`:

| Array | Shape |
|---|---|
| Text | N × 30 × 768 |
| Image | N × 50 × 768 |
| Text anchor | N × 4 × 768 |
| Image anchor | N × 4 × 768 |

Rows follow RecBole's internal item order, and row 0 is all zeros for padding. N includes that row: 56,855 for Art, 18,897 for Electronics and 24,830 for Office. To check the item order, place a `tokens.json` file next to the arrays with a `tokens` list of item IDs in row order, starting with `"[PAD]"`.

## Running

```bash
python run_am4srec.py --dataset art --seed 2026
python run_am4srec.py --dataset electronics --seed 2026
python run_am4srec.py --dataset office --seed 2026
```

The results in the paper use seeds 2026 to 2030. Each run writes to a new folder under `runs/`. The checkpoint is selected by validation NDCG@10 before the popularity prior is applied; HR@10, NDCG@10, HR@20 and NDCG@20 are then computed with full ranking over all items. The `epoch` field in `metrics.json` identifies the selected `epoch-<number>.pt`.

Options:

- `--smoke` trains for one epoch and skips the test set.
- `--checkpoint <path>` evaluates saved weights; use the same dataset and seed as the run that produced them.
- `--no-prior` reports the scores without the popularity prior.

## Popularity prior

At inference, the score of item i for user u is

```text
s(u, i) / temper + w * p_u * log(n0 + n_i)
```

where `n_i` is the number of training interactions of item i and `p_u` is the share of the user's input history that falls in the most popular quarter of items. The values of `temper`, `n0` and `w` for each dataset are in its YAML file.
