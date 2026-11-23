# Progress-aware spoiler filter

![Project poster](poster.png)

Hide a TV-show comment only from people who **have not watched that episode yet**.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmedDatori/progress-aware-spoiler-filter/blob/main/main.ipynb)

Course project for CMP4507 Text Mining, Bahçeşehir University.

## Contents

1. [The idea](#the-idea)
2. [Results](#results)
3. [How it works](#how-it-works)
4. [The notebook](#the-notebook)
5. [How to run it](#how-to-run-it)
6. [Files](#files)
7. [Data and models](#data-and-models)
8. [Limitations](#limitations)
9. [Authors](#authors)

## The idea

Normal spoiler detectors answer **yes or no** for everyone. But a comment is only a spoiler for *some* viewers:

> "I can't believe Walt escaped in that car!"
>
> - Someone who has watched episode 15 → **not a spoiler**, show it.
> - Someone who has only watched up to episode 10 → **spoiler**, hide it.

To decide this, we need two answers for every comment:

| Question | Model | Output |
|---|---|---|
| Is the comment about the story at all? | **Plot classifier** | `P(plot)` |
| Which episode is it about? | **Episode matcher** | a probability for each episode |

For a viewer who has watched up to episode `k`:

```
P(spoiler) = P(plot) × P(episode > k)
```

If this is high, the comment is hidden.

## Results

All numbers are on the **test set: 4 shows that the models never saw in training** (3,105 comments).

### Episode matching

MRR (Mean Reciprocal Rank) = the average of `1 / rank of the right episode`. 1.0 is perfect.

| Model | Test MRR | Top-1 |
|---|---|---|
| Random guessing | 0.134 | |
| BM25 (word overlap) | 0.363 | 0.212 |
| Embedding model, no training (nomic) | 0.476 | 0.318 |
| + BM25 mix | 0.493 | 0.335 |
| Fine-tuned embedding model | 0.542 | 0.390 |
| + BM25 mix (**stage 1**) | 0.554 | 0.403 |
| + reranker, no training | 0.601 | 0.459 |
| + fine-tuned reranker (**final**) | **0.636** | **0.507** |
| Best result in the original paper (Longformer) | 0.611 | |

- The right episode is first for **51%** of comments, in the top 3 for **72%**, and in the top 5 for **79%**.
- Validation MRR is 0.637, almost the same as test, so the settings we picked on validation were not overfitted.
- Total size: about **300M parameters** (two 149M models).

### The full filter

We act as a viewer at every point of every test show (206,968 viewer–comment pairs). Every system is allowed
to hide 10% of the safe comments, and we count how many spoilers it hides.

| System | Spoilers hidden | AUC |
|---|---|---|
| Classic detector (`P(plot)` only, same for every viewer) | 45.0% | 0.825 |
| **Ours** (`P(plot) × P(episode > k)`) | **74.4%** | **0.912** |
| Ours with perfect plot labels | 97.4% | 0.985 |

The plot classifier reaches test AUC 0.883. The last row shows it is the weakest part: with a perfect plot
classifier, the filter would hide almost every spoiler.

### Where the matcher fails

- **Short comments** are hard: MRR 0.52 for 1–10 words, 0.69 for 41+ words.
- **Per show:** Arcane 0.72, Legend of Korra 0.68, Kaguya-sama 0.63, Attack on Titan 0.58.
- **Wrong guesses:** 20% are only one episode away, and 62% pick an earlier episode than the right one.

## How it works

```mermaid
flowchart LR
    C[Comment] --> P[Plot classifier]
    C --> S1[Stage 1<br/>bi-encoder + BM25<br/>scores every episode]
    S1 --> S2[Stage 2<br/>reranker<br/>re-checks the top 15 episodes]
    S2 --> E["P(episode)"]
    P --> F["P(spoiler) = P(plot) × P(episode > k)"]
    E --> F
```

**Episode summaries are long** (about 1,200 words), so we split them into 200-word chunks. An episode gets the
score of its best chunk.

**Stage 1: find the likely episodes (fast).**
- A bi-encoder (`nomic-ai/modernbert-embed-base`) turns the comment and every chunk into vectors. The score is
  their cosine similarity.
- We fine-tune it on 24,000 training comments. Each comment gets the right chunk and 3 similar-looking wrong
  chunks, and the model learns to pick the right one.
- We add a little BM25 (word overlap), because it catches names and rare words the embeddings miss.

**Stage 2: re-check the best ones (slower, more accurate).**
- A cross-encoder (`Alibaba-NLP/gte-reranker-modernbert-base`) reads the comment and a chunk **together**, so it
  sees more detail.
- It only reads the top 15 episodes from stage 1, using the 4 best chunks of each.
- Final score = reranker score + stage 1 score. Both are z-scored first, so they are on the same scale.

**Plot classifier.** We fine-tune `nomic-ai/modernbert-embed-base` on the hand-labelled comments (plot or not).

**From scores to probabilities.** `softmax(scores / T)`, where the temperature T is fitted on the validation set.

**Fair evaluation.** The validation shows are also in the training file, so we leave them out of training.
All settings (mix weights, K, M, T) are picked on validation. The test shows are used only once, at the end.

## The notebook

Everything is in one notebook, [`main.ipynb`](main.ipynb), with the outputs of our run saved in it.

| Section | What it does | Time on an A100 |
|---|---|---|
| 1. Setup | Mount Google Drive, make folders | seconds |
| 2. Data | Download the dataset, look at it, random baseline | 1 min |
| 3. Evaluation | MRR / top-1 / top-3, save and load scores | seconds |
| 4. BM25 baseline | Word-overlap search, whole summaries vs chunks | 2 min |
| 5. Embedding models | 3 models with no training; the best one (nomic) on test | 5 min |
| 6. Mix with BM25 | `z(dense) + w · z(bm25)`, w picked on validation | seconds |
| 7. Fine-tune the bi-encoder | Find hard negatives, train, score → **stage 1** | ~25 min |
| 8. Reranker | Out of the box, then fine-tuned → **final matcher** | ~65 min |
| 9. Plot classifier | Fine-tune and score the test comments | ~5 min |
| 10. Full filter | Combine both models and simulate viewers | 1 min |
| 11. Error analysis | By show, by comment length, how far off the wrong guesses are | seconds |
| 12. Results | All matching results in one table | seconds |

Every long step saves its output to Drive (scores, models, predictions), and later cells load it from there.
Long cells are marked `# long run`. After a restart, rerun the quick cells and skip the long ones that already
finished.

## How to run it

1. Click **Open in Colab** at the top of this page.
2. **Runtime → Change runtime type → GPU.** An A100 is fastest. A T4 also works but is about 3× slower.
3. In section 1, change `ROOT` if you want a different Drive folder. The default is
   `My Drive/Projects/Progress Aware Spoiler Detector`.
4. Run the cells from top to bottom. The whole notebook takes about 2 hours on an A100.

**Skip the training.** Our trained models are in [Releases](https://github.com/AhmedDatori/progress-aware-spoiler-filter/releases).
Unzip `v6_bi.zip` and `v6_rr.zip` into the `models/` folder in your Drive folder. Then skip the training
cells in sections 7 and 8 and run the scoring cells.

## Files

```
main.ipynb                   the whole project: data → models → filter → results
results/matching_results.csv MRR, top-1 and top-3 for every model on val and test
poster.png                   project poster
LICENSE                      MIT
```

Folders that the notebook creates in your Drive folder (not in this repo):

```
data/raw/        the downloaded dataset
results/scores/  saved scores of every model (used to mix models later)
models/v6_bi/    fine-tuned bi-encoder (stage 1)
models/v6_rr/    fine-tuned reranker (stage 2)
```

## Data and models

- **Dataset:** [`bobotran/spoiler-matching`](https://huggingface.co/datasets/bobotran/spoiler-matching), from
  Tran, Xu & McAuley, *Spoiler Detection as Semantic Text Matching*, EMNLP 2023. It has Reddit comments from 13 shows,
  each linked to the episode it talks about, plus one summary per episode.
  - Matching: 204k training comments (9 shows), 2,787 validation, 3,105 test (4 new shows).
  - Plot classifier: hand-labelled comments, plot or not plot.
- **Base models:**
  - [`nomic-ai/modernbert-embed-base`](https://huggingface.co/nomic-ai/modernbert-embed-base) (149M): bi-encoder
    and plot classifier.
  - [`Alibaba-NLP/gte-reranker-modernbert-base`](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base) (149M):
    reranker.

## Limitations

- One dataset, and only 4 test shows.
- One training run (one seed) for each model.
- We compare to the paper's reported number; we did not rerun their model.
- The reranker makes the matcher much slower than stage 1 alone.
- The plot classifier is the weakest part of the filter.

## Authors

- **Ahmed Can**
- **Hamza Khamach**

CMP4507 Text Mining, Bahçeşehir University, 2026.
