# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Our best model predicts hidden ratings to within 0.925 stars (RMSE), 3% better than the best simple average (0.955), and without being told any genres it discovered a "sci-fi vs. musicals" taste factor.**

## The question
Can you predict what someone will like from what everyone else
likes? We wanted to know how much a few hidden "taste" patterns,
found with the SVD, add on top of simply knowing which movies are
good and which people rate generously.

## The idea
Put the ratings in a matrix: one row per user, one column per
movie. 94% of it is empty. If tastes depend on a few hidden
factors, the full matrix should be close to low rank. We predict
the baseline (average + user effect + movie effect), then let the
SVD fill in the personal part with its best rank-k approximation.
We hid 10% of the ratings as a test set and never used them to
build any model.

## Results
1. **Low rank beats averages, but only with the baseline subtracted.**
   Filling the gaps with movie averages and taking an SVD never beat
   the baseline (best validation RMSE 0.993 vs. 0.973), but the SVD of
   the baseline deviations did, reaching a test RMSE of 0.925 at k = 15
   compared with 0.955 for the baseline.
   ![Test error against k](figures/rmse_vs_k.png)
2. **What it learned.** Without being told any genres, the SVD found a
   "sci-fi vs. musicals" factor and an "edgy vs. mainstream" factor.
   From just 10 of my ratings it moved Return of the Jedi up by 0.30
   stars and Liar Liar down by 0.16, although 8 of its top 10 picks
   were the same crowd favorites the simple baseline recommends.

## Limitations
- The gain is small. The SVD's personal part is a correction of a few
  tenths of a star, and the 3% improvement is about the same size as
  the 0.02 stars that scores moved when we changed the random split.
- With only 10 ratings, a new user mostly gets the same crowd favorites
  as everyone else, and a user with no ratings gets only the baseline.
- Movies with one or two ratings can get extreme movie effects and land
  at the top of everyone's list unless we filter to popular movies.
- The data is 100,000 ratings from 943 people in 1998, so it says
  nothing about newer movies.

## How to run it
Open any notebook in `notebooks/`, click "Open in Colab", then
Runtime -> Run all. Each notebook downloads the data itself.
Our functions are in `src/evaluate.py` and `src/models.py`.

| Notebook | What it shows |
|---|---|
| `01_ratings_matrix` | The ratings as a 943 x 1682 matrix that is 93.7% empty |
| `02_baselines` | An honest train/test split and five simple baselines |
| `03_low_rank` | Three SVD models, choosing k with validation data |
| `04_what_it_learned` | Naming the hidden factors and recommending for a new user |
| `05_hero_figure` | The summary figure above |

## Data and references
- MovieLens 100K, GroupLens Research
  (https://grouplens.org/datasets/movielens/100k/). Not included
  here, as required by its license.
- F. M. Harper and J. A. Konstan (2015), The MovieLens Datasets:
  History and Context, ACM TiiS 5(4).
- C. Eckart and G. Young (1936), The approximation of one matrix
  by another of lower rank, Psychometrika 1, 211-218.

## Use of AI tools
I used Claude Code (Anthropic) to help write and debug the notebook
code and the functions in `src/`, to draft and edit the explanation
text in the notebooks, and to draft this README. I checked the outputs
and the numbers quoted here against the notebooks.

## About
Caleb Bright, MATH 344L, University of South Carolina, Fall 2026.
