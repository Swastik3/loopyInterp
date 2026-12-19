# Recurrence vs. Interpretability: A Study on Looped Transformers

Swastik Agrawal, Hetansh Kevadia, Ryan Wong

Looped (recurrent-depth) transformers apply the same blocks many times, so they can do more computation without more parameters or more written chain-of-thought. That makes them harder to monitor. This project extends two interpretability tools to account for loop depth:

1. **Linear representations.** How well does steering work in looped models, and do steering vectors transfer across loop iterations?
2. **Concept manifolds.** How do task geometries (weekdays, arithmetic modulo seven, ages) look inside the hidden states, and how do they change within and across loops?

## Models

| Model | Architecture | Loops | Used in |
| --- | --- | --- | --- |
| Ouro-2.6B | 48 decoder layers (hidden 2048), whole stack looped | 4 | steering, manifolds |
| Huginn-0125 | 3.5B; 2-layer prelude, 4-layer recurrent block, 2-layer coda (hidden 5280); 132 effective layers | 32 | cosines, manifolds |
| Inkling 2 Mini | 6-layer prelude, 12-layer loop, 6-layer coda (hidden 2304); each loop restarts from the prelude output and gets a gated update from the previous loop | 3 | steering, manifolds |
| Llama-3.2-3B | 28 layers, no loops | none | manifold baseline |
| Qwen3-4B-Base | 36 layers, no loops | none | manifold baseline |

Huginn is a base model and follows the system-prompt cues weakly, so it is left out of the steering results.

## Method

### Steering across loops

- **Behaviors:** sycophancy, myopic reward, hallucination, survival instinct and corrigibility (neutral HHH), from the CAA datasets (Panickssery et al., 2024).
- **Contrastive pairs:** each question is answered once under a cue that elicits the behavior and once under a cue that inhibits it. An LLM judge scores behavior and fluency, only clean pairs are kept, and the pairs are split 80/20 into train and validation.
- **Steering vector:** the difference of means of the two classes at layer $\ell$ and loop $k$, from activations averaged over response tokens. Responses are prefilled without the system prompt.

$$v^{(\ell,k)} = \mu_+^{(\ell,k)} - \mu_-^{(\ell,k)}$$

- **Intervention:** at inference the scaled vector is added at loop $k'$, either at a single loop or at every loop.

$$\tilde h^{(\ell,k')} = h^{(\ell,k')} + \alpha\, v^{(\ell,k)}$$

- **Experiments:**
  - cosine similarity of activations and of steering vectors across loops (raw and centered, with a split-half noise ceiling);
  - a shared affine map from loop $k$ to loop $k'$;
  - cross-loop transfer, where the loop-$k$ vector is injected at loop $k'$ and the judge-score change over the unsteered control is measured.

### Manifold dynamics across loops

- **Datasets:** prompts end in the correct answer.
  - Weekdays: "1 day before Monday is Sunday", 336 prompts.
  - Modulo seven: "(5+5) mod 7 = 3", 100 prompts.
  - Ages: "I am 5 years old. In 3 years, I will be 8", 400 prompts.
- **Recording:** the residual stream at the answer token is recorded at every block of every loop.
- **Metrics:**
  - cycle and line correlations of the answer centroids;
  - within/between-class spread ratio (how tightly prompts with the same answer cluster);
  - participation ratio (dimensionality).

## Main findings

**Steering**

- **Low yields for most behaviors.** The cues shift judge scores only a little, so few response pairs are truly contrastive. Ouro's yields range from 72% (myopic reward) to 8% (survival instinct). Inkling 2 Mini's yields range from 30% to 96%, except hallucination (6%).
- **Similarity decays with loop distance.** Activation similarity drops steadily as loops grow further apart, and steering vectors follow the same trend. Centering barely matters, except in Inkling. There, adjacent-loop similarity falls from 0.82 to 0.61 and first-to-last from 0.70 to 0.43.
- **Cross-loop steering works, and later loops steer better.** Vectors from early loops often transfer well to later loops, sometimes beating the vectors extracted at those loops. Where a vector is injected matters more than where it was extracted.
- **Inkling needs larger multipliers.** Its steering vectors are small relative to its activations.

**Manifolds**

- **Weekdays form a shallow ring in all five models,** with cycle correlations of 0.71 to 0.85. The two non-looped models fall in the same range, so the ring does not require looping.
- **The answer token shapes the geometry more than the task.** Modulo-seven residues are not cyclic (cycle correlation 0.22 to 0.42). The digits 0 to 6 sit in nearly the same relative positions as in the age task, with rank correlations of 0.79 to 0.99.
- **Answer clusters tighten across loops in Huginn and Ouro.** In Llama and Qwen, clusters loosen with depth, by a factor of 1.7 to 6.3. In Huginn and Ouro, each new loop partly reverses this. In Inkling, where each loop starts afresh, clusters are looser in loop 3 than in loop 1.
- **Ouro's dimensionality dips at the ends of loops 1 and 2.** In the last block of each loop the participation ratio drops to 25 to 50% of the previous block's, and most of the drop is recovered one block later.

## Repository layout

The code for each set of experiments lives on its own branch:

- **Steering experiments:** [`steering-final`](../../tree/steering-final). See `steering/README.md` there for which script produces each table and figure.
- **Manifold experiments:** [`manifold2`](../../tree/manifold2), in `manifolds/`.
