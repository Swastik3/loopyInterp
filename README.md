# Recurrence vs Interpretability: A Study on Looped Transformers

## Model Comparison


|                                 | Huginn                                                                                                                    | Ouro                                                                                                                             | Nanbeige                                                                                  |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| **How it's trained**            | Random number of loops each step (usually 20 to 40, sometimes way more); learns from only the last 8 loops to save memory | Always 4 loops (started at 8, but that was unstable); learns from every loop at once, plus an exit gate that learns when to stop | Always exactly 2 loops; trained from scratch, which beat looping an already-trained model |
| **Real layers**                 | 8 (2 start + 4 looped + 2 end)                                                                                            | 24 (1.4B) or 48 (2.6B), all looped                                                                                               | 22, all looped                                                                            |
| **Layers of compute (default)** | 132 at 32 loops                                                                                                           | 96 (1.4B) or 192 (2.6B) at 4 loops                                                                                               | 44 at 2 loops                                                                             |
| **How loss is calculated**      | Only on the final answer after the last loop                                                                              | After every loop, blended by how likely the model is to stop there                                                               | Once, on the final output after both passes                                               |
| **Default loops**               | 32                                                                                                                        | 4                                                                                                                                | 2                                                                                         |
| **Loops you can set**           | 1 to 64+, generally better the longer you run                                                                             | 1 to 8; past 4 slowly hurts, below 4 is faster but less accurate                                                                 | Fixed at 2                                                                                |


## Directions (Steering and Probing)

Do not run any experiments on Nanbeige for now.

### Experiment 1:

**Transport maps: derive the loop-j vector from the loop-i vector.** 

- Instead of extracting a separate vector per loop, learn a single linear map $T\_{ij}$ that carries directions between loops, and test whether one map works for *all* concepts. If it does, the loop changes the coordinate system in a concept-independent way, which is a strong structural claim. Precedent: Jacobian-lens transports exist for reading content, not for constructing steering vectors
  - Step 1: Find contrastive datasets for high level behaviors (open-ended) [DONE]
    - Step 1.1: Test baseline performance of the model on the dataset with and without the queues.
  - Step 2: Measure steering baseline performance (by layer and by loop) on them, extracting a new steering vector for each (loop_index, layer) pair.
    - Compare best baseline across behaviors for both models, Huginn and Ouro
- Step 3A: Compare cosine similarity of steering vectors for a given model and behavior across different loops but same layers
- Step 3B: Learn a common linear map for loop i to loop j for a each layer and see if these maps hold across concepts.



&nbsp;

&nbsp;

NOTES: 

- Huginn has other checkpoints (2 more I think), if we want to study training dynamics.