# Steering code for the paper

Code for the steering results in the paper (Sec. 3.1, 4.1, 5.1, App. B), on Huginn, Ouro-2.6B and Inkling 2 Mini.
Outputs go to `runs/v1/` (not tracked).

| Paper item | Script |
| --- | --- |
| Contrastive dataset, judge filter, yields (Table 1), unsteered baselines | `run_pipeline.py` (on a pod: `run_pod.sh <model> <out_dir>`) |
| Response-mean activations at every (loop, layer) site | `activations.py` (called by `run_pipeline.py`) |
| Steering vectors (difference of means, Eq. 1), split halves | `vectors.py` |
| Steering-vector cosines across loops (Table 7), affine transport maps | `exp1_step2.py` |
| Per-token activation cosines across loops, raw and centered (Fig. 1) | `exp1_token_cos.py` |
| Steering at a single loop, cross-loop transfer (Fig. 2), every-loop steering | `exp2_steer.py` (`--stage baseline/select/transfer/multiloop`) |
| Inkling 2 Mini Exp2 on Modal | `modal_inkling.py` |
| Results tables / working figures | `exp1_report.py`, `exp1_plots.py` |
| Paper figures | `paper_figs/loop_distance_cosine.py` (Fig. 1), `paper_figs/cross_loop_heatmap.py` (Fig. 2) |

Shared modules: `models.py` (loading, batched sampling), `judge.py` (LLM judge), `behavior_prompts.py` (cues, judge prompts, scales).
`run_exp1.sh` runs `vectors.py` + `exp1_step2.py` after a model's dataset run.

Datasets (`datasets/`): CAA (Panickssery et al., 2024) generate and open-ended test sets for the five behaviors.
