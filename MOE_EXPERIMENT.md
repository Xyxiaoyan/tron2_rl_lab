# Four teacher MoE experiment

## Status

The main experiment trains the router with PPO from four checkpoint-initialized, frozen experts. The direct route completed a 2048-environment, one-iteration smoke test on 2026-12-03. Its `model_1.pt` reports iteration 1; every expert actor and encoder tensor matches its source teacher checkpoint. The smaller 8, 32 and 256 environment startup attempts failed during Isaac Sim physics initialization, before model loading.

Earlier 100-iteration and warmup-initialized runs were pipeline checks, not performance comparisons. An attempted warmup-initialized run stopped at iteration 167 when its chat terminal closed; its `model_100.pt` predates the checkpoint iteration fix and must not be used for resumption.

## Training protocol

- Initialize the four expert actors and encoders from the continuous, stairs, obstacle and gap checkpoints listed in `logs/rsl_rl/teacher_checkpoints_teachers_20260826_000740.env`.
- Freeze all expert weights. Initialize the critic and action noise from the continuous teacher. The router starts with a bias toward that expert and receives no offline warmup.
- Train the router with PPO on `Isaac-Limx-SF-TRON2A-MoE-v0`, seed 42, 2048 environments, 24 steps per environment per iteration, for 5000 iterations. PPO also updates its auxiliary critic and action noise. This is 245,760,000 simulator transitions, matching the original distillation script's default environment and iteration counts. Save every 100 iterations.
- Keep the 1024 environment, 2000 iteration attempt out of the comparison. It was stopped early and never used as a result.

## Evaluation protocol

Evaluate the MoE `model_5000.pt` and the existing distilled `model_5000.pt` in the same `Isaac-Limx-SF-TRON2A-MoE-Play-v0` environment. Use deterministic inference, the same evaluation seeds (123, 456, 789), and at least 100 completed episodes per terrain family and seed. Report each family's time-limit fraction (episode survival), mean episode reward and episode count. For MoE, also report mean gate weights per family. Aggregate seeds only after all runs finish. The 100 iteration pilot results do not enter this aggregate.

The original distilled checkpoint is `logs/rsl_rl/sf_tron_2a_multi_teacher/2026-08-31_23-41-26_routed_v2/model_5000.pt`. Matching simulator transitions permits an end-policy comparison; the two training algorithms differ, so a performance difference alone does not isolate the effect of architecture.

## Main run: train the router from four teachers

Do not omit the four `--teacher_*` arguments: that would leave frozen experts at random weights.

```bash
source logs/rsl_rl/teacher_checkpoints_teachers_20260826_000740.env
/home/xiaoy/anaconda3/envs/isaaclab/bin/python scripts/rsl_rl/train.py \
  --task Isaac-Limx-SF-TRON2A-MoE-v0 --headless \
  --num_envs 2048 --max_iterations 5000 --save_interval 100 \
  --seed 42 --run_name direct_init_seed42 \
  --teacher_continuous "$CONTINUOUS_CHECKPOINT" \
  --teacher_stairs "$STAIRS_CHECKPOINT" \
  --teacher_obstacle "$OBSTACLE_CHECKPOINT" \
  --teacher_gap "$GAP_CHECKPOINT"
```

## Optional comparison: offline router warmup before PPO

The checkpoint below already contains a router trained for 1000 offline action-regression updates on teacher replay. Starting PPO from it tests whether pretraining the router changes subsequent learning; it is not part of the main direct-initialization run.

```bash
/home/xiaoy/anaconda3/envs/isaaclab/bin/python scripts/rsl_rl/train.py \
  --task Isaac-Limx-SF-TRON2A-MoE-v0 --headless \
  --num_envs 2048 --max_iterations 5000 --save_interval 100 \
  --seed 42 --run_name matched_seed42_user --resume True \
  --checkpoint_path logs/rsl_rl/sf_tron_2a_moe/gate_warmup_seed42.pt
```

## Final stage: joint fine-tuning on the continuous Camp course

`Isaac-Limx-SF-TRON2A-MoE-Camp-Finetune-v0` uses the original `SF_TRON2A_CampEnvCfg` and its `TRON_CAMP_TRAINING_TERRAIN_CFG`: each episode crosses a continuous mixed course rather than one separate teacher terrain. Start from the router-trained `model_5000.pt`. The four expert actors and encoders, router, critic and action noise are all trainable. The expert learning rate is `3e-6`; the router and critic learning rate is `3e-5`. The optimizer is reset for this new phase. `--max_iterations 500` adds 500 iterations to the loaded iteration 5000, ending at `model_5500.pt`.

```bash
/home/xiaoy/anaconda3/envs/isaaclab/bin/python scripts/rsl_rl/train.py \
  --task Isaac-Limx-SF-TRON2A-MoE-Camp-Finetune-v0 --headless \
  --num_envs 256 --max_iterations 500 --save_interval 50 \
  --seed 42 --run_name camp_all_trainable_seed42 --resume True \
  --checkpoint_path logs/rsl_rl/sf_tron_2a_moe/2026-12-03_18-11-05_direct_init_seed42/model_5000.pt \
  --finetune_experts
```

The 256-environment, one-iteration smoke test completed on this task. Its checkpoint has iteration 5001 and confirms updates to the router, all four experts and critic, with optimizer learning rates `3e-5` and `3e-6`. The Camp task has no per-teacher label, so this phase logs aggregate `Gate/global_to_*` weights along with episode reward and termination metrics. Evaluate both the source and fine-tuned checkpoints on the same Camp Play task before accepting the adaptation.

The MoE Camp Play task uses ten complete mixed tracks (ten difficulty rows, one column) to fit an 8 GB GPU; training still uses the original 10 by 10 terrain grid. A 32-environment, 10-frame rendered Play smoke test passed with this reduced Play-only map. For extended visual inspection, use one environment and follow its camera.
