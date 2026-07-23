"""
content_b.py -- Chapters 6 to 12:
Colab training analysis, training configuration, loss functions, training
results, Phase 0 and the LoRA diagnosis, Phase 1 results, HD dataset work.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from report_builder import (
    h1, h2, h3, para, rich, bullets, numbered, code_block, callout,
    figure, table, REPORT_DIR,
)

PROJECT_ROOT = REPORT_DIR.parent


def _loss_stats(rel_path: str):
    """Read a loss_log.csv and return summary statistics, or None."""
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return None
    vals = []
    with open(p, newline="", encoding="utf-8") as fh:
        r = csv.reader(fh)
        next(r, None)
        for row in r:
            if len(row) >= 2:
                try:
                    vals.append(float(row[1]))
                except ValueError:
                    pass
    if not vals:
        return None
    a = np.array(vals)
    q = np.array_split(a, 4)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
        "q1_med": float(np.median(q[0])),
        "q4_med": float(np.median(q[-1])),
    }


S1500 = _loss_stats("ThermalProject/checkpoints/loss_log.csv")
S360 = _loss_stats("checkpoints/grayscale_run/loss_log.csv")


# =============================================================================
# CHAPTER 6
# =============================================================================

def chapter_6(doc):
    h1(doc, "6", "Google Colab Training Analysis")

    para(doc,
         "This chapter documents the training runs actually executed, the environment each ran in, and "
         "why each exists. Every value reported here was extracted from the project's own artefacts: the "
         "hyperparameter file written by the Colab run, the TensorBoard event logs, the saved model "
         "configuration files and the per-step loss logs. Nothing is reconstructed from memory.")

    h2(doc, "6.1", "Why Training Moved to a Hosted Runtime")

    para(doc,
         "The project began on local hardware — an RTX 3050 Laptop GPU with 6 GB of VRAM — and the "
         "optimisations documented in Chapter 9 were developed specifically to fit that budget. They "
         "succeeded for inference and for short training runs. They did not survive a sustained "
         "multi-thousand-step run: the local training log terminates in an unrecoverable CUDA "
         "out-of-memory error inside a ControlNet downsampling convolution.")

    code_block(doc,
               'File "D:\\Thermal_Project\\scripts\\train.py", line 432, in train\n'
               '    down_block_res_samples, mid_block_res_sample = controlnet(\n'
               '  ...\n'
               '  File "...\\diffusers\\models\\controlnet.py", line 804, in forward\n'
               '    sample, res_samples = downsample_block(\n'
               '  ...\n'
               '  File "...\\torch\\nn\\modules\\conv.py", line 456, in _conv_forward\n'
               '    return F.conv2d(input, weight, bias, self.stride,\n'
               'RuntimeError: CUDA error: out of memory')

    para(doc,
         "This is the observed failure that motivated the migration, and it is reported here rather than "
         "presented as a free choice. The local run had reached 360 optimiser steps before terminating. "
         "Colab supplies a T4 or L4 class accelerator with roughly 16 GB of VRAM, which removes the "
         "memory pressure without requiring any change to the training code — the same script runs in "
         "both environments.")

    h2(doc, "6.2", "The Colab Execution Path")

    figure(doc, "fig_6_1_colab_workflow", 6,
           "The Colab execution path, designed so that private checkpoint artefacts never need to be "
           "pushed to a public repository.")

    para(doc,
         "The obvious approach — cloning the repository into a Colab session — does not work here, for a "
         "reason that is itself instructive. The trained ControlNet checkpoint is 1.4 GB and is "
         "deliberately not committed to version control. A clone would therefore supply the scripts but "
         "not the weights. Worse, if the repository used Git LFS and the session lacked the LFS "
         "extension, the clone would produce small pointer files that have the correct names and "
         "extensions but contain no model data — a failure mode that presents as a confusing loading "
         "error far from its cause. This is the same hazard the loader guards against by checking for "
         "actual weight files rather than configuration files, as described in Section 15.6.")

    para(doc,
         "Instead the scripts directory, the final_model checkpoint directory and requirements.txt are "
         "bundled into a single archive, uploaded once to Google Drive, and unpacked into the session. "
         "Checkpoints are written directly back to the mounted Drive path, so that a session "
         "disconnection — a routine occurrence on hosted runtimes — does not destroy training progress.")

    h2(doc, "6.3", "Experiment Register")

    para(doc,
         "Four distinct training runs were executed. Each isolated a different variable, and treating "
         "them as separate experiments rather than as one long process is what made the diagnosis in "
         "Chapter 10 possible.")

    figure(doc, "fig_6_2_experiment_register", 6,
           "The four training runs, their configurations and their outcomes.")

    h3(doc, "6.3.1", "EXP-1 — Phase 0, Thermal ControlNet and LoRA")

    para(doc,
         "The original attempt, trained on 4,146 paired thermal-infrared and RGB images on the local "
         "RTX 3050. The TensorBoard log records 10,370 logged steps with a learning rate decaying from "
         "1×10⁻⁶ to zero, consistent with a scheduler reaching the end of its decay. The LoRA "
         "configuration used rank 16 with alpha 32, dropout 0.1, and targeted both attention and "
         "feed-forward projections, producing a 25.9 MB adapter. The loss function was Min-SNR-5 "
         "weighted MSE. This run completed and produced checkpoints; Chapter 10 addresses what was "
         "subsequently found wrong with them.")

    h3(doc, "6.3.2", "EXP-2 — Colab Desert ControlNet")

    para(doc,
         "A ControlNet-only run on the 401-pair Desert class, executed through the stock diffusers "
         "train_controlnet.py script rather than the project's custom trainer. Its value is as a "
         "control: it establishes a clean ControlNet baseline with no LoRA involved at all, using a "
         "well-tested reference implementation. If ControlNet conditioning on raw intensity were "
         "fundamentally broken, this run would have shown it. Its complete hyperparameter set was "
         "recovered from the hparams.yml written alongside the checkpoints and is reproduced in Table 7.2.")

    h3(doc, "6.3.3", "EXP-3 — Colab Grayscale ControlNet and LoRA")

    para(doc,
         "The run that produced the deployed artefacts. Trained on the 801-pair multi-class manifest "
         "spanning Cars, Flowers and Desert, using the project's own trainer with both ControlNet and a "
         "rank-8 LoRA adapter trainable. It ran for 1,500 optimiser steps with checkpoints every 500 and "
         "validation grids every 250. Its per-step loss log and six validation grids survive and form "
         "the basis of Chapters 9 and 11. Its ControlNet is in production; its LoRA is disabled.")

    h3(doc, "6.3.4", "EXP-4 — Local Grayscale Run")

    para(doc,
         "The local attempt that terminated at 360 steps with the out-of-memory error quoted in Section "
         "6.1. Its loss log survives and is consistent with EXP-3 over the same interval, which "
         "corroborates that the two environments were running equivalent computations.")

    h2(doc, "6.4", "Training Environments")

    table(doc, 6, "Training environments compared.",
          ["Property", "Local workstation", "Google Colab"],
          [
              ["GPU", "NVIDIA RTX 3050 Laptop", "NVIDIA T4 / L4 class"],
              ["VRAM", "**6.0 GB**", "**~16 GB**"],
              ["Compute capability", "8.6 (Ampere)", "7.5 / 8.9"],
              ["PyTorch", "2.1.2 + cu118", "Session default"],
              ["DataLoader workers", "**0 (Windows spawn limitation)**", "**2**"],
              ["Sustained training viability", "**Terminated by OOM at step 360**", "**Completed 2,000 steps**"],
              ["Checkpoint destination", "Local filesystem", "Mounted Google Drive"],
          ],
          widths=[4.4, 5.6, 5.4], font_size=8.8)

    para(doc,
         "The DataLoader worker count differs for a platform reason rather than a performance one. "
         "PyTorch's DataLoader uses multiprocessing for parallel loading, and on Windows multiprocessing "
         "uses spawn semantics rather than fork. Spawn re-imports the main module in each child process, "
         "which breaks unless the entry point is guarded, and in this training setup produced a "
         "bootstrapping RuntimeError. Setting workers to zero moves all loading onto the main thread: "
         "reliable, but a throughput bottleneck that leaves the GPU waiting on the CPU. On Colab's Linux "
         "runtime, fork semantics apply and two workers are used.")

    h2(doc, "6.5", "Chapter Summary")

    para(doc,
         "Four training runs were executed across two environments. Local hardware proved adequate for "
         "inference and short runs but not for sustained training, terminating in an out-of-memory "
         "failure that is documented rather than glossed. The Colab path was constructed to keep private "
         "checkpoints out of version control while remaining reproducible from a single archive. The "
         "separation of the runs into distinct, individually-configured experiments — particularly the "
         "ControlNet-only control run — is what subsequently permitted the adapter fault to be isolated "
         "by experiment rather than by conjecture.")


# =============================================================================
# CHAPTER 7
# =============================================================================

def chapter_7(doc):
    h1(doc, "7", "Training Configuration")

    para(doc,
         "This chapter specifies every training hyperparameter and explains what each controls. Values "
         "are taken from the argument defaults in the training scripts and from the hyperparameter file "
         "written by the Colab run.")

    h2(doc, "7.1", "Optimiser")

    para(doc,
         "Both training scripts use AdamW with beta values of 0.9 and 0.999, epsilon of 1×10⁻⁸ and "
         "weight decay of 1×10⁻². AdamW is the standard choice for transformer and diffusion training. "
         "It maintains per-parameter adaptive learning rates from running estimates of the first and "
         "second gradient moments, which handles the widely differing gradient scales across a deep "
         "network far better than plain stochastic gradient descent. The W denotes decoupled weight "
         "decay: the regularisation term is applied directly to the weights rather than folded into the "
         "gradient, which is the mathematically correct formulation and behaves more predictably when "
         "the adaptive scaling is active.")

    para(doc,
         "The Colab reference run additionally enabled 8-bit Adam, which stores optimiser moments in "
         "8-bit rather than 32-bit precision. Since AdamW holds two moment tensors per parameter, this "
         "reduces optimiser state memory by roughly three quarters — a meaningful saving when the "
         "trainable ControlNet alone has 361 million parameters.")

    h2(doc, "7.2", "Dual Learning-Rate Parameter Groups")

    para(doc,
         "The project's own trainer constructs the optimiser with two parameter groups carrying "
         "different learning rates. This is a deliberate design decision, and it reflects the fact that "
         "the two trainable components are solving qualitatively different problems.")

    code_block(doc,
               'optimizer = torch.optim.AdamW(\n'
               '    [\n'
               '        {"params": cn_params,   "lr": args.lr_controlnet},   # 1e-5\n'
               '        {"params": lora_params, "lr": args.lr_lora},         # 1e-4\n'
               '    ],\n'
               '    betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8,\n'
               ')')

    para(doc,
         "ControlNet is learning a conditioning capability essentially from scratch: it must discover "
         "how to convert intensity gradients into useful structural residuals. The LoRA adapter, by "
         "contrast, is nudging an already-competent generator towards a colour distribution. The "
         "reasoning at the time was that the component learning something new should move conservatively "
         "to avoid destabilising the residuals the frozen backbone consumes, while the component making "
         "a small correction could move faster.")

    callout(doc, "A design decision that became a prime suspect",
            "The deployed configuration sets lr_lora to 1×10⁻⁴ and lr_controlnet to 1×10⁻⁵ — a tenfold "
            "gap. Chapter 10 identifies this ratio as the leading hypothesis for why the trained adapter "
            "turned out to be actively harmful. The reasoning above is not obviously wrong, but it was "
            "not validated, and the outcome suggests the adapter was permitted to move into a regime the "
            "frozen backbone could not absorb. It is recorded here as it was implemented, not as it "
            "should have been.", kind="warn")

    h2(doc, "7.3", "Learning-Rate Schedules")

    para(doc,
         "Two different schedules appear across the runs, and the difference is worth noting because it "
         "reflects two defensible philosophies.")

    para(doc,
         "The project's trainer applies linear warmup followed by cosine decay to a floor. Warmup spans "
         "the lesser of 200 steps or one twentieth of the run, ramping the rate linearly from zero. "
         "Warmup exists because Adam's second-moment estimates are unreliable in the first few steps, "
         "and taking full-size steps on unreliable estimates can move weights somewhere training "
         "struggles to recover from. Cosine decay then anneals smoothly, but is clamped to five percent "
         "of the peak rather than reaching zero, so that late training continues to make progress rather "
         "than freezing.")

    para(doc,
         "The Colab reference run instead used a constant rate of 1×10⁻⁵ after a 500-step warmup. This "
         "avoids a documented pitfall — a cosine schedule reaching zero causes the final epochs to "
         "contribute nothing — at the cost of never fine-tuning at a reduced rate.")

    figure(doc, "fig_9_3_lr_schedules", 7,
           "Learning-rate schedules as implemented across the runs, showing the tenfold gap between the "
           "two parameter groups in the deployed configuration.", width_cm=14.0)

    h2(doc, "7.4", "Mixed Precision and Memory Strategy")

    para(doc,
         "Training runs in fp16 mixed precision under torch.autocast with a gradient scaler. The "
         "arrangement is more subtle than simply halving all precision, and the details matter.")

    bullets(doc, [
        ("Forward pass in fp16.  ",
         "Activations and most operations use half precision, halving activation memory and engaging the "
         "GPU's tensor cores."),
        ("Master weights in fp32.  ",
         "The U-Net is explicitly loaded in float32 because LoRA adapters are numerically fragile in "
         "half precision; accumulating small low-rank updates in fp16 risks losing them to rounding."),
        ("Gradient scaling.  ",
         "fp16 has a narrow dynamic range and small gradients underflow to zero. The scaler multiplies "
         "the loss by a large factor before backpropagation and divides it out before the optimiser "
         "step, keeping gradients inside the representable range."),
        ("Validation casting.  ",
         "Validation temporarily casts the U-Net and ControlNet to fp16 to build an inference pipeline, "
         "then restores fp32 so that training gradients remain stable."),
    ])

    h2(doc, "7.5", "Gradient Accumulation and Checkpointing")

    para(doc,
         "Batch size is fixed at 1 because a single 512×512 sample with ControlNet active is already "
         "close to the memory ceiling. A batch of one produces extremely noisy gradient estimates, so "
         "gradient accumulation is used to recover an effective batch: gradients are accumulated across "
         "several forward and backward passes before a single optimiser step. The project trainer "
         "accumulates 8 steps for an effective batch of 8; the Colab reference run accumulates 4.")

    para(doc,
         "Gradient checkpointing trades computation for memory. Ordinarily every intermediate activation "
         "is retained for the backward pass, which for a deep U-Net is the dominant memory cost. With "
         "checkpointing, only a subset is kept and the remainder are recomputed on demand during "
         "backpropagation. The cost is roughly 20 to 30 percent additional compute time; the benefit is "
         "that training fits at all. xFormers memory-efficient attention is enabled where available, "
         "avoiding materialisation of the full attention matrix.")

    para(doc,
         "Gradients are clipped to a maximum norm of 1.0 before each optimiser step, which bounds the "
         "damage a single anomalous batch can do.")

    h2(doc, "7.6", "Checkpointing and Validation Strategy")

    para(doc,
         "Checkpoints are written every 500 steps into separate controlnet and lora subdirectories. "
         "ControlNet is saved in diffusers format; the adapter is saved through PEFT, which writes only "
         "the adapter tensors rather than the full U-Net — hence 6.2 MB rather than 3.4 GB.")

    para(doc,
         "Separating the two is what makes them independently resumable, and that property proved "
         "decisive. When the adapter was diagnosed as harmful, the trained ControlNet could be "
         "warm-started into a new fine-tune while a fresh adapter was initialised from scratch. Had they "
         "been checkpointed as a single artefact, salvaging the good half would have required either "
         "surgery on the saved file or discarding both.")

    para(doc,
         "One limitation is recorded explicitly in the script's own help text: optimiser and scheduler "
         "state are not checkpointed. Resuming therefore restores weights but resets Adam's momentum "
         "estimates and the scheduler position. For warm-starting a new fine-tune this is acceptable and "
         "arguably desirable; for resuming an interrupted run it introduces a discontinuity.")

    h2(doc, "7.7", "Complete Configuration Tables")

    table(doc, 7, "Training configuration of the project trainer (scripts/train.py defaults).",
          ["Parameter", "Value", "Purpose"],
          [
              ["resolution", "512 × 512", "SD v1.5 native resolution"],
              ["batch_size", "1", "Maximum that fits alongside ControlNet"],
              ["grad_accum", "8", "Effective batch of 8"],
              ["lr_controlnet", "1 × 10⁻⁵", "Conservative: learning a new capability"],
              ["lr_lora", "**1 × 10⁻⁴**", "**Tenfold higher; see Chapter 10**"],
              ["lora_rank", "8", "Adapter capacity (alpha set equal to rank)"],
              ["max_steps", "4000 (1500 executed)", "Optimiser steps"],
              ["warmup", "min(200, max_steps/20)", "Linear ramp from zero"],
              ["schedule", "cosine to 0.05 floor", "Anneal without freezing"],
              ["mixed_precision", "fp16", "Required for the memory budget"],
              ["gradient_checkpointing", "enabled", "Trades ~25% speed for large memory saving"],
              ["max_grad_norm", "1.0", "Bounds the effect of anomalous batches"],
              ["checkpoint_every", "500", "Checkpoint interval"],
              ["validate_every", "250", "Validation grid interval"],
              ["val_samples", "4", "Class-balanced validation samples per grid"],
              ["seed", "42", "Reproducibility"],
          ],
          widths=[4.4, 3.8, 7.2], font_size=8.6)

    table(doc, 7, "Colab reference run configuration, from the recorded hparams.yml.",
          ["Parameter", "Value", "Parameter", "Value"],
          [
              ["pretrained model", "runwayml/stable-diffusion-v1-5", "learning_rate", "1 × 10⁻⁵"],
              ["resolution", "512", "lr_scheduler", "constant"],
              ["train_batch_size", "1", "lr_warmup_steps", "500"],
              ["gradient_accumulation_steps", "4", "max_train_steps", "2000"],
              ["gradient_checkpointing", "true", "num_train_epochs", "20"],
              ["xformers attention", "true", "checkpointing_steps", "500"],
              ["use_8bit_adam", "**true**", "validation_steps", "100"],
              ["adam_beta1 / beta2", "0.9 / 0.999", "adam_weight_decay", "0.01"],
              ["adam_epsilon", "1 × 10⁻⁸", "max_grad_norm", "1.0"],
              ["dataloader_num_workers", "0", "proportion_empty_prompts", "0"],
              ["controlnet_model_name_or_path", "null (from scratch)", "seed", "null"],
              ["allow_tf32", "false", "report_to", "tensorboard"],
          ],
          widths=[4.6, 3.4, 4.0, 3.4], font_size=8.4)

    h2(doc, "7.8", "Chapter Summary")

    para(doc,
         "Training uses AdamW with two learning-rate parameter groups, fp16 mixed precision with fp32 "
         "master weights, gradient accumulation to recover an effective batch of eight from a physical "
         "batch of one, and gradient checkpointing to fit within memory. Checkpoints separate ControlNet "
         "from the adapter, which proved to be the decision that allowed a good component to be retained "
         "when a bad one had to be discarded. The tenfold learning-rate gap between the two groups is "
         "recorded here as implemented and revisited critically in Chapter 10.")


# =============================================================================
# CHAPTER 8
# =============================================================================

def chapter_8(doc):
    h1(doc, "8", "Loss Functions")

    para(doc,
         "This chapter specifies the training objective, explains the intuition behind it, and — "
         "importantly — explains why its numerical value is a poor indicator of output quality. That "
         "last point is not a theoretical aside; it is the direct reason a defective adapter survived "
         "training undetected.")

    h2(doc, "8.1", "The Diffusion Objective")

    para(doc,
         "Diffusion training does not compare a generated image with a target image. It compares two "
         "noise tensors. The sequence, as implemented in both training scripts, is shown in Figure 8.1.")

    figure(doc, "fig_8_1_loss_mechanics", 8,
           "The five stages of a single training step, and the reason the resulting loss value is a weak "
           "proxy for output quality.")

    h2(doc, "8.2", "Epsilon-Prediction Mean Squared Error")

    para(doc, "The objective minimised is")

    para(doc,
         "L(θ)  =  E[ ‖ ε − ε_θ(x_t, t, c, r) ‖² ]",
         bold=True, align=1)

    para(doc,
         "where ε is the Gaussian noise actually added, x_t is the noised latent at timestep t, c is the "
         "CLIP text embedding, r is the set of thirteen ControlNet residual tensors, and ε_θ is the "
         "U-Net's prediction. The expectation runs over training images, sampled noise and sampled "
         "timesteps.")

    para(doc,
         "Two implementation details in the training loop are worth noting. The loss is computed in "
         "float32 even under autocast, by explicitly casting both the prediction and the target, because "
         "accumulating a mean over a large tensor in fp16 loses precision. And the loss is divided by "
         "the gradient accumulation count before backpropagation, so that accumulating N steps produces "
         "the same gradient magnitude as a true batch of N rather than N times larger.")

    code_block(doc,
               'loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")\n'
               'loss = loss / args.grad_accum      # normalise for accumulation\n'
               'scaler.scale(loss).backward()')

    h3(doc, "8.2.1", "Why Predict Noise Rather Than the Image?")

    para(doc,
         "Predicting the noise rather than the clean image is a reparameterisation, and the two are "
         "mathematically interchangeable given the noise schedule. Noise prediction is preferred in "
         "practice because it yields a better-conditioned target. The added noise is drawn from a "
         "standard normal distribution and therefore has consistent scale and statistics regardless of "
         "the timestep, whereas the clean image target varies enormously in effective difficulty across "
         "the schedule. A network trained to predict a well-normalised, consistently-scaled target "
         "converges more reliably.")

    h2(doc, "8.3", "Min-SNR Weighting in Phase 0")

    para(doc,
         "The Phase 0 thermal run used a Min-SNR-5 weighted variant. Plain MSE gives every timestep "
         "equal weight, which is not obviously right: at very high noise levels the task is nearly "
         "trivial, since the answer is almost exactly the input, while at low noise levels it requires "
         "genuine detail reconstruction. Uniform weighting therefore spends much of the gradient budget "
         "on timesteps that teach little. Min-SNR weighting rescales the per-timestep contribution by "
         "the signal-to-noise ratio, clamped at a maximum of 5, concentrating gradient on the informative "
         "middle of the schedule and typically producing sharper output.")

    para(doc,
         "The deployed grayscale trainer uses unweighted MSE. This is a simplification rather than an "
         "improvement, and re-introducing Min-SNR weighting is a reasonable candidate for future work.")

    h2(doc, "8.4", "Why the Loss Curve Is a Weak Signal")

    para(doc,
         "This section is the methodological heart of the report, and its conclusion shaped how every "
         "subsequent result was evaluated.")

    para(doc,
         "Consider what happens at a single training step. A timestep t is drawn uniformly from the "
         "1,000-step schedule. If a large t is drawn, the latent is almost pure noise and the network's "
         "task — name the noise — is close to trivial, producing a very low loss. If a small t is drawn, "
         "the latent is nearly clean and isolating the small noise component is genuinely difficult, "
         "producing a much higher loss. With a physical batch size of one, exactly one timestep is "
         "sampled per step.")

    para(doc,
         "The result is that the per-step loss varies across roughly two orders of magnitude for reasons "
         "that have nothing whatsoever to do with model quality. The measured statistics from the "
         "deployed run make this concrete.")

    if S1500:
        table(doc, 8, "Per-step loss statistics from the deployed run (1,500 steps).",
              ["Statistic", "Value", "Interpretation"],
              [
                  ["Steps logged", f"{S1500['n']:,}", "One value per optimiser step"],
                  ["Minimum", f"{S1500['min']:.6f}", "A high-timestep sample: near-trivial"],
                  ["Maximum", f"{S1500['max']:.6f}", "A low-timestep sample: genuinely hard"],
                  ["Ratio max / min", f"{S1500['max'] / max(S1500['min'], 1e-9):,.0f}×",
                   "**Spread driven by timestep sampling, not by learning**"],
                  ["Mean", f"{S1500['mean']:.6f}", "Inflated by the right-skewed tail"],
                  ["Median", f"{S1500['median']:.6f}", "The robust summary"],
                  ["Median, first quartile", f"{S1500['q1_med']:.6f}", "Early training"],
                  ["Median, final quartile", f"{S1500['q4_med']:.6f}",
                   f"**{(1 - S1500['q4_med'] / max(S1500['q1_med'], 1e-9)) * 100:.0f}% reduction — the real signal**"],
              ],
              widths=[4.4, 3.2, 7.8], font_size=8.8)

    callout(doc, "The consequence that governs this project's evaluation",
            "A healthy-looking loss curve told nobody that the LoRA adapter was broken. The curve for "
            "the run that produced the harmful adapter declines steadily and looks entirely normal. Only "
            "generation-level, pipeline-level visual evaluation exposed the fault. This is why the "
            "training loop renders a conditioning / generated / ground-truth validation grid every 250 "
            "steps, and why those grids — not the loss curve — are treated throughout this report as the "
            "primary health check.", kind="warn")

    h2(doc, "8.5", "Chapter Summary")

    para(doc,
         "The training objective is an epsilon-prediction mean squared error over randomly sampled "
         "diffusion timesteps, computed in float32 and normalised for gradient accumulation. Its "
         "per-step value is dominated by timestep sampling rather than by model quality, spanning orders "
         "of magnitude for reasons unrelated to learning. The interpretable signal is the trend in the "
         "median, which fell by a meaningful margin across the deployed run; the authoritative signal "
         "for output quality is visual validation.")


# =============================================================================
# CHAPTER 9
# =============================================================================

def chapter_9(doc):
    h1(doc, "9", "Training Results and Resource Analysis")

    para(doc,
         "This chapter presents the recorded training data and the resource characteristics of the "
         "system. All curves are plotted from the project's own logs.")

    h2(doc, "9.1", "Loss Curves")

    figure(doc, "fig_9_1_loss_curves", 9,
           "Recorded training loss for all three instrumented runs, on logarithmic axes. The grey band "
           "is per-step loss; the heavy line is an exponential moving average.")

    para(doc,
         "The three curves tell different stories, and the contrast between them is informative.")

    para(doc,
         "EXP-1, the Phase 0 thermal run, shows an exponential moving average that declines briefly and "
         "then rises and oscillates across the remainder of a long run. It does not exhibit the "
         "monotonic downward trend that would indicate healthy convergence. Given what was subsequently "
         "learned about this run, that is consistent with a model struggling against a task in which a "
         "substantial part of the target is genuinely unpredictable from the input.")

    para(doc,
         "EXP-2, the ControlNet-only Colab baseline, rises quickly from its initial value and then holds "
         "essentially flat. This is the expected signature of training under a constant learning rate "
         "with no decay, and — importantly — it is the signature of a run that is neither improving "
         "dramatically nor diverging. Its value was as a control rather than as a source of a deployed "
         "artefact.")

    para(doc,
         "EXP-3, the deployed grayscale run, is the only one of the three showing a clear and sustained "
         "downward trend in its moving average across the full 1,500 steps. Combined with the visual "
         "progression in Chapter 11, this is the strongest available evidence that the pipeline learns "
         "the intended mapping.")

    figure(doc, "fig_9_2_loss_distribution", 9,
           "Loss distribution and quartile trend for the deployed run, illustrating both the right skew "
           "created by timestep sampling and the genuine downward trend in the median.")

    h2(doc, "9.2", "Learning-Rate Behaviour")

    para(doc,
         "The schedules are shown in Figure 7.1. The TensorBoard logs confirm the implementations "
         "behaved as specified: the Colab run held a constant 1×10⁻⁵ throughout after warmup, while the "
         "Phase 0 run's rate decayed to zero by the end of its schedule — which, as noted in Section "
         "7.3, means its final steps contributed essentially nothing.")

    h2(doc, "9.3", "VRAM Budget")

    para(doc,
         "Fitting five stacked models into 6 GB was the dominant engineering constraint of the entire "
         "project. Figure 9.3 sets out the budget and the contribution of each optimisation.")

    figure(doc, "fig_9_4_vram_budget", 9,
           "Peak VRAM budget with and without optimisation, and the contribution of each individual "
           "technique.", width_cm=15.4)

    table(doc, 9, "Memory optimisations, their mechanism and their cost.",
          ["Technique", "Saving", "Mechanism", "Cost"],
          [
              ["fp16 precision", "~3.5 GB", "Halves weight and activation storage", "Narrower dynamic range; needs gradient scaling"],
              ["xFormers attention", "~1.25 GB", "Avoids materialising the full attention matrix", "External dependency"],
              ["Gradient checkpointing", "~0.9 GB", "Recomputes activations during backward", "**~25% slower training**"],
              ["Attention slicing", "~0.5 GB", "Processes attention heads sequentially", "Modestly slower inference"],
              ["VAE tiling", "~0.3 GB", "Decodes the latent in overlapping tiles", "Slight seam risk"],
              ["VAE slicing", "~0.2 GB", "Decodes batch elements one at a time", "Negligible at batch size 1"],
              ["Gradient accumulation", "indirect", "Permits batch size 1 with a larger effective batch", "More steps per optimiser update"],
          ],
          widths=[3.4, 1.9, 5.4, 4.7], font_size=8.4)

    para(doc,
         "Every one of these is a deliberate trade-off rather than a framework default, and each was "
         "selected for a specific reason. Their combined effect brings peak usage from a projected 7.0 GB "
         "— which does not fit — to approximately 3.6 GB, which does. Section 15.1 records that VAE "
         "tiling and slicing are applied in the standalone inference CLI but are not yet enabled in the "
         "production loader, which remains an open item.")

    h2(doc, "9.4", "Inference Timing and Throughput")

    figure(doc, "fig_9_5_throughput", 9,
           "Inference stage timing on the target GPU, and the cost of the best-of-N generation mode.",
           width_cm=15.0)

    para(doc,
         "End-to-end generation takes approximately 36 seconds per 512×512 image at 50 denoising steps "
         "on the RTX 3050. The denoising loop dominates entirely, as expected: it is fifty sequential "
         "forward passes through both the U-Net and ControlNet, and nothing else in the pipeline is "
         "within an order of magnitude of it. The roughly 75-second cold start is paid once per server "
         "lifetime rather than per request, which is precisely why the asynchronous loading described in "
         "Section 4.4.1 exists.")

    para(doc,
         "The choice of sampler matters here. Training uses DDPM, which is required for the forward "
         "noising process. Inference swaps in UniPC, a multistep predictor-corrector sampler that "
         "reaches comparable quality in substantially fewer steps — roughly 30 UniPC steps approach what "
         "would need 50 or more DDPM steps. Validation during training uses DDIM at 20 steps, trading "
         "quality for speed since validation runs frequently and only needs to be indicative.")

    h2(doc, "9.5", "Chapter Summary")

    para(doc,
         "Of the three instrumented runs, only the deployed grayscale run shows sustained convergence in "
         "its loss trend. Memory optimisation reduced peak usage from an infeasible 7.0 GB to "
         "approximately 3.6 GB through a stack of six deliberate trade-offs. Inference completes in "
         "roughly 36 seconds per image, dominated by the fifty-step denoising loop.")


# =============================================================================
# CHAPTER 10
# =============================================================================

def chapter_10(doc):
    h1(doc, "10", "Phase 0 Results and the LoRA Failure Diagnosis")

    para(doc,
         "This chapter documents the original thermal attempt and the controlled experiment that "
         "identified why its trained adapter had to be disabled. It is the most important chapter in the "
         "report, because it describes the point at which the project stopped guessing and started "
         "measuring.")

    h2(doc, "10.1", "Phase 0 Configuration and Outcome")

    para(doc,
         "The project did not begin with grayscale. It began with 4,146 paired thermal-infrared and RGB "
         "images and a complete ControlNet-plus-LoRA training run against them. That run finished and "
         "produced saved checkpoints. The system around it worked: the backend served, the frontend "
         "displayed results, inference completed in approximately 36 seconds per image.")

    para(doc,
         "The outputs, however, were not good. Evaluating them properly surfaced two entirely separate "
         "problems, and distinguishing between them turned out to be the central intellectual task of "
         "the project.")

    h2(doc, "10.2", "Problem One: The Physics Ceiling")

    para(doc,
         "The first problem is not a defect and admits no code fix. As established in Section 1.3.1, "
         "true surface colour is absent from the thermal signal. A model trained on this task learns the "
         "statistical distribution of colours given a thermal appearance, and at inference returns "
         "something drawn from that distribution. Cars are rendered in statistically common car colours "
         "rather than their actual colour. Roads are grey. The sky follows whatever the training "
         "distribution contained.")

    table(doc, 10, "Realistic capability ceiling for thermal-to-RGB translation.",
          ["Capability", "Achievable", "Limiting factor"],
          [
              ["Scene structure and layout", "85 – 90%", "Recoverable; thermal encodes geometry"],
              ["Object class recognition", "80 – 90%", "Recoverable given diverse training data"],
              ["Broad colour zones", "70 – 80%", "Statistical inference from context"],
              ["Lighting mood", "65 – 75%", "Weakly constrained by the input"],
              ["Fine texture detail", "5 – 15%", "Resolution and information loss"],
              ["Exact object colour", "**0 – 20%**", "**Physically absent from the input**"],
              ["Overall photorealism", "60 – 75%", "Composite of the above"],
          ],
          widths=[4.6, 2.6, 8.2], font_size=8.8)

    h2(doc, "10.3", "Problem Two: A Trained Adapter That Made Things Worse")

    para(doc,
         "The second problem was an engineering fault, and unlike the first it was fixable — but only "
         "once it had been correctly localised. The initial symptom was blocky, oversaturated orange "
         "artifacts in generated output. Any number of things could produce that: an undertrained "
         "ControlNet, a corrupted checkpoint, a precision fault in the merge, a prompt mismatch, an "
         "unsuitable scheduler.")

    para(doc,
         "The approach taken was a controlled ablation rather than a retrain-and-hope cycle. Three "
         "conditions were evaluated on a fixed input image, holding everything else constant.")

    figure(doc, "fig_10_1_ablation", 10,
           "The three-way controlled ablation that isolated the fault to the adapter, together with the "
           "alternative explanations eliminated experimentally.")

    para(doc,
         "The logic is straightforward. Condition A, ControlNet alone with the adapter disabled, "
         "produced correct structure, plausible colours and clean output. Condition B, both components "
         "active, produced the artifacts. Condition C is the decisive one: the adapter active with the "
         "ControlNet conditioning scale set to zero, removing its contribution entirely. It reproduced "
         "the same artifacts. Since the fault persists when ControlNet contributes nothing, and "
         "disappears when the adapter is disabled, the fault is localised to the adapter.")

    figure(doc, "fig_10_2_artifact_severity", 10,
           "Artifact severity and output quality across the three ablation conditions.", width_cm=14.4)

    h2(doc, "10.4", "Alternative Explanations Eliminated")

    para(doc,
         "Localising the fault to the adapter is not the same as knowing what is wrong with it. Several "
         "candidate explanations were tested and eliminated.")

    table(doc, 10, "Candidate causes tested and ruled out.",
          ["Candidate cause", "Test applied", "Result"],
          [
              ["Corrupted weight file", "Inspected adapter tensors numerically",
               "**Eliminated** — no NaN or Inf; max |w| = 0.58"],
              ["fp16 merge precision", "Repeated the merge in fp32",
               "**Eliminated** — output identical"],
              ["Prompt mismatch", "Varied the prompt across the range used in training",
               "**Eliminated** — artifacts persist"],
              ["Scheduler choice", "Varied sampler and step count",
               "**Eliminated** — artifacts persist"],
              ["ControlNet contribution", "Set conditioning scale to zero",
               "**Eliminated** — artifacts persist (Condition C)"],
              ["Undertrained ControlNet", "Evaluated ControlNet alone",
               "**Eliminated** — Condition A is clean"],
          ],
          widths=[3.8, 5.6, 6.0], font_size=8.6)

    para(doc,
         "The numerical inspection is worth dwelling on. The adapter tensors are clean: no non-finite "
         "values, and a maximum absolute weight of 0.58, which is entirely unremarkable. This rules out "
         "file corruption and numerical blow-up during training. The conclusion is more uncomfortable "
         "than either: training ran to completion without error and produced weights that are perfectly "
         "well-formed and actively harmful.")

    h2(doc, "10.5", "Open Hypotheses")

    figure(doc, "fig_10_3_root_cause", 10,
           "Fault tree for the adapter failure. Four candidate causes were eliminated by experiment; two "
           "falsifiable hypotheses remain open.")

    para(doc,
         "Two hypotheses remain, both recorded in the project's configuration file so that they are not "
         "lost.")

    para(doc,
         "The first is the learning-rate imbalance discussed in Section 7.2. The adapter trained at "
         "1×10⁻⁴ against ControlNet's 1×10⁻⁵ — a tenfold gap. Since the adapter modifies attention "
         "projections inside a frozen backbone, an adapter that moves too far too fast may drive those "
         "projections into a regime the rest of the frozen network cannot accommodate. The test is "
         "direct: retrain with the rates matched and compare.")

    para(doc,
         "The second concerns an interaction between PEFT and gradient checkpointing. Checkpointing is "
         "enabled by reaching through the PEFT wrapper to the underlying model, and reentrant gradient "
         "checkpointing is known to interact poorly with the forward hooks adapter libraries install. If "
         "gradients reaching the adapter are subtly wrong, training would proceed without error and "
         "converge on incorrect weights — which matches the observed evidence precisely. The test is to "
         "disable reentrant checkpointing, or to run a short control with checkpointing off entirely.")

    h2(doc, "10.6", "The Decision Taken")

    para(doc,
         "Two decisions followed. Operationally, the adapter was disabled in production. The "
         "configuration flag remains present with the full diagnosis recorded beside it in a comment, "
         "so that a retrained adapter can be A/B tested against the current behaviour without "
         "archaeology.")

    para(doc,
         "Strategically, the project moved to grayscale. The reasoning was that two unknowns were "
         "confounded — an ill-posed physical problem and a pipeline of unproven correctness — and that "
         "continuing to debug against thermal data would mean never learning which was responsible for "
         "any given failure. Grayscale-to-RGB exercises identical pipeline mechanics while largely "
         "removing the physical ambiguity and eliminating the data problems entirely, since a grayscale "
         "twin is a deterministic function of its colour source and is therefore perfectly aligned by "
         "construction, with no dual-camera parallax and no registration error.")

    callout(doc, "This is a de-risking strategy, not a retreat to an easier problem",
            "The purpose of moving to grayscale was to establish that the pipeline and the training "
            "recipe are correct on a problem where correctness is verifiable, so that the harder thermal "
            "case can be re-attacked with a hardened pipeline and a known-good recipe. Chapter 16 sets "
            "out the route back. The training script's own header comment states the design intent "
            "explicitly: reusing it for the thermal dataset requires only swapping the manifest, with no "
            "code changes.", kind="info")

    h2(doc, "10.7", "Chapter Summary")

    para(doc,
         "Phase 0 surfaced a physics-level ceiling and, independently, a trained adapter that degraded "
         "output. A three-way controlled ablation localised the fault to the adapter, and six candidate "
         "causes were eliminated by direct experiment. Two falsifiable hypotheses remain on record. The "
         "adapter is disabled in production, and the project moved to grayscale specifically to separate "
         "the two confounded unknowns rather than to avoid the harder problem.")


# =============================================================================
# CHAPTER 11
# =============================================================================

def chapter_11(doc):
    h1(doc, "11", "Phase 1 Results: Grayscale to RGB")

    para(doc,
         "This chapter presents the results of the deployed run. All imagery reproduced here is taken "
         "directly from the validation grids written by the training script, and the quantitative "
         "figures are computed from those same saved files.")

    h2(doc, "11.1", "Validation Methodology")

    para(doc,
         "Every 250 steps, training pauses and generates a validation grid. Four held-out samples are "
         "drawn round-robin across classes, generated with a fixed seed of 42 so that successive grids "
         "are directly comparable, and rendered as a three-row image: conditioning input on the top row, "
         "model output in the middle, ground truth at the bottom. Generation uses DDIM at 20 steps with "
         "guidance 7.5 and a negative prompt suppressing grayscale and monochrome output.")

    para(doc,
         "Placing the ground truth directly beneath the generated output is deliberate. It makes both "
         "the structural agreement and the colour divergence immediately legible without any measurement, "
         "which — given the weakness of the loss signal established in Chapter 8 — is the primary "
         "instrument by which the run was monitored.")

    h2(doc, "11.2", "Final Validation Grid")

    figure(doc, "fig_11_1_validation_grid", 11,
           "The validation grid at step 1,500. Top row: grayscale conditioning input. Middle: model "
           "output. Bottom: ground-truth colour original, unseen during training.", width_cm=13.2)

    para(doc,
         "The grid supports two conclusions, and they should be stated separately because they are "
         "independent.")

    para(doc,
         "Structural fidelity is high. Vehicle geometry, kerb lines, paving joints, foliage boundaries "
         "and the fine detail of railings and signage all survive generation intact. Nothing is "
         "displaced, duplicated or invented. This is the clearest available evidence that ControlNet has "
         "successfully learned to extract structure from raw intensity — the non-standard adaptation "
         "described in Section 5.5 — because a failure of that adaptation would manifest exactly here, "
         "as geometric distortion or ignored layout.")

    para(doc,
         "Colour is plausible but not veridical. The model renders vehicles in a confident red where the "
         "ground truth shows dark green and blue. This is not a defect. It is the one-to-many ambiguity "
         "of Section 1.3.1 appearing exactly where theory predicts it: a mid-grey car body in the "
         "conditioning image is genuinely consistent with a red car, a green car or a blue car, and the "
         "model commits to one plausible answer rather than hedging towards a desaturated average. A "
         "different seed would produce a different, equally defensible colour.")

    h2(doc, "11.3", "Progression Across Training")

    figure(doc, "fig_11_2_progression", 11,
           "The same validation sample generated at successive checkpoints, alongside its conditioning "
           "input.", width_cm=15.4)

    para(doc,
         "The progression shows colour coherence and saturation improving steadily while scene geometry "
         "remains locked to the conditioning input from the earliest checkpoint onward. That combination "
         "is diagnostic. It indicates that ControlNet establishes structural control early — which is "
         "expected, given that it is training at a conservative rate on a task with abundant signal — "
         "while the colour distribution is refined over the remainder of the run.")

    h2(doc, "11.4", "Before and After Comparison")

    figure(doc, "fig_11_3_before_after", 11,
           "Grayscale input against generated output for all four held-out validation samples.",
           width_cm=14.6)

    h2(doc, "11.5", "Quantitative Read-Out")

    para(doc,
         "Formal perceptual metrics were not implemented inside the training loop, and Chapter 15 "
         "records that as a genuine methodological gap. Two measurements can nonetheless be computed "
         "directly from the saved validation grid, and both are reported here — including the one that "
         "is unflattering.")

    figure(doc, "fig_11_4_fidelity_analysis", 11,
           "Structural and chromatic measurements computed from the step-1,500 validation grid.",
           width_cm=15.4)

    para(doc,
         "Structural fidelity was measured as the Pearson correlation between the luminance of the "
         "generated output and the conditioning input. The mean across the four samples is 0.942, with a "
         "range of 0.909 to 0.959. There is a neat property here: because each grayscale conditioning "
         "image is by construction the ITU-R 601-2 luma of its colour original, this single correlation "
         "simultaneously measures agreement with the conditioning input and with ground-truth "
         "luminance. A value near 0.95 confirms that the generative process preserves the luminance "
         "structure it was conditioned on.")

    para(doc,
         "Colour saturation was measured as mean chroma, taken as the per-pixel difference between the "
         "maximum and minimum RGB channel. Here the finding is negative and is reported as such: the "
         "model over-saturates systematically, by factors ranging from 2.0× to 4.7× relative to ground "
         "truth. This is consistent with the vivid reds visible in Figure 11.1 and represents a real "
         "limitation of the current checkpoint.")

    callout(doc, "An honest reading of the quantitative evidence",
            "Structure is preserved to a high standard and the measurement supports that claim "
            "confidently. Colour is not merely uncertain in hue — which the physics predicts and excuses "
            "— it is measurably over-saturated in magnitude, which the physics does not excuse. "
            "Correlation and chroma are crude proxies, and this finding is the strongest argument in the "
            "report for implementing SSIM, PSNR and FID: a proper perceptual metric suite would have "
            "surfaced the over-saturation during training rather than during report preparation.",
            kind="warn")

    h2(doc, "11.6", "Comparison with Phase 0")

    table(doc, 11, "Phase 0 against Phase 1.",
          ["Aspect", "Phase 0 (thermal)", "Phase 1 (grayscale)"],
          [
              ["Training pairs", "4,146", "801 (+144 HD)"],
              ["Pair alignment", "Sensor-dependent", "**Exact by construction**"],
              ["Physical ambiguity", "**Severe (one-to-many)**", "Minimal"],
              ["Structural fidelity", "Distortion observed", "**Mean r = 0.942**"],
              ["Colour accuracy", "Statistical only", "Plausible; over-saturated"],
              ["LoRA adapter", "**Diagnosed harmful**", "**Diagnosed harmful; disabled**"],
              ["ControlNet", "Usable", "**Deployed in production**"],
              ["Loss trend", "Flat then rising", "**Sustained decline**"],
          ],
          widths=[3.8, 5.6, 5.6], font_size=8.8)

    para(doc,
         "One row deserves comment to avoid overstating the result. The adapter problem was not solved "
         "by moving to grayscale — the deployed run's adapter was diagnosed harmful as well, and is "
         "likewise disabled. What the move achieved was disentangling the two unknowns: it established "
         "that the pipeline, the data engineering and the ControlNet conditioning approach are all "
         "sound, which means the remaining adapter problem is a bounded, isolated defect with two "
         "specific hypotheses attached rather than one symptom among many in a system of unknown "
         "correctness.")

    h2(doc, "11.7", "Chapter Summary")

    para(doc,
         "The deployed run preserves structure with a mean luminance correlation of 0.942 against its "
         "conditioning input across held-out validation samples, confirming that ControlNet transfers "
         "successfully to raw-intensity conditioning. Colour is plausible and committed rather than "
         "averaged, as the generative formulation intends, but is measurably over-saturated by a factor "
         "of 2.0 to 4.7 — a limitation reported here rather than omitted, and the clearest motivation "
         "for the metric work scheduled in the roadmap.")


# =============================================================================
# CHAPTER 12
# =============================================================================

def chapter_12(doc):
    h1(doc, "12", "The High-Resolution Dataset")

    para(doc,
         "This chapter documents the most recent work: construction of a high-resolution paired dataset, "
         "a defect discovered and fixed during that work, and the fine-tuning plan built around it.")

    h2(doc, "12.1", "Motivation")

    para(doc,
         "The Cars, Flowers and Desert classes are limited by their source resolution. Flowers in "
         "particular must be upscaled fourfold to reach the training resolution, which cannot create "
         "detail that was never captured. If output sharpness is limited by target sharpness, then "
         "better targets should produce better output — and testing that hypothesis without changing "
         "anything else is a clean experiment.")

    para(doc,
         "The HD dataset was assembled to run exactly that test: substantially higher source resolution, "
         "the same unchanged pipeline. It therefore also validates a claim made in Chapter 4 — that the "
         "pipeline scales with data quality without requiring code changes.")

    h2(doc, "12.2", "Dataset Statistics")

    table(doc, 12, "HD_Desert dataset statistics.",
          ["Property", "Value"],
          [
              ["Matched pairs", "**144**"],
              ["Native resolution", "~4060 × 3045 (approximately 12.4 megapixels)"],
              ["Downsample factor to training resolution", "~7.9× linear, ~62× in pixel count"],
              ["Train / validation split", "**130 / 14** (90 / 10, seeded at 42)"],
              ["Verification result", "**All 144 pairs matched; resolutions identical**"],
              ["Manifest", "dataset/hd_desert_manifest.jsonl (kept standalone)"],
              ["Captioning", "Heuristic HSV analysis, as for the Desert class"],
          ],
          widths=[6.4, 9.0], font_size=9)

    para(doc,
         "The manifest is deliberately kept separate from the multi-class manifest. This fine-tuning "
         "phase trains on exactly these 144 pairs rather than remixing them with Cars, Flowers and "
         "Desert, so that any change in output quality is attributable to the new data rather than to a "
         "shifted class balance.")

    h2(doc, "12.3", "A Defect Found and Fixed")

    para(doc,
         "During preparation the script terminated with an unhandled exception partway through the "
         "batch. The cause was a single source photograph exceeding roughly 200 megapixels.")

    figure(doc, "fig_12_1_bug", 12,
           "Defect report for the Pillow decompression-bomb guard encountered during HD dataset "
           "preparation.", width_cm=15.2)

    para(doc,
         "Pillow raises DecompressionBombError when an image exceeds a default threshold of roughly 179 "
         "megapixels. This is a deliberate security control, not a bug: a small compressed file that "
         "decodes to an enormous bitmap is a well-known denial-of-service vector against services that "
         "accept user-supplied images.")

    para(doc,
         "The fix raises the ceiling explicitly at module import.")

    code_block(doc,
               'from PIL import Image\n\n'
               'Image.MAX_IMAGE_PIXELS = 500_000_000   # large stock photos;\n'
               '                                       # see prepare_paired_dataset.py')

    para(doc,
         "Two aspects of this are worth noting beyond the one-line change. First, raising the limit is "
         "the correct response in this specific context and would not be correct in general: these are "
         "trusted local files being processed by a local script, not untrusted uploads arriving at a "
         "public endpoint. The guard exists for a threat model that does not apply here. Second, the "
         "same fix was already present in prepare_paired_dataset.py, so applying it identically — rather "
         "than working around the problem locally — keeps a single convention for image-size policy "
         "across every preparation script in the project.")

    h2(doc, "12.4", "Fine-Tuning Plan")

    para(doc,
         "The fine-tuning plan responds directly to the diagnosis in Chapter 10 and is designed so that "
         "the known defect is not carried forward.")

    numbered(doc, [
        "Warm-start ControlNet from the existing trained checkpoint, retaining the structural "
        "conditioning knowledge that the ablation established is sound.",
        "Do not resume the existing LoRA adapter. Either initialise a fresh rank-8 adapter, or disable "
        "LoRA entirely — scripts/train_controlnet_only.py exists precisely to support the latter, "
        "freezing the U-Net completely and training ControlNet alone.",
        "Reduce learning rates. The ControlNet-only script defaults to 5×10⁻⁶, half the previous rate, "
        "appropriate for fine-tuning an already-trained component.",
        "Keep the run short. At roughly 500 to 2,000 steps over 130 training images, a longer run risks "
        "overfitting a small dataset.",
        "Validate every 250 steps against held-out HD samples, since visual validation remains the "
        "authoritative quality signal.",
    ])

    para(doc,
         "The ControlNet-only script is worth describing briefly because its existence is a direct "
         "consequence of the diagnosis. It loads the U-Net purely to compute the loss signal, holds it "
         "in evaluation mode with no gradients, and makes ControlNet the sole trainable component. This "
         "removes the adapter from the experiment entirely, so that any remaining output problem cannot "
         "be attributed to it.")

    h2(doc, "12.5", "Chapter Summary")

    para(doc,
         "A 144-pair dataset at approximately 12 megapixels per source was assembled and fully verified, "
         "providing genuine detail to downsample from rather than interpolated detail to upsample into. "
         "A decompression-bomb defect encountered during preparation was fixed consistently with existing "
         "precedent in the codebase. The associated fine-tuning plan warm-starts the component that was "
         "shown to work and refuses to propagate the one that was shown not to.")
