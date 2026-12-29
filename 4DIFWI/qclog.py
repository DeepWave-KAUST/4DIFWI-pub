#from filters import bandpass, bandpass_torch  # <-- adjust to your actual module path

import os
import json
import datetime

import numpy as np
import torch
import matplotlib.pyplot as plt

# ============================================================
# Parameter logging
# ============================================================
def log_run_parameters(log_path, stage_label=None, **params):
    """
    Append a snapshot of run/stage parameters to a JSON log file at
    `log_path`. Creates the file if it doesn't exist; otherwise loads the
    existing list of entries and appends a new one -- so calling this once
    for the overall config and again per stage builds a full audit trail of
    every stage's exact settings (and, if you pass them, results) over time.
    """
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [make_serializable(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return {"__ndarray__": True, "shape": list(obj.shape), "dtype": str(obj.dtype)}
        if isinstance(obj, torch.Tensor):
            return {"__tensor__": True, "shape": list(obj.shape),
                     "dtype": str(obj.dtype), "device": str(obj.device)}
        if isinstance(obj, torch.device):
            return str(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if callable(obj):
            return getattr(obj, "__name__", str(obj))
        return obj

    entry = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "stage": stage_label,
        "parameters": make_serializable(params),
    }

    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            try:
                log_data = json.load(f)
            except json.JSONDecodeError:
                log_data = []
    else:
        log_data = []

    log_data.append(entry)

    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)

    print(f"[log] '{stage_label or 'run'}' parameters logged to {log_path}")


def make_run_log_path(log_dir="exp_logs", run_name=None):
    """Build a unique log file path for THIS run (see previous version)."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"run_log_{run_name}_{timestamp}.json" if run_name else f"run_log_{timestamp}.json"
    return os.path.join(log_dir, fname)


LOG_PATH = make_run_log_path(run_name=None)  # <-- set a run_name here to label this experiment


# ============================================================
# Checkpointing — save/restore everything needed to resume mid-multistage
# without re-running earlier stages.
# ============================================================
def save_checkpoint(path, stage_label, inr_sed, inr_diff, opt_base, opt_diff, k_eps):
    """
    Save everything needed to pick up training right after `stage_label`
    finished:
      - both INR networks' weights (this IS the model -- model_base/model_mon
        are derived from these every epoch, there's no separate parameter
        tensor to save)
      - both optimizers' internal state (Adam's per-parameter moment
        estimates -- restarting with a fresh Adam optimizer effectively
        re-triggers a warmup and gives different update directions than a
        true resume would)
      - k_eps (decays across epochs/stages, not recoverable from the
        network weights alone)
      - RNG state, so the random shot_sel sequence continues rather than
        restarting from the same draws it would've made post-resume anyway
    """
    ckpt = {
        "completed_stage_label": stage_label,
        "inr_sed_state_dict": inr_sed.state_dict(),
        "inr_diff_state_dict": inr_diff.state_dict(),
        "opt_base_state_dict": opt_base.state_dict(),
        "opt_diff_state_dict": opt_diff.state_dict(),
        "k_eps": k_eps,
        "rng_state": torch.random.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(ckpt, path)
    print(f"[checkpoint] saved after stage '{stage_label}' -> {path}")
 
 
def _move_optimizer_state_to_device(optimizer, device):
    """Adam's per-parameter state (exp_avg, exp_avg_sq, step) isn't always
    auto-migrated to the model's device by load_state_dict -- if left on
    CPU (from the map_location='cpu' load below) while the parameters are
    on GPU, the next opt.step() throws a device-mismatch error. Move it
    explicitly instead of relying on that."""
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
 
 
# def load_checkpoint(path, inr_sed, inr_diff, opt_base, opt_diff, device=None):
#     """Restore INR weights, optimizer states, k_eps, and RNG state. Returns
#     the label of the stage this checkpoint was saved after, and k_eps.
 
#     Always loads the raw file to CPU first (map_location='cpu'), regardless
#     of `device` -- the CUDA RNG state tensors specifically must be plain
#     CPU ByteTensors for torch.cuda.set_rng_state_all() to accept them;
#     loading them straight onto GPU via map_location=dev breaks that. Model
#     and optimizer state are then moved to the target device explicitly.
#     """
#     target_device = device or dev
#     ckpt = torch.load(path, map_location="cpu")
 
#     inr_sed.load_state_dict(ckpt["inr_sed_state_dict"])
#     inr_diff.load_state_dict(ckpt["inr_diff_state_dict"])
#     inr_sed.to(target_device)
#     inr_diff.to(target_device)
 
#     opt_base.load_state_dict(ckpt["opt_base_state_dict"])
#     opt_diff.load_state_dict(ckpt["opt_diff_state_dict"])
#     _move_optimizer_state_to_device(opt_base, target_device)
#     _move_optimizer_state_to_device(opt_diff, target_device)
 
#     if ckpt.get("rng_state") is not None:
#         torch.random.set_rng_state(ckpt["rng_state"])  # already CPU, no .cpu() needed now
#     if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
#         torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])  # already CPU ByteTensors
 
#     print(f"[checkpoint] loaded, resuming AFTER stage '{ckpt['completed_stage_label']}' from {path}")
#     return ckpt["completed_stage_label"], ckpt["k_eps"]


def load_checkpoint(path, inr_sed, inr_diff, opt_base, opt_diff, device=None):
    """Restore INR weights, optimizer states, k_eps, and RNG state."""

    target_device = device or dev
    ckpt = torch.load(path, map_location="cpu")

    # Restore INR weights
    inr_sed.load_state_dict(ckpt["inr_sed_state_dict"])
    inr_diff.load_state_dict(ckpt["inr_diff_state_dict"])
    inr_sed.to(target_device)
    inr_diff.to(target_device)

    # Restore optimizer states
    opt_base.load_state_dict(ckpt["opt_base_state_dict"])
    opt_diff.load_state_dict(ckpt["opt_diff_state_dict"])
    _move_optimizer_state_to_device(opt_base, target_device)
    _move_optimizer_state_to_device(opt_diff, target_device)

    # Restore CPU RNG state
    if ckpt.get("rng_state") is not None:
        torch.random.set_rng_state(ckpt["rng_state"])

    # Restore CUDA RNG states if compatible
    if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():

        saved_states = ckpt["cuda_rng_state"]
        current_states = torch.cuda.get_rng_state_all()

        compatible = (
            len(saved_states) == len(current_states)
            and all(
                saved.numel() == current.numel()
                for saved, current in zip(saved_states, current_states)
            )
        )

        if compatible:
            try:
                torch.cuda.set_rng_state_all(saved_states)
                print("[checkpoint] CUDA RNG states restored.")
            except RuntimeError as e:
                print(f"[checkpoint] WARNING: CUDA RNG restoration failed: {e}")
                print("[checkpoint] Continuing without restoring CUDA RNG.")
        else:
            print("[checkpoint] WARNING: CUDA RNG state size mismatch.")
            print("[checkpoint] Continuing without restoring CUDA RNG.")

    print(
        f"[checkpoint] loaded, resuming AFTER stage "
        f"'{ckpt['completed_stage_label']}' from {path}"
    )

    return ckpt["completed_stage_label"], ckpt["k_eps"]


def fwi_qc_plot(label, epoch, loss_histories, model_base_np, model_mon_np, V_np,
                 source_x, source_z, syn_qc, obs_qc, dt, cfg,show_vel_kwargs):
    """Modular Implicit-FWI QC. Toggle panels on/off via `cfg`; layout adapts
    to however many panels are turned on."""
    panels = []
    if cfg["show_baseline_model"]:
        panels.append("baseline")
    if cfg["show_monitor_model"]:
        panels.append("monitor")
    if cfg["show_difference"]:
        panels.append("difference")
    if cfg["show_mask"]:
        panels.append("mask")
    if cfg["show_loss_curve"]:
        panels.append("loss")
    if cfg["show_gather"]:
        panels.append("gather")
    if cfg["show_trace"]:
        panels.append("trace")
    if cfg["show_spectrum"]:
        panels.append("spectrum")
    if not panels:
        return

    ncols = min(4, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    shot_i, trace_i = cfg["shot_idx"], cfg["trace_idx"]
    obs_np = obs_qc[shot_i].detach().cpu().numpy() if obs_qc is not None else None
    syn_np = syn_qc[shot_i].detach().cpu().numpy() if syn_qc is not None else None
    t = np.arange(0,obs_np.shape[-1]*dt,dt)

    for ax, panel in zip(axes, panels):
        if panel == "baseline":
            ax.imshow(model_base_np, **show_vel_kwargs)
            ax.set_title(f"{label} | epoch {epoch}\nBaseline")

        elif panel == "monitor":
            ax.imshow(model_mon_np, **show_vel_kwargs)
            ax.set_title("Monitor")

        elif panel == "difference":
            ax.imshow(model_mon_np - model_base_np, cmap="seismic",
                      vmin=-cfg["diff_vmax"], vmax=cfg["diff_vmax"], aspect="auto")
            ax.set_title("Monitor - Baseline")

        elif panel == "mask":
            ax.imshow(V_np, cmap="gray", vmin=0, vmax=1, aspect="auto")
            ax.set_title("Level-set mask V")

        elif panel == "loss":
            for name, hist in loss_histories.items():
                ax.plot(hist, label=name)
            ax.set_xlabel("epoch"); ax.set_ylabel("loss")
            ax.legend(fontsize=7)
            ax.set_title("Loss history")

        elif panel == "gather" and obs_np is not None:
            vmax = np.percentile(np.abs(obs_np), 98) + 1e-12
            ax.imshow((obs_np - syn_np).T, aspect="auto", cmap="seismic",
                      vmin=-vmax, vmax=vmax)
            ax.set_title(f"{cfg['qc_target']}: obs-syn residual, shot {shot_i}")
            ax.set_xlabel("receiver #"); ax.set_ylabel("sample")

        elif panel == "trace" and obs_np is not None:
            ax.plot(t[:obs_np.shape[-1]], obs_np[trace_i], c="gray", label="observed")
            ax.plot(t[:syn_np.shape[-1]], syn_np[trace_i], c="r", ls="--", label="synthetic")
            ax.set_title(f"{cfg['qc_target']}: shot {shot_i}, trace {trace_i}")
            ax.set_xlabel("Time (s)"); ax.legend(fontsize=8)

        elif panel == "spectrum" and obs_np is not None:
            obs_tr, syn_tr = obs_np[trace_i], syn_np[trace_i]
            freqs = np.fft.rfftfreq(len(obs_tr), d=dt)
            ax.plot(freqs, np.abs(np.fft.rfft(obs_tr))/np.abs(np.fft.rfft(obs_tr)).max(), c="gray", label="observed")
            ax.plot(freqs, np.abs(np.fft.rfft(syn_tr))/np.abs(np.fft.rfft(syn_tr)).max(), c="r", label="synthetic")
            ax.set_xlim(0, cfg["fmax"])
            ax.set_xlabel("Frequency (Hz)"); ax.legend(fontsize=8)
            ax.set_title(f"{cfg['qc_target']}: spectrum, shot {shot_i} trace {trace_i}")

    for ax in axes[len(panels):]:
        ax.axis("off")

    fig.suptitle(f"Implicit FWI QC — {label}, epoch {epoch}", fontsize=13, fontweight="bold")
    plt.tight_layout(); plt.show()