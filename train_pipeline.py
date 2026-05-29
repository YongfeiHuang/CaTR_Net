import os, time, yaml
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from argparse import ArgumentParser
from pytorch_lightning import Trainer
from pytorch_lightning.strategies import DDPStrategy
# from torchviz import make_dot  # optional for graph visualization

from utils.plotting import plot_confusion_matrix, plot_curve
from utils.metrics import MetricsCallback, write_summary
from utils.latency import measure_latency
from utils.misc import visualize_model_graph, show_gpu_info

from utils.get_datamodule_cls import get_datamodule_cls
from utils.get_model_cls import get_model_cls
from utils.seed import seed_everything

# Set visible GPUs
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
# Define the path to the configuration directory
CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def _unwrap_core_model(model):
    core = model
    for _ in range(3):
        if hasattr(core, "model"):
            core = core.model
        else:
            break
    return core


@torch.no_grad()
def collect_interpretability_arrays(model, datamodule, subject_id):
    """
    Collect interpretability arrays on the test set.

    Newly exported arrays for Figure 6b:
        temporal_weights.npy       : sigmoid temporal gate b(t)
        temporal_effective.npy     : lambda_t * tanh(alpha_t) * b(t)
        rtr_alpha.npy              : learned alpha_t, one value per subject
        rtr_effective_scale.npy    : lambda_t * tanh(alpha_t), one value per subject
    """
    model.eval()
    core = _unwrap_core_model(model)

    if hasattr(datamodule, "setup"):
        datamodule.setup("test")

    test_loader = datamodule.test_dataloader()
    device = next(model.parameters()).device

    all_channel = []
    all_temporal = []
    all_temporal_effective = []
    all_labels = []
    all_subjects = []

    # For feature-manifold visualization.
    all_features_before = []  # Features immediately after conv_block.
    all_features_after = []   # Features after LRCR/RTRM refinement.

    # ---- Compute the learned RTRM residual scale once for this trained subject model ----
    # In the code, actual RTRM output is:
    #   x + residual_scale * tanh(alpha) * (b(t) * x)
    # Therefore effective temporal modulation is residual_scale * tanh(alpha) * b(t).
    rtr_alpha_value = None
    rtr_effective_scale_value = None
    temporal_module = getattr(core, "temporal_reweight", None)
    if temporal_module is not None and hasattr(temporal_module, "alpha"):
        alpha_t = temporal_module.alpha.detach().cpu()
        residual_scale_t = float(getattr(temporal_module, "residual_scale", 1.0))
        rtr_alpha_value = float(alpha_t.item())
        rtr_effective_scale_value = float(residual_scale_t * torch.tanh(alpha_t).item())
        print(
            f"Subject {subject_id}: RTRM alpha_t={rtr_alpha_value:.6f}, "
            f"effective_scale=lambda_t*tanh(alpha_t)={rtr_effective_scale_value:.8f}"
        )

    # ---- Hooks for feature manifold ----
    handles = []
    is_post_window = getattr(core, "refinement_position", None) == "post_window"

    def hook_before(module, inp, out):
        all_features_before.append(out.detach().cpu().view(out.size(0), -1).numpy())

    def hook_after(module, inp, out):
        all_features_after.append(out.detach().cpu().view(out.size(0), -1).numpy())

    if hasattr(core, "conv_block"):
        handles.append(core.conv_block.register_forward_hook(hook_before))
    # In post-window mode, temporal_reweight is called once per sliding window.
    # Hooking it directly would save 5x more feature rows than labels.
    # Therefore, post-window features are read from core.last_features_after after the forward pass.
    if hasattr(core, "temporal_reweight") and not is_post_window:
        handles.append(core.temporal_reweight.register_forward_hook(hook_after))

    for batch in test_loader:
        if isinstance(batch, dict):
            x, y = batch["x"], batch["y"]
        else:
            x, y = batch[:2]

        x, y = x.to(device), y.to(device)
        _ = model(x)  # Trigger forward pass and hooks.

        if is_post_window and hasattr(core, "last_features_after") and core.last_features_after is not None:
            feat_after = core.last_features_after.detach().cpu().view(core.last_features_after.size(0), -1).numpy()
            all_features_after.append(feat_after)

        # ---- LRCR channel weights ----
        if hasattr(core, "get_last_channel_weights"):
            ch = core.get_last_channel_weights()
            if ch is not None:
                all_channel.append(ch.detach().cpu())

        # ---- RTRM sigmoid gate b(t) and effective modulation ----
        if hasattr(core, "get_last_temporal_weights"):
            tp = core.get_last_temporal_weights()
            if tp is not None:
                tp_cpu = tp.detach().cpu()
                all_temporal.append(tp_cpu)

                if rtr_effective_scale_value is not None:
                    # Shape is kept identical to temporal_weights: [batch, T].
                    eff_tp = rtr_effective_scale_value * tp_cpu
                    all_temporal_effective.append(eff_tp.numpy())

        all_labels.append(y.detach().cpu())
        all_subjects.append(torch.full((y.shape[0],), int(subject_id), dtype=torch.long))

    # Remove hooks to avoid memory leaks.
    for h in handles:
        h.remove()

    out = {}
    if len(all_channel) > 0:
        out["channel_weights"] = np.concatenate(all_channel, axis=0)
    if len(all_temporal) > 0:
        out["temporal_weights"] = np.concatenate(all_temporal, axis=0)
    if len(all_temporal_effective) > 0:
        out["temporal_effective"] = np.concatenate(all_temporal_effective, axis=0)
    if rtr_alpha_value is not None:
        out["rtr_alpha"] = np.array([rtr_alpha_value], dtype=np.float64)
    if rtr_effective_scale_value is not None:
        out["rtr_effective_scale"] = np.array([rtr_effective_scale_value], dtype=np.float64)

    out["labels"] = np.concatenate(all_labels, axis=0)
    out["subjects"] = np.concatenate(all_subjects, axis=0)

    if len(all_features_before) > 0:
        out["features_before"] = np.concatenate(all_features_before, axis=0)
    if len(all_features_after) > 0:
        out["features_after"] = np.concatenate(all_features_after, axis=0)

    return out


# Main training and testing pipeline
def train_and_test(config):
    # Create result and checkpoints directories
    model_name = config["model"]
    dataset_name = config["dataset_name"]
    seed = config["seed"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")  # Format: YYYYMMDD_HHMM
    refinement_position = config.get("model_kwargs", {}).get("refinement_position", None)
    module_order = config.get("model_kwargs", {}).get("module_order", None)
    name_parts = [model_name]
    if refinement_position:
        name_parts.append(refinement_position)
    if module_order:
        name_parts.append(module_order)
    result_model_name = "_".join(name_parts)
    result_dir = (
            Path(__file__).resolve().parent /
            f"results/{result_model_name}_{dataset_name}_seed-{seed}_aug-{config['preprocessing']['interaug']}"
            f"_GPU{config['gpu_id']}_{timestamp}"
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["checkpoints", "confmats", "curves"]:
        (result_dir / sub).mkdir(parents=True, exist_ok=True)

    # Save config to the result directory
    with open(result_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # Retrieve model and datamodule classes
    model_cls = get_model_cls(model_name)
    datamodule_cls = get_datamodule_cls(dataset_name)

    config["model_kwargs"]["n_channels"] = datamodule_cls.channels
    config["model_kwargs"]["n_classes"] = datamodule_cls.classes

    # Parse subject IDs from config
    subj_cfg = config["subject_ids"]
    subject_ids = datamodule_cls.all_subject_ids if subj_cfg == "all" else \
        [subj_cfg] if isinstance(subj_cfg, int) else \
            subj_cfg

    # Initialize containers for tracking metrics across subjects
    test_accs, test_losses, test_kappas = [], [], []
    train_times, test_times, response_times = [], [], []
    all_confmats = []

    # Global containers for interpretability export
    all_channel_weights = []
    all_temporal_weights = []
    all_temporal_effective = []
    all_rtr_alpha = []
    all_rtr_effective_scale = []
    all_labels = []
    all_subject_ids = []
    all_features_before = []
    all_features_after = []

    # Spatial convolution weights are now saved per subject, not only from the last model.
    all_spatial_weights = []
    spatial_subject_ids = []

    # Loop through each subject ID for training and testing
    for subject_id in subject_ids:
        print(f"\n>>> Training on subject: {subject_id}")

        # Set seed for reproducibility
        seed_everything(config["seed"])
        metrics_callback = MetricsCallback()

        # Initialize PyTorch Lightning Trainer
        trainer = Trainer(
            max_epochs=config["max_epochs"],
            devices=-1 if config.get("gpu_id", 0) == -1 else [config.get("gpu_id", 0)],
            num_sanity_val_steps=0,
            accelerator="auto",
            strategy="auto" if config.get("gpu_id", 0) != -1
            else DDPStrategy(find_unused_parameters=True),
            logger=False,
            enable_checkpointing=False,
            callbacks=[metrics_callback],
        )

        # Instantiate datamodule and model
        datamodule = datamodule_cls(config["preprocessing"], subject_id=subject_id)
        model = model_cls(**config["model_kwargs"], max_epochs=config["max_epochs"])

        # Optionally visualize the model graph
        # visualize_model_graph(model, model_name=model_name)

        # Count total number of model parameters
        param_count = sum(p.numel() for p in model.parameters())

        # ---------------- TRAIN ----------------
        st_train = time.time()
        trainer.fit(model, datamodule=datamodule)
        train_times.append((time.time() - st_train) / 60)  # minutes

        # ---------------- TEST -----------------
        st_test = time.time()
        test_results = trainer.test(model, datamodule)
        test_duration = time.time() - st_test
        test_times.append(test_duration)

        # -------- INTERPRETABILITY EXPORT --------
        interp = collect_interpretability_arrays(model, datamodule, subject_id)

        if "features_before" in interp:
            all_features_before.append(interp["features_before"])
        if "features_after" in interp:
            all_features_after.append(interp["features_after"])

        if "channel_weights" in interp:
            all_channel_weights.append(interp["channel_weights"])
        if "temporal_weights" in interp:
            all_temporal_weights.append(interp["temporal_weights"])
        if "temporal_effective" in interp:
            all_temporal_effective.append(interp["temporal_effective"])
        if "rtr_alpha" in interp:
            all_rtr_alpha.append(interp["rtr_alpha"])
        if "rtr_effective_scale" in interp:
            all_rtr_effective_scale.append(interp["rtr_effective_scale"])

        all_labels.append(interp["labels"])
        all_subject_ids.append(interp["subjects"])

        # -------- Save spatial convolution weights for this subject --------
        # This fixes the previous issue where spatial_weights.npy only came from the last subject.
        try:
            core = _unwrap_core_model(model)
            spatial_w = core.conv_block.spat_conv.weight.detach().cpu().numpy()
            spatial_w = np.abs(np.squeeze(spatial_w))
            all_spatial_weights.append(spatial_w)
            spatial_subject_ids.append(int(subject_id))
            print(f"Subject {subject_id}: exported spatial weights, shape={spatial_w.shape}")
        except Exception as e:
            print(f"Subject {subject_id}: failed to export spatial weights: {e}")

        # ---------------- LATENCY --------------
        # Deduce input shape from one sample of the test dataset
        sample_x, _ = datamodule.test_dataset[0]
        input_shape = (1, *sample_x.shape)  # prepend batch dim
        # device_str = "cuda:" + str(config["gpu_id"]) if config["gpu_id"] != -1 else "cpu"
        device_str = "cpu"
        lat_ms = measure_latency(model, input_shape, device=device_str)
        response_times.append(lat_ms)

        # ---------------- METRICS --------------
        test_accs.append(test_results[0]["test_acc"])
        test_losses.append(test_results[0]["test_loss"])
        test_kappas.append(test_results[0]["test_kappa"])

        # compute & store this subject's confusion matrix
        cm = model.test_confmat.numpy()
        all_confmats.append(cm)

        # plot per-subject if requested
        if config.get("plot_cm_per_subject", False):
            plot_confusion_matrix(
                cm, save_path=result_dir / f"confmats/confmat_subject_{subject_id}.png",
                class_names=datamodule_cls.class_names,
                title=f"Confusion Matrix – Subject {subject_id}",
            )

        # Plot and save loss and accuracy curves if available
        if metrics_callback.train_loss and metrics_callback.val_loss:
            plot_curve(
                metrics_callback.train_loss,
                metrics_callback.val_loss,
                "Loss",
                subject_id,
                result_dir / f"curves/subject_{subject_id}_loss.png",
            )
        if metrics_callback.train_acc and metrics_callback.val_acc:
            plot_curve(
                metrics_callback.train_acc,
                metrics_callback.val_acc,
                "Accuracy",
                subject_id,
                result_dir / f"curves/subject_{subject_id}_acc.png",
            )

        # Optionally save the trained model's weights
        if config.get("save_checkpoint", False):
            ckpt_path = result_dir / f"checkpoints/subject_{subject_id}_model.ckpt"
            trainer.save_checkpoint(ckpt_path)

    # Summarize and save final results
    write_summary(
        result_dir,
        result_model_name,
        dataset_name,
        subject_ids,
        param_count,
        test_accs,
        test_losses,
        test_kappas,
        train_times,
        test_times,
        response_times,
    )

    # -------- SAVE GLOBAL INTERPRETABILITY ARRAYS --------
    interp_dir = result_dir / "interpretability"
    interp_dir.mkdir(parents=True, exist_ok=True)

    if len(all_features_before) > 0:
        np.save(interp_dir / "features_before.npy", np.concatenate(all_features_before, axis=0))
    if len(all_features_after) > 0:
        np.save(interp_dir / "features_after.npy", np.concatenate(all_features_after, axis=0))

    np.save(interp_dir / "labels.npy", np.concatenate(all_labels, axis=0))
    np.save(interp_dir / "subjects.npy", np.concatenate(all_subject_ids, axis=0))

    if len(all_channel_weights) > 0:
        np.save(interp_dir / "channel_weights.npy", np.concatenate(all_channel_weights, axis=0))

    if len(all_temporal_weights) > 0:
        np.save(interp_dir / "temporal_weights.npy", np.concatenate(all_temporal_weights, axis=0))

    if len(all_temporal_effective) > 0:
        np.save(interp_dir / "temporal_effective.npy", np.concatenate(all_temporal_effective, axis=0))

    if len(all_rtr_alpha) > 0:
        np.save(interp_dir / "rtr_alpha.npy", np.concatenate(all_rtr_alpha, axis=0))

    if len(all_rtr_effective_scale) > 0:
        np.save(interp_dir / "rtr_effective_scale.npy", np.concatenate(all_rtr_effective_scale, axis=0))

    # Save spatial weights by subject and their across-subject mean.
    # For backward compatibility, spatial_weights.npy is now saved as the across-subject mean,
    # not as the last subject's weights.
    if len(all_spatial_weights) > 0:
        try:
            spatial_arr = np.stack(all_spatial_weights, axis=0)
            np.save(interp_dir / "spatial_weights_by_subject.npy", spatial_arr)
            np.save(interp_dir / "spatial_subject_ids.npy", np.array(spatial_subject_ids, dtype=np.int64))
            np.save(interp_dir / "spatial_weights_mean.npy", spatial_arr.mean(axis=0))
            np.save(interp_dir / "spatial_weights.npy", spatial_arr.mean(axis=0))
            print(
                f"Spatial weights saved: by_subject shape={spatial_arr.shape}, "
                f"mean shape={spatial_arr.mean(axis=0).shape}"
            )
        except Exception as e:
            print(f"Failed to save stacked spatial weights: {e}")

    print(f"Interpretability arrays saved to: {interp_dir}")
    if len(all_temporal_effective) > 0:
        print("✅ Saved temporal_effective.npy for Figure 6b effective modulation.")
    else:
        print("⚠️ temporal_effective.npy was not saved. This usually means RTRM alpha was not found.")

    # plot the average confusion matrix if requested
    if config.get("plot_cm_average", True) and all_confmats:
        avg_cm = np.mean(np.stack(all_confmats), axis=0)
        plot_confusion_matrix(
            avg_cm, save_path=result_dir / "confmats/avg_confusion_matrix.png",
            class_names=datamodule_cls.class_names,
            title="Average Confusion Matrix",
        )


# Command-line argument parsing
def parse_arguments():
    """Parses command-line arguments."""
    parser = ArgumentParser()
    parser.add_argument("--model", type=str, default="catrnet",
                        help="Name of the model to use. Default: catrnet.")
    parser.add_argument("--dataset", type=str, default="bcic2a",
                        help="Name of the dataset to use."
                             "Options: bcic2a, bcic2b, hgd, reh_mi, bcic3"
                        )
    parser.add_argument("--loso", action="store_true", default=False,
                        help="Enable subject-independent (LOSO) mode"
                        )
    parser.add_argument("--gpu_id", type=int, default=1, help="GPU device ID to use")

    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed value (overrides config if specified)")
    parser.add_argument("--interaug", action="store_true",
                        help="Enable inter-trial augmentation (overrides config if specified)")
    parser.add_argument("--no_interaug", action="store_true",
                        help="Disable inter-trial augmentation (overrides config if specified)")
    return parser.parse_args()


# ----------------------------------------------
# Main function to run the training and testing pipeline
# ----------------------------------------------
def run():
    # show_gpu_info()     # Uncomment to display GPU info
    args = parse_arguments()

    # load config
    config_path = os.path.join(CONFIG_DIR, f"{args.model}.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Keep the runtime model name consistent with the command-line argument.
    # This is important for --model catrnet, because train_and_test() uses config["model"].
    config["model"] = args.model

    # Adjust training parameters based on LOSO setting
    if args.loso:
        config["dataset_name"] = args.dataset + "_loso"
        config["max_epochs"] = config["max_epochs_loso_hgd"] if args.dataset == "hgd" else config["max_epochs_loso"]
        config["model_kwargs"]["warmup_epochs"] = config["model_kwargs"]["warmup_epochs_loso"]
    else:
        config["dataset_name"] = args.dataset
        config["max_epochs"] = config["max_epochs_2b"] if args.dataset == "bcic2b" else config["max_epochs"]

    config["preprocessing"] = config["preprocessing"][args.dataset]
    config["preprocessing"]["z_scale"] = config["z_scale"]

    # Override interaug if specified
    if args.interaug:
        config["preprocessing"]["interaug"] = True
    elif args.no_interaug:
        config["preprocessing"]["interaug"] = False
    else:
        config["preprocessing"]["interaug"] = config["interaug"]
    config.pop("interaug", None)

    config["gpu_id"] = args.gpu_id

    # Override seed if specified
    if args.seed is not None:
        config["seed"] = args.seed

    # set to True to plot confusion matrices
    config["plot_cm_per_subject"] = True
    config["plot_cm_average"] = True

    train_and_test(config)


if __name__ == "__main__":
    run()
