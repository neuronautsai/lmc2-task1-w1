"""Configuration for the LMC2 Task 1 pipeline."""
from dataclasses import dataclass
from pathlib import Path

ORGANELLES = ("Nucleus", "Mitochondria", "Tubulin", "Actin")
MODALITIES = ("BF", "DIC", "PC")
UNKNOWN_MODALITY = len(MODALITIES)  # index used when the modality label is withheld or not recognised


def modality_id(name):
    return MODALITIES.index(name) if name in MODALITIES else UNKNOWN_MODALITY


@dataclass(frozen=True)
class ChallengeConfig:
    data_root: Path = Path("/content/drive/MyDrive/LMC2/task1")
    pairs_csv: Path = Path("/content/drive/MyDrive/LMC2/task1/pairs.csv")
    output_dir: Path = Path("/content/drive/MyDrive/LMC2/outputs")
    prepared_dir: Path | None = None  # local folder with prepare_dataset.py output, None reads raw TIFFs
    patch_size: int = 256
    batch_size: int = 4
    learning_rate: float = 1e-4
    epochs: int = 50
    seed: int = 42
    num_workers: int = 4
    crops_per_image: int = 4
    base_channels: int = 32
    tile_size: int = 512
    tile_overlap: int = 64
    val_subset: int = 100
    # Week 3 options, defaults reproduce the Week 2 run exactly
    lr_schedule: str = "const"  # "const" or "cosine" (per-epoch cosine decay to lr_min_factor times the base rate)
    lr_min_factor: float = 0.01
    modality_mode: str = "none"  # "none" or "film" (modality-aware conditioning, see unet.py)
    modality_dropout: float = 0.3  # chance per image that the modality label is hidden during training
    # Per-image percentile normalization, applied to inputs and targets
    p_low: float = 1.0
    p_high: float = 99.5
    # Training target rule (review of Week 3, item 3). The defaults keep the declared rule above. Only the training
    # targets change: inputs and the validation targets used for checkpoint selection and the local proxy keep the
    # declared rule, so the proxy numbers stay comparable with earlier runs.
    train_target_p_low: float | None = None  # None uses p_low
    train_target_p_high: float | None = None  # None uses p_high
    train_target_clip: bool = True
    train_prepared_dir: Path | None = None  # prepared folder built with the training target rule (None uses prepared_dir)
    output_activation: str = "sigmoid"  # "sigmoid" (output in (0, 1)) or "linear" (unbounded output)
    # SSIM term in the loss (review of Week 3, item 5): loss = (1 - w) * L1 + w * (1 - SSIM), SSIM computed like the local
    # proxy (skimage defaults: 7 x 7 uniform window, data range 1). w = 0 keeps the plain L1 loss of Weeks 2 and 3.
    ssim_weight: float = 0.0
    # #333 options, defaults reproduce the runs above
    arch: str = "unet"  # "unet" (the U-Net above) or "smp" (U-Net decoder on a pretrained encoder, item 2)
    encoder_name: str = "resnet34"  # smp encoder, for example resnet34 or tu-convnext_tiny
    encoder_weights: str | None = "imagenet"  # None or "none" trains the encoder from scratch
    encoder_lr_mult: float = 0.1  # learning rate of the pretrained encoder relative to the decoder
    ssim_norm: bool = False  # SSIM term on prediction and target normalized per crop like the official scorer (item 4)
    pcc_weight: float = 0.0  # beta in loss + beta * (1 - PCC), PCC per observed crop channel (item 4)
    loss_term_organelles: str = ""  # comma list (e.g. "Tubulin,Actin") that gets the SSIM and PCC terms, "" = all
    select_on: str = "val_subset"  # "val_subset" (proxy SSIM on val_subset validation images, as before) or
    # "heldout": official-style mean of macro SSIM and PCC on held-out training studies (item 5)
    heldout_frac: float = 0.1  # share of training groups held out for checkpoint selection (GroupShuffleSplit, seed 42)
    ema_decay: float = 0.0  # > 0 keeps an exponential moving average of the weights, used for selection and saving (item 6)
    ssl_checkpoint: str = ""  # ssl_encoder.pt from ssl_pretrain.py, loaded into the smp encoder before training (Run B)
    extra_input: str = ""  # "bm3d": a BM3D-denoised copy of the input as a second input channel (item 11)
    extra_input_dir: Path | None = None  # folder of <prepared stem>_bm3d.npy written by bm3d_input.py build
    init_from: str = ""  # checkpoint whose model weights start the training (continuation at a lower learning rate, #333)
    # focus augmentation (#333 review of 6 December, item 5): with probability focus_aug_p a training crop takes its input
    # from a transmitted-light slice off best focus (focus_slices.py build), the targets stay at best focus. 0 = off.
    focus_aug_p: float = 0.0
    focus_dir: Path | None = None  # folder of <prepared stem>_focus.npy and focus_index.csv written by focus_slices.py
    # review of 6 December, remaining items. Defaults keep the earlier behaviour.
    balanced_sampling: str = ""  # "organelle": training images drawn with weight 1 / (images observing the organelle),
    # averaged over the organelles each image observes, so Tubulin and Actin images are drawn as often as the others
    train_organelles: str = ""  # comma list (e.g. "Tubulin,Actin"): specialist model, trained, selected and saved on
    # these organelles only (loss masked to them, images without any of them left out). "" = all four
    keep_top_k: int = 0  # > 0 keeps the k best checkpoints by the selection rule as top_<epoch>.pt (average_checkpoints.py)
    # balanced_sampling "organelle_study" (item 7 as specified): organelle first, then study with weight
    # 1 / sqrt(its images observing the organelle), then image
    organelle_mean_loss: bool = False  # item 7: each loss term averaged per organelle, then over the organelles
    term_min_range: float = 0.0  # item 3 guard: > 0 leaves the SSIM and PCC terms out on target crops whose p99.8 - p2
    # range is below it (L1 only there). 0 = off


def declared_rule(cfg):
    return (float(cfg.p_low), float(cfg.p_high), True)


def train_target_rule(cfg):
    lo = cfg.p_low if cfg.train_target_p_low is None else cfg.train_target_p_low
    hi = cfg.p_high if cfg.train_target_p_high is None else cfg.train_target_p_high
    return (float(lo), float(hi), bool(cfg.train_target_clip))
