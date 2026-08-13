import argparse


def add_default_args():
    parser = argparse.ArgumentParser(description="PyTorch Lightning Training")
    parser.add_argument("--data", metavar="DIR", type=str,
                        help="path(s) to dataset (comma-separated)")
    parser.add_argument("--epochs", default=100, type=int, metavar="N",
                        help="number of total epochs to run (max_epochs)")
    parser.add_argument("--min-epochs", default=10, type=int, metavar="N",
                        help="minimum number of epochs before early stopping can trigger (default: 10)")
    parser.add_argument("--batch-size", default=64, type=int, metavar="N",
                        help="mini-batch size")
    parser.add_argument("--lr", "--learning-rate", default=1e-3, type=float,
                        metavar="LR", help="initial learning rate", dest="lr")
    parser.add_argument("--wd", "--weight-decay", default=1e-3, type=float,
                        metavar="W", help="weight decay (default: 0.)", dest="weight_decay")

    parser.add_argument("--resume", default="", type=str, metavar="PATH",
                        help="path to latest checkpoint (default: none)")
    parser.add_argument("--pretrained", default="", type=str, metavar="PATH",
                        help="path to pretrained checkpoint (default: none)")
    parser.add_argument("--optimizer", default="adam", help="sgd/adam")
    parser.add_argument("--output-path", default=".", type=str, dest="output_path",
                        help="output path")
    parser.add_argument("--export-predictions", action="store_true",
                        help="Export predictions in npz format")
    parser.add_argument("--prediction-path", default=".", type=str, dest="prediction_path",
                        help="prediction output path")
    parser.add_argument("--metadata", default="", type=str, help="metadata for output")

    parser.add_argument("--gpus", type=int, default=1, help="number of gpus")
    parser.add_argument("--num-nodes", dest="num_nodes", type=int, default=1,
                        help="number of compute nodes")
    parser.add_argument("--precision", type=str, default="16-mixed", help="32,16-mixed,bf16-mixed")
    parser.add_argument("--accumulate", type=int, default=1,
                        help="accumulate grad batches (total-bs=accumulate-batches*bs)")

    parser.add_argument("--input-size", dest="input_size", help="input size (in seconds)",
                        type=float, default=2.5)
    parser.add_argument("--finetune", action="store_true",
                        help="finetuning (downstream classification task; ",
                        default=False)
    parser.add_argument("--linear-eval", action="store_true",
                        help="linear evaluation instead of full finetuning", default=False)
    parser.add_argument("--query-attention-head", action="store_true",
                        help="use query attention head (only with --linear-eval)", default=False)
    parser.add_argument("--finetuning-mode", type=str,
                        choices=["frozen_linear", "frozen_query", "full_finetune"],
                        help="finetuning strategy: frozen_linear (freeze backbone, train linear head), "
                             "frozen_query (freeze backbone, train query-attention head), "
                             "full_finetune (train all)",
                        default=None)

    parser.add_argument("--lr-schedule", type=str, default="const",
                        help="const/warmup-const/warmup-cos/warmup-cos-restart/warmup-poly")
    parser.add_argument("--lr-num-warmup-steps", type=int, default=1000,
                        help="number of linear lr warmup steps")

    parser.add_argument("--discriminative-lr-factor", type=float, default=None,
                        help="factor by which the lr decreases per layer group during finetuning (FM full finetune only)")
    parser.add_argument("--lr-find", action="store_true", default=False,
                        help="run lr finder before training run")
    parser.add_argument("--auto-batch-size", action="store_true")

    parser.add_argument("--refresh-rate", type=int, default=0,
                        help="progress bar refresh rate (0 to disable)")

    parser.add_argument("--mlflow", action="store_true", help="also log to mlflow")
    parser.add_argument("--mlflow-experiment-name", type=str, default=None,
                        help="MLflow experiment name (default: uses executable name)")

    parser.add_argument("--amsgrad", action="store_true",
                        help="use AMSGrad variant of Adam/AdamW (matches OxfordSSL/ElderNet default)")

    parser.add_argument("--bootstrap", action="store_true",
                        help="enable bootstrap confidence intervals for test evaluation")
    parser.add_argument("--bootstrap-iterations", type=int, default=1000,
                        help="number of bootstrap iterations")

    parser.add_argument("--early-stopping", action="store_true", help="enable early stopping")
    parser.add_argument("--early-stopping-patience", type=int, default=10,
                        help="early stopping patience (epochs)")
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0,
                        help="minimum change to qualify as improvement")
    parser.add_argument("--early-stopping-monitor", type=str, default="macro_auc_agg_val0",
                        help="metric to monitor for early stopping (e.g., macro_auc_agg_val0 for classification, mae_agg_val0 for regression)")
    parser.add_argument("--early-stopping-mode", type=str, default="max", choices=["min", "max"],
                        help="mode for early stopping: 'max' for metrics to maximize (AUC), 'min' for metrics to minimize (MAE, loss)")

    parser.add_argument("--fs-model", type=float, default=100,
                        help="sampling frequency of the model")
    parser.add_argument("--fs-data", type=float, default=100,
                        help="sampling frequency of the dataset")

    return parser

def add_model_specific_args(parser):
    # All prepped dataset variants are acc-only (acc_x, acc_y, acc_z).
    parser.add_argument("--input-channels", type=int, default=3)
    parser.add_argument("--architecture", type=str, default="xresnet1d50",
                        help="baselines: xresnet1d50/inception1d/s4/tinyhar; "
                             "foundation models: normwear/unimts/eldernet/oxfordssl")

    return parser

def add_application_specific_args(parser):
    parser.add_argument("--modality", type=str, default="movement", choices=["movement"],
                        help="data modality (movement only)")

    parser.add_argument("--normalize", action="store_true",
                        help="Normalize input using dataset stats")
    parser.add_argument("--finetune-dataset", type=str, default="pamap2",
                        help="Dataset name for fine-tuning")
    parser.add_argument("--chunk-length-train", type=float, default=1.,
                        help="training chunk length in multiples of input size")
    parser.add_argument("--stride-fraction-train", type=float, default=1.,
                        help="training stride in multiples of input size")
    parser.add_argument("--stride-fraction-valtest", type=float, default=1.,
                        help="val/test stride in multiples of input size")
    parser.add_argument("--chunkify-train", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="split train recordings into non-overlapping input_size windows "
                             "(default: True; pass --no-chunkify-train for one-crop-per-subject)")

    parser.add_argument("--eval-only", type=str, default="",
                        help="path to model checkpoint for evaluation")

    # Movement-specific dataset arguments
    parser.add_argument("--num-classes", type=int, default=None,
                        help="Number of classes (auto-detected if not specified)")
    parser.add_argument("--cv-fold", type=int, default=0)
    parser.add_argument("--checkpoint-monitor", type=str, default="macro_auc_agg_val0",
                        help="Metric to monitor for model checkpointing (e.g., macro_auc_agg_val0 for classification, mae_agg_val0 for regression)")
    parser.add_argument("--checkpoint-mode", type=str, default="max", choices=["min", "max"],
                        help="Mode for checkpoint monitoring: 'max' for metrics to maximize (AUC), 'min' for metrics to minimize (MAE, loss)")

    return parser

def parse_args():
    """Build the full parser and return parsed hparams."""
    parser = add_default_args()
    parser = add_model_specific_args(parser)
    parser = add_application_specific_args(parser)
    return parser.parse_args()
