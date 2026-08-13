import dataclasses
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import lightning.pytorch as lp
from torch.utils.data import DataLoader
from torchvision import transforms

from clinical_ts.utils.eval_utils_cafa import multiclass_roc_curve
from clinical_ts.data.time_series_dataset import *
from clinical_ts.data.time_series_dataset_utils import *
from clinical_ts.data.time_series_dataset_transforms import *
from clinical_ts.utils.bootstrap_utils import empirical_bootstrap
from clinical_ts.utils.schedulers import (
    get_constant_schedule,
    get_constant_schedule_with_warmup,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_cosine_with_hard_restarts_schedule_with_warmup,
    get_polynomial_decay_schedule_with_warmup,
    get_invsqrt_decay_schedule_with_warmup,
)


# Global analysis-unit length (seconds). Models load/crop at their own native
# input size, but evaluation metrics are always computed on WINDOW_SECONDS
# windows: a model's crops within one window are max-pooled into a single
# window-level prediction (and label). 30 must be a multiple of every model
# crop size (6/10/30 s) so crops tile a window cleanly.
WINDOW_SECONDS = 30


# Defined at module scope so it stays picklable for the bootstrap multiprocessing pool.
def mcrc_flat(targs, preds, classes):
    _, _, res = multiclass_roc_curve(targs, preds, classes=classes)
    return np.array(list(res.values()))


def compute_window_idmap(ds, window_frames):
    """Map each crop of a TimeSeriesDataset to a 30 s-window id.

    Two crops share an id iff they belong to the same subject AND the same
    WINDOW_SECONDS span of that subject's recording. Used at eval time to
    max-pool a model's crops back up to 30 s windows.
    """
    df_idx = np.asarray(ds.get_id_mapping())
    start = getattr(ds, "start_idx_mapping", None)
    if start is None or len(start) != len(df_idx):
        return df_idx.astype(np.int64)
    start = np.asarray(start)
    win_in_subj = start // max(int(window_frames), 1)
    span = int(win_in_subj.max()) + 1 if len(win_in_subj) else 1
    return df_idx.astype(np.int64) * span + win_in_subj.astype(np.int64)


class Main_Lite(lp.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        self.lr = self.hparams.lr
        print(hparams)

    def forward(self, x, **kwargs):
        # Quick fix for NaNs in the input.
        x[torch.isnan(x)] = 0
        return self.model(x, **kwargs)

    # ------------------------------------------------------------------ #
    # Evaluation hooks
    # ------------------------------------------------------------------ #
    def on_validation_epoch_end(self):
        for i in range(len(self.val_preds)):
            self.on_valtest_epoch_eval({"preds": self.val_preds[i], "targs": self.val_targs[i]}, dataloader_idx=i, test=False)
            self.val_preds[i].clear()
            self.val_targs[i].clear()

    def on_test_epoch_end(self):
        for i in range(len(self.test_preds)):
            self.on_valtest_epoch_eval({"preds": self.test_preds[i], "targs": self.test_targs[i]}, dataloader_idx=i, test=True)
            self.test_preds[i].clear()
            self.test_targs[i].clear()

    def eval_scores(self, targs, preds, classes=None, bootstrap=False):
        _, _, res = multiclass_roc_curve(targs, preds, classes=classes)
        if bootstrap:
            n_iterations = getattr(self.hparams, "bootstrap_iterations", 1000)
            point, low, high, _ = empirical_bootstrap(
                (targs, preds), mcrc_flat, n_iterations=n_iterations, score_fn_kwargs={"classes": classes}
            )
            res2 = {}
            for i, k in enumerate(res.keys()):
                res2[k] = point[i]
                res2[k + "_low"] = low[i]
                res2[k + "_high"] = high[i]
            return res2
        return res

    def on_valtest_epoch_eval(self, outputs_all, dataloader_idx, test=False):
        preds_all = torch.cat(outputs_all["preds"]).cpu()
        targs_all = torch.cat(outputs_all["targs"]).cpu()
        if self.hparams.finetune_dataset == "thew" or self.hparams.finetune_dataset.startswith("segrhythm"):
            preds_all = F.softmax(preds_all.float(), dim=-1)
            targs_all = torch.eye(len(self.lbl_itos))[targs_all].to(preds_all.device)
        else:
            preds_all = torch.sigmoid(preds_all.float())
        preds_all = preds_all.numpy()
        targs_all = targs_all.numpy()
        res = self.eval_scores(targs_all, preds_all, classes=self.lbl_itos, bootstrap=test)
        res = {k + "_auc_noagg_" + ("test" if test else "val") + str(dataloader_idx): v for k, v in res.items()}
        res = {k.replace("(", "_").replace(")", "_"): v for k, v in res.items()}
        self.log_dict(res)
        print("epoch", self.current_epoch, "test" if test else "val", "noagg:", res["macro_auc_noagg_" + ("test" if test else "val") + str(dataloader_idx)])
        preds_all_agg, targs_all_agg = self.val_datasets[0].aggregate_predictions(
            preds_all, targs_all, self.test_idmaps[dataloader_idx] if test else self.val_idmaps[dataloader_idx], aggregate_fn=np.mean
        )
        res_agg = self.eval_scores(targs_all_agg, preds_all_agg, classes=self.lbl_itos, bootstrap=test)
        res_agg = {k + "_auc_agg_" + ("test" if test else "val") + str(dataloader_idx): v for k, v in res_agg.items()}
        res_agg = {k.replace("(", "_").replace(")", "_"): v for k, v in res_agg.items()}
        self.log_dict(res_agg)
        print("epoch", self.current_epoch, "test" if test else "val", "agg:", res_agg["macro_auc_agg_" + ("test" if test else "val") + str(dataloader_idx)])

        # Export predictions if enabled.
        if getattr(self.hparams, "export_predictions", False) and test:
            prediction_dir = Path(getattr(self.hparams, "prediction_path", "."))
            prediction_dir.mkdir(parents=True, exist_ok=True)

            idmap = self.test_idmaps[dataloader_idx]
            unique_sample_ids = np.unique(idmap)

            self._export_predictions(
                preds=preds_all, targs=targs_all, idmap=idmap,
                dataloader_idx=dataloader_idx, epoch=self.current_epoch, agg=False,
            )
            self._export_predictions(
                preds=preds_all_agg, targs=targs_all_agg, idmap=unique_sample_ids,
                dataloader_idx=dataloader_idx, epoch=self.current_epoch, agg=True,
            )

    def _export_predictions(self, preds, targs, idmap, dataloader_idx, epoch, agg):
        """Export predictions to an npz file.

        Args:
            preds: Prediction probabilities.
            targs: Ground truth targets.
            idmap: Sample ID mapping (df row indices) - for noagg it maps each window to a
                sample, for agg it holds the unique sample IDs in order.
            dataloader_idx: Index of the dataloader.
            epoch: Current epoch number.
            agg: Whether these are aggregated predictions.
        """
        prediction_dir = Path(getattr(self.hparams, "prediction_path", "."))

        # Determine strategy from hparams.
        linear_eval = getattr(self.hparams, "linear_eval", False)
        query_head = getattr(self.hparams, "query_attention_head", False)
        if linear_eval and query_head:
            strategy = "frozen_query"
        elif linear_eval:
            strategy = "frozen_linear"
        else:
            strategy = "full_finetune"

        arch = getattr(self.hparams, "architecture", "unknown")

        # Folder name: {dataset}_{model}_{strategy}
        folder_name = f"{self.hparams.finetune_dataset}_{arch}_{strategy}"
        full_prediction_dir = prediction_dir / folder_name / ("agg" if agg else "noagg")
        full_prediction_dir.mkdir(parents=True, exist_ok=True)

        pred_file = full_prediction_dir / f"test_{dataloader_idx}_epoch_{epoch}_{'agg' if agg else 'noagg'}.npz"
        np.savez(
            pred_file,
            preds=preds,
            targs=targs,
            idmap=idmap,
            lbl_itos=np.array(self.lbl_itos),
            epoch=epoch,
            model=arch,
            strategy=strategy,
            dataset=self.hparams.finetune_dataset,
        )
        print(f"Saved predictions to: {pred_file}")

    # ------------------------------------------------------------------ #
    # Dataset / transform hooks (overridable in derived classes)
    # ------------------------------------------------------------------ #
    def setup_dataset(self, target_folder, df_mapped, lbl_itos, mean, std):
        """Dataset-specific modifications in derived classes."""
        return df_mapped, lbl_itos, mean, std

    def setup_transforms(self, tfms_lst):
        """Hook for model-specific transforms.

        The default delegates to the model's own ``get_model_transforms`` if it
        provides one. Derived classes may override this for custom behaviour.
        """
        if hasattr(self.model, "get_model_transforms"):
            tfms_lst = self.model.get_model_transforms(tfms_lst)
        return tfms_lst

    def setup(self, stage):
        # Window/crop geometry (multi-label detection design):
        #   - WINDOW_SECONDS (30 s) is the global analysis unit; eval metrics are
        #     computed on 30 s windows, formed by max-pooling a model's crops.
        #   - input_size is the MODEL's native crop size (6/10/30 s).
        #   - crop_frames = model crop size; window_frames = 30 s.
        #   - load_frames = how much REAL data the loader reads per chunk. All
        #     benchmarked models crop <= 30 s, so this equals crop_frames and
        #     consecutive crops group into one 30 s window.
        #   - output_size = crop_frames (what __getitem__ returns).
        crop_frames = int(self.hparams.input_size * self.hparams.fs_data)
        window_frames = int(WINDOW_SECONDS * self.hparams.fs_data)
        load_frames = min(crop_frames, window_frames)
        input_size_data = crop_frames  # output_size of every dataset crop
        chunkify_train = self.hparams.chunkify_train
        chunk_length_train = int(self.hparams.chunk_length_train * load_frames) if chunkify_train else 0
        stride_train = int(self.hparams.stride_fraction_train * load_frames)
        chunkify_valtest = True
        chunk_length_valtest = load_frames if chunkify_valtest else 0
        stride_valtest = int(self.hparams.stride_fraction_valtest * load_frames)
        train_datasets = []
        val_datasets = []
        test_datasets = []
        self.ds_mean = None
        self.ds_std = None
        self.lbl_itos = None
        for i, target_folder in enumerate(list(self.hparams.data.split(","))):
            target_folder = Path(target_folder)
            df_mapped, lbl_itos, mean, std = load_dataset(target_folder)
            df_mapped, lbl_itos, mean, std = self.setup_dataset(target_folder, df_mapped, lbl_itos, mean, std)
            print("Folder:", target_folder, "Samples:", len(df_mapped))
            if self.lbl_itos is None:
                self.lbl_itos = lbl_itos
            if self.ds_mean is None:
                self.ds_mean = mean
                self.ds_std = std
            # In annotation mode so each crop gets its own label computed from the frames it actually covers.
            label_memmap_path = target_folder / ("memmap_label.npy")
            has_annotation = label_memmap_path.exists()

            tfms_lst = []
            if self.hparams.fs_model != self.hparams.fs_data:
                tfms_lst.append(Resample(self.hparams.fs_data, self.hparams.fs_model))
            if self.hparams.normalize:
                tfms_lst.append(Normalize(self.ds_mean, self.ds_std))
            # Model-specific transforms (e.g. UniMTS g -> m/s^2 scaling). This runs
            # after Resample/Normalize and before SequenceToSampleLabelTransform/ToTensor.
            tfms_lst = self.setup_transforms(tfms_lst)
            # In annotation mode, aggregate per-frame labels into a per-window target.
            # multi-label tasks -> fractional vector (per-class fraction within the crop).
            if has_annotation:
                num_classes = getattr(self.hparams, "num_classes", None) or len(getattr(self, "lbl_itos", []))
                task = getattr(self, "task_type", "classification_multi")
                majority_vote = task == "classification_single"
                tfms_lst.append(SequenceToSampleLabelTransform(
                    majority_vote=majority_vote,
                    num_classes=num_classes,
                    binary=False,
                    epoch_length=0,
                ))
            tfms_lst.append(ToTensor())
            tfms = tfms_lst[0] if len(tfms_lst) == 1 else transforms.Compose(tfms_lst)
            # Resolve train/val/test from the K subject-stratified folds.
            # train = every fold not used for val or test.
            K = int(df_mapped.strat_fold.max()) + 1
            cv_fold = int(getattr(self.hparams, "cv_fold", 0))
            if K >= 10:
                test_fold, val_fold = K - 1, K - 2
                split_desc = f"single 8:1:1 (K={K}, test={test_fold}, val={val_fold})"
            else:
                test_fold = cv_fold % K
                val_fold = (cv_fold + 1) % K
                split_desc = f"{K}-fold CV fold {cv_fold} (test={test_fold}, val={val_fold})"
            df_test = df_mapped[df_mapped.strat_fold == test_fold]
            df_val = df_mapped[df_mapped.strat_fold == val_fold]
            df_train = df_mapped[~df_mapped.strat_fold.isin([test_fold, val_fold])]
            if "subject_id" in df_mapped.columns:
                s_tr = set(df_train["subject_id"]); s_va = set(df_val["subject_id"])
                s_te = set(df_test["subject_id"])
                overlap = (s_tr & s_va) | (s_tr & s_te) | (s_va & s_te)
                if overlap:
                    raise RuntimeError(
                        f"SUBJECT LEAKAGE at train time for {target_folder.name}: "
                        f"subjects {sorted(overlap)} appear in more than one of "
                        f"train/val/test (cv_fold={cv_fold}). Re-prep the dataset."
                    )
            print(f"  {target_folder.name}: annotation_mode={has_annotation}  "
                  f"(label memmap {'found' if has_annotation else 'not found'})  split={split_desc}")
            #   when chunkify_train=False, i.e. one random crop per subject per epoch)
            if chunkify_train:
                print(f"  chunkify_train=True  window={chunk_length_train} frames "
                      f"({chunk_length_train / max(1, self.hparams.fs_data):.1f}s)  "
                      f"stride={stride_train} frames")
            else:
                print(f"  chunkify_train=False  -> 1 random crop per subject per epoch "
                      f"(consider --chunkify-train for more training data)")

            pad_short = getattr(self.model, "pad_short_crops_to_output_size", False)
            min_chunk = load_frames
            dataset_config_train = TimeSeriesDatasetConfig(
                df=df_train,
                output_size=input_size_data,
                data_folder=target_folder,
                chunk_length=chunk_length_train,
                min_chunk_length=min_chunk,
                stride=stride_train,
                transforms=tfms,
                col_lbl=("label_file" if has_annotation else "label"),
                memmap_filename=target_folder / ("memmap.npy"),
                annotation=has_annotation,
                pad_to_output_size=pad_short,
            )
            train_datasets.append(TimeSeriesDataset(dataset_config_train))
            dataset_config_val = dataclasses.replace(dataset_config_train)
            dataset_config_val.df = df_val
            dataset_config_val.chunk_length = chunk_length_valtest
            dataset_config_val.stride = stride_valtest
            dataset_config_val.transforms = tfms
            val_datasets.append(TimeSeriesDataset(dataset_config_val))
            dataset_config_test = dataclasses.replace(dataset_config_val)
            dataset_config_test.df = df_test
            test_datasets.append(TimeSeriesDataset(dataset_config_test))
            print("\n", target_folder)
            if i < len(self.hparams.data.split(",")):
                print("train dataset:", len(train_datasets[-1]), "samples")
            print("val dataset:", len(val_datasets[-1]), "samples")
            print("test dataset:", len(test_datasets[-1]), "samples")
        if len(train_datasets) > 1:
            print("\nCombined:")
            self.train_dataset = ConcatTimeSeriesDataset(train_datasets)
            self.val_datasets = [ConcatTimeSeriesDataset(val_datasets)] + val_datasets
            print("train dataset:", len(self.train_dataset), "samples")
            print("val datasets (total):", len(self.val_datasets[0]), "samples")
            self.test_datasets = [ConcatTimeSeriesDataset(test_datasets)] + test_datasets
            print("test datasets (total):", len(self.test_datasets[0]), "samples")
        else:
            self.train_dataset = train_datasets[0]
            self.val_datasets = val_datasets
            self.test_datasets = test_datasets
        self.val_preds = [[] for _ in range(len(self.val_datasets))]
        self.val_targs = [[] for _ in range(len(self.val_datasets))]
        self.test_preds = [[] for _ in range(len(self.test_datasets))]
        self.test_targs = [[] for _ in range(len(self.test_datasets))]
        self.val_idmaps = [ds.get_id_mapping() for ds in self.val_datasets]
        self.test_idmaps = [ds.get_id_mapping() for ds in self.test_datasets]
        # 30 s-window idmaps: crop -> window id, for max-pooling crops into the
        # 30 s analysis unit at eval time (multi-label detection).
        self.val_window_idmaps = [compute_window_idmap(ds, window_frames) for ds in self.val_datasets]
        self.test_window_idmaps = [compute_window_idmap(ds, window_frames) for ds in self.test_datasets]

        self.class_weights = None

    # ------------------------------------------------------------------ #
    # Dataloaders
    # ------------------------------------------------------------------ #
    def train_dataloader(self):
        drop_last = len(self.train_dataset) >= self.hparams.batch_size
        return DataLoader(self.train_dataset, collate_fn=tsdata_collate_fn, batch_size=self.hparams.batch_size, num_workers=1, shuffle=True, drop_last=drop_last)

    def val_dataloader(self):
        return [DataLoader(ds, collate_fn=tsdata_collate_fn, batch_size=self.hparams.batch_size, num_workers=1) for ds in self.val_datasets]

    def test_dataloader(self):
        return [DataLoader(ds, collate_fn=tsdata_collate_fn, batch_size=self.hparams.batch_size, num_workers=1) for ds in self.test_datasets]

    # ------------------------------------------------------------------ #
    # Train / validation / test steps
    # ------------------------------------------------------------------ #
    def _step(self, data_batch, batch_idx, train, test=False, dataloader_idx=0):
        preds_all = self.forward(data_batch["seq"])
        loss = self.criterion(preds_all, data_batch["label"])
        self.log("train_loss" if train else ("test_loss" if test else "val_loss"), loss)
        if not train and not test:
            self.val_preds[dataloader_idx].append(preds_all.detach())
            self.val_targs[dataloader_idx].append(data_batch["label"])
        elif not train and test:
            self.test_preds[dataloader_idx].append(preds_all.detach())
            self.test_targs[dataloader_idx].append(data_batch["label"])
        return loss

    def training_step(self, train_batch, batch_idx):
        return self._step(train_batch, batch_idx, train=True)

    def validation_step(self, val_batch, batch_idx, dataloader_idx=0):
        return self._step(val_batch, batch_idx, train=False, test=False, dataloader_idx=dataloader_idx)

    def test_step(self, test_batch, batch_idx, dataloader_idx=0):
        return self._step(test_batch, batch_idx, train=False, test=True, dataloader_idx=dataloader_idx)

    # ------------------------------------------------------------------ #
    # Optimizer / scheduler
    # ------------------------------------------------------------------ #
    def configure_optimizers(self):
        if self.hparams.optimizer == "sgd":
            opt = torch.optim.SGD
        elif self.hparams.optimizer == "adam":
            opt = torch.optim.AdamW
        else:
            raise NotImplementedError("Unknown Optimizer.")

        # Discriminative learning rates (foundation-model full finetune only). Derived
        # classes opt in by implementing ``_get_discriminative_param_groups``.
        disc_lr_factor = getattr(self.hparams, "discriminative_lr_factor", None)
        use_disc_lr = (
            disc_lr_factor is not None
            and disc_lr_factor > 0
            and not getattr(self.hparams, "linear_eval", False)
            and hasattr(self, "_get_discriminative_param_groups")
        )
        param_groups = self._get_discriminative_param_groups(self.lr, disc_lr_factor) if use_disc_lr else None

        # AMSGrad option (no-op for SGD; AdamW supports it).
        amsgrad = bool(getattr(self.hparams, "amsgrad", False))
        opt_kwargs = {"weight_decay": self.hparams.weight_decay}
        if opt is torch.optim.AdamW and amsgrad:
            opt_kwargs["amsgrad"] = True

        if param_groups is not None:
            for g in param_groups:
                g["weight_decay"] = self.hparams.weight_decay
            optimizer = opt(param_groups, lr=self.lr, **opt_kwargs)
        else:
            optimizer = opt(self.parameters(), self.lr, **opt_kwargs)

        if self.hparams.lr_schedule == "const":
            scheduler = get_constant_schedule(optimizer)
        elif self.hparams.lr_schedule == "warmup-const":
            scheduler = get_constant_schedule_with_warmup(optimizer, self.hparams.lr_num_warmup_steps)
        elif self.hparams.lr_schedule == "warmup-cos":
            scheduler = get_cosine_schedule_with_warmup(optimizer, self.hparams.lr_num_warmup_steps, self.hparams.epochs * len(self.train_dataloader()), num_cycles=0.5)
        elif self.hparams.lr_schedule == "warmup-cos-restart":
            scheduler = get_cosine_with_hard_restarts_schedule_with_warmup(optimizer, self.hparams.lr_num_warmup_steps, self.hparams.epochs * len(self.train_dataloader()), num_cycles=self.hparams.epochs - 1)
        elif self.hparams.lr_schedule == "warmup-poly":
            scheduler = get_polynomial_decay_schedule_with_warmup(optimizer, self.hparams.lr_num_warmup_steps, self.hparams.epochs * len(self.train_dataloader()), num_cycles=self.hparams.epochs - 1)
        elif self.hparams.lr_schedule == "warmup-invsqrt":
            scheduler = get_invsqrt_decay_schedule_with_warmup(optimizer, self.hparams.lr_num_warmup_steps)
        elif self.hparams.lr_schedule == "linear":
            scheduler = get_linear_schedule_with_warmup(optimizer, 0, self.hparams.epochs * len(self.train_dataloader()))
        else:
            assert False
        return (
            [optimizer],
            [{"scheduler": scheduler, "interval": "step", "frequency": 1}],
        )

    # ------------------------------------------------------------------ #
    # Checkpoint loading (S4-compatible)
    # ------------------------------------------------------------------ #
    def load_weights_from_checkpoint(self, checkpoint):
        checkpoint = torch.load(checkpoint, map_location=lambda storage, loc: storage)
        pretrained_dict = checkpoint["state_dict"]
        model_dict = self.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

    def load_state_dict(self, state_dict, strict=True):
        for name, param in self.named_parameters():
            if name in state_dict:
                param.data = state_dict[name].data.to(param.device)
            elif strict:
                raise KeyError(f"Key {name} not found in state_dict")
        for name, param in self.named_buffers():
            if name in state_dict:
                param.data = state_dict[name].data.to(param.device)
            elif strict:
                raise KeyError(f"Buffer {name} not found in state_dict")
