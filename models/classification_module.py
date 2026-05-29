import torch
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from utils.lr_scheduler import linear_warmup_cosine_decay


class ClassificationModule(LightningModule):
    """PyTorch Lightning wrapper for MI-EEG classification models."""

    def __init__(
        self,
        model,
        n_classes: int,
        lr: float = 9e-4,
        beta_1: float = 0.5,
        weight_decay: float = 1e-3,
        optimizer: str = "adam",
        scheduler: bool = True,
        warmup_epochs: int = 20,
        max_epochs: int = 1000,
        **kwargs,
    ):
        super().__init__()
        self.model = model
        self.n_classes = n_classes
        self.lr = lr
        self.beta_1 = beta_1
        self.weight_decay = weight_decay
        self.optimizer_name = optimizer.lower()
        self.use_scheduler = scheduler
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.test_confmat = torch.zeros(n_classes, n_classes, dtype=torch.int64)
        self._test_preds = []
        self._test_targets = []
        self.save_hyperparameters(ignore=["model"])

    def forward(self, x):
        return self.model(x)

    @staticmethod
    def _unpack_batch(batch):
        if isinstance(batch, dict):
            return batch["x"], batch["y"]
        return batch[:2]

    def _shared_step(self, batch):
        x, y = self._unpack_batch(batch)
        logits = self(x)
        loss = F.cross_entropy(logits, y.long())
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        return loss, acc, preds.detach(), y.detach()

    def training_step(self, batch, batch_idx):
        loss, acc, _, _ = self._shared_step(batch)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, acc, _, _ = self._shared_step(batch)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def on_test_epoch_start(self):
        self._test_preds = []
        self._test_targets = []

    def test_step(self, batch, batch_idx):
        loss, acc, preds, y = self._shared_step(batch)
        self._test_preds.append(preds.cpu())
        self._test_targets.append(y.cpu())
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return {"test_loss": loss, "test_acc": acc}

    def on_test_epoch_end(self):
        if len(self._test_preds) == 0:
            return
        preds = torch.cat(self._test_preds).numpy()
        targets = torch.cat(self._test_targets).numpy()
        labels = list(range(self.n_classes))
        cm = confusion_matrix(targets, preds, labels=labels)
        self.test_confmat = torch.tensor(cm, dtype=torch.int64)
        kappa = float(cohen_kappa_score(targets, preds, labels=labels))
        self.log("test_kappa", kappa, prog_bar=True, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        if self.optimizer_name == "adamw":
            opt = torch.optim.AdamW(
                self.parameters(),
                lr=self.lr,
                betas=(self.beta_1, 0.999),
                weight_decay=self.weight_decay,
            )
        else:
            opt = torch.optim.Adam(
                self.parameters(),
                lr=self.lr,
                betas=(self.beta_1, 0.999),
                weight_decay=self.weight_decay,
            )

        if not self.use_scheduler:
            return opt

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=linear_warmup_cosine_decay(
                warmup_steps=self.warmup_epochs,
                total_steps=self.max_epochs,
            ),
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
