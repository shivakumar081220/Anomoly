import logging
import os
import re

import torch
import torch.nn as nn

from network.anomaly_detector_model import AnomalyDetector


# -------------------------------------------------
# 🔐 SAFE COMPATIBILITY FIX (PyTorch 1.x & 2.x)
# -------------------------------------------------
# add_safe_globals exists ONLY in PyTorch >= 2.0
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([AnomalyDetector])


# -------------------------------------------------
def get_torch_device():
    """Return CUDA if available, else CPU"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------
def load_model(model_path):
    """
    Safely load a PyTorch model
    Compatible with PyTorch 1.8 – 2.6+
    """
    logging.info(f"Loading model from: {model_path}")

    try:
        # PyTorch >= 2.0 supports weights_only
        model = torch.load(
            model_path,
            map_location="cpu",
            weights_only=False
        )
    except TypeError:
        # PyTorch 1.x fallback
        model = torch.load(model_path, map_location="cpu")

    return model


# -------------------------------------------------
def get_loader_shape(loader):
    assert len(loader) != 0
    return loader[0].shape


# -------------------------------------------------
class TorchModel(nn.Module):
    """
    Wrapper around torch.nn.Module
    """

    def __init__(self, model):
        super().__init__()
        self.device = get_torch_device()
        self.model = model.to(self.device)
        self.iteration = 0
        self.is_data_parallel = False
        self.callbacks = []

    # ---------------------------------------------
    def register_callback(self, callback_fn):
        self.callbacks.append(callback_fn)

    def forward(self, *inputs, **kwargs):
        return self.model(*inputs, **kwargs)

    # ---------------------------------------------
    def data_parallel(self):
        self.is_data_parallel = True
        if not isinstance(self.model, nn.DataParallel):
            self.model = nn.DataParallel(self.model)
        return self

    # ---------------------------------------------
    @classmethod
    def load_model(cls, model_path):
        """
        Load model and extract epoch number from filename
        """
        filename = os.path.basename(model_path)
        nums = re.findall(r"\d+", filename)
        epoch_start = max(map(int, nums)) if nums else 0

        print(epoch_start)  # expected output

        return epoch_start, cls(load_model(model_path))

    # ---------------------------------------------
    def notify_callbacks(self, notification, *args):
        for callback in self.callbacks:
            method = getattr(callback, notification, None)
            if callable(method):
                method(*args)

    # ---------------------------------------------
    def fit(
        self,
        train_iter,
        criterion,
        optimizer,
        eval_iter=None,
        epochs=10,
        epoch_start=0,
        network_model_path_base=None,
        save_every=None,
        evaluate_every=None,
    ):
        criterion = criterion.to(self.device)
        self.notify_callbacks("on_training_start", epochs)
        try:
            for epoch in range(epoch_start + 1, epochs + 1):
                train_loss = self.do_epoch(
                    criterion=criterion,
                    optimizer=optimizer,
                    data_iter=train_iter,
                    epoch=epoch,
                )

                if save_every and network_model_path_base and epoch % save_every == 0:
                    checkpoint_path = os.path.join(
                        network_model_path_base,
                        f"epoch_{epoch}.pt",
                    )
                    logging.info(f"Saving model: {checkpoint_path}")
                    self.save(checkpoint_path)

                val_loss = None
                if eval_iter is not None and evaluate_every and epoch % evaluate_every == 0:
                    val_loss = self.evaluate(criterion, eval_iter)

                self.notify_callbacks(
                    "on_training_iteration_end", train_loss, val_loss
                )
        finally:
            self.notify_callbacks("on_training_end", self)

    def do_epoch(self, criterion, optimizer, data_iter, epoch):
        self.train()
        iterations = len(data_iter)
        if iterations == 0:
            raise ValueError("Training data loader is empty")
        self.notify_callbacks("on_epoch_start", epoch, iterations)
        losses = []

        for iteration, batch in enumerate(data_iter):
            inputs, targets = batch
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            optimizer.zero_grad()
            outputs = self(inputs)
            loss = criterion(outputs, targets)
            if not torch.isfinite(loss).all():
                raise RuntimeError("Training loss is NaN or infinite")
            loss.backward()
            optimizer.step()

            loss_value = float(loss.detach().item())
            losses.append(loss_value)
            self.iteration += 1
            self.notify_callbacks(
                "on_epoch_step",
                self.iteration,
                iteration,
                loss_value,
            )

        epoch_loss = sum(losses) / len(losses)
        self.notify_callbacks("on_epoch_end", epoch_loss)
        return epoch_loss

    def evaluate(self, criterion, data_iter):
        iterations = len(data_iter)
        if iterations == 0:
            raise ValueError("Evaluation data loader is empty")
        was_training = self.training
        self.eval()
        self.notify_callbacks("on_evaluation_start", iterations)
        losses = []
        try:
            with torch.no_grad():
                for iteration, batch in enumerate(data_iter):
                    inputs, targets = batch
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)
                    outputs = self(inputs)
                    loss = criterion(outputs, targets)
                    if not torch.isfinite(loss).all():
                        raise RuntimeError("Evaluation loss is NaN or infinite")

                    loss_value = float(loss.item())
                    losses.append(loss_value)
                    self.notify_callbacks(
                        "on_evaluation_step",
                        iteration,
                        outputs,
                        targets,
                        loss_value,
                    )
        finally:
            self.train(was_training)
            self.notify_callbacks("on_evaluation_end")

        return sum(losses) / len(losses)

    def save(self, model_path):
        os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
        torch.save(self.model, model_path)