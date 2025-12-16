import logging
import os
import time
import re

import torch
import torch.nn as nn
import torch.serialization

from network.anomaly_detector_model import AnomalyDetector


# -------------------------------------------------
# 🔐 Allow-list custom class (PyTorch 2.6+ fix)
# -------------------------------------------------
torch.serialization.add_safe_globals([AnomalyDetector])


# -------------------------------------------------
def get_torch_device():
    """Return CUDA if available, else CPU"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------
def load_model(model_path):
    """
    Safely load a PyTorch model (PyTorch 1.x – 2.6+ compatible)
    """
    logging.info(f"Loading model from: {model_path}")

    try:
        # PyTorch 2.6+
        model = torch.load(
            model_path,
            map_location="cpu",
            weights_only=False
        )
    except TypeError:
        # Older PyTorch
        model = torch.load(model_path, map_location="cpu")

    return model


# -------------------------------------------------
def get_loader_shape(loader):
    assert len(loader) != 0
    return loader[0].shape


# -------------------------------------------------
class TorchModel(nn.Module):
    """
    Wrapper around a torch.nn.Module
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

        print(epoch_start)  # expected output (you already saw this)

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

        for epoch in range(epoch_start + 1, epochs + 1):
            train_loss = self.do_epoch(
                criterion=criterion,
                optimizer=optimizer,
                data_iter=train_iter,
                epoch=epoch,
            )

            if save_every and network_model_path_base and epoch % save_every == 0:
                path = os.path.join(network_model_path_base, f"epoch_{epoch}.pt")
                logging.info(f"Saving model: {path}")
                self.save(path)

            val_loss = None
            if eval_iter and evaluate_every and epoch % evaluate_every == 0:
                val_loss = self.evaluate(criterion, eval_iter)

            self.notify_callbacks(
                "on_training_iteration_end", train_loss, val_loss
            )

        self.notify_callbacks("on_training_end", self.model)

        if network_model_path_base:
            self.save(os.path.join(network_model_path_base, f"epoch_{epoch}.pt"))

    # ---------------------------------------------
    def evaluate(self, criterion, data_iter):
        self.eval()
        total_loss = 0

        with torch.no_grad():
            for iteration, (batch, targets) in enumerate(data_iter):
                batch = self.data_to_device(batch, self.device)
                targets = self.data_to_device(targets, self.device)

                outputs = self.model(batch)
                loss = criterion(outputs, targets)

                total_loss += loss.item()

                self.notify_callbacks(
                    "on_evaluation_step",
                    iteration,
                    outputs.cpu(),
                    targets.cpu(),
                    loss.item(),
                )

        return total_loss / len(data_iter)

    # ---------------------------------------------
    def do_epoch(self, criterion, optimizer, data_iter, epoch):
        self.train()
        total_loss = 0

        self.notify_callbacks("on_epoch_start", epoch, len(data_iter))

        for iteration, (batch, targets) in enumerate(data_iter):
            self.iteration += 1

            batch = self.data_to_device(batch, self.device)
            targets = self.data_to_device(targets, self.device)

            outputs = self.model(batch)
            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            self.notify_callbacks(
                "on_epoch_step",
                self.iteration,
                iteration,
                loss.item(),
            )

        loss = total_loss / len(data_iter)
        self.notify_callbacks("on_epoch_end", loss)
        return loss

    # ---------------------------------------------
    def data_to_device(self, data, device):
        if isinstance(data, (list, tuple)):
            return type(data)(d.to(device) for d in data)
        return data.to(device)

    # ---------------------------------------------
    def save(self, model_path):
        if self.is_data_parallel:
            torch.save(self.model.module, model_path)
        else:
            torch.save(self.model, model_path)

    # ---------------------------------------------
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
