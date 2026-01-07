"""Trainer for HTGformer."""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional

from .evaluator import evaluate, print_metrics


def train_step(
    model: nn.Module,
    batch: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
) -> float:
    """Execute single training step.
    
    Args:
        model: HTGformer model
        batch: Batch containing 'input' and 'labels'
        optimizer: Optimizer instance
        loss_fn: Loss function
        
    Returns:
        Loss value as float
    """
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    predictions = model(batch["input"])
    
    # Compute loss
    loss = loss_fn(predictions, batch["labels"])
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    return loss.item()


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    loss_fn: nn.Module,
    task_type: str,
) -> Dict[str, float]:
    """Validate model on dataset.
    
    Args:
        model: HTGformer model
        dataloader: Iterable of batches
        loss_fn: Loss function
        task_type: Task type for metrics
        
    Returns:
        Dictionary of metrics including loss
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    total_loss = 0.0
    num_batches = 0
    
    for batch in dataloader:
        predictions = model(batch["input"])
        loss = loss_fn(predictions, batch["labels"])
        
        all_predictions.append(predictions)
        all_labels.append(batch["labels"])
        total_loss += loss.item()
        num_batches += 1
    
    # Aggregate
    avg_loss = total_loss / max(num_batches, 1)
    
    # Stack predictions and labels
    if all_predictions:
        all_predictions = torch.stack(all_predictions) if all_predictions[0].dim() == 1 else torch.cat(all_predictions)
        all_labels = torch.stack(all_labels) if all_labels[0].dim() == 0 else torch.cat(all_labels)
        
        # Compute metrics
        metrics = evaluate(all_predictions, all_labels, task_type)
    else:
        metrics = {}
    
    metrics["loss"] = avg_loss
    return metrics


def train_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    epoch: int,
    val_dataloader=None,
    task_type: str = "node_classification",
) -> float:
    """Train for one epoch.
    
    Args:
        model: HTGformer model
        dataloader: Training data iterable
        optimizer: Optimizer instance
        loss_fn: Loss function
        epoch: Current epoch number
        val_dataloader: Optional validation data
        task_type: Task type for validation metrics
        
    Returns:
        Average training loss for epoch
    """
    total_loss = 0.0
    num_batches = 0
    
    for batch in dataloader:
        loss = train_step(model, batch, optimizer, loss_fn)
        total_loss += loss
        num_batches += 1
    
    avg_loss = total_loss / max(num_batches, 1)
    
    # Validation
    if val_dataloader:
        val_metrics = validate(model, val_dataloader, loss_fn, task_type)
        print(f"Epoch {epoch}: train_loss = {avg_loss:.4f}, ", end="")
        print_metrics(val_metrics, prefix="val_")
    else:
        print(f"Epoch {epoch}: loss = {avg_loss:.4f}")
    
    return avg_loss


def train(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    num_epochs: int,
    val_dataloader=None,
    task_type: str = "node_classification",
) -> None:
    """Full training loop.
    
    Args:
        model: HTGformer model
        dataloader: Training data iterable
        optimizer: Optimizer instance
        loss_fn: Loss function
        num_epochs: Number of epochs to train
        val_dataloader: Optional validation data
        task_type: Task type for validation metrics
    """
    for epoch in range(1, num_epochs + 1):
        train_epoch(
            model, dataloader, optimizer, loss_fn, epoch,
            val_dataloader=val_dataloader,
            task_type=task_type
        )
