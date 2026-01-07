"""Evaluation metrics for HTGformer.

Based on paper Table 2:
- Link Prediction: AUC, AP (Average Precision)
- Node Classification: Macro-F1, Recall
- Node Regression: MAE
"""

from typing import Dict
import torch
import torch.nn.functional as F


def compute_auc(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute Area Under ROC Curve for binary classification.
    
    Args:
        predictions: Model predictions (logits or probabilities)
        labels: Binary ground truth labels (0 or 1)
        
    Returns:
        AUC score
    """
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    preds = torch.sigmoid(predictions).detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    
    return roc_auc_score(labels, preds)


def compute_ap(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute Average Precision for binary classification.
    
    Args:
        predictions: Model predictions (logits or probabilities)
        labels: Binary ground truth labels (0 or 1)
        
    Returns:
        AP score
    """
    try:
        from sklearn.metrics import average_precision_score
    except ImportError:
        raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    preds = torch.sigmoid(predictions).detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    
    return average_precision_score(labels, preds)


def compute_macro_f1(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute Macro-F1 score for multi-class classification.
    
    Args:
        predictions: Model predictions (logits, shape: [N, num_classes])
        labels: Ground truth labels (shape: [N])
        
    Returns:
        Macro-F1 score
    """
    try:
        from sklearn.metrics import f1_score
    except ImportError:
        raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    preds = predictions.argmax(dim=-1).detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    
    return f1_score(labels, preds, average='macro')


def compute_recall(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute Recall for multi-class classification.
    
    Args:
        predictions: Model predictions (logits, shape: [N, num_classes])
        labels: Ground truth labels (shape: [N])
        
    Returns:
        Macro Recall score
    """
    try:
        from sklearn.metrics import recall_score
    except ImportError:
        raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    preds = predictions.argmax(dim=-1).detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    
    return recall_score(labels, preds, average='macro')


def compute_mae(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute Mean Absolute Error for regression.
    
    Args:
        predictions: Model predictions
        labels: Ground truth values
        
    Returns:
        MAE score
    """
    return F.l1_loss(predictions, labels).item()


def compute_accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute accuracy for classification.
    
    Args:
        predictions: Model predictions (logits)
        labels: Ground truth labels
        
    Returns:
        Accuracy score
    """
    preds = predictions.argmax(dim=-1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total


def evaluate(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    task_type: str,
) -> Dict[str, float]:
    """Evaluate predictions based on task type.
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        task_type: One of 'link_prediction', 'node_classification', 'node_regression'
        
    Returns:
        Dictionary of metric name -> score
    """
    metrics = {}
    
    if task_type == "link_prediction":
        metrics["auc"] = compute_auc(predictions, labels)
        metrics["ap"] = compute_ap(predictions, labels)
        
    elif task_type == "node_classification":
        metrics["macro_f1"] = compute_macro_f1(predictions, labels)
        metrics["recall"] = compute_recall(predictions, labels)
        metrics["accuracy"] = compute_accuracy(predictions, labels)
        
    elif task_type == "node_regression":
        metrics["mae"] = compute_mae(predictions, labels)
        
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    
    return metrics


def print_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    """Pretty print evaluation metrics.
    
    Args:
        metrics: Dictionary of metric name -> score
        prefix: Optional prefix string
    """
    parts = [f"{k}: {v:.4f}" for k, v in metrics.items()]
    print(f"{prefix}{', '.join(parts)}")

