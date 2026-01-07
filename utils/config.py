"""Configuration schema and validation."""

REQUIRED_FIELDS = ["dataset", "time_steps", "hidden_dim", "task_type"]


def validate_config(config: dict) -> dict:
    """Validate configuration has all required fields.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Validated configuration dictionary
        
    Raises:
        ValueError: If required fields are missing
    """
    missing = [f for f in REQUIRED_FIELDS if f not in config]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")
    return config

