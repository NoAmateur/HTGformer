"""Prompt templates for LLM-based node type encoding."""

from typing import List


def build_node_type_prompt(
    node_type: str,
    relations: List[str],
) -> str:
    """Build prompt for node type encoding.
    
    Args:
        node_type: Name of the node type (e.g., 'author', 'paper')
        relations: List of relation descriptions involving this node type
        
    Returns:
        Formatted prompt string
    """
    relations_str = ", ".join(relations) if relations else "none"
    
    prompt = (
        f"Describe the semantic meaning of a '{node_type}' node "
        f"in a heterogeneous graph. "
        f"This node type participates in the following relations: {relations_str}. "
        f"Provide a concise embedding-friendly description."
    )
    
    return prompt


