"""LLM encoder for node type embeddings.

Based on HTGformer paper (SIGIR 2025):
- Uses LLM to encode node type semantic information
- Extracts last hidden layer vectors as semantic embeddings
- Supports local LLM models: LLaMA3, Qwen, etc.

Paper requirement: LLaMA3 or equivalent (Qwen2.5-3B/7B)
"""

from pathlib import Path
from typing import Dict, List
import torch

from .prompts import build_node_type_prompt


# Default model path (Qwen2.5-3B-Instruct)
DEFAULT_MODEL_PATH = "/home/lhb/.cache/modelscope/hub/models/Qwen/Qwen2.5-3B-Instruct"


class LocalLLMEncoder:
    """Local LLM encoder using transformers.
    
    Extracts embeddings from the last hidden layer of LLM.
    This is the paper-compliant implementation using LLaMA3/Qwen.
    
    Supported models:
    - LLaMA3-8B (paper default)
    - Qwen2.5-3B/7B (equivalent performance)
    - Any HuggingFace compatible model
    """
    
    def __init__(
        self, 
        model_path: str = DEFAULT_MODEL_PATH,
        embedding_dim: int = 128,
        device: str = "cuda:0",
        torch_dtype: str = "float16",
    ):
        """Initialize local LLM encoder.
        
        Args:
            model_path: Path to local model or HuggingFace model name
            embedding_dim: Target embedding dimension (will project if different)
            device: Device to run model on ('cuda' or 'cpu')
            torch_dtype: Data type for model weights ('float16', 'bfloat16', 'float32')
        """
        try:
            from transformers import AutoTokenizer, AutoModel
        except ImportError:
            raise ImportError(
                "transformers not found. Please install:\n"
                "pip install torch>=2.1.0 transformers>=4.40.0"
            )
        
        print(f"Loading LLM from {model_path}...")
        
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        dtype = dtype_map.get(torch_dtype, torch.float16)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True
        )
        
        # Load model
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()
        
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self.hidden_dim = self.model.config.hidden_size
        
        # Projection layer if dimensions don't match
        if self.hidden_dim != embedding_dim:
            self.projection = torch.nn.Linear(
                self.hidden_dim, embedding_dim
            ).to(device).to(dtype)
            torch.nn.init.xavier_uniform_(self.projection.weight)
            print(f"  Added projection: {self.hidden_dim} -> {embedding_dim}")
        else:
            self.projection = None
        
        print(f"  Model loaded successfully")
        print(f"  Hidden dim: {self.hidden_dim}")
        print(f"  Output dim: {embedding_dim}")
    
    def encode(self, prompt: str) -> torch.Tensor:
        """Encode prompt text into semantic embedding vector.
        
        按照 HTGformer 论文要求：使用 LLM 的【倒数第二层】隐藏状态。
        
        Args:
            prompt: Text description of node type
            
        Returns:
            Normalized embedding vector of shape (embedding_dim,)
        """
        # Tokenize input
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Extract hidden states from second-to-last layer (论文要求)
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            
            # hidden_states 是 tuple: (embedding, layer1, layer2, ..., last_layer)
            # 复现协议要求使用 final hidden layer
            all_hidden_states = outputs.hidden_states
            hidden_states = all_hidden_states[-1]  # (1, seq_len, hidden_dim)
            
            attention_mask = inputs['attention_mask']
            
            # Mean pooling over sequence length (excluding padding)
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            embedding = (sum_embeddings / sum_mask).squeeze(0)  # (hidden_dim,)
            
            # Project to target dimension if needed
            if self.projection is not None:
                embedding = self.projection(embedding.to(self.dtype))
        
        # Normalize and return on CPU as float32
        embedding = embedding.float()
        embedding = embedding / embedding.norm()
        return embedding.cpu()


def get_or_create_type_embeddings(
    node_types: List[str],
    relation_info: Dict[str, List[str]],
    cache_path: str,
    embedding_dim: int = 128,
    model_path: str = DEFAULT_MODEL_PATH,
    force_recreate: bool = False,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """Get cached node type embeddings or create new ones using LLM.
    
    This function follows the HTGformer paper's approach:
    1. Generate text prompt for each node type
    2. Pass through LLM to get semantic representation
    3. Extract last hidden layer as embedding
    4. Cache for reuse during training
    
    Args:
        node_types: List of node type names (e.g., ['paper', 'author'])
        relation_info: Dict of {node_type: [relation descriptions]}
        cache_path: Path to cache file for embeddings
        embedding_dim: Output embedding dimension
        model_path: Path to local LLM model
        force_recreate: If True, regenerate even if cache exists
        device: Device for LLM inference
        
    Returns:
        Dict of {node_type: embedding tensor}
    """
    cache_path = Path(cache_path)
    
    # Try to load from cache
    if cache_path.exists() and not force_recreate:
        print(f"Loading cached LLM embeddings from {cache_path}")
        embeddings = torch.load(cache_path)
        print(f"  Loaded {len(embeddings)} node type embeddings")
        return embeddings
    
    # Create new embeddings using local LLM
    print(f"Creating node type embeddings using local LLM...")
    print(f"  Model: {model_path}")
    
    encoder = LocalLLMEncoder(
        model_path=model_path,
        embedding_dim=embedding_dim,
        device=device,
    )
    
    embeddings = {}
    for ntype in node_types:
        relations = relation_info.get(ntype, [])
        prompt = build_node_type_prompt(ntype, relations)
        print(f"  Encoding '{ntype}'...")
        embeddings[ntype] = encoder.encode(prompt)
    
    # Save to cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, cache_path)
    print(f"Saved embeddings to {cache_path}")
    
    # Free GPU memory
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return embeddings
