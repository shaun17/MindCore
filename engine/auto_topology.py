"""
auto_topology.py — Synapse Matrix Auto-Topology Builder
Biomimetic Mind Engine

Purpose:
Generate natural language descriptions for Layer 1 (sensor) and Layer 2 (impulse) nodes,
obtain text embeddings, then compute cosine similarity between them.
The resulting similarity matrix serves as synapse weights for the fully-connected layer,
enabling "neural network connections without hardcoding".

Examples:
"sleep_deprived" and "impulse_sleep" have high similarity → strong connection;
"is_raining" may produce moderate connection with "impulse_withdraw".
"""

import os
import json
import numpy as np

# Supports mock mode to avoid hard dependency on external APIs
try:
    from sentence_transformers import SentenceTransformer
    HAS_LOCAL_MODEL = True
except ImportError:
    HAS_LOCAL_MODEL = False

from engine.config import DATA_DIR, TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES
from engine.layer1_sensors import ALL_KEYS as LAYER1_KEYS
from engine.layer2_impulses import IMPULSE_NAMES as LAYER2_KEYS

SYNAPSE_MATRIX_PATH = os.path.join(DATA_DIR, "Synapse_Matrix.npy")

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    dot_product = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot_product / (norm1 * norm2))

class AutoTopologyBuilder:
    def __init__(self):
        self.use_mock = not HAS_LOCAL_MODEL
        
        if not self.use_mock:
            print("[AutoTopology] Loading lightweight local NLP model (all-MiniLM-L6-v2)...")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            print("[AutoTopology] Local model loaded successfully. No network or API fees required.")
        else:
            print("[AutoTopology] WARNING: sentence-transformers not installed. Falling back to pseudo-random hash wiring (Mock Embeddings).")
            
    def get_embeddings_batch(self, texts: list) -> list:
        """Batch-compute embedding vectors for texts."""
        if self.use_mock:
            # Generate random vectors, but use hash-based seed for consistency per word
            embeddings = []
            for t in texts:
                np.random.seed(abs(hash(t)) % (2**32))
                embeddings.append(np.random.randn(384))
            return embeddings
            
        print(f"[AutoTopology] Batch embedding locally: {len(texts)}  texts...")
        embeddings = self.model.encode(texts)
        return embeddings

    def generate_descriptions(self) -> tuple:
        """Generate natural language descriptions (prompts) for all nodes."""
        # Last nodes) for ignored_long_time continuous pressure supplement, or for padding to 50.
        # Ensure L1 count matches config
        l1_descriptions = []
        for key in LAYER1_KEYS:
            # Strip prefix and underscores to use as natural language text
            desc = key.replace("is_", "").replace("_", " ")
            l1_descriptions.append(f"The person is experiencing {desc}")
            
        # Pad to match configured node count
        while len(l1_descriptions) < TOTAL_LAYER1_NODES:
            l1_descriptions.append("The person feeling general need pressure and loneliness")

        l2_descriptions = []
        for key in LAYER2_KEYS:
            desc = key.replace("impulse_", "").replace("_", " ")
            l2_descriptions.append(f"The urge and impulse to {desc}")

        return l1_descriptions, l2_descriptions

    def build_matrix(self, threshold: float = 0.25) -> np.ndarray:
        """
        Build synapse weight matrix.
        
        Args:
            threshold: Similarity threshold; synapses below this are zeroed out for sparsification.
        """
        print("[AutoTopology] Building synapse connection matrix...")
        l1_desc, l2_desc = self.generate_descriptions()
        
        print(f"[AutoTopology] Extracting Layer 1 sensor node embeddings ({len(l1_desc)}  nodes)...")
        l1_embeddings = self.get_embeddings_batch(l1_desc)
        
        print(f"[AutoTopology] Extracting Layer 2 impulse node embeddings ({len(l2_desc)}  nodes)...")
        l2_embeddings = self.get_embeddings_batch(l2_desc)
        
        matrix = np.zeros((TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES), dtype=np.float64)
        print("[AutoTopology] Computing cosine similarity and weaving connections...")
        for i in range(TOTAL_LAYER1_NODES):
            for j in range(TOTAL_LAYER2_NODES):
                sim = cosine_similarity(l1_embeddings[i], l2_embeddings[j])
                # Keep only positive correlations above threshold (sparsification)
                if sim > threshold:
                    # Exponential amplification: make strong connections stronger
                    matrix[i, j] = (sim - threshold) ** 0.5
                else:
                    matrix[i, j] = 0.0
                    
        # Normalize: constrain total weight to reasonable range for LIF model
        matrix = matrix / (np.max(matrix) + 1e-8) * 2.0  # Max synapse weight = 2.0
        
        print(f"[AutoTopology] Matrix built! Sparsity (non-zero elements): {np.sum(matrix > 0)} / {matrix.size}")
        return matrix

    def save_matrix(self, matrix: np.ndarray, path: str = SYNAPSE_MATRIX_PATH):
        np.save(path, matrix)
        print(f"[AutoTopology] Synapse matrix saved to {path}")

if __name__ == "__main__":
    builder = AutoTopologyBuilder()
    matrix = builder.build_matrix()
    builder.save_matrix(matrix)
