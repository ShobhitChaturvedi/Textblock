
import os
import sys
import time

def log(msg):
    with open('diagnostic_log.txt', 'a') as f:
        f.write(f"[{time.ctime()}] {msg}\n")
    print(msg)

log("Starting diagnostic...")
log(f"Python version: {sys.version}")
log(f"Current working directory: {os.getcwd()}")

try:
    import torch
    log(f"Torch version: {torch.version.__version__}")
    log(f"CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    log(f"Failed to import torch: {e}")

try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
    log("Successfully imported sentence-transformers")
    
    log("Loading Bi-Encoder (all-mpnet-base-v2)...")
    model = SentenceTransformer('all-mpnet-base-v2')
    log("Bi-Encoder loaded.")
    
    log("Loading Cross-Encoder (cross-encoder/ms-marco-MiniLM-L-6-v2)...")
    cross_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    log("Cross-Encoder loaded.")
except Exception as e:
    log(f"Failed to load sentence-transformers: {e}")

log("Diagnostic complete.")
