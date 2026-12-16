Put the converted chapter model here before starting Docker Compose.

Expected default filename: `chapter-q4_k_m.gguf`.

The model is deliberately excluded from Git and Docker build contexts. Compose mounts
this directory read-only into the llama.cpp container at `/models`.
