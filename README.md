# Taller 04 — Variantes de la Arquitectura Transformer (BERT, GPT-2, ViT) y Fine-Tuning Controlado

Guía 08 de Inteligencia Artificial (SIS070) — Unidad III.

## Notebook principal
[`unidad-3-transformers/Taller04_Arquitectura_Transformer.ipynb`](unidad-3-transformers/Taller04_Arquitectura_Transformer.ipynb)

## Entorno de ejecución
La guía sugiere Google Colaboratory con GPU T4. Este taller se ejecutó en el entorno local del estudiante (VS Code + Jupyter), con autorización explícita del docente para usar el equipo propio en lugar de Colab, usando una GPU NVIDIA GeForce RTX 3060 Ti (8 GB VRAM).

- Entorno virtual: `.venv` (Python 3.10)
- `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124` (soporte CUDA)
- Dependencias completas en [`requirements.txt`](requirements.txt)

## Contenido
- **Sección 1:** Inspección y comparación de BERT (BETO, Encoder-only), GPT-2 (Decoder-only) y ViT (Vision Transformer).
- **Sección 2:** Fine-tuning base de `distilbert-base-uncased` sobre `fancyzhx/ag_news` (1200 train / 300 test, seed=42).
- **Sección 3:** Dos experimentos controlados (tasa de aprendizaje extrema y secuencia/épocas mayores) con análisis comparativo, consideraciones de PEFT/LoRA y riesgos éticos/legales (Ley N.° 29733).

Capturas de pantalla del notebook ejecutado en [`capturas/`](capturas).
