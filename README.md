# Taller 04 — Variantes de la Arquitectura Transformer (BERT, GPT-2, ViT) y Fine-Tuning Controlado

Guía 08 de Inteligencia Artificial (SIS070) — Unidad III.

## Notebook principal
[`unidad-3-transformers/Taller04_Arquitectura_Transformer.ipynb`](unidad-3-transformers/Taller04_Arquitectura_Transformer.ipynb) — las 5 celdas ejecutadas secuencialmente ([1] a [5]), sin errores, con outputs conservados.

## Entorno de ejecución
La guía sugiere Google Colaboratory con GPU T4. Este taller se ejecutó en el entorno local del estudiante (VS Code + Jupyter), con autorización explícita del docente para usar el equipo propio en lugar de Colab, usando una GPU NVIDIA GeForce RTX 3060 Ti (8 GB VRAM).

- Entorno virtual: `.venv` (Python 3.10)
- `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124` (soporte CUDA)
- Dependencias completas en [`requirements.txt`](requirements.txt)

---

## Cobertura de la Rúbrica de Calificación (20 puntos)

### 1. Ejecución Completa en Colab y GitHub (5 pts)
Las 5 celdas se ejecutaron secuencialmente en GPU (local, con autorización docente) sin errores, conservando todos los outputs, y el notebook está publicado en este repositorio público de GitHub con enlace funcional.

![Celda 1 - Verificación de GPU](capturas/01_titulo_y_celda1_gpu.png)

### 2. Comparativa de Variantes — Sección 1 (5 pts)
Se ejecutó la Celda 2 y se completó la tabla comparativa de BERT (BETO), GPT-2 y ViT con capas/cabezas reales impresas, casos de uso industriales y el cálculo de parches de ViT (224/16=14 → 14×14=196 parches).

![Predicción ViT y análisis Sección 1](capturas/02_vit_prediccion_y_analisis_s1.png)

### 3. Ejecución del Experimento Base — Sección 2 (5 pts)
Se ejecutó la Celda 3 **sin alterar ningún parámetro** sobre `fancyzhx/ag_news` (1200 train / 300 test, `seed=42`), registrando con precisión las métricas base: Training/Validation Loss por época, Accuracy, tiempo y VRAM.

![Celda 3 - código base (NO MODIFICAR)](capturas/03_celda3_codigo_base_no_modificar.png)

![Resultados base y análisis Sección 2](capturas/04_resultados_base_y_analisis_s2.png)

**Resultado real:** Val. Loss = 0.4679 | Accuracy = 86.33% | Tiempo = 9.42 s | VRAM = 2128.2 MB

### 4. Cambios Controlados y Análisis Técnico — Sección 3 (5 pts)
Se ejecutaron las Celdas 4 (learning_rate=5e-3) y 5 (max_length=256, epochs=4), se construyó la tabla comparativa de los 3 experimentos y se explicó con rigor técnico el olvido catastrófico (LR extremo), el sobreajuste y el costo O(n²) de la atención (secuencia más larga), alternativas PEFT/LoRA y 2 riesgos éticos/legales citando la Ley N.° 29733.

![Experimento 1 - colapso por LR extremo](capturas/05_resultados_experimento1_colapso.png)

![Experimento 2 - 4 épocas, secuencia de 256 tokens](capturas/06_resultados_experimento2_4epocas.png)

![Análisis final Sección 3 - tabla comparativa de los 3 experimentos](capturas/07_analisis_final_seccion3.png)

**Tabla comparativa real de los 3 experimentos:**

| Experimento | learning_rate | max_length | epochs | Training Loss final | Val. Loss final | Accuracy | Tiempo (s) | VRAM máx. (MB) |
|---|---|---|---|---|---|---|---|---|
| Base | 2e-5 | 128 | 2 | 0.3853 | 0.4679 | 86.33% | 9.42 | 2128.2 |
| Exp. 1 (LR extremo) | 5e-3 | 128 | 2 | 1.3863 | 1.3862 | 24.67% | 8.82 | 2131.3 |
| Exp. 2 (secuencia larga + más épocas) | 2e-5 | 256 | 4 | 0.2074 | 0.4418 | 87.33% | 25.82 | 2522.9 |

---

## Contenido del notebook
- **Sección 1:** Inspección y comparación de BERT (BETO, Encoder-only), GPT-2 (Decoder-only) y ViT (Vision Transformer).
- **Sección 2:** Fine-tuning base de `distilbert-base-uncased` sobre `fancyzhx/ag_news` (1200 train / 300 test, seed=42).
- **Sección 3:** Dos experimentos controlados (tasa de aprendizaje extrema y secuencia/épocas mayores) con análisis comparativo, consideraciones de PEFT/LoRA y riesgos éticos/legales (Ley N.° 29733).

Todas las capturas de pantalla del notebook ejecutado están en [`capturas/`](capturas).
