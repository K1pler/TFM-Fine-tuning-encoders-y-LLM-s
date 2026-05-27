# TFM — Clasificación de noticias en español mediante fine-tuning de encoders, LLMs y generación de resúmenes

# Codigo disponibles en https://github.com/K1pler/TFM-Fine-tuning-encoders-y-LLM-s

Repositorio con el **código reproducible** del Trabajo Fin de Máster *Clasificación de noticias en español mediante fine-tuning de encoders, LLMs y generación de resúmenes*.

Aquí está la parte ejecutable: notebooks de preparación de datos, entrenamiento de encoders y evaluación de modelos generativos. La memoria en LaTeX vive en `TFM ROLAND limpio/` y no forma parte de este README.

---

## Qué hace el proyecto

1. **Preparar un corpus** de noticias en español (depuración, filtro de idioma, calidad de resúmenes, balanceo por tema).
2. **Clasificar** noticias en **7 categorías** con dos enfoques:
   - **Encoders** (BETO, BERTIN, DistilBETO) con *fine-tuning* supervisado.
   - **LLM** en *zero-shot* y *few-shot* sin reentrenar pesos.
3. **Generar resúmenes** con los mismos LLM y evaluarlos con ROUGE y BERTScore frente al resumen editorial de referencia.

Taxonomía de clases: `cultura`, `deportes`, `economía`, `españa`, `estilo_de_vida`, `internacional`, `tecnología`.

---

## Estructura del repositorio (código)

```
.
├── notebooks/
│   ├── EDA/
│   │   ├── 01_preparacion_corpus_dataset.ipynb    # Corpus en bruto → chunks depurados
│   │   └── 02_obtener_calidad_articulos.ipynb     # Filtros de calidad + JSONL balanceado
│   └── clasificacion/
│       ├── Unificado_trials.ipynb                 # LLM: clasificación + resúmenes (6 modelos)
│       ├── 04_BETO _clasificacion_topicos.ipynb   # Fine-tuning BETO (2 variantes de entrada)
│       ├── 04_BERTIN _clasificacion_topicos.ipynb # Fine-tuning BERTIN
│       └── 04_DistilBETO _triple_campos_artifacts.ipynb  # Fine-tuning DistilBETO
├── requirements.txt
└── .env.example          # Plantilla de variables (crear .env a partir de ella)
```

Los **datos** (`data/`), la **caché de Hugging Face** y los **artefactos pesados** (checkpoints, CSV, gráficos) no se versionan en git. Se configuran por rutas locales o variables de entorno.

---

## Requisitos

- Python 3.10+ (recomendado)
- GPU NVIDIA con suficiente VRAM para cargar LLM de 3B–4B (cuantización vía `bitsandbytes` en el flujo unificado)
- [MiKTeX](https://miktex.org/) solo si compilas la memoria LaTeX (fuera del alcance de este README)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
```

Dependencias principales: `pandas`, `torch`, `transformers`, `datasets`, `scikit-learn`, `rouge-score`, `bert-score`, `sentence-transformers`, `jupyter`.

---

## Configuración

### Datos de entrada

Coloca el corpus original en:

```
data/raw/roland.jsonl
```

(ruta relativa a la raíz del repositorio, como esperan los notebooks de EDA).

### Variables de entorno

Crea un archivo `.env` en la raíz del repo (no se sube a git). Ejemplo:

```env
# Token de Hugging Face (modelos con acceso restringido)
HUGGINGFACE_HUB_TOKEN=hf_...

# Rutas absolutas recomendadas (evitan llenar el disco del repo)
TFM_ARTIFACTS_ROOT=D:/tfm_artifacts
TFM_HF_CACHE_ROOT=D:/tfm_hf_cache
```

| Variable | Uso |
|----------|-----|
| `HUGGINGFACE_HUB_TOKEN` | Descarga de modelos en Hugging Face (Llama, Gemma, etc.) |
| `TFM_ARTIFACTS_ROOT` | Salidas de `Unificado_trials` y checkpoints de encoders |
| `TFM_HF_CACHE_ROOT` | Caché local de modelos HF (opcional, fuera del repo) |

Si no defines las rutas `TFM_*`, los notebooks intentan resolver rutas relativas al directorio del proyecto.

---

## Flujo de ejecución recomendado

Ejecutar los notebooks **en este orden** desde la raíz del repo (kernel con el venv activado):

| Paso | Notebook | Salida principal |
|------|----------|------------------|
| 1 | `notebooks/EDA/01_preparacion_corpus_dataset.ipynb` | `data/raw/processed_chunks/` |
| 2 | `notebooks/EDA/02_obtener_calidad_articulos.ipynb` | `data/raw/good_summary/good_summaries_balanced.jsonl` |
| 3 | `notebooks/clasificacion/04_BETO _clasificacion_topicos.ipynb` | Checkpoints y métricas BETO |
| 4 | `notebooks/clasificacion/04_BERTIN _clasificacion_topicos.ipynb` | Checkpoints y métricas BERTIN |
| 5 | `notebooks/clasificacion/04_DistilBETO _triple_campos_artifacts.ipynb` | Checkpoints y métricas DistilBETO |
| 6 | `notebooks/clasificacion/Unificado_trials.ipynb` | Resultados LLM por trial y modelo |

Los tres notebooks de encoders son independientes entre sí; el orden 3–5 es interchangeable.

---

## Notebook unificado de LLM (`Unificado_trials.ipynb`)

Centraliza la evaluación de **seis modelos generativos** con el mismo protocolo:

| Alias | Modelo en Hugging Face |
|-------|------------------------|
| Gemma-4-E2B | `google/gemma-4-E2B-it` |
| Qwen3-4B-Instruct-2507 | `Qwen/Qwen3-4B-Instruct-2507` |
| Phi-4-mini-instruct | `microsoft/Phi-4-mini-instruct` |
| Llama-3.2-3B-Instruct | `meta-llama/Llama-3.2-3B-Instruct` |
| LFM2.5-1.2B | `LiquidAI/LFM2.5-1.2B-Instruct` |
| SmolLM3-3B | `HuggingFaceTB/SmolLM3-3B` |

**Clasificación**

- Entrada: título + resumen (resumen truncado a 1024 tokens).
- Estrategias: *zero-shot* y *few-shot* (un ejemplo fijo por tema en few-shot).
- **2 trials** estratificados de **70 noticias** (10 por tema), sin solapamiento dentro de cada trial.

**Resúmenes**

- Entrada: título + cuerpo (cuerpo truncado a 8192 tokens).
- Mismo subconjunto del **trial 0** para todos los modelos.
- Métricas: ROUGE-1, ROUGE-L, BERTScore (12 capas, modelo `dccuchile/bert-base-spanish-wwm-cased` en CPU).

**Salidas** (bajo `TFM_ARTIFACTS_ROOT/unificado_trials/`):

```
unificado_trials/
├── trial_00/<modelo>/...
├── trial_01/<modelo>/...
├── eval_manifest_trial_00.jsonl
├── eval_manifest_trial_01.jsonl
└── comparativa_6_modelos_mean_std.csv
```

La ejecución es tolerante a fallos: un error en una noticia o trial no detiene el resto. Puede reanudarse si ya existen resultados en disco (ver documentación interna del notebook).

---

## Notebooks de encoders (BETO, BERTIN, DistilBETO)

Cada notebook entrena el mismo esquema supervisado sobre el JSONL balanceado:

- Partición estratificada **80 % / 10 % / 10 %** (semilla 42).
- Dos variantes de entrada:
  - **Título + resumen** (secuencia corta, p. ej. 128 tokens).
  - **Título + cuerpo** (secuencia larga, p. ej. 384 tokens).
- Búsqueda en rejilla de hiperparámetros (learning rate, weight decay, épocas, warmup).
- *Early stopping* y selección del mejor punto por **F1 macro** en validación.

Los mejores pesos y CSV de la rejilla se guardan bajo rutas configuradas en cada notebook (habitualmente dentro de `TFM_ARTIFACTS_ROOT`).

## Reproducibilidad y buenas prácticas

- Fijar semillas donde el notebook lo indica (`random`, `numpy`, `torch`).
- No versionar `.env`, datos en bruto, PDFs ni artefactos de compilación LaTeX (ver `.gitignore`).
- Para repetir evaluaciones LLM desde cero: borrar `TFM_ARTIFACTS_ROOT/unificado_trials/` o desactivar la carga de resultados previos en `Unificado_trials.ipynb`.
- Los notebooks asumen ejecutarse con el directorio de trabajo en `notebooks/<subcarpeta>/`; las rutas `BASE_DIR` suben dos niveles hasta la raíz del repo.

---

## Autor

Roland Kepler Astudillo Cueva — Máster en Tecnologías de Análisis de Datos Masivos: Big Data (Universidad de Murcia).
