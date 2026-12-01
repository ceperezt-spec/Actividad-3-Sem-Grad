# Proyecto MLOps – Semana 2: Pipeline automatizado y calidad de datos

**Seminario de Grado A2** – Calidad, integración y gobernanza de datos en un entorno distribuido.
**Autor:** Cesar Andres Perez Tierradentro · **Fecha:** 01/11/2026

Pipeline reproducible que valida datos de entrada (sin librerías externas), ejecuta pruebas y entrena un
`RandomForestClassifier` sobre el dataset **Iris**, registrando todo en **MLflow**. Todo se ejecuta con **un solo comando**.

## 1. Estructura del repositorio

```
├── pipeline.py          # Orquestador multiplataforma (validar → probar → entrenar)
├── Makefile             # Alternativa: `make all`
├── data_validation.py   # Validación de tipos, nulos y rangos (solo stdlib)
├── data_contract.json   # Contrato de datos oficial (esquema + ejemplo válido e inválido)
├── train.py             # Entrenamiento + validación del modelo + logging en MLflow
├── app.py               # API FastAPI: /health, /predict, /model-info (+ logs estructurados)
├── Dockerfile           # Imagen de la API (y del servidor MLflow)
├── docker-compose.yml   # Orquesta api + mlflow
├── test_api.py          # 10 peticiones de prueba a la API con tiempos de respuesta
├── tests/               # pytest: validación de datos y esquema Pydantic
├── .env.example         # Plantilla para el RUN_ID
├── requirements.txt     # Dependencias de desarrollo (incluye requirements-api.txt)
├── requirements-api.txt # Dependencias de la API, con versiones fijadas
└── README.md
```

## 2. Requisitos previos

| Requisito | Versión |
|-----------|---------|
| Python | 3.9 o superior |
| Git | cualquiera |
| make (opcional) | solo si usas el Makefile; en Windows usa `python pipeline.py` |

## 3. Reproducción desde cero

```bash
# 1. Clonar
git clone <URL_DEL_REPOSITORIO>
cd <NOMBRE_DEL_REPOSITORIO>

# 2. Crear y activar entorno virtual
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
.venv\Scripts\activate             # Windows (PowerShell/CMD)

# 3. Instalar dependencias
pip install -r requirements.txt    # o: make install

# 4. Ejecutar TODO el pipeline con un solo comando
python pipeline.py                 # o: make all
```

Parámetros opcionales de entrenamiento (se pasan al final):

```bash
python pipeline.py --n_estimators 200 --max_depth 5 --run_name prueba_1
```

### Qué hace el pipeline

| Paso | Acción | Falla si… |
|------|--------|-----------|
| 1 | `data_validation.py`: valida las 150 filas de Iris contra el contrato | hay tipos incorrectos, nulos o valores fuera de rango |
| 2 | `data_validation.py --examples`: comprueba que el ejemplo válido pasa y el inválido es rechazado | el validador no se comporta como el contrato indica |
| 3 | `pytest tests/` | alguna prueba falla |
| 4 | `train.py`: valida datos, entrena, registra en MLflow y comprueba el umbral de calidad | `accuracy` en test < `--min_accuracy` (0.8 por defecto) |

Si un paso falla, el pipeline se detiene con código de salida 1.

### Comandos individuales (Makefile)

```bash
make validate-data     # solo validación de datos
make test              # solo pruebas
make train ARGS="--n_estimators 200"
```

## 4. Validación de datos

`data_validation.py` usa únicamente la biblioteca estándar y verifica, según `data_contract.json`:

1. **Tipos correctos** (`float`; se rechazan `str`, `bool`, listas).
2. **Ausencia de nulos** (`None` y `NaN`).
3. **Rangos lógicos** por variable (también rechaza `inf`) y campos faltantes o no definidos.

```bash
python data_validation.py                                  # dataset completo
python data_validation.py --examples                       # ejemplos del contrato
python data_validation.py --input '{"sepal_length_cm":5.1,"sepal_width_cm":3.5,"petal_length_cm":1.4,"petal_width_cm":0.2}'
```

## 5. Contrato de datos (`data_contract.json`)

| Variable | Tipo | Nulo | Rango |
|----------|------|------|-------|
| `sepal_length_cm` | float | No | 4.0 – 8.0 |
| `sepal_width_cm` | float | No | 1.5 – 5.0 |
| `petal_length_cm` | float | No | 0.5 – 7.5 |
| `petal_width_cm` | float | No | 0.0 – 3.0 |

Salida: `prediction` ∈ {0: setosa, 1: versicolor, 2: virginica}. El archivo incluye `examples.valid_input`,
`examples.invalid_input` y los errores esperados para este último. Cualquier cambio al esquema debe incrementar `version`.

## 6. Resultados en MLflow

La base local es `mlflow.db` (se crea sola con SQLite). Para visualizar las corridas:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# abrir http://127.0.0.1:5000  → experimento "Proyecto_Final_Grado"
```

Métricas registradas: `train_accuracy`, `accuracy`, `gap`, `cv_mean`, `cv_std`; además el modelo y el contrato como artefactos.

## 7. Solución de problemas

- **`ModuleNotFoundError: data_validation`**: ejecuta los comandos desde la raíz del repositorio.
- **`make` no existe en Windows**: usa `python pipeline.py` (equivalente).
- **Error de `skops_trusted_types`** al guardar el modelo: actualiza MLflow (`pip install -U mlflow`).

---

# Semanas 3 y 4: API de inferencia y despliegue con Docker

## 8. Arquitectura

```
 [train.py] --registra run + modelo--> [mlflow :5000] <--carga runs:/RUN_ID/iris_model-- [api :8000]
                                            ▲                                                ▲
                                     navegador (UI)                              curl / Swagger (/docs)
```

Ambos servicios usan la misma imagen (`Dockerfile`). El servidor MLflow guarda base de datos y artefactos en el volumen
`mlflow-data` y los sirve por HTTP (`--serve-artifacts`), por lo que la API no necesita acceder a archivos de tu PC.

## 9. Despliegue con Docker (requiere Docker Desktop en ejecución)

```bash
# 1. Levantar MLflow
docker compose up -d --build mlflow

# 2. Entrenar registrando en ese servidor (desde tu venv activo)
#    PowerShell:
$env:MLFLOW_TRACKING_URI="http://localhost:5000"; python train.py --run_name docker_v1
#    CMD:   set MLFLOW_TRACKING_URI=http://localhost:5000 && python train.py --run_name docker_v1
#    Linux/macOS: MLFLOW_TRACKING_URI=http://localhost:5000 python train.py --run_name docker_v1
#    → copia el "Run ID: ..." que imprime

# 3. Guardar el RUN_ID
copy .env.example .env             # (Linux/macOS: cp .env.example .env)
#    edita .env y reemplaza PEGA_AQUI_TU_RUN_ID por el Run ID real

# 4. Desplegar todo el ecosistema
docker compose up -d --build

# 5. Verificar
docker compose ps
docker compose logs -f api
```

| Servicio | URL |
|----------|-----|
| Swagger UI de la API | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |

Para apagar: `docker compose down` (conserva los datos; `docker compose down -v` borra el volumen).
Si cambias de modelo, edita `RUN_ID` en `.env` y ejecuta `docker compose up -d --force-recreate api`.

## 10. Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/health` | Estado de la API; `online` si el modelo cargó, `degraded` si no |
| POST | `/predict` | Predicción; entrada validada con el contrato (422 si es inválida) |
| GET | `/model-info` | RUN_ID, accuracy, fecha de entrenamiento, parámetros y versión del contrato |

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"sepal_length_cm":5.1,"sepal_width_cm":3.5,"petal_length_cm":1.4,"petal_width_cm":0.2}'
curl http://localhost:8000/model-info
```

> En PowerShell usa `curl.exe` y comillas simples externas, o ejecuta `python test_api.py`.

Respuesta de `/predict`:
```json
{"prediction":"setosa","class_id":0,"probabilities":{"setosa":1.0,"versicolor":0.0,"virginica":0.0},
 "model_run_id":"<RUN_ID>","model_version":"iris_rf_<8 primeros caracteres>","request_id":"<uuid>","latency_ms":12.3}
```

## 11. Pruebas y logs

```bash
python test_api.py            # 5 peticiones válidas + 5 inválidas, tiempos y evidencias/api_tests.json
python -m pytest tests -q     # validación de datos y esquema Pydantic
docker compose logs api       # un JSON por evento: model_loaded, prediction, validation_error
```

Cada predicción registra `request_id`, `model_version`, `model_run_id`, entrada, salida y `latency_ms`.

## 12. Solución de problemas (Docker)

- **`/health` devuelve `degraded`**: el `RUN_ID` de `.env` es incorrecto o ese run no está en el servidor MLflow de Docker.
  Revisa `docker compose logs api` y confirma el run en http://localhost:5000.
- **Los runs de la actividad 1 no aparecen en la UI de Docker**: viven en tu `mlflow.db` local, con rutas de Windows. El servidor de Docker empieza vacío; entrena de nuevo como en el paso 2.
- **`docker compose` no se reconoce**: abre Docker Desktop y espera a que indique que está en ejecución.
- **Puerto ocupado (5000/8000)**: cierra el proceso que lo usa (por ejemplo, una `mlflow ui` local) o cambia el puerto izquierdo en `docker-compose.yml`.
