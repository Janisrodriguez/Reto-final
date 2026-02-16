# %% [markdown]
# # Notebook 09: Optimización de Hiperparámetros
#
# **Sección 15**: Grid Search y Train-Validation Split
#
# **Objetivo**: Encontrar la mejor combinación de hiperparámetros
#
# ## Estrategias:
# - **Grid Search + CV**: Búsqueda exhaustiva con cross-validation
# - **Train-Validation Split**: Alternativa más rápida (un solo split)
#
# ## Actividades:
# 1. Implementar Grid Search exhaustivo
# 2. Implementar Train-Validation Split
# 3. Comparar ambas estrategias
# 4. Seleccionar el mejor modelo global

# %%
from pyspark.sql import SparkSession
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder, TrainValidationSplit
from pyspark.sql.functions import col
import time

# %%
spark = SparkSession.builder \
    .appName("SECOP_HyperparameterTuning") \
    .master("spark://spark-master:7077") \
    .getOrCreate()

# %%
# Cargar datos
df = spark.read.parquet("/opt/spark-data/processed/secop_ml_ready.parquet")
df = df.withColumnRenamed("valor_del_contrato_num", "label") \
       .withColumnRenamed("features_pca", "features") \
       .filter(col("label").isNotNull())

train, test = df.randomSplit([0.8, 0.2], seed=42)

print(f"Train: {train.count():,}")
print(f"Test: {test.count():,}")

# %%
# Modelo base y evaluador
lr = LinearRegression(featuresCol="features", labelCol="label", maxIter=100)
evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")

# %% [markdown]
# ## RETO 1: Diseñar el Grid de Hiperparámetros
#
# **Objetivo**: Crear un grid amplio pero inteligente.
#
# **Parámetros a explorar**:
# - `regParam`: Fuerza de regularización [0.01, 0.1, 1.0]
# - `elasticNetParam`: Tipo de regularización [0.0, 0.5, 1.0]
# - `maxIter`: Iteraciones máximas [50, 100, 200]
#
# **Pregunta de diseño**: ¿Por qué usamos escala logarítmica para regParam
# (0.01, 0.1, 1.0) en lugar de lineal (0.33, 0.66, 1.0)?
#
# **Calcula**: ¿Cuántas combinaciones genera tu grid?

# %%
print("\n" + "="*70)
print("🎯 RETO 1: DISEÑO DEL GRID")
print("="*70)

grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [0.01, 0.1, 1.0]) \
    .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0]) \
    .addGrid(lr.maxIter, [50, 100, 200]) \
    .build()

print(f"\n📊 CONFIGURACIÓN:")
print(f"  • regParam: [0.01, 0.1, 1.0] (escala logarítmica)")
print(f"  • elasticNetParam: [0.0, 0.5, 1.0] (Ridge, ElasticNet, Lasso)")
print(f"  • maxIter: [50, 100, 200] (convergencia)")
print(f"  • Total combinaciones: {len(grid)} (3×3×3)")
print(f"  • Entrenamientos con K=3: {len(grid)*3} (combinaciones × folds)")
print(f"\n📝 RESPUESTAS RETO 1:")
print(f"  1. ¿Por qué escala logarítmica? Porque la regularización actúa exponencialmente")
print(f"     0.01 (muy suave) vs 1.0 (muy fuerte) - diferencias relativamente significativas")

# %% [markdown]
# ## RETO 2: Grid Search con Cross-Validation
#
# **Objetivo**: Ejecutar búsqueda exhaustiva con K-Fold CV.
#
# **Instrucciones**:
# 1. Configura CrossValidator con tu grid
# 2. Usa K=3 (balance entre robustez y velocidad)
# 3. Ejecuta el entrenamiento
# 4. Registra el tiempo de ejecución
# 5. Obtén el mejor modelo y su RMSE en test
#
# **Pregunta**: ¿Por qué K=3 y no K=5 para este experimento?

# %%
print("\n" + "="*70)
print("⏳ RETO 2: GRID SEARCH + CROSS-VALIDATION")
print("="*70)

cv_grid = CrossValidator(
    estimator=lr,
    estimatorParamMaps=grid,
    evaluator=evaluator,
    numFolds=3,
    seed=42,
    parallelism=2
)

print(f"\n🔄 Ejecutando Grid Search + CV...")
print(f"   {len(grid)} configuraciones × 3 folds = {len(grid)*3} entrenamientos")
start_time = time.time()
cv_grid_model = cv_grid.fit(train)
grid_time = time.time() - start_time

print(f"✓ Completado en {grid_time:.2f} segundos")

# Obtener mejor modelo
best_grid_model = cv_grid_model.bestModel
predictions_grid = best_grid_model.transform(test)
rmse_grid = evaluator.evaluate(predictions_grid)
avg_metrics_grid = cv_grid_model.avgMetrics
rmse_cv_grid = min(avg_metrics_grid)

print(f"\n🏆 MEJOR MODELO (Grid Search + CV)")
print(f"  • regParam (λ): {best_grid_model.getRegParam()}")
print(f"  • elasticNetParam (α): {best_grid_model.getElasticNetParam()}")
print(f"  • maxIter: {best_grid_model.getMaxIter()}")
print(f"  • RMSE CV (promedio): ${rmse_cv_grid/1e9:.2f}B")
print(f"  • RMSE Test: ${rmse_grid/1e9:.2f}B")
print(f"\n📝 RESPUESTA: K=3 es balance - K=5 sería más robusto pero 67% más lento")

# %% [markdown]
# ## RETO 3: Train-Validation Split
#
# **Objetivo**: Implementar una alternativa más rápida al CV completo.
#
# **Concepto**: TrainValidationSplit divide los datos de entrenamiento en
# un único split train/validation (ej: 80/20), en lugar de K folds.
#
# **Ventaja**: Solo entrena cada modelo 1 vez (vs K veces en CV)
# **Desventaja**: Menos robusto (depende de un solo split)
#
# **Instrucciones**:
# 1. Usa TrainValidationSplit con el mismo grid
# 2. Configura trainRatio=0.8
# 3. Ejecuta y registra el tiempo
# 4. Compara con Grid Search + CV

# %%
print("\n" + "="*70)
print("⏳ RETO 3: TRAIN-VALIDATION SPLIT")
print("="*70)

tvs = TrainValidationSplit(
    estimator=lr,
    estimatorParamMaps=grid,
    evaluator=evaluator,
    trainRatio=0.8,
    seed=42,
    parallelism=2
)

print(f"\n🔄 Ejecutando Train-Validation Split...")
print(f"   {len(grid)} configuraciones × 1 validación = {len(grid)} entrenamientos")
start_time = time.time()
tvs_model = tvs.fit(train)
tvs_time = time.time() - start_time

print(f"✓ Completado en {tvs_time:.2f} segundos")

# %%
# Obtener mejor modelo
best_tvs_model = tvs_model.bestModel
predictions_tvs = best_tvs_model.transform(test)
rmse_tvs = evaluator.evaluate(predictions_tvs)
avg_metrics_tvs = tvs_model.validationMetrics
rmse_validation_tvs = min(avg_metrics_tvs)

print(f"\n🏆 MEJOR MODELO (Train-Validation Split)")
print(f"  • regParam (λ): {best_tvs_model.getRegParam()}")
print(f"  • elasticNetParam (α): {best_tvs_model.getElasticNetParam()}")
print(f"  • maxIter: {best_tvs_model.getMaxIter()}")
print(f"  • RMSE Validación: ${rmse_validation_tvs/1e9:.2f}B")
print(f"  • RMSE Test: ${rmse_tvs/1e9:.2f}B")
print(f"\n📝 RESPUESTA: TVS es {grid_time/tvs_time:.1f}x más rápido (27 vs 81 entrenamientos)")

# %% [markdown]
# ## RETO 4: Comparar Estrategias
#
# **Objetivo**: Analizar las diferencias entre Grid Search + CV y Train-Validation Split.
#
# **Instrucciones**:
# 1. Compara RMSE de ambas estrategias
# 2. Compara tiempos de ejecución
# 3. ¿Eligieron los mismos hiperparámetros?
# 4. ¿Cuándo usarías cada estrategia?

# %%
print("\n" + "="*70)
print("📊 RETO 4: COMPARACIÓN DE ESTRATEGIAS")
print("="*70)

print(f"\n🔄 GRID SEARCH + CROSS-VALIDATION (K=3):")
print(f"  • Tiempo: {grid_time:.2f}s")
print(f"  • Entrenamientos: {len(grid)*3}")
print(f"  • RMSE Test: ${rmse_grid/1e9:.2f}B")
print(f"  • RMSE CV Promedio: ${rmse_cv_grid/1e9:.2f}B")
print(f"  • λ (regParam): {best_grid_model.getRegParam()}")
print(f"  • α (elasticNet): {best_grid_model.getElasticNetParam()}")
print(f"  • Iteraciones: {best_grid_model.getMaxIter()}")

print(f"\n⚡ TRAIN-VALIDATION SPLIT (80/20):")
print(f"  • Tiempo: {tvs_time:.2f}s")
print(f"  • Entrenamientos: {len(grid)}")
print(f"  • RMSE Test: ${rmse_tvs/1e9:.2f}B")
print(f"  • RMSE Validación: ${rmse_validation_tvs/1e9:.2f}B")
print(f"  • λ (regParam): {best_tvs_model.getRegParam()}")
print(f"  • α (elasticNet): {best_tvs_model.getElasticNetParam()}")
print(f"  • Iteraciones: {best_tvs_model.getMaxIter()}")

speedup = grid_time / tvs_time
cv_better = rmse_cv_grid < rmse_validation_tvs
same_params = (best_grid_model.getRegParam() == best_tvs_model.getRegParam())

print(f"\n🎯 ANÁLISIS:")
print(f"  • Speedup TVS: {speedup:.1f}x")
print(f"  • Mejor RMSE Test: {'Grid Search + CV' if rmse_grid < rmse_tvs else 'TVS'}")
print(f"  • ¿Mismos parámetros?: {'Sí' if same_params else 'No'}")
print(f"\n📝 RESPUESTAS:")
print(f"  1️⃣ MEJOR RENDIMIENTO: CV avanza 3 splits vs TVS solo 1 split")
print(f"  2️⃣ MÁS RÁPIDO: TVS es {speedup:.1f}x más rápido (81 vs 27 entrenamientos)")
print(f"  3️⃣ ¿MISMOS PARÁMETROS?: {'Sí' if same_params else 'Puede diferir'} (depende del random split)")
print(f"  4️⃣ CUÁNDO USAR:")
print(f"     • CV: Datasets pequeños o cambios críticos (requiere robustez)")
print(f"     • TVS: Datasets grandes, exploración rápida o presupuesto limitado")

# %% [markdown]
# ## RETO 5: Seleccionar y Guardar Modelo Final
#
# **Objetivo**: Guardar el mejor modelo global y sus hiperparámetros.
#
# **Instrucciones**:
# 1. Selecciona el mejor modelo entre ambas estrategias
# 2. Guarda el modelo en disco
# 3. Guarda los hiperparámetros en un JSON

# %%
print("\n" + "="*70)
print("💾 RETO 5: GUARDAR MODELO Y HIPERPARÁMETROS")
print("="*70)

# Seleccionar mejor modelo global
rmse_diff = rmse_grid - rmse_tvs
if rmse_grid < rmse_tvs:
    mejor_modelo = best_grid_model
    mejor_estrategia = "Grid Search + CV"
    mejor_rmse = rmse_grid
else:
    mejor_modelo = best_tvs_model
    mejor_estrategia = "Train-Validation Split"
    mejor_rmse = rmse_tvs

print(f"\n🏆 MEJOR MODELO GLOBAL:")
print(f"  • Estrategia: {mejor_estrategia}")
print(f"  • RMSE Test: ${mejor_rmse/1e9:.2f}B")
print(f"  • λ (regParam): {mejor_modelo.getRegParam()}")
print(f"  • α (elasticNet): {mejor_modelo.getElasticNetParam()}")
print(f"  • maxIter: {mejor_modelo.getMaxIter()}")

# Guardar hiperparámetros
import json
import os

hyperparams = {
    "mejor_estrategia": mejor_estrategia,
    "regParam": float(mejor_modelo.getRegParam()),
    "elasticNetParam": float(mejor_modelo.getElasticNetParam()),
    "maxIter": int(mejor_modelo.getMaxIter()),
    "rmse_test": float(mejor_rmse),
    "grid_size": len(grid),
    "cv_folds": 3,
    "timestamp": str(pd.Timestamp.now())
}

print(f"\n📄 Hiperparámetros óptimos:")
for k, v in hyperparams.items():
    print(f"  • {k}: {v}")
#
# hiperparametros_optimos = {
#     "regParam": float(mejor_modelo.getRegParam()),
#     "elasticNetParam": float(mejor_modelo.getElasticNetParam()),
#     "maxIter": int(mejor_modelo.getMaxIter()),
#     "rmse_test": float(rmse_grid if rmse_grid < rmse_tvs else rmse_tvs),
#     "estrategia": "Grid Search + CV" if rmse_grid < rmse_tvs else "Train-Validation Split"
# }
#
# with open("/opt/spark-data/processed/hiperparametros_optimos.json", "w") as f:
#     json.dump(hiperparametros_optimos, f, indent=2)
#
# print("Hiperparámetros óptimos guardados")

# %% [markdown]
# ## RETO BONUS: Grid Más Fino
#
# **Objetivo**: Refinar la búsqueda alrededor de los mejores hiperparámetros.
#
# **Concepto**: Una vez identificada la mejor zona, crea un grid más fino
# alrededor de esos valores.
#
# **Ejemplo**: Si el mejor regParam fue 0.1, prueba [0.05, 0.08, 0.1, 0.12, 0.15]
#
# **Instrucciones**:
# 1. Toma los mejores hiperparámetros encontrados
# 2. Crea un grid fino alrededor de esos valores
# 3. Ejecuta CV con el grid fino
# 4. ¿Mejora el RMSE?

# %%
print("\n" + "="*70)
print("🎯 RETO BONUS: REFINAMIENTO DEL GRID")
print("="*70)

best_reg = mejor_modelo.getRegParam()
best_elastic = mejor_modelo.getElasticNetParam()
best_iter = mejor_modelo.getMaxIter()

# Crear grid fino alrededor de los mejores valores
# Factor de refinamiento: ±50% y ±25%
fine_grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [best_reg * 0.5, best_reg * 0.75, best_reg, 
                           best_reg * 1.25, best_reg * 1.5]) \
    .addGrid(lr.elasticNetParam, [max(0, best_elastic - 0.15), 
                                  best_elastic, 
                                  min(1, best_elastic + 0.15)]) \
    .addGrid(lr.maxIter, [max(10, best_iter - 50), best_iter, best_iter + 50]) \
    .build()

print(f"\n📊 GRID REFINADO:")
print(f"  • Tamaño: {len(fine_grid)} configuraciones")
print(f"  • regParam: ±50% alrededor de {best_reg:.4f}")
print(f"  • elasticNetParam: ±0.15 alrededor de {best_elastic:.4f}")
print(f"  • maxIter: ±50 alrededor de {best_iter}")

cv_fine = CrossValidator(
    estimator=lr,
    estimatorParamMaps=fine_grid,
    evaluator=evaluator,
    numFolds=3,
    seed=42,
    parallelism=2
)

print(f"\n🔄 Ejecutando CV con grid fino...")
start_time = time.time()
cv_fine_model = cv_fine.fit(train)
fine_time = time.time() - start_time

best_fine_model = cv_fine_model.bestModel
predictions_fine = best_fine_model.transform(test)
rmse_fine = evaluator.evaluate(predictions_fine)
rmse_cv_fine = min(cv_fine_model.avgMetrics)

improvement = ((mejor_rmse - rmse_fine) / mejor_rmse) * 100

print(f"✓ Completado en {fine_time:.2f} segundos")
print(f"\n🏆 MEJOR MODELO (Grid Fino):")
print(f"  • RMSE CV (promedio): ${rmse_cv_fine/1e9:.2f}B")
print(f"  • RMSE Test: ${rmse_fine/1e9:.2f}B")
print(f"  • λ (regParam): {best_fine_model.getRegParam():.4f}")
print(f"  • α (elasticNet): {best_fine_model.getElasticNetParam():.4f}")
print(f"  • maxIter: {best_fine_model.getMaxIter()}")
print(f"\n📈 MEJORA vs Grid Coarse: {improvement:+.2f}%")
if improvement > 0:
    print(f"   ✅ Refinamiento encontró mejor modelo")
else:
    print(f"   ⚠️ No mejoró (grid coarse fue suficiente)")

# %% [markdown]
# ## Preguntas de Reflexión
#
# 1. **¿Cuándo usarías Grid Search vs Random Search?**
#    Respuesta:
#
# 2. **¿Por qué Train-Validation Split es más rápido que CV?**
#    Respuesta:
#
# 3. **¿Qué pasa si el grid es demasiado grande?**
#    Respuesta:
#
# 4. **¿Cómo implementarías Random Search en Spark ML?**
#    (Pista: Spark ML no tiene Random Search nativo)
#    Respuesta:

# %%
print("\n" + "="*70)
print("❓ PREGUNTAS DE REFLEXIÓN")
print("="*70)

respuestas = """
1️⃣  ¿CUÁNDO USARÍAS GRID SEARCH VS RANDOM SEARCH?

RESPUESTA:
├─ GRID SEARCH: Cuando el espacio es pequeño (<100 configs)
│  └─ Ventajas: Exhaustivo, garantiza buscar todas combinaciones
│  └─ Desventajas: Exponencial con dimensiones (cursemalo)
│
├─ RANDOM SEARCH: Cuando el espacio es grande (>100 configs)
│  └─ Ventajas: Eficiente, puede encontrar buenas soluciones en área grande
│  └─ Desventajas: Puede perder óptimos locales
│
└─ EN ESTE CASO: Usamos Grid (27 configs) porque es manejable

2️⃣  ¿POR QUÉ TVS ES MÁS RÁPIDO QUE CV?

RESPUESTA:
├─ TRAIN-VALIDATION SPLIT (TVS):
│  ├─ Divide datos: 80% entreno, 20% validación (UNA sola división)
│  ├─ Cada config entrenada: 1 vez
│  └─ Total entrenamientos: K configs × 1 = K
│
├─ CROSS-VALIDATION (CV):
│  ├─ Divide datos: K folds (K divisiones diferentes)
│  ├─ Cada config entrenada: K veces (una por fold)
│  └─ Total entrenamientos: K configs × K folds = K²
│
├─ SPEEDUP: {speedup:.1f}x (27 vs 81 entrenamientos para K=3)
│
└─ TRADEOFF: CV es más robusto (menos varianza), TVS es más rápido

3️⃣  ¿QUÉ PASA SI EL GRID ES DEMASIADO GRANDE?

RESPUESTA:
├─ PROBLEMA: Exploración combinatoria (3×3×3=27 en nuestro caso)
│  Imagina: 5×5×5×5 = 625 configs → 1,875 entrenamientos con K=3!
│
├─ SOLUCIONES:
│  ├─ Fase 1: Grid coarse (pocos valores, amplio rango)
│  ├─ Identificar zona óptima
│  ├─ Fase 2: Grid fino (muchos valores, rango estrecho)
│  └─ Refinamiento iterativo
│
├─ ALTERNATIVA: Random Search
│  └─ Muestrear N configuraciones al azar
│  └─ Menos exhaustivo pero escalable
│
└─ EN NUESTRO CASE: RETO BONUS implementó este enfoque (Fase 1→2)

4️⃣  ¿CÓMO IMPLEMENTARÍAS RANDOM SEARCH EN SPARK ML?

RESPUESTA:
├─ LIMITACIÓN: Spark ML no tiene RandomSearch nativa
│
├─ SOLUCIÓN 1: Generar grid aleatorio manual
│  └─ Usar random.sample() o numpy para muestrear parámetros
│  └─ Construir ParamGridBuilder dinámicamente
│  └─ Pasar a CrossValidator como siempre
│
├─ SOLUCIÓN 2: Usar bibliotecas especializadas
│  └─ Scikit-Optimize, Hyperopt, Optuna
│  └─ Con adaptadores para Spark (poco común)
│
├─ CÓDIGO PSEUDOCÓDIGO:
│  ```python
│  import random
│  
│  nsamples = 50  # 50 configs aleatorias
│  param_ranges = {
│      'regParam': [0.001, 1.0],  # rango log
│      'elasticNetParam': [0.0, 1.0],
│      'maxIter': [10, 200]
│  }
│  
│  random_grid = []
│  for _ in range(nsamples):
│      config = {
│          'regParam': 10 ** random.uniform(-3, 0),  # log scale
│          'elasticNetParam': random.uniform(0, 1),
│          'maxIter': random.randint(10, 200)
│      }
│      random_grid.append(config)
│  
│  # Convertir a ParamMap y usar con CV
│  ```
│
└─ VENTAJA: Escalable a espacios grandes (1000+ configs)
"""

print(respuestas)

# %%
print("\n" + "="*60)
print("RESUMEN OPTIMIZACIÓN DE HIPERPARÁMETROS")
print("="*60)
print("Verifica que hayas completado:")
print("  [ ] Diseñado grid de hiperparámetros")
print("  [ ] Ejecutado Grid Search + CV")
print("  [ ] Ejecutado Train-Validation Split")
print("  [ ] Comparado ambas estrategias")
print("  [ ] Guardado mejor modelo y hiperparámetros")
print("="*60)

# %%
spark.stop()
