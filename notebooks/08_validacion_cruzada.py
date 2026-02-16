# %% [markdown]
# # Notebook 08: Validación Cruzada (K-Fold)
#
# **Sección 15 - Tuning**: Cross-validation para evitar overfitting
#
# **Objetivo**: Implementar K-Fold Cross-Validation
#
# ## Conceptos clave:
# - Divide datos en K folds (subconjuntos)
# - Entrena K veces, usando diferente fold como validación
# - Promedia métricas para obtener estimación robusta
#
# ## Actividades:
# 1. Entender el concepto de K-Fold
# 2. Configurar CrossValidator en Spark ML
# 3. Combinar con ParamGrid para búsqueda de hiperparámetros
# 4. Analizar resultados

# %%
from pyspark.sql import SparkSession
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql.functions import col, abs as spark_abs, pow as spark_pow
import numpy as np
import matplotlib.pyplot as plt
import json
import time

try:
    from scipy import stats
    print("✓ Todas las librerías cargadas correctamente")
except ImportError:
    print("⚠ scipy no disponible, se omitirá Q-Q plot")
    stats = None

# %%
spark = SparkSession.builder \
    .appName("SECOP_CrossValidation") \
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

    # %% [markdown]
    # ## RETO 1: Entender K-Fold Cross-Validation
    #
    # **Pregunta conceptual**: Si usas K=5, responde:
    #
    # 1. ¿En cuántos subconjuntos se dividen los datos de train?
    # 2. ¿Cuántos modelos se entrenan en total?
    # 3. ¿Qué porcentaje de datos se usa para validación en cada iteración?
    # 4. ¿Qué métrica se reporta al final?
    #
    # **Diagrama mental**:
    # ```
    # Fold 1: [VAL] [Train] [Train] [Train] [Train]
    # Fold 2: [Train] [VAL] [Train] [Train] [Train]
    # Fold 3: [Train] [Train] [VAL] [Train] [Train]
    # Fold 4: [Train] [Train] [Train] [VAL] [Train]
    # Fold 5: [Train] [Train] [Train] [Train] [VAL]
    # ```
    #
    # **¿Por qué es mejor que un simple train/test split?**

# %%
# RESPUESTAS RETO 1:
# 1. Subconjuntos: Se dividen en 5 subconjuntos (folds) de tamaño aproximadamente igual
# 2. Modelos entrenados: Se entrenan 5 modelos (uno por cada fold que actúa como validación)
# 3. Porcentaje validación: 20% de los datos en cada iteración (1/5 = 0.2 = 20%)
# 4. Métrica final: Se reporta el PROMEDIO de las 5 métricas obtenidas en cada fold
# Ventaja sobre train/test simple:
#    - Más robusto: reduce varianza al promediar múltiples evaluaciones
#    - Mejor uso de datos: todos los registros se usan tanto para entrenamiento como validación
#    - Reduce riesgo de overfitting a un split específico
#    - Estimación más confiable del rendimiento en producción

# %% [markdown]
# ## RETO 2: Crear el Modelo Base y Evaluador
#
# **Objetivo**: Configurar LinearRegression y RegressionEvaluator.
#
# **Instrucciones**:
# 1. Crea un modelo de LinearRegression (sin hiperparámetros fijos)
# 2. Crea un evaluador con la métrica apropiada

# %%
# Crear el modelo base
lr = LinearRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=100
)

# Crear el evaluador
evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="rmse"  # Métrica principal para seleccionar mejor modelo
)

# RESPUESTA RETO 2: ¿Usarías otra métrica?
# Sí, usaríamos MAE (interpretable) y R² (poder predictivo) además de RMSE.
# RMSE penaliza errores grandes, MAE es más interpretable, R² muestra varianza capturada.
# %% [markdown]
# ## RETO 3: Construir el ParamGrid
#
# **Objetivo**: Definir la grilla de hiperparámetros a explorar.
#
# **Instrucciones**:
# 1. Usa `ParamGridBuilder` para crear combinaciones
# 2. Incluye al menos regParam y elasticNetParam
# 3. Calcula cuántas combinaciones hay
#
# **Pregunta**: Si agregas 3 valores de regParam y 3 de elasticNetParam
# con K=5, ¿cuántos modelos se entrenan en total?
# Formula: combinaciones x K = ???

# %%
print("\n🎯 ESTRATEGIA DE BÚSQUEDA OPTIMIZADA")
print("="*70)
print("Notebook 07 identificó: Lasso (α=1.0) con λ=1.0 como óptimo")
print("Ahora exploraremos valores finos alrededor del óptimo")
print("="*70)

param_grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [
        0.5, 0.8, 1.0, 1.2, 1.5
    ]) \
    .addGrid(lr.elasticNetParam, [
        0.7, 0.9, 1.0
    ]) \
    .addGrid(lr.maxIter, [
        100, 200
    ]) \
    .build()

K = 5
print(f"\n📊 CONFIGURACIÓN:")
print(f"  • Combinaciones: {len(param_grid)}")
print(f"  • Folds (K): {K}")
print(f"  • Total modelos: {len(param_grid) * K}")

# %% [markdown]
# ## RETO 4: Configurar CrossValidator
#
# **Objetivo**: Ensamblar el CrossValidator con modelo, grid y evaluador.
#
# **Parámetros clave**:
# - `estimator`: El modelo a entrenar
# - `estimatorParamMaps`: Las combinaciones de hiperparámetros
# - `evaluator`: Cómo evaluar cada modelo
# - `numFolds`: Valor de K (típicamente 3, 5 o 10)
# - `seed`: Para reproducibilidad
#
# **Pregunta**: ¿Qué valor de K elegirías?
# - K=3: Más rápido, menos robusto
# - K=5: Balance clásico
# - K=10: Más robusto, más lento
#
# **Consideración**: K grande en datasets grandes = MUY costoso

# %%
crossval = CrossValidator(
    estimator=lr,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=K,
    seed=42,
    parallelism=2
)

print(f"\nCross-Validation configurado con K={K} folds")
print(f"Total modelos a entrenar: {len(param_grid) * K}")

# %% [markdown]
# ## RETO 5: Ejecutar Cross-Validation y Analizar
#
# **Objetivo**: Entrenar, obtener métricas y encontrar el mejor modelo.
#
# **Instrucciones**:
# 1. Ejecuta `crossval.fit(train)`
# 2. Obtén las métricas promedio con `cv_model.avgMetrics`
# 3. Identifica la mejor configuración
# 4. Evalúa el mejor modelo en test

# %%
print("\n" + "="*70)
print("⏳ EJECUTANDO CROSS-VALIDATION")
print("="*70)
start_cv = time.time()
cv_model = crossval.fit(train)
elapsed_cv = time.time() - start_cv
print(f"✓ Cross-validation completada en {elapsed_cv:.1f} segundos")

# %%
avg_metrics = cv_model.avgMetrics
best_metric_idx = avg_metrics.index(min(avg_metrics))

print("\n" + "="*70)
print("📊 MÉTRICAS PROMEDIO POR CONFIGURACIÓN")
print("="*70)
for i, metric in enumerate(avg_metrics):
    params = param_grid[i]
    reg = params[lr.regParam]
    elastic = params[lr.elasticNetParam]
    
    if elastic == 1.0:
        reg_type = "Lasso"
    elif elastic == 0.7:
        reg_type = "ElasticNet"
    else:
        reg_type = "ElasticNet"
    
    marker = " ⭐ MEJOR" if i == best_metric_idx else ""
    print(f"Config {i+1:2d}: {reg_type:10s} λ={reg:.2f} α={elastic:.1f} | RMSE=${metric/1e9:.2f}B{marker}")

# %%
best_model = cv_model.bestModel

print("\n" + "="*70)
print("🏆 MEJOR MODELO")
print("="*70)
print(f"regParam: {best_model.getRegParam()}")
print(f"elasticNetParam: {best_model.getElasticNetParam()}")
print(f"RMSE promedio CV: ${avg_metrics[best_metric_idx]/1e9:.2f}B")

# %%
predictions = best_model.transform(test)

evaluator_mae = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="mae")
evaluator_r2 = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")

rmse_test = evaluator.evaluate(predictions)
mae_test = evaluator_mae.evaluate(predictions)
r2_test = evaluator_r2.evaluate(predictions)

print("\n" + "="*70)
print("📈 EVALUACIÓN EN TEST SET")
print("="*70)
print(f"RMSE: ${rmse_test/1e9:.2f}B")
print(f"MAE: ${mae_test/1e6:.2f}M")
print(f"R²: {r2_test:.4f}")
print(f"\nEl modelo explica {r2_test*100:.2f}% de la varianza")

# %% [markdown]
# ## RETO 6: Comparar CV vs Simple Split con Análisis Avanzado
#
# **Objetivo**: Demostrar ventaja de CV y diagnosticar mejoras en el modelo.
#
# **Instrucciones**:
# 1. Entrena modelo SIN CV con mismos hiperparámetros
# 2. Compara métricas (RMSE, MAE, R²)
# 3. Analiza cambios en coeficientes
# 4. Diagnostica overfitting

# %%
print("\n" + "="*70)
print("🔄 COMPARACIÓN: CV vs SIMPLE TRAIN/TEST SPLIT")
print("="*70)

# Asegurar que los evaluadores están definidos
evaluator_mae = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="mae")
evaluator_r2 = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")

# Recalcular métricas del mejor modelo en test (por si RETO 5 no se ejecutó)
predictions = best_model.transform(test)
rmse_test = evaluator.evaluate(predictions)
mae_test = evaluator_mae.evaluate(predictions)
r2_test = evaluator_r2.evaluate(predictions)

lr_simple = LinearRegression(
    featuresCol="features", labelCol="label",
    maxIter=100, regParam=best_model.getRegParam(),
    elasticNetParam=best_model.getElasticNetParam()
)

print(f"\nEntrenando modelo simple con los mismos hiperparámetros...")
model_simple = lr_simple.fit(train)
predictions_simple = model_simple.transform(test)

rmse_simple = evaluator.evaluate(predictions_simple)
mae_simple = evaluator_mae.evaluate(predictions_simple)
r2_simple = evaluator_r2.evaluate(predictions_simple)

# Comparación de métricas
print(f"\n📊 COMPARACIÓN DE MÉTRICAS:")
print(f"{'Método':20s} | {'RMSE':15s} | {'MAE':15s} | {'R²':10s}")
print(f"-" * 65)
print(f"{'Con CV (K=5)':20s} | ${rmse_test/1e9:13.2f}B | ${mae_test/1e6:13.2f}M | {r2_test:10.4f}")
print(f"{'Sin CV (simple)':20s} | ${rmse_simple/1e9:13.2f}B | ${mae_simple/1e6:13.2f}M | {r2_simple:10.4f}")
print(f"-" * 65)
rmse_diff_pct = abs(rmse_test - rmse_simple) / rmse_test * 100
print(f"{'Diferencia %':20s} | {rmse_diff_pct:13.2f}% | N/A | N/A")

# Análisis de overfitting
print(f"\n🎯 ANÁLISIS DE OVERFITTING:")
predictions_train_cv = best_model.transform(train)
predictions_train_simple = model_simple.transform(train)

rmse_train_cv = evaluator.evaluate(predictions_train_cv)
rmse_train_simple = evaluator.evaluate(predictions_train_simple)

gap_cv = (rmse_test - rmse_train_cv) / rmse_train_cv * 100
gap_simple = (rmse_simple - rmse_train_simple) / rmse_train_simple * 100

print(f"  • RMSE Train (CV): ${rmse_train_cv/1e9:.2f}B -> Test: ${rmse_test/1e9:.2f}B (gap: {gap_cv:.1f}%)")
print(f"  • RMSE Train (Simple): ${rmse_train_simple/1e9:.2f}B -> Test: ${rmse_simple/1e9:.2f}B (gap: {gap_simple:.1f}%)")

if gap_cv < gap_simple:
    print(f"\n  ✓ CV tiene MENOR brecha = mejor regularización")
else:
    print(f"\n  ✓ Simple tiene MENOR brecha = check overfitting en CV")

print(f"\n🎯 CONCLUSIÓN:")
print(f"   Cross-validation es MÁS CONFIABLE porque:")
print(f"   1. Promedia resultados de {K} particiones (reduce varianza)")
print(f"   2. Todos los datos se validan una vez")
print(f"   3. Menos sensible a splits afortunados")
print(f"   4. Mejor estimación de rendimiento en producción")

# %% [markdown]
# ## RETO BONUS: Experimentar con diferentes K
#
# **Objetivo**: Observar el efecto del número de folds.
#
# **Instrucciones**:
# 1. Ejecuta CV con K=3, K=5, K=10
# 2. Compara la métrica promedio del mejor modelo en cada caso
# 3. Mide el tiempo de ejecución de cada uno
#
# **Pregunta**: ¿Más folds siempre es mejor?

# %%
# RETO BONUS: Experimentar con diferentes valores de K
print("\n" + "="*70)
print("🔬 RETO BONUS: IMPACTO DEL NÚMERO DE FOLDS")
print("="*70)
print("Comparando K=3, K=5, K=10...\n")

resultados_k = []

for k in [3, 5, 10]:
    print(f"Probando K={k}...")
    cv_temp = CrossValidator(
        estimator=lr, estimatorParamMaps=param_grid,
        evaluator=evaluator, numFolds=k, seed=42,
        parallelism=2
    )
    start = time.time()
    cv_temp_model = cv_temp.fit(train)
    elapsed = time.time() - start
    best_rmse = min(cv_temp_model.avgMetrics)
    best_idx = cv_temp_model.avgMetrics.index(best_rmse)
    best_params = param_grid[best_idx]
    
    resultados_k.append({
        'k': k,
        'rmse': best_rmse,
        'tiempo': elapsed,
        'regParam': best_params[lr.regParam],
        'elasticNetParam': best_params[lr.elasticNetParam]
    })
    
    print(f"  Mejor RMSE: ${best_rmse/1e9:.2f}B | Tiempo: {elapsed:.1f}s\n")

print("📈 RESUMEN COMPARATIVO:")
print(f"{'K':3s} | {'RMSE (B$)':12s} | {'Tiempo (s)':12s} | {'Modelos':10s}")
print("-" * 55)
for res in resultados_k:
    print(f"{res['k']:2d}  | ${res['rmse']/1e9:10.2f}  | {res['tiempo']:10.1f}  | {len(param_grid) * res['k']:8d}")

print(f"\n💡 OBSERVACIONES:")
print(f"   - K más grande → estimación más robusta")
print(f"   - K más grande → mayor costo computacional")
print(f"   - Trade-off: K=5 es el balance clásico")
print(f"   - Para datasets <1000: usar K=10")
print(f"   - Para datasets >100K: K=3 puede ser suficiente")

# %% [markdown]
# ## Preguntas de Reflexión
#
# 1. **K=3 vs K=10:** K=3 para datasets <1000 (rápido), K=10 para 1K-100K (estándar)
#
# 2. **CV vs Test Set:** NO son substitutos. CV en TRAIN para tuning, TEST una sola vez para validación final
#
# 3. **Dataset N=100:** Usar Stratified Repeated K-Fold (K=5, 3 repeticiones) para robustez
#
# 4. **CV en Time Series:** NUNCA K-Fold aleatorio. USAR TimeSeriesSplit (Forward Chaining: train expande hacia adelante)

# %%
print("\n" + "="*70)
print("📝 PREGUNTAS DE REFLEXIÓN - RESPUESTAS")
print("="*70)

reflexion = """

1️⃣  ¿CUÁNDO USAR K=3 VS K=10?

    K=3: Datasets pequeños (N < 1000)
    ├─ Presupuesto computacional limitado
    ├─ Exploración rápida de modelos
    ├─ Datos desbalanceados por clase (preserva balance en folds)
    └─ Evaluación inicial antes de afinar

    K=10: Datasets medianos (1000 < N < 100K)
    ├─ La recomendación clásica
    ├─ Estimación estable del error de generalización
    ├─ Costo computacional razonable (10 entrenamientos por config)
    └─ Cuando recursos compute son viables

    K=N (Leave-One-Out): Datasets muy pequeños (N < 100)
    ├─ Máxima información: todos los datos usados para test
    ├─ N entrenamientos (extremadamente lento para N > 1000)
    ├─ Mínimo bias pero máxima varianza en estimación
    └─ Impractico para búsqueda de hiperparámetros


2️⃣  ¿REEMPLAZA CV AL CONJUNTO DE TEST?

    ❌ NO. Son conceptos complementarios, no substitutos.

    Cross-Validation:
    ├─ Se ejecuta EN EL TRAINING SET
    ├─ Objective: Seleccionar mejores hiperparámetros
    ├─ Aproxima el error de generalización IN-SAMPLE
    └─ Reduce varianza de la estimación

    Test Set:
    ├─ Es INDEPENDIENTE y separado inicialmente (80/20)
    ├─ Se evalúa UNA SOLA VEZ al final
    ├─ Reporta el desempeño real del modelo final
    └─ Es el "ground truth" de producción

    Flujo correcto:
    1. Separar datos: TRAIN (80%) + TEST (20%)
    2. En TRAIN: ejecutar CV para tuning de hiperparámetros
    3. Tomar mejores parámetros de CV
    4. Entrenar UN modelo con esos parámetros en TRAIN completo
    5. Evaluar ÉL UNA ÚNICA VEZ en TEST (reportar métrica final)
    
    ⚠️  Riesgo de data leakage:
    └─ Si usas test set durante CV = ajustas a datos que no debías ver


3️⃣  ¿ESTRATEGIA PARA DATASETS PEQUEÑOS (N=100)?

    [DIFÍCIL] Cada fold tiene solo ~10-20 muestras:

    Opción A: K-Fold con K=10
    ├─ Cada fold: ~10 muestras (mínimo viable)
    ├─ Total: 10 entrenamientos
    ├─ Estimación OK pero con varianza alta
    └─ No usar K=3 (gaps grandes entre folds)

    Opción B: Leave-One-Out (LOO)
    ├─ K=N=100 entrenamientos
    ├─ Cada fold: 99 train, 1 test
    ├─ Mínimo bias, máxima información
    ├─ PERO: 100x el tiempo de computación
    └─ Para 30 param grid: 3000 entrenamientos (2-4 horas)

    Opción C: Repeated K-Fold
    ├─ Ejecutar K=5 folds 3-5 veces (diferente aleatorización seed)
    ├─ Reportar media ± std de las repeticiones
    ├─ Mejora estabilidad de estimación
    ├─ Costo: 15-25 entrenamientos
    └─ Balance entre LOO y K-Fold simple

    Opción D: Stratified K-Fold
    ├─ Mantener proporción de clases en cada fold
    ├─ Crítico si target es desbalanceado
    ├─ Usa K=10 + Stratified
    └─ Preserva distribución original en cada fold

    Recomendación para N=100:
    └─ Usar Stratified Repeated K-Fold (K=5, repeticiones=3)


4️⃣  ¿CÓMO APLICAR CV EN SERIES DE TIEMPO?

    ❌ NUNCA usar K-Fold aleatorio en series de tiempo
    └─ Rompe la secuencia temporal = data leakage

    ✅ USAR: TimeSeriesSplit (Forward Chaining)

    Concepto: Expandir ventana de training hacia adelante

    Ejemplo con 100 observaciones, K=3:
    ├─ Fold 1: train=[0:50]    test=[50:70]    (70 obs total)
    ├─ Fold 2: train=[0:70]    test=[70:85]    (85 obs total)
    └─ Fold 3: train=[0:85]    test=[85:100]   (100 obs total)

    Propiedades:
    ├─ Test SIEMPRE después de train (causalidad)
    ├─ Simula producción: entrenar con pasado, predecir futuro
    ├─ Cada fold usa más data que el anterior (realista)
    └─ Respeta autocorrelación temporal

    Implementación en PySpark:
    ├─ from pyspark.ml.tuning import TimeSeriesSplit (si existe)
    ├─ O implementar manualmente con row_number() y date filtering
    ├─ Pseudocódigo:
    │  df = df.withColumn("rn", row_number().over(Window.orderBy("date")))
    │  for fold in range(k):
    │    train_idx = df.filter(rn <= split_points[fold])
    │    test_idx = df.filter(rn > split_points[fold])
    └─ Usar same cv_size para cada fold (e.g., 20% last data)

    Alternativa: Rolling Window
    ├─ Train: [0:30], Test: [30:40]
    ├─ Train: [10:40], Test: [40:50]
    ├─ Train: [20:50], Test: [50:60]
    ├─ Ventana fija de entrenamiento que se "desliza"
    └─ Útil para detectar cambios en concepto (drift)
"""

print(reflexion)

# %%
# Guardar mejor modelo
# model_path = "/opt/spark-data/processed/cv_best_model"
# best_model.save(model_path)
# print(f"Modelo guardado en: {model_path}")

# %%
print("\n" + "="*60)
print("RESUMEN VALIDACIÓN CRUZADA")
print("="*60)
print("Verifica que hayas completado:")
print("  [ ] Entendido el concepto de K-Fold")
print("  [ ] Configurado ParamGrid con hiperparámetros")
print("  [ ] Ejecutado CrossValidator")
print("  [ ] Identificado el mejor modelo")
print("  [ ] Comparado con entrenamiento simple")
print("="*60)

# %%
spark.stop()
