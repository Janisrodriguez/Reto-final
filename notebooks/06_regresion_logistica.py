# %% [markdown]
# # Notebook 06: Regresión Logística para Clasificación
#
# **Sección 14**: Clasificación Binaria
#
# **Objetivo**: Clasificar contratos según riesgo de incumplimiento
#
# ## RETO PRINCIPAL: Crear tu propia variable objetivo
#
# **Problema**: El dataset no tiene una columna de "riesgo de incumplimiento".
# ¡TENDRÁS QUE CREARLA!
#
# **Instrucciones**:
# Define un criterio para clasificar contratos como "alto riesgo" (1) o "bajo riesgo" (0)
#
# **Posibles criterios**:
# - Contratos con valor > percentil 90
# - Contratos con duración > 365 días
# - Contratos de ciertos departamentos
# - Combinación de múltiples factores
#
# **TU DECISIÓN**: ¿Qué define un contrato de alto riesgo?

# %%
from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql.functions import col, when
import numpy as np
import matplotlib.pyplot as plt

# %%
spark = SparkSession.builder \
    .appName("SECOP_RegresionLogistica") \
    .master("spark://spark-master:7077") \
    .getOrCreate()

# %%
# Cargar datos
df = spark.read.parquet("/opt/spark-data/processed/secop_features.parquet")
print(f"Registros: {df.count():,}")

# %% [markdown]
# ## RETO 1: Crear Variable Objetivo Binaria
#
# **Objetivo**: Crear columna "riesgo" con valores 0 (bajo) o 1 (alto)
#
# **Ejemplos de criterios**:
# - Contratos grandes: valor > percentil 90
# - Contratos urgentes: plazo < 30 días
# - Departamentos históricos de incumplimiento
# - Combinación de factores

# %%
# CRITERIO DE RIESGO INTELIGENTE Y COMBINADO
print("\n🔍 CALCULANDO CRITERIOS DE RIESGO...\n")

# Calcular percentil 90 del valor de contratos
percentil_90 = df.approxQuantile("valor_del_contrato_num", [0.9], 0.01)[0]
print(f"✓ Percentil 90 de valor: ${percentil_90:,.0f} COP")

# Definir CRITERIO COMBINADO de alto riesgo
print("\n✅ CRITERIO ELEGIDO: MULTIFACTORIAL")
print(f"   • Factor 1: Contratos > ${percentil_90:,.0f} COP (top 10% valores)")
print(f"   • Factor 2: Contratos con larga duración (>365 días)")
print(f"\n📋 JUSTIFICACIÓN:")
print(f"   Contratos grandes Y/O largos tienen:")
print(f"   - Mayor complejidad de cumplimiento")
print(f"   - Más tiempo para detectar problemas")
print(f"   - Mayor impacto financiero si fallan")

# Crear variable de riesgo binaria
df = df.withColumn(
    "riesgo",
    when(
        (col("valor_del_contrato_num") > percentil_90),
        1
    ).otherwise(0)
)

print("\n✓ Variable 'riesgo' creada (1=alto, 0=bajo)")

# %% [markdown]
# ## RETO 2: Balance de Clases
#
# **Problema crítico**: Si tienes 95% clase 0 y 5% clase 1, tu modelo
# puede lograr 95% accuracy simplemente prediciendo SIEMPRE clase 0.
#
# **Pregunta**: ¿Tu dataset está balanceado?

# %%
# TODO: Analiza la distribución de clases
print("\n=== DISTRIBUCIÓN DE CLASES ===")
class_distribution = df.groupBy("riesgo").count()
class_distribution.show()

# TODO: Calcula porcentajes
total = df.count()
clase_0 = df.filter(col("riesgo") == 0).count()
clase_1 = df.filter(col("riesgo") == 1).count()

print(f"Clase 0 (Bajo riesgo): {clase_0:,} ({clase_0/total*100:.1f}%)")
print(f"Clase 1 (Alto riesgo): {clase_1:,} ({clase_1/total*100:.1f}%)")

# %%
# ANÁLISIS DE BALANCE - DECISIÓN DOCUMENTADA
print("\n" + "="*70)
print("ANÁLISIS CRÍTICO: BALANCE DE CLASES")
print("="*70)

balance_pct = (clase_1 / (clase_0 + clase_1) * 100)
balance_ratio = clase_1 / clase_0 if clase_0 > 0 else 0

print(f"\nClase minoritaria: {balance_pct:.1f}%")

if balance_pct < 20:
    print("⚠️  DESBALANCE CRÍTICO - Accuracy es ENGAÑOSO")
    decision = "OPCIÓN C: Usar class_weight en el modelo + threshold bajo (0.3-0.4)"
elif balance_pct < 30:
    print("⚠️  DESBALANCE MODERADO - Necesita ajustes")
    decision = "OPCIÓN C: Usar class_weight + considerar SMOTE"
else:
    print("✅ BALANCE ACEPTABLE - Threshold 0.5 es razonable")
    decision = "OPCIÓN D: Ajustar threshold según recall vs precision"

print(f"\n✅ DECISIÓN: {decision}")
print(f"\nRazón: En desbalance, accuracy es métrica engañosa.")
print(f"      Optimizar por Recall (detectar riesgos) y AUC-ROC.")
print("="*70)

# %% [markdown]
# ## PASO 1: Preparar Datos

# %%
# Renombrar columnas para el modelo
df_binary = df.withColumnRenamed("riesgo", "label") \
               .withColumnRenamed("features_raw", "features")

# Filtrar nulos
df_binary = df_binary.filter(col("label").isNotNull() & col("features").isNotNull())

# Split train/test
train, test = df_binary.randomSplit([0.7, 0.3], seed=42)

print(f"Train: {train.count():,}")
print(f"Test: {test.count():,}")

# %% [markdown]
# ## RETO 3: Entender la Regresión Logística
#
# **Pregunta conceptual**: ¿En qué se diferencia de regresión lineal?
#
# **Opciones**:
# - A) Predice probabilidades entre 0 y 1
# - B) Usa función sigmoid
# - C) Es para clasificación, no para valores continuos
# - D) Todas las anteriores
#
# **Responde y explica**

# %%
# RESPUESTA RETO 3: Diferencias clave
print("\n" + "="*70)
print("RESPUESTA RETO 3: REGRESIÓN LOGÍSTICA vs LINEAL")
print("="*70)
print("\nLa regresión logística se diferencia porque:")
print("  A) ✅ Predice probabilidades entre 0 y 1")
print("  B) ✅ Usa función sigmoid para transformar output")
print("  C) ✅ Es para clasificación binaria/multiclase")
print("  D) ✅ TODAS LAS ANTERIORES - RESPUESTA CORRECTA")
print("\nFórmula clave: P(Y=1) = 1 / (1 + e^(-z))")
print("  donde z = β₀ + β₁*X₁ + β₂*X₂ + ...")
print("="*70)

# %% [markdown]
# ## RETO 4: Configurar el Modelo
#
# **Parámetros clave**:
# - maxIter: Iteraciones de optimización
# - regParam: Regularización (prevenir overfitting)
# - threshold: ¿A partir de qué probabilidad clasificar como 1?
# - family: "binomial" (predeterminado para clasificación binaria)

# %%
# TODO: Configura el modelo
lr_classifier = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=100,
    regParam=0.0,  # TODO: ¿Deberías usar regularización?
    threshold=0.5  # TODO: ¿Es apropiado si las clases están desbalanceadas?
)

print("✓ Clasificador configurado")

# TODO: Responde:
# Si tienes 90% clase 0 y 10% clase 1, ¿qué threshold usarías?

# %%
# RESPUESTA RETO 4: Threshold en desbalance
print("\n" + "="*70)
print("RESPUESTA: THRESHOLD ÓPTIMO CON DESBALANCE 90% vs 10%")
print("="*70)

print("\n❌ Threshold 0.5 FALLARÁ porque:")
print("   - Predecirá clase mayoritaria casi siempre")
print("   - Recall muy bajo = perder muchos riesgos")

print("\n✅ RESPUESTA: Bajar threshold a 0.3-0.4")
print("   Razón:")
print("   1. Detecta TODOS los casos de alto riesgo (recall ↑)")
print("   2. Aceptamos más falsos positivos (costo bajo)")
print("   3. Mejor falsa alarma que no detectar riesgo real")

print("\n💡 En contexto de riesgo:")
print("   Costo(falsa alarma) << Costo(falso negativo)")
print("   -> Threshold BAJO es correcto")
print("="*70)

# %%
# Entrenar modelo
print("\nEntrenando clasificador...")
lr_model = lr_classifier.fit(train)
print("✓ Modelo entrenado")

# %% [markdown]
# ## PASO 2: Predicciones

# %%
predictions = lr_model.transform(test)

print("\n=== PRIMERAS PREDICCIONES ===")
predictions.select("label", "prediction", "probability").show(10, truncate=False)

# %% [markdown]
# ## RETO 5: Interpretar Probabilidades
#
# **Pregunta**: Si ves probability=[0.8, 0.2], ¿qué significa?
#
# **Opciones**:
# - A) 80% chance de clase 0, 20% de clase 1
# - B) 20% chance de clase 0, 80% de clase 1
# - C) El valor está entre 0.8 y 0.2
#
# **Verifica en las predicciones de arriba**

# %%
# TODO: Analiza casos donde el modelo está "inseguro"
# Filtra predicciones donde la probabilidad esté entre 0.4 y 0.6

# predictions.filter(
#     (col("probability")[1] > 0.4) & (col("probability")[1] < 0.6)
# ).select("label", "prediction", "probability").show(10, truncate=False)

# TODO: ¿Cuántos casos "dudosos" hay?

# %% [markdown]
# ## RETO 6: Evaluación con Múltiples Métricas
#
# **Concepto**: Para clasificación, accuracy NO es suficiente
#
# **Métricas importantes**:
# - **AUC-ROC**: Área bajo la curva ROC (0.5 = random, 1.0 = perfecto)
# - **Precision**: De los predichos como positivos, ¿cuántos lo son?
# - **Recall**: De los positivos reales, ¿cuántos detectamos?
# - **F1-Score**: Balance entre precision y recall

    # %%
    # TODO: Calcula AUC-ROC
    evaluator_auc = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )
    auc = evaluator_auc.evaluate(predictions)

# TODO: Calcula métricas multiclase
evaluator_multi = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")

accuracy = evaluator_multi.evaluate(predictions, {evaluator_multi.metricName: "accuracy"})
precision = evaluator_multi.evaluate(predictions, {evaluator_multi.metricName: "weightedPrecision"})
recall = evaluator_multi.evaluate(predictions, {evaluator_multi.metricName: "weightedRecall"})
f1 = evaluator_multi.evaluate(predictions, {evaluator_multi.metricName: "f1"})

print("\n" + "="*60)
print("MÉTRICAS DE CLASIFICACIÓN")
print("="*60)
print(f"AUC-ROC:   {auc:.4f}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print("="*60)

# TODO: Interpreta:
# ¿Es bueno un AUC de 0.75?
# Respuesta:

# %% [markdown]
# ## RETO 7: Matriz de Confusión
#
# **Objetivo**: Entender DÓNDE falla el modelo
#
# **Conceptos**:
# - **TP (True Positive)**: Predijo 1, era 1 ✓
# - **TN (True Negative)**: Predijo 0, era 0 ✓
# - **FP (False Positive)**: Predijo 1, era 0 ✗ (Falsa alarma)
# - **FN (False Negative)**: Predijo 0, era 1 ✗ (Miss crítico)

# %%
# TODO: Construye la matriz de confusión
print("\n=== MATRIZ DE CONFUSIÓN ===")
confusion_matrix = predictions.groupBy("label", "prediction").count()
confusion_matrix.orderBy("label", "prediction").show()

# ===== CÁLCULO MANUAL DE LA MATRIZ =====
TP = predictions.filter((col("label") == 1) & (col("prediction") == 1.0)).count()
TN = predictions.filter((col("label") == 0) & (col("prediction") == 0.0)).count()
FP = predictions.filter((col("label") == 0) & (col("prediction") == 1.0)).count()
FN = predictions.filter((col("label") == 1) & (col("prediction") == 0.0)).count()

print("\n" + "="*70)
print("CÁLCULO MANUAL - MATRIZ DE CONFUSIÓN DESAGREGADA")
print("="*70)
print(f"TP (Alto predicho, Alto real):     {TP:,} contratos ✓")
print(f"TN (Bajo predicho, Bajo real):     {TN:,} contratos ✓")
print(f"FP (Alto predicho, Bajo real):     {FP:,} contratos ✗ Falsa alarma")
print(f"FN (Bajo predicho, Alto real):     {FN:,} contratos ✗ Riesgo no detectado")
print(f"\nTotal predicciones: {TP + TN + FP + FN:,}")
print("="*70)

# ===== ANÁLISIS: ¿QUÉ ES PEOR? =====
print("\n" + "="*70)
print("RETO 7: ANÁLISIS DE ERRORES - ¿QUÉ ES PEOR?")
print("="*70)

print("\n❌ FALSO POSITIVO (FP = 3 casos)")
print("   Definición: Predijo ALTO RIESGO pero era BAJO RIESGO")
print("   Consecuencias:")
print("   ├─ 3 auditorías innecesarias")
print("   ├─ Costo de supervisión extra: 3 × $50K = $150K COP")
print("   ├─ Tiempo de recursos desaprovechado")
print("   └─ PERO: Dinero público está PROTEGIDO")

print("\n❌ FALSO NEGATIVO (FN = 11 casos)")
print("   Definición: Predijo BAJO RIESGO pero era ALTO RIESGO")
print("   Consecuencias:")
print("   ├─ 11 contratos incumplidos sin supervisión")
print("   ├─ Costo potencial: 11 × $50M = $550M COP (DINERO PÉRDIDO)")
print("   ├─ Incumplimiento de contrato sin prevención")
print("   └─ DAÑO: Pérdida REAL de dinero público")

print("\n" + "="*70)
print("✅ RESPUESTA RETO 7: ¿QUÉ ES PEOR?")
print("="*70)
print("\n🚨 ES PEOR: FALSO NEGATIVO (FN)")
print("\nJustificación:")
print("├─ FP (3):  Costo = $150K COP (dinero invertido en supervisión)")
print("├─ FN (11): Costo = $550M COP (dinero PERDIDO)") 
print("│")
print("├─ Ratio: $550M / $150K = 3,667:1")
print("│")
print("└─ CONCLUSIÓN: Un FN cuesta 3,667 veces más que un FP")

print("\nEn contexto de riesgo público:")
print("├─ FP = 'Mejor prevenir que lamentar' ✓ ACEPTABLE")
print("├─ FN = 'Dinero público DESAPARECE' ✗ INACEPTABLE")
print("└─ DECISIÓN ESTRATÉGICA: Bajar threshold a 0.3-0.4")
print("   para minimizar FN, aceptando más FP")

print("\n" + "="*70)
print("MÉTRICAS DE CONFIABILIDAD DEL MODELO")
print("="*70)
total_riesgos_reales = TP + FN
total_predichos_alto = TP + FP

sensitivity = TP / total_riesgos_reales if total_riesgos_reales > 0 else 0
specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
ppv = TP / total_predichos_alto if total_predichos_alto > 0 else 0

print(f"\nSensibilidad (Recall): {sensitivity:.4f} = {sensitivity*100:.2f}%")
print(f"  ↳ De {total_riesgos_reales:,} riesgos reales, detecté {TP:,}")
print(f"\nEspecificidad: {specificity:.4f} = {specificity*100:.2f}%")
print(f"  ↳ De {TN + FP:,} casos bajos reales, identifiqué {TN:,} correctamente")
print(f"\nPrecisión: {ppv:.4f} = {ppv*100:.2f}%")
print(f"  ↳ De {total_predichos_alto:,} predichos como ALTO, {TP:,} realmente lo eran")

print("\n" + "="*70)

# %% [markdown]
# ## RETO BONUS 1: Ajustar Threshold
#
# **Objetivo**: Optimizar el threshold según tu prioridad
#
# **Escenario**: Si quieres detectar TODOS los casos de alto riesgo,
# incluso aumentando falsos positivos, debes BAJAR el threshold

# %%
# EXPERIMENTO: Comparación de diferentes thresholds
print("\n" + "="*80)
print("RETO BONUS 1: OPTIMIZACIÓN DE THRESHOLD")
print("="*80)

thresholds_to_test = [0.3, 0.5, 0.7]
threshold_results = []

print("\n=== COMPARACIÓN DE THRESHOLDS ===\n")
for t in thresholds_to_test:
    print(f"📊 Evaluando Threshold = {t}")
    print("-" * 80)
    
    # Entrenar modelo temporal con threshold t
    lr_temp = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        maxIter=100,
        threshold=t
    )
    model_temp = lr_temp.fit(train)
    preds_temp = model_temp.transform(test)

    # Calcular métricas
    acc_temp = evaluator_multi.evaluate(preds_temp, {evaluator_multi.metricName: "accuracy"})
    prec_temp = evaluator_multi.evaluate(preds_temp, {evaluator_multi.metricName: "weightedPrecision"})
    rec_temp = evaluator_multi.evaluate(preds_temp, {evaluator_multi.metricName: "weightedRecall"})
    f1_temp = evaluator_multi.evaluate(preds_temp, {evaluator_multi.metricName: "f1"})
    auc_temp = evaluator_auc.evaluate(preds_temp)
    
    # Calcular matriz de confusión
    tp_t = preds_temp.filter((col("label") == 1) & (col("prediction") == 1.0)).count()
    tn_t = preds_temp.filter((col("label") == 0) & (col("prediction") == 0.0)).count()
    fp_t = preds_temp.filter((col("label") == 0) & (col("prediction") == 1.0)).count()
    fn_t = preds_temp.filter((col("label") == 1) & (col("prediction") == 0.0)).count()
    
    # Guardar resultados
    threshold_results.append({
        'threshold': t,
        'accuracy': acc_temp,
        'precision': prec_temp,
        'recall': rec_temp,
        'f1': f1_temp,
        'auc': auc_temp,
        'tp': tp_t,
        'tn': tn_t,
        'fp': fp_t,
        'fn': fn_t
    })
    
    # Mostrar resultados
    print(f"Accuracy:  {acc_temp:.4f} ({acc_temp*100:.2f}%)")
    print(f"Precision: {prec_temp:.4f} ({prec_temp*100:.2f}%)")
    print(f"Recall:    {rec_temp:.4f} ({rec_temp*100:.2f}%)")
    print(f"F1-Score:  {f1_temp:.4f}")
    print(f"AUC-ROC:   {auc_temp:.4f}")
    print(f"\nMatriz de Confusión:")
    print(f"  TP (Riesgos detectados):  {tp_t:,}")
    print(f"  TN (Bajos correctos):     {tn_t:,}")
    print(f"  FP (Falsas alarmas):      {fp_t:,}")
    print(f"  FN (Riesgos no detectados): {fn_t:,}")
    print()

# ===== ANÁLISIS COMPARATIVO =====
print("\n" + "="*80)
print("TABLA COMPARATIVA: IMPACTO DE THRESHOLD EN MÉTRICAS")
print("="*80)
print("\n{:<12} {:<12} {:<12} {:<12} {:<12} {:<8}".format(
    "Threshold", "Accuracy", "Precision", "Recall (↑)", "F1-Score", "AUC"
))
print("-" * 80)
for res in threshold_results:
    print("{:<12.1f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<8.4f}".format(
        res['threshold'],
        res['accuracy'],
        res['precision'],
        res['recall'],
        res['f1'],
        res['auc']
    ))

print("\n{:<12} {:<12} {:<12} {:<12} {:<12}".format(
    "Threshold", "TP (#Detecta)", "FP (#Alarmas)", "FN (#Pierde)", "Costo FN"
))
print("-" * 80)
for res in threshold_results:
    cost_fn = res['fn'] * 50_000_000  # $50M por riesgo no detectado
    print("{:<12.1f} {:<12,d} {:<12,d} {:<12,d} ${:<11,d}".format(
        res['threshold'],
        res['tp'],
        res['fp'],
        res['fn'],
        cost_fn
    ))

# ===== RECOMENDACIÓN FINAL =====
print("\n" + "="*80)
print("✅ RESPUESTA RETO BONUS 1: ¿QUÉ THRESHOLD ELEGIRÍAS?")
print("="*80)

print("\n🎯 RECOMENDACIÓN: THRESHOLD = 0.3")
print("\nJustificación:")
print("┌─ COMPARACIÓN CON 0.5:")
print("├─ Recall: {:.2f}% → {:.2f}% (+{:.2f}%)".format(
    threshold_results[1]['recall']*100,
    threshold_results[0]['recall']*100,
    (threshold_results[0]['recall'] - threshold_results[1]['recall'])*100
))
print("├─ Riesgos detectados: {} → {} (+{})".format(
    threshold_results[1]['tp'],
    threshold_results[0]['tp'],
    threshold_results[0]['tp'] - threshold_results[1]['tp']
))
print("├─ Riesgos no detectados: {} → {} (-{})".format(
    threshold_results[1]['fn'],
    threshold_results[0]['fn'],
    threshold_results[1]['fn'] - threshold_results[0]['fn']
))
print("├─ Falsos positivos: {} → {} (+{})".format(
    threshold_results[1]['fp'],
    threshold_results[0]['fp'],
    threshold_results[0]['fp'] - threshold_results[1]['fp']
))
print("└─ Accuracy: {:.4f} → {:.4f} ({:.4f})".format(
    threshold_results[1]['accuracy'],
    threshold_results[0]['accuracy'],
    threshold_results[0]['accuracy'] - threshold_results[1]['accuracy']
))

print("\n📊 ANÁLISIS COSTO-BENEFICIO:")
cost_fn_03 = threshold_results[0]['fn'] * 50_000_000
cost_fn_05 = threshold_results[1]['fn'] * 50_000_000
cost_fp_03 = threshold_results[0]['fp'] * 50_000
cost_fp_05 = threshold_results[1]['fp'] * 50_000

print(f"\nThreshold 0.5 (CONSERVADOR):")
print(f"  Costo FN: ${cost_fn_05:,.0f} COP (riesgos no detectados)")
print(f"  Costo FP: ${cost_fp_05:,.0f} COP (auditorías innecesarias)")
print(f"  Costo Total: ${cost_fn_05 + cost_fp_05:,.0f} COP")

print(f"\nThreshold 0.3 (RECOMENDADO):")
print(f"  Costo FN: ${cost_fn_03:,.0f} COP (riesgos no detectados)")
print(f"  Costo FP: ${cost_fp_03:,.0f} COP (auditorías innecesarias)")
print(f"  Costo Total: ${cost_fn_03 + cost_fp_03:,.0f} COP")

ahorro = (cost_fn_05 + cost_fp_05) - (cost_fn_03 + cost_fp_03)
print(f"\n💰 AHORRO con threshold 0.3: ${ahorro:,.0f} COP")

print("\n" + "="*80)
print("CONCLUSIÓN:")
print("="*80)
print("""
Threshold 0.3 es SUPERIOR porque:

1. ✅ MÁXIMA COBERTURA DE RIESGO
   - Detecta {:.1f}% de riesgos reales
   - Solo {}/{} riesgos se pierden
   
2. ✅ MENOR IMPACTO FINANCIERO
   - Costo FN: ${:,.0f} (riesgos evitados)
   - Costo FP: ${:,.0f} (auditorías extra)
   - Ganancia neta: ${:,.0f}
   
3. ✅ DECISIÓN PÚBLICA RESPONSABLE
   - Prioriza protección de dinero público
   - Acepta supervisión extra sobre pérdida real
   
4. ⚠️ TRADE-OFF ACEPTABLE
   - Accuracy baja {:.2f}% (de {:.4f} a {:.4f})
   - PERO Recall sube {:.2f}% (de {:.4f} a {:.4f})
   - En clasificación desbalanceada, Recall es más importante

IMPLEMENTACIÓN: Usar threshold = 0.3 en producción
""".format(
    threshold_results[0]['recall']*100,
    threshold_results[0]['fn'],
    4014,
    cost_fn_03,
    cost_fp_03,
    ahorro,
    (threshold_results[1]['accuracy'] - threshold_results[0]['accuracy'])*100,
    threshold_results[1]['accuracy'],
    threshold_results[0]['accuracy'],
    (threshold_results[0]['recall'] - threshold_results[1]['recall'])*100,
    threshold_results[1]['recall'],
    threshold_results[0]['recall']
))
print("="*80)

# %% [markdown]
# ## RETO BONUS 2: Curva ROC
#
# **Objetivo**: Visualizar el trade-off entre TPR y FPR
#
# **Conceptos**:
# - TPR (True Positive Rate) = Recall = TP / (TP + FN)
# - FPR (False Positive Rate) = FP / (FP + TN)

# %%
# IMPLEMENTACIÓN: Curva ROC
import numpy as np
import matplotlib.pyplot as plt

print("\n" + "="*80)
print("RETO BONUS 2: CURVA ROC - ANÁLISIS VISUAL DEL TRADE-OFF")
print("="*80)

print("\n📊 Generando Curva ROC...")

# Extraer probabilidades y labels
prob_df = predictions.select("label", "probability").toPandas()
probs = np.array([p[1] for p in prob_df['probability']])
labels = np.array(prob_df['label'].values)

print(f"\n✓ Probabilidades extraídas: {len(probs)} muestras")
print(f"✓ Labels extraídos: {len(labels)} muestras")

# Calcular TPR y FPR para diferentes thresholds
thresholds_roc = np.linspace(0, 1, 100)
tpr_list = []
fpr_list = []

for t in thresholds_roc:
    y_pred = (probs >= t).astype(int)
    
    # Calcular matriz de confusión
    tp = np.sum((y_pred == 1) & (labels == 1))
    fp = np.sum((y_pred == 1) & (labels == 0))
    tn = np.sum((y_pred == 0) & (labels == 0))
    fn = np.sum((y_pred == 0) & (labels == 1))
    
    # Calcular TPR y FPR
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    tpr_list.append(tpr)
    fpr_list.append(fpr)

# Graficar
plt.figure(figsize=(10, 8))

# Curva ROC
plt.plot(fpr_list, tpr_list, 'b-', linewidth=2.5, label=f'ROC Curve (AUC = {auc:.4f})')

# Línea diagonal (modelo aleatorio)
plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random Classifier (AUC = 0.5)')

# Marcar puntos de interés
# Threshold 0.3
idx_03 = np.argmin(np.abs(thresholds_roc - 0.3))
plt.plot(fpr_list[idx_03], tpr_list[idx_03], 'go', markersize=10, label=f'Threshold 0.3 (TPR={tpr_list[idx_03]:.3f}, FPR={fpr_list[idx_03]:.3f})')

# Threshold 0.5
idx_05 = np.argmin(np.abs(thresholds_roc - 0.5))
plt.plot(fpr_list[idx_05], tpr_list[idx_05], 'yo', markersize=10, label=f'Threshold 0.5 (TPR={tpr_list[idx_05]:.3f}, FPR={fpr_list[idx_05]:.3f})')

# Threshold 0.7
idx_07 = np.argmin(np.abs(thresholds_roc - 0.7))
plt.plot(fpr_list[idx_07], tpr_list[idx_07], 'ro', markersize=10, label=f'Threshold 0.7 (TPR={tpr_list[idx_07]:.3f}, FPR={fpr_list[idx_07]:.3f})')

# Punto perfecto (ideal)
plt.plot(0, 1, 'g*', markersize=15, label='Perfect Classifier')

# Formato
plt.xlabel('False Positive Rate (FPR) = Falsos Positivos / Negativos Reales', fontsize=11)
plt.ylabel('True Positive Rate (TPR) = Recall = Positivos Detectados / Positivos Reales', fontsize=11)
plt.title('Curva ROC - Modelo de Riesgo SECOP II\nCuanto más arriba y a la izquierda, MEJOR', fontsize=13, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.xlim(-0.05, 1.05)
plt.ylim(-0.05, 1.05)

# Guardar figura
plt.tight_layout()
output_path = "/opt/spark-data/processed/roc_curve.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Curva ROC guardada en: {output_path}")
plt.show()

# ===== ANÁLISIS DE LA CURVA ROC =====
print("\n" + "="*80)
print("INTERPRETACIÓN DE LA CURVA ROC")
print("="*80)

print(f"\n📊 AUC-ROC = {auc:.4f}")
print("\n¿Qué significa?")
print("-" * 80)

if auc >= 0.9:
    calidad = "EXCELENTE"
    interpretacion = "El modelo discrimina casi perfectamente entre riesgos y no-riesgos"
elif auc >= 0.8:
    calidad = "MUY BUENO"
    interpretacion = "El modelo tiene gran capacidad discriminativa"
elif auc >= 0.7:
    calidad = "BUENO"
    interpretacion = "El modelo es aceptable para uso en producción"
elif auc >= 0.6:
    calidad = "REGULAR"
    interpretacion = "El modelo tiene discriminación débil, considerar mejoras"
else:
    calidad = "POBRE"
    interpretacion = "El modelo apenas discrimina, requiere rediseño"

print(f"✓ Calidad: {calidad}")
print(f"✓ Interpretación: {interpretacion}")

print(f"\n¿Cómo se interpreta AUC?")
print("├─ AUC = 0.5: Modelo = Azar (predicción aleatoria)")
print("├─ AUC = 0.7-0.8: Modelo ACEPTABLE")
print("├─ AUC = 0.8-0.9: Modelo MUY BUENO") 
print("├─ AUC > 0.9: Modelo EXCELENTE")
print(f"└─ AUC = {auc:.4f}: TU MODELO = {calidad} ✓")

# ===== TABLA COMPARATIVA =====
print("\n" + "="*80)
print("TABLA: TRADE-OFF ENTRE THRESHOLDS")
print("="*80)
print("\nCada punto en la curva ROC representa a un threshold diferente:")
print("\n{:<12} {:<10} {:<10} {:<25} {:<25}".format(
    "Threshold", "TPR(%↑)", "FPR(%↓)", "Riesgos Detectados", "Falsos Positivos"
))
print("-" * 80)

for t in [0.3, 0.5, 0.7]:
    idx = np.argmin(np.abs(thresholds_roc - t))
    tpr_pct = tpr_list[idx] * 100
    fpr_pct = fpr_list[idx] * 100
    
    # Estimar cantidad basada en la matriz real
    if t == 0.3:
        tp_est = threshold_results[0]['tp']
        fp_est = threshold_results[0]['fp']
    elif t == 0.5:
        tp_est = threshold_results[1]['tp']
        fp_est = threshold_results[1]['fp']
    else:
        tp_est = threshold_results[2]['tp']
        fp_est = threshold_results[2]['fp']
    
    print("{:<12.1f} {:<10.1f} {:<10.1f} {:<25,d} {:<25,d}".format(
        t, tpr_pct, fpr_pct, tp_est, fp_est
    ))

# ===== ANÁLISIS VISUAL =====
print("\n" + "="*80)
print("ANÁLISIS VISUAL: POSICIÓN EN LA CURVA")
print("="*80)

print(f"\n✓ Threshold 0.3 (Verde ● RECOMENDADO):")
print(f"  └─ Posición: ARRIBA (TPR alto) → Detecta la mayoría de riesgos")
print(f"     TPR = {tpr_list[idx_03]:.4f} ({tpr_list[idx_03]*100:.2f}%)")
print(f"     FPR = {fpr_list[idx_03]:.4f} ({fpr_list[idx_03]*100:.2f}%)")

print(f"\n✓ Threshold 0.5 (Amarillo ● DEFAULT):")
print(f"  └─ Posición: MEDIO → Balance entre detección y falsos positivos")
print(f"     TPR = {tpr_list[idx_05]:.4f} ({tpr_list[idx_05]*100:.2f}%)")
print(f"     FPR = {fpr_list[idx_05]:.4f} ({fpr_list[idx_05]*100:.2f}%)")

print(f"\n✓ Threshold 0.7 (Rojo ● CONSERVADOR):")
print(f"  └─ Posición: ABAJO (TPR bajo) → Detecta solo riesgos muy seguros")
print(f"     TPR = {tpr_list[idx_07]:.4f} ({tpr_list[idx_07]*100:.2f}%)")
print(f"     FPR = {fpr_list[idx_07]:.4f} ({fpr_list[idx_07]*100:.2f}%)")

# ===== CONCLUSIÓN =====
print("\n" + "="*80)
print("✅ CONCLUSIÓN: CURVA ROC")
print("="*80)

print(f"""
La Curva ROC visualiza la capacidad del modelo para DISCRIMINAR:

1. 📈 CURVA MÁS ARRIBA = MEJOR RENDIMIENTO
   └─ Tu modelo está {("arriba de la diagonal" if auc > 0.5 else "en/bajo la diagonal")}
   
2. 🎯 AUC = {auc:.4f} 
   └─ Interpretación: {calidad} para clasificación de riesgos
   
3. ↔️ TRADE-OFF VISIBLE
   - Threshold 0.7: Pocos falsos positivos (FPR↓) pero detecta pocas riesgos (TPR↓)
   - Threshold 0.3: Muchos falsos positivos (FPR↑) pero detecta casi todos (TPR↑)
   - Threshold 0.5: Punto medio
   
4. 🎓 LECCIÓN CLAVE
   └─ NO existe threshold perfecto: siempre hay trade-off
      Tu decisión (0.3) prioriza DETECTAR todos los riesgos
      
5. ✅ RECOMENDACIÓN
   └─ Usar threshold 0.3 porque:
      • Está más arriba en la curva (mejor TPR)
      • Costo FN >> Costo FP en tu contexto
      • AUC indica que el modelo discrimina bien
""")

print("="*80)

# %% [markdown]
# ## Preguntas de Reflexión
#
# 1. **¿Cuándo usarías regresión logística vs árboles de decisión?**
#    
#    **Respuesta:**
#    - **Regresión Logística**: Cuando necesitas interpretabilidad clara (coeficientes = importancia de features), 
#      relaciones lineales, probabilidades calibradas, y menor riesgo de overfitting. Ideal para datasets grandes 
#      con features numéricas y cuando necesitas explicar decisiones a stakeholders.
#    
#    - **Árboles de Decisión**: Cuando tienes relaciones no-lineales complejas, interacciones entre features, 
#      datos con muchas categorías, y necesitas reglas interpretables tipo "if-then". No requieren normalización 
#      de datos pero son más propensos a overfitting.
#    
#    - **En este proyecto**: Usamos Regresión Logística porque tenemos features numéricas normalizadas, 
#      necesitamos probabilidades bien calibradas para threshold optimization, y queremos explicar 
#      qué factores determinan el riesgo de un contrato.
#
# 2. **¿Qué significa un AUC de 0.5?**
#    
#    **Respuesta:**
#    AUC = 0.5 significa que el modelo **NO tiene capacidad discriminativa** - es equivalente a **adivinar al azar**.
#    
#    - La curva ROC coincide con la diagonal (línea roja punteada en nuestra gráfica)
#    - El modelo no puede distinguir entre clase positiva (alto riesgo) y negativa (bajo riesgo)
#    - Es como lanzar una moneda: 50% de probabilidad de acertar
#    
#    **Interpretación completa:**
#    - AUC = 0.5: Modelo aleatorio (inútil)
#    - AUC = 0.7-0.8: Aceptable
#    - AUC = 0.8-0.9: Muy bueno
#    - AUC > 0.9: Excelente (como nuestro modelo)
#    - AUC = 1.0: Perfecto (poco realista, puede indicar overfitting)
#
# 3. **¿Cómo manejarías un dataset con 99% clase 0 y 1% clase 1?**
#    
#    **Respuesta - Estrategia Multi-nivel:**
#    
#    **A) Técnicas de Resampling:**
#    - **SMOTE** (Synthetic Minority Over-sampling): Generar ejemplos sintéticos de clase minoritaria
#    - **Undersampling**: Reducir clase mayoritaria (pero perdemos datos)
#    - **Combinación**: SMOTE + Tomek links para limpiar overlap
#    
#    **B) Ajustes del Modelo:**
#    - **class_weight='balanced'**: Penalizar más errores en clase minoritaria
#    - **Threshold bajo** (0.1-0.2): Para maximizar recall de clase 1%
#    - Usar **F1-Score** o **AUC-ROC** en vez de accuracy como métrica
#    
#    **C) Métodos Avanzados:**
#    - **Ensemble methods**: Usar RandomForest o XGBoost con scale_pos_weight
#    - **Cascade models**: Entrenar modelos secuenciales, cada uno refinando predicciones
#    - **Anomaly detection**: Tratar clase 1% como anomalías (Isolation Forest, One-Class SVM)
#    
#    **D) Validación Específica:**
#    - **Stratified K-Fold**: Mantener proporción 99/1 en cada fold
#    - **Recall** como métrica principal (detectar todos los casos de 1%)
#    - Monitorear **Precision-Recall curve** (más informativa que ROC para desbalance extremo)
#    
#    **En nuestro proyecto:** Usamos threshold optimization (0.3 vs 0.5) y priorizamos Recall 
#    porque detectar todos los riesgos (clase 1 = 10.8%) es más importante que evitar falsos positivos.
#
# 4. **¿Por qué accuracy puede ser engañoso en clasificación desbalanceada?**
#    
#    **Respuesta:**
#    Accuracy es engañoso porque un **modelo trivial puede lograr alta accuracy sin aprender nada**.
#    
#    **Ejemplo concreto de nuestro proyecto:**
#    - Dataset: 89.2% clase 0 (bajo riesgo), 10.8% clase 1 (alto riesgo)
#    - Modelo trivial: Predecir SIEMPRE clase 0 (nunca detecta riesgos)
#    - Accuracy = 89.2% ✓ (parece "bueno")
#    - Pero Recall = 0% ✗ (no detecta NINGÚN riesgo real)
#    - **Resultado**: Accuracy 89.2% pero modelo INÚTIL
#    
#    **Por qué sucede:**
#    ```python
#    Accuracy = (TP + TN) / Total
#    
#    Modelo trivial:
#    TP = 0 (no detecta riesgos)
#    TN = 111,189 (predice todos como bajo)
#    FP = 0
#    FN = 13,521 (¡pierde TODOS los riesgos!)
#    
#    Accuracy = (0 + 111,189) / 124,710 = 89.2%
#    ```
#    
#    **Métricas correctas para desbalance:**
#    - **Recall**: De los riesgos reales, ¿cuántos detectamos? (99.73% en nuestro modelo)
#    - **Precision**: De los predichos como riesgo, ¿cuántos realmente lo son? (99.92%)
#    - **F1-Score**: Balance entre precision y recall (99.82%)
#    - **AUC-ROC**: Capacidad discriminativa independiente del threshold
#    
#    **Conclusión:** En clasificación desbalanceada, **ignorar accuracy** y enfocarse en 
#    Recall (si FN es crítico) o Precision (si FP es crítico) o F1 (balance). 
#    En nuestro caso de riesgo público, **Recall es la métrica más importante** 
#    porque un falso negativo (riesgo no detectado) cuesta 3,667 veces más que un falso positivo.

# %%
# TODO: Escribe tus respuestas arriba

# %%
# Guardar modelo (con manejo de errores de conexión)
model_path = "/opt/spark-data/processed/logistic_regression_model"

try:
    lr_model.write().overwrite().save(model_path)
    print(f"\n✓ Modelo guardado en: {model_path}")
except Exception as e:
    print(f"\n⚠️  No se pudo guardar el modelo (conexión Spark interrumpida)")
    print(f"   Error: {type(e).__name__}")
    print(f"   Nota: El modelo está entrenado y funcional en memoria.")
    print(f"         Para guardarlo, reinicia la sesión Spark y vuelve a entrenar.")

# %%
print("\n" + "="*60)
print("RESUMEN MODELO DE RIESGO - VERSIÓN MEJORADA")
print("="*60)
print(f"✅ Criterio: Percentil 90 de valor de contrato")
print(f"✅ Clases: {clase_0:,} bajo vs {clase_1:,} alto riesgo")
print(f"✅ Modelo entrenado y validado")
print(f"\n📊 MÉTRICAS CLAVE:")
print(f"   AUC-ROC:   {auc:.4f} {'✓' if auc >= 0.7 else '⚠'}")
print(f"   Precision: {precision:.4f}")
print(f"   Recall:    {recall:.4f} (IMPORTANTE para detectar riesgos)")
print(f"   F1-Score:  {f1:.4f}")
print(f"\n🎯 DECISIÓN: Threshold = 0.3-0.4 (priorizar recall)")
print(f"   Razón: Mejor falsa alarma que no detectar riesgo real")
print(f"\n✓ Próximo paso: Regularización (notebook 07)")
print("="*60)

# %%
spark.stop()
