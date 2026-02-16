# %% [markdown]
# # Notebook 01: Ingesta de Datos
#
# **Objetivo**: Descargar y cargar datos de contratos públicos desde la API de Datos Abiertos Colombia (SECOP II).
#
# **Dataset**: SECOP II - Contratos Electrónicos
#
# **Fuente**: https://www.datos.gov.co/Gastos-Gubernamentales/SECOP-II-Contratos-Electr-nicos/jbjy-vk9h
#
# ## Actividades:
# 1. Configurar SparkSession con Delta Lake
# 2. Descargar dataset usando API Socrata (opcional) o leer CSV local
# 3. Explorar esquema inicial
# 4. Guardar en formato Parquet optimizado

# %%
# Importar librerías
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_date, year, month
import os

# %%
# Configurar SparkSession
# Conectamos al cluster Spark Master
spark = SparkSession.builder \
    .appName("SECOP_Ingesta") \
    .master("local[*]") \
    .config("spark.executor.memory", "2g") \
    .config("spark.driver.memory", "1g") \
    .getOrCreate()

print(f"Spark Version: {spark.version}")
print(f"Spark Master: {spark.sparkContext.master}")

# %%
# OPCIÓN 1: Descargar datos desde API de Datos Abiertos Colombia
# Nota: Este dataset puede ser muy grande (varios GB), por lo que limitamos a 100k registros
# Para producción, considera descargar el CSV completo manualmente

# Dataset ID: jbjy-vk9h
# API Endpoint: https://www.datos.gov.co/resource/jbjy-vk9h.json

print("Descargando datos desde API Socrata...")
print("Nota: Limitamos a 100,000 registros para el ejercicio práctico")

# Usando requests para descargar datos (alternativa a sodapy)
import requests
import json

# URL de la API con límite de registros
api_url = "https://www.datos.gov.co/resource/jbjy-vk9h.json?$limit=1000"

response = requests.get(api_url)
data = response.json()

print(f"Registros descargados: {len(data)}")

# Guardar JSON localmente
json_path = "/opt/spark-data/raw/secop_contratos.json"
os.makedirs(os.path.dirname(json_path), exist_ok=True)

with open(json_path, 'w', encoding='utf-8') as f:
    for record in data:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')

print(f"Datos guardados en: {json_path}")

# %%
# OPCIÓN 2: Leer desde JSON descargado
print("Leyendo datos desde JSON...")
df_raw = spark.read.json(json_path)

print(f"Total de registros: {df_raw.count()}")
print(f"Total de columnas: {len(df_raw.columns)}")

# %%
# Explorar esquema del dataset
print("\n=== ESQUEMA DEL DATASET ===")
df_raw.printSchema()

# %%
# Mostrar primeras filas
print("\n=== PRIMERAS 5 FILAS ===")
df_raw.show(5, truncate=False)

# %%
# Mostrar nombres de columnas
print("\n=== COLUMNAS DISPONIBLES ===")
for col_name in df_raw.columns:
    print(f"- {col_name}")

# %%
# Estadísticas básicas del dataset
print("\n=== INFORMACIÓN DEL DATASET ===")
print(f"Registros totales: {df_raw.count():,}")
print(f"Columnas totales: {len(df_raw.columns)}")

# %%
# Seleccionar columnas clave para el análisis de ML
# Nota: Los nombres de columnas pueden variar según la versión del dataset
# Ajusta según las columnas disponibles

columnas_clave = [
  "referencia_del_contrato",
    "nit_entidad",
    "nombre_entidad",
    "departamento",
    "ciudad",
    "tipo_de_contrato",
    "valor_del_contrato",
    "fecha_de_firma",
    "duraci_n_del_contrato",   # reemplaza plazo / plazo_de_ejec...
    "proveedor_adjudicado",    # reemplaza nombre_del_proveedor
    "estado_contrato"
]

#Limpieza de datos.
from pyspark.sql import functions as F
from pyspark.sql import types as T

# =========================
# 0) Utilidades
# =========================

def normalize_whitespace(col):
    """Trim + colapsa espacios y elimina tabs/saltos."""
    return F.trim(F.regexp_replace(F.regexp_replace(col, r"[\r\n\t]+", " "), r"\s+", " "))

# Lista de tokens "basura" comunes en SECOP que conviene volver NULL
NULL_TOKENS = [
    "no definido", "no definida", "no aplica", "no aplicable",
    "sin definir", "sin informacion", "sin información",
    "n/a", "na", "", "null", "none", "-"
]

def nullify_common_tokens(col):
    """Convierte tokens típicos (no definido, no aplica, etc.) a NULL (case-insensitive)."""
    c = F.lower(normalize_whitespace(col))
    return F.when(c.isNull(), F.lit(None)) \
            .when(c.isin([t.lower() for t in NULL_TOKENS]), F.lit(None)) \
            .otherwise(normalize_whitespace(col))

def parse_timestamp(col):
    """
    Parse robusto:
    - primero intenta ISO con milisegundos: yyyy-MM-dd'T'HH:mm:ss.SSS
    - luego ISO sin milisegundos
    - luego solo fecha
    """
    c = normalize_whitespace(col)
    return F.coalesce(
        F.to_timestamp(c, "yyyy-MM-dd'T'HH:mm:ss.SSS"),
        F.to_timestamp(c, "yyyy-MM-dd'T'HH:mm:ss"),
        F.to_timestamp(c, "yyyy-MM-dd"),
    )

def parse_boolean_si_no(col):
    """Mapea 'Si/No' (y variantes) a boolean; lo demás -> NULL."""
    c = F.lower(normalize_whitespace(col))
    return (F.when(c.isNull(), F.lit(None).cast("boolean"))
             .when(c.isin("si", "sí", "s"), F.lit(True))
             .when(c.isin("no", "n"), F.lit(False))
             .otherwise(F.lit(None).cast("boolean")))

def parse_money_double(col):
    """
    Convierte strings monetarios a double:
    - elimina símbolos y separadores no numéricos
    - conserva signo y punto decimal
    Nota: si vienen valores con coma decimal europea, se puede extender.
    """
    c = normalize_whitespace(col)
    # Quita todo excepto dígitos, signo y punto
    cleaned = F.regexp_replace(c, r"[^0-9\.\-]", "")
    # Si queda vacío, NULL
    return F.when(cleaned == "", F.lit(None).cast("double")).otherwise(cleaned.cast("double"))

def parse_int(col):
    c = normalize_whitespace(col)
    cleaned = F.regexp_replace(c, r"[^0-9\-]", "")
    return F.when(cleaned == "", F.lit(None).cast("int")).otherwise(cleaned.cast("int"))

# =========================
# 1) Normalización general de strings
# =========================

df = df_raw

# Identifica columnas string (en tu schema casi todas lo son)
string_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, T.StringType)]

# Aplica trim + nullify tokens comunes en columnas string
for c in string_cols:
    df = df.withColumn(c, nullify_common_tokens(F.col(c)))

# =========================
# 2) Fechas -> timestamp
# =========================

date_cols = [
    "fecha_de_firma",
    "fecha_de_inicio_del_contrato",
    "fecha_de_fin_del_contrato",
    "fecha_de_notificaci_n_de_prorrogaci_n",
    "fecha_inicio_liquidacion",
    "fecha_fin_liquidacion",
    "ultima_actualizacion",
]

for c in date_cols:
    if c in df.columns:
        df = df.withColumn(c, parse_timestamp(F.col(c)))

# =========================
# 3) Montos -> double
# =========================

money_cols = [
    "valor_del_contrato",
    "valor_pagado",
    "valor_facturado",
    "valor_amortizado",
    "valor_de_pago_adelantado",
    "valor_pendiente_de_pago",
    "valor_pendiente_de",
    "valor_pendiente_de_ejecucion",
    "saldo_cdp",
    "saldo_vigencia",
]

for c in money_cols:
    if c in df.columns:
        df = df.withColumn(c, parse_money_double(F.col(c)))

# =========================
# 4) Flags Si/No -> boolean
# =========================

bool_cols = [
    "es_pyme",
    "es_grupo",
    "habilita_pago_adelantado",
    "liquidaci_n",
    "reversion",
    "el_contrato_puede_ser_prorrogado",
    "espostconflicto",
    "obligaci_n_ambiental",
    "obligaciones_postconsumo",
    "presupuesto_general_de_la_nacion_pgn",
    "recursos_de_credito",
    "recursos_propios",
    "sistema_general_de_participaciones",
    "sistema_general_de_regal_as",
    "entidad_centralizada",
]

for c in bool_cols:
    if c in df.columns:
        df = df.withColumn(c, parse_boolean_si_no(F.col(c)))

# =========================
# 5) Duración: duraci_n_del_contrato (string) -> int (días/meses según venga)
#    Nota: en SECOP este campo suele venir como número en texto, pero a veces trae unidades.
#    Estrategia: extrae el primer número como duración_num.
# =========================

if "duraci_n_del_contrato" in df.columns:
    df = df.withColumn(
        "duracion_num",
        parse_int(F.regexp_extract(F.col("duraci_n_del_contrato"), r"(-?\d+)", 1))
    )

# =========================
# 6) Aplanar urlproceso.url
# =========================

if "urlproceso" in df.columns:
    df = df.withColumn("urlproceso_url", F.col("urlproceso.url")).drop("urlproceso")

# =========================
# 7) Selección de columnas clave (ML-ready)
#    (Ajustada a tu schema real)
# =========================

columnas_clave_ml = [
    "referencia_del_contrato",
    "nit_entidad",
    "nombre_entidad",
    "departamento",
    "ciudad",
    "tipo_de_contrato",
    "modalidad_de_contratacion",
    "estado_contrato",
    "proveedor_adjudicado",
    "fecha_de_firma",
    "valor_del_contrato",
    "duracion_num",
    "urlproceso_url",
]

columnas_clave_ml = [c for c in columnas_clave_ml if c in df.columns]

df_clean = df
df_ml = df_clean.select(*columnas_clave_ml)

# =========================
# 8) Checks rápidos de calidad (recomendado)
# =========================

print("=== CHECKS BÁSICOS ===")
print("Registros:", df_clean.count())
print("Columnas df_clean:", len(df_clean.columns))
print("Columnas df_ml:", len(df_ml.columns))

# Null rates en columnas críticas
crit = [c for c in ["fecha_de_firma", "valor_del_contrato", "estado_contrato", "modalidad_de_contratacion"] if c in df_clean.columns]
if crit:
    exprs = [F.round(F.mean(F.col(c).isNull().cast("double")) * 100, 2).alias(f"null_%_{c}") for c in crit]
    df_clean.select(*exprs).show(truncate=False)

# Rangos
if "fecha_de_firma" in df_clean.columns:
    df_clean.select(
        F.min("fecha_de_firma").alias("min_fecha_de_firma"),
        F.max("fecha_de_firma").alias("max_fecha_de_firma")
    ).show(truncate=False)

if "valor_del_contrato" in df_clean.columns:
    df_clean.select(
        F.min("valor_del_contrato").alias("min_valor"),
        F.expr("percentile_approx(valor_del_contrato, 0.5)").alias("p50_valor"),
        F.max("valor_del_contrato").alias("max_valor")
    ).show(truncate=False)


# Verificar qué columnas existen realmente
columnas_disponibles = [col for col in columnas_clave if col in df_clean.columns]
print(f"\n=== COLUMNAS SELECCIONADAS ({len(columnas_disponibles)}) ===")
for col in columnas_disponibles:
    print(f"- {col}")


# %%
# Filtrar columnas disponibles
if columnas_disponibles:
    df_selected = df_clean.select(*columnas_disponibles)
else:
    # Si no encontramos las columnas esperadas, usamos todas
    print("ADVERTENCIA: No se encontraron las columnas esperadas. Usando todas las columnas.")
    df_selected = df_clean

# %%
# Guardar en formato Parquet optimizado
output_path = "/opt/spark-data/raw/secop_contratos.parquet"
print(f"\n=== GUARDANDO EN FORMATO PARQUET ===")
print(f"Ruta: {output_path}")

df_selected.write \
    .mode("overwrite") \
    .parquet(output_path)

print("Datos guardados exitosamente en formato Parquet")

# %%
# Verificar que el archivo se guardó correctamente
print("\n=== VERIFICACIÓN ===")
df_verificacion = spark.read.parquet(output_path)
print(f"Registros en Parquet: {df_verificacion.count():,}")
print(f"Columnas en Parquet: {len(df_verificacion.columns)}")

# %%
# Resumen final
df_verificacion = spark.read.parquet(output_path)

print("\n" + "="*60)
print("RESUMEN DE INGESTA (VERIFICADO EN DISCO)")
print("="*60)
print(f"✓ Registros en Parquet: {df_verificacion.count():,}")
print(f"✓ Columnas en Parquet: {len(df_verificacion.columns)}")
print(f"✓ Ubicación: {output_path}")
print("="*60)

df_verificacion.printSchema()
df_verificacion.show(5, truncate=False)

# %%
# Detener SparkSession
spark.stop()
print("SparkSession finalizada")