import streamlit as st
import pandas as pd
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras #, layers, regularizers
from keras import layers, regularizers

# Título de la aplicación
st.title("Visor de abandono")
st.write("Grupo 19 - Aprendizaje automático.")

df = pl.read_excel("ImputadosLimpiosPruebas.xlsx")
st.write("Tabla de datos:")
st.dataframe(df)

cantidadSegmentos = 4
randomState = 42
umbral = 0.50
nSplits = 5
epochs = 150
batch_size = 64
patience = 10
keras.utils.set_random_seed(randomState)

models = {
        'MLP': tf.keras.Sequential([
            tf.keras.layers.Input(shape=(44,)),
            tf.keras.layers.Dense(units=45, activation="relu"),
            tf.keras.layers.Dense(units=90, activation="leaky_relu"),
            tf.keras.layers.Dense(units=45, activation="swish"),
            tf.keras.layers.Dense(units=1, activation="sigmoid")
            ]), # Modelo 10

        'DNN': tf.keras.Sequential([
            tf.keras.layers.Input(shape=(44,)),
            tf.keras.layers.Dense(units=45, activation="relu"),
            tf.keras.layers.Dense(units=90, activation="leaky_relu"),
            tf.keras.layers.Dense(units=90, activation="swish"),
            tf.keras.layers.Dense(units=90, activation="leaky_relu"),
            tf.keras.layers.Dense(units=45, activation="relu"),
            tf.keras.layers.Dense(units=1, activation="sigmoid")
            ]), # Modelo 11

        'MLP regularizada': tf.keras.Sequential([
            tf.keras.layers.Input(shape=(44,)),
            tf.keras.layers.Dense(
                units=45,
                activation="relu",
                kernel_regularizer=keras.regularizers.L1L2(
                    l1=0.00001,
                    l2=0.001
                    )
                ),
            tf.keras.layers.Dense(
                units=90,
                activation="leaky_relu",
                kernel_regularizer=keras.regularizers.L1L2(
                    l1=0.00001,
                    l2=0.001
                    )
                ),
            tf.keras.layers.Dense(
                units=45,
                activation="swish",
                kernel_regularizer=keras.regularizers.L1L2(
                    l1=0.00001,
                    l2=0.001
                    )
                ),
            tf.keras.layers.Dense(units=1, activation="sigmoid")
            ]), # Modelo 12

        'MLP con Dropout': tf.keras.Sequential([
            tf.keras.layers.Input(shape=(44,)),
            tf.keras.layers.Dense(units=45, activation="relu"),
            keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(units=90, activation="leaky_relu"),
            keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(units=45, activation="swish"),
            keras.layers.Dropout(0.30), #*
            tf.keras.layers.Dense(units=1, activation="sigmoid")
            ]), # Modelo 13

        'MLP con Batch Normalization': tf.keras.Sequential([
            tf.keras.layers.Input(shape=(44,)),
            tf.keras.layers.Dense(units=45, use_bias="False"),
            keras.layers.BatchNormalization(
                momentum=0.99,
                epsilon=0.001,
                center=True,
                scale=True
            ),
            keras.layers.Activation("relu"),
            tf.keras.layers.Dense(units=90, use_bias="False"),
            keras.layers.BatchNormalization(
                momentum=0.99,
                epsilon=0.001,
                center=True,
                scale=True
            ),
            keras.layers.Activation("relu"),
            tf.keras.layers.Dense(units=45, use_bias="False"),
            keras.layers.BatchNormalization(
                momentum=0.99,
                epsilon=0.001,
                center=True,
                scale=True
            ),
            keras.layers.Activation("relu"),
            tf.keras.layers.Dense(units=1, activation="sigmoid")
            ]), # Modelo 14
    }

dfExactitud = pl.read_excel("exactitud.xlsx")
st.write("Tabla de Exactitud:")
st.dataframe(dfExactitud)

dfPredicciones = pl.read_excel("predicciones.xlsx")
st.write("Tabla de Predicciones:")
st.dataframe(dfPredicciones)

st.write("Resumen de Predicciones:")

resumen = dfPredicciones.select(
    pl.lit(0).alias("Categoría"),
    *[(pl.col(c) == 0).sum().alias(c)
      for c in dfPredicciones.columns]
).vstack(
    dfPredicciones.select(
        pl.lit(1).alias("Categoría"),
        *[(pl.col(c) == 1).sum().alias(c)
          for c in dfPredicciones.columns]
    )
)

st.dataframe(resumen)
#===============================================================================

import streamlit as st
import polars as pl

df = pl.read_excel("ImputadosLimpiosPruebas.xlsx")

st.sidebar.header("Filtros de datos")

# Copia de los datos originales
dfFiltrado = df.clone()

# Restablecer filtros
if st.sidebar.button("Restablecer filtros", use_container_width=True):
    for key in list(st.session_state.keys()):
        if key.startswith("filtro_"):
            del st.session_state[key]

    st.rerun()

# Seleccionar columnas que se desean filtrar
columnasFiltro = st.sidebar.multiselect(
    "Variables para filtrar:",
    options=df.columns,
    key="filtro_columnas"
)

# Generar filtros dinámicamente
for columna in columnasFiltro:

    tipo = df.schema[columna]

    # Variables numéricas
    if tipo.is_numeric():

        minimo = df[columna].min()
        maximo = df[columna].max()

        if minimo is not None and maximo is not None:

            if minimo < maximo:

                rango = st.sidebar.slider(
                    label=columna,
                    min_value=minimo,
                    max_value=maximo,
                    value=(minimo, maximo),
                    key=f"filtro_{columna}"
                )

                dfFiltrado = dfFiltrado.filter(
                    pl.col(columna).is_between(
                        rango[0], rango[1]
                    )
                )

    # Variables categóricas
    else:

        categorias = (
            df[columna]
            .drop_nulls()
            .unique()
            .sort()
            .to_list()
        )

        seleccion = st.sidebar.multiselect(
            label=columna,
            options=categorias,
            default=categorias,
            key=f"filtro_{columna}"
        )

        dfFiltrado = dfFiltrado.filter(
            pl.col(columna).is_in(seleccion)
        )

# Mostrar tabla filtrada
st.write("Tabla de datos:")

st.dataframe(
    dfFiltrado,
    use_container_width=True,
    hide_index=True,
    height=450
)
#=====================================================================

col1, col2, col3, col4 = st.columns(4)

total = df.height
filtrados = dfFiltrado.height
excluidos = total - filtrados

porcentaje = filtrados / total * 100 if total else 0

col1.metric("Total registros", total)
col2.metric("Registros filtrados", filtrados)
col3.metric("Registros excluidos", excluidos)
col4.metric("Participación", f"{porcentaje:.2f}%")
#====================================================================

columna = "Contract"

categorias = df[columna].unique().sort().to_list()

seleccion = st.segmented_control(
    "Tipo de contrato:",
    options=categorias,
    selection_mode="multi",
    default=categorias
)

dfFiltrado = dfFiltrado.filter(
    pl.col(columna).is_in(seleccion)
)

st.dataframe(dfFiltrado)

#=======================================================================
