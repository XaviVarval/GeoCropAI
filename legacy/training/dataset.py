"""DEPRECATED

Legacy dataset helper archived outside ``src/``.

Replaced by: ``src/dataset_loader.py``
Deprecated on: 2026-07-12
Reason: replaced by ``DatasetLoader`` within ``TrainingPipeline v2``.
New location: ``legacy/training/dataset.py``
This module is retained only for historical reference and is not part of the official API.
"""

# ==========================================================
# DATASET.PY
# Carga y preparación del dataset para entrenamiento
# GeoCropAI
# ==========================================================

import pandas as pd

from sklearn.model_selection import train_test_split

from config import *

# ==========================================================
# COLUMNAS A ELIMINAR
# ==========================================================

COLUMNAS_DESCARTAR = [

    "system:index",

    ".geo",

    "especie_original"

]

# ==========================================================
# CARGA DATASET
# ==========================================================

def load_dataset():

    print("=" * 60)
    print("CARGANDO DATASET")
    print("=" * 60)

    # ------------------------------------------------------

    if not DATASET.exists():

        raise FileNotFoundError(
            f"\nNo existe el dataset:\n{DATASET}"
        )

    # ------------------------------------------------------

    df = pd.read_csv(DATASET)

    if df.empty:
        raise ValueError(
            "\nEl dataset está vacío."
        )

    print(f"\nDataset : {DATASET.name}")

    print(f"Registros : {len(df):,}")

    print(f"Columnas : {len(df.columns)}")

    # ------------------------------------------------------
    # Eliminar columnas innecesarias
    # ------------------------------------------------------

    eliminar = []

    for c in COLUMNAS_DESCARTAR:

        if c in df.columns:

            eliminar.append(c)

    if eliminar:

        df = df.drop(columns=eliminar)

        print("\nColumnas eliminadas:")

        print(eliminar)

    # ------------------------------------------------------
    # Verificación columna clase
    # ------------------------------------------------------

    if "clase" not in df.columns:

        raise ValueError(
            "\nEl dataset no contiene la columna 'clase'."
        )

    # ------------------------------------------------------
    # Valores nulos
    # ------------------------------------------------------

    nulos = df.isnull().sum().sum()

    if nulos > 0:

        print(
            f"\nADVERTENCIA: {nulos} valores nulos encontrados."
        )

        print("Serán eliminados.")

        df = df.dropna()

    # ------------------------------------------------------
    # Variables
    # ------------------------------------------------------

    variables = list(
        df.drop(columns=["clase"]).columns
    )

    X = df[variables]

    y = df["clase"]

    print(f"\nVariables predictoras : {len(variables)}")

    # ------------------------------------------------------
    # Distribución clases
    # ------------------------------------------------------

    print("\nDistribución clases")

    print(
        y.value_counts().sort_index()
    )

    print("\nPorcentaje por clase")

    print(
        (y.value_counts(normalize=True) * 100).round(2)
    )

    # ------------------------------------------------------
    # Train Test
    # ------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y

    )

    print("\nTrain :", len(X_train))

    print("Test  :", len(X_test))

    print("=" * 60)

    if len(variables) == 0:
        raise ValueError(
        "\nNo existen variables predictoras."
    )

    return (

        X_train,

        X_test,

        y_train,

        y_test,

        variables,

        df

    )

# ==========================================================
# SOLO INFORMACIÓN
# ==========================================================

def dataset_info():

    df = pd.read_csv(DATASET)

    print(df.info())

    print(df.describe())

# ==========================================================
# CARGAR DATASET COMPLETO
# ==========================================================

def load_full_dataset():

    df = pd.read_csv(DATASET)

    eliminar = []

    for c in COLUMNAS_DESCARTAR:

        if c in df.columns:

            eliminar.append(c)

    if eliminar:

        df = df.drop(columns=eliminar)

    return df
