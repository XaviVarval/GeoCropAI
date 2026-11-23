#!/bin/sh
set -eu

# Inicializa los volúmenes nombrados desde los artefactos que ya existen en el
# checkout. La operación es idempotente: no reemplaza datos restaurados o
# entrenados previamente en Docker.

mkdir -p \
  /target/data \
  /target/models/checkpoints \
  /target/models/geocropai/modelos \
  /target/models/geocropai/resultados \
  /target/mlflow

if [ ! -e /target/data/raw/SECTOR_2_MOD_XGBOOST.csv ] && [ -d /seed/data ]; then
  cp -a /seed/data/. /target/data/
fi

if [ ! -e /target/models/checkpoints/modelo_cerezo_rf.pkl ] && [ -d /seed/modelos ]; then
  cp -a /seed/modelos/. /target/models/checkpoints/
fi

# Candidatos generados por el proyecto integrado, si el respaldo está
# disponible en el checkout.
if [ ! -e /target/models/checkpoints/candidates ] && [ -d /seed/checkpoints/candidates ]; then
  mkdir -p /target/models/checkpoints/candidates
  cp -a /seed/checkpoints/candidates/. /target/models/checkpoints/candidates/
fi

# El framework GeoCropAI vendorizado usa un namespace propio dentro del mismo
# volumen para no mezclar sus artefactos con los checkpoints de la API.
if [ ! -e /target/models/geocropai/modelos/xgboost_model.pkl ] && [ -d /seed/modelos ]; then
  cp -a /seed/modelos/. /target/models/geocropai/modelos/
fi
if [ ! -e /target/models/geocropai/resultados/experiments ] && [ -d /seed/resultados ]; then
  cp -a /seed/resultados/. /target/models/geocropai/resultados/
fi

# La imagen final usa UID 1000. El bootstrap corre como root para poder
# preparar volúmenes Docker nuevos sin exigir una operación manual posterior.
chown -R 1000:1000 /target/data /target/models /target/mlflow
touch /tmp/bootstrap.done
echo "Runtime volumes initialized"
