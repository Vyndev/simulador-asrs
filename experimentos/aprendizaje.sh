#!/bin/sh
# Curva de aprendizaje del agente: evalúa los puntos de control de un entrenamiento en réplicas de validación fijas.
# Validación: los 27 escenarios con la semilla 200 001 (disjunta de las de entrenamiento, 1 a 5 000, y de las de evaluación, desde
# 100 001), episodios de 20 000 tareas, el largo de los episodios de entrenamiento. Cada entrenamiento escribe su propio CSV,
# salidas/experimentos/aprendizaje_<etiqueta>_<recuperación>.csv, así varias evaluaciones pueden correr a la vez.
#   sh experimentos/aprendizaje.sh <entrenamiento.pt> <etiqueta> <recuperación> [procesos]
# Toma el punto inicial y, para cada meta de decisiones, el primer punto de control que la alcanza, más el último.
# Las referencias (heurística, regla sin entrenar y candidata al azar) van en aprendizaje_ref.csv (ver experimentos/comentarios.sh).
PY=${PY:-.venv/bin/python}
RUTA=$1; ETIQUETA=$2; REC=$3; PROCESOS=${4:-4}
METAS=${METAS:-"0 10000 20000 35000 50000 75000 100000 150000 200000 300000 450000 600000 900000 1200000 1500000 1800000"}
PUNTOS=$($PY -c "
import os, sys
puntos = sorted(int(n[:-3]) for n in os.listdir('$RUTA.pc') if n.endswith('.pt'))
elegidos = {next(p for p in puntos if p >= m) for m in map(int, '$METAS'.split()) if m <= puntos[-1]} | {puntos[-1]}
print(' '.join(f'{p:07d}' for p in sorted(elegidos)))")
METODOS=""
for p in $PUNTOS; do
  METODOS="$METODOS agente:$ETIQUETA@$p=$RUTA.pc/$p.pt"
done
$PY scripts/experimentos.py evaluar --bloque aprendizaje_${ETIQUETA}_$REC --escenarios todos --metodos $METODOS --recuperaciones $REC \
  --replicas 1 --semilla-inicial 200001 --tareas 20000 --procesos $PROCESOS
