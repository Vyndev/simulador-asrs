#!/bin/sh
# E4e y E4f: como E4a y E4b pero parten de la más cercana (w = 0): la red y el peso de bloqueo tienen que aprender a evitar los bloqueos.
# E4: la red parte de la regla de la salida estimada (más cercana con penalización w por bloquear) y aprende encima de ella, con la
# recompensa atribuida. Un solo escenario (inventario sintético, variabilidad real, llenado 70 %), 150 000 decisiones, en paralelo:
#   a  recompensa propia (solo lo que causa cada decisión), gamma 0,9, k inicial 10
#   b  como a con k inicial 3 (la red pesa más frente a la regla base)
#   c  recompensa atribuida con el resto del intervalo, gamma 0,99, k inicial 10 (control de «propia»)
#   d  como a con otra semilla de entrenamiento (repetibilidad)
# Con k pequeño la política inicial sigue siendo la regla (la red evaluada elige el máximo, sin sorteo), pero los pesos de la red pueden
# moverla: con k = 50 la red no alcanzaba a apartarse de la más cercana (E3).
#   nohup sh experimentos/e4.sh <w> > salidas/registros/e4.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
W=0
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python
ESC=inventario_sintetico/real/0.7
M=salidas/modelos/e4; R=salidas/registros; mkdir -p $M $R
VAL="--escenarios $ESC --recuperaciones fcfs --replicas 2 --semilla-inicial 200001 --tareas 20000"
PASOS=150000
export ASRS_INFO_SALIDA=estimada

entrenar() {
  v=$1; shift
  for intento in 1 2 3; do
    "$PY" scripts/experimentos.py entrenar --pasos $PASOS --escenarios $ESC --recuperacion fcfs --puntos-control --atribuir \
      --peso-bloqueo $W --salida $M/$v.pt "$@" >> $R/e4_$v.log 2>&1 && return 0
    sleep 30
  done
  return 1
}

evaluar_pc() {
  v=$1
  PUNTOS=$("$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$M/$v.pt.pc') if n.endswith('.pt'))
print(' '.join(f'{x:07d}' for x in sorted({next(q for q in p if q >= m) for m in (0, 30000, 60000, 100000) if m <= p[-1]} | {p[-1]})))")
  METODOS=""; for p in $PUNTOS; do METODOS="$METODOS agente:$v@$p=$M/$v.pt.pc/$p.pt"; done
  "$PY" scripts/experimentos.py evaluar --bloque e4_$v $VAL --metodos $METODOS --procesos 1 >> $R/e4_eval_$v.log 2>&1
}

echo "$(date '+%F %H:%M') inicia e4ef: parte de la más cercana (w = 0)"
(entrenar e --propia --gamma 0.9 --cercania-inicial 10 && evaluar_pc e) &
(entrenar f --propia --gamma 0.9 --cercania-inicial 3 && evaluar_pc f) &
wait
echo "$(date '+%F %H:%M') termina e4ef"
