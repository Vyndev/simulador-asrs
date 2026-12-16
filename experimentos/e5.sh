#!/bin/sh
# E5: la prueba que queda para el aprendizaje. La regla D gana mucho en unos escenarios y pierde hasta 25 puntos en otros (e-commerce con
# variabilidad alta, FCFS entre accesibles): ninguna regla fija sirve en todos. El agente parte de D y entrena en los 27 escenarios con
# la información estimada de salida y la recompensa atribuida; el aprendizaje aporta si aprende cuándo confiar en la estimación.
#   a  recompensa propia, gamma 0,9, k = 10, l = 10 (E4a)      c  recompensa atribuida con el intervalo, gamma 0,99 (E4c)
# Criterio fijado antes de ver resultados: la ventaja media del agente en los 54 casos (27 escenarios × 2 reglas, 2 semillas de
# validación) supera en 3 puntos o más a la mejor de las dos reglas fijas (más cercana o D).
#   nohup sh experimentos/e5.sh > salidas/registros/e5.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python
M=salidas/modelos/e5; R=salidas/registros; mkdir -p $M $R
export ASRS_INFO_SALIDA=estimada
entrenar() {  # entrenar <nombre> <recuperación> <argumentos...>
  v=$1; rec=$2; shift 2
  for intento in 1 2 3; do
    "$PY" scripts/experimentos.py entrenar --pasos 600000 --escenarios todos --recuperacion $rec --puntos-control --atribuir \
      --peso-bloqueo 1.0 --cercania-inicial 10 --salida $M/$v.pt "$@" >> $R/e5_$v.log 2>&1 && return 0
    sleep 30
  done
  return 1
}
evaluar() {  # evaluar <nombre> <recuperación>: el último punto y el de ~150 000
  v=$1; rec=$2
  P=$("$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$M/$v.pt.pc') if n.endswith('.pt'))
print(' '.join(f'{x:07d}' for x in sorted({next(q for q in p if q >= 150000), p[-1]})))")
  MET=""; for p in $P; do MET="$MET agente:$v@$p=$M/$v.pt.pc/$p.pt"; done
  "$PY" scripts/experimentos.py evaluar --bloque e5_$v --escenarios todos --recuperaciones $rec --replicas 2 --semilla-inicial 200001 \
    --tareas 20000 --metodos $MET --procesos 2 >> $R/e5_eval_$v.log 2>&1
}
echo "$(date '+%F %H:%M') inicia e5"
for rec in fcfs fcfs_accesible; do
  (entrenar a_$rec $rec --propia --gamma 0.9 && evaluar a_$rec $rec) &
  (entrenar c_$rec $rec --gamma 0.99 && evaluar c_$rec $rec) &
done
wait
echo "$(date '+%F %H:%M') termina e5"
