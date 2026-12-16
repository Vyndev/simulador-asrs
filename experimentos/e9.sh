#!/bin/sh
# E9: el agente con pedidos conocidos (ASRS_INFO_SALIDA=anticipacion: cada recuperación se conoce con la anticipación real entre pedido y
# despacho de ecommerce-roy-bansal-2020, mediana 39,7 h). Dos preguntas, con criterios fijados antes de ver resultados:
#   a  parte de la regla D (k = 10, l = 10), recompensa propia, gamma 0,9. Aporta si su ventaja media en los 54 casos (27 escenarios ×
#      2 reglas, 2 semillas de validación) supera en 3 puntos o más a la mejor regla fija con la misma información.
#   z  parte de la más cercana (l = 0), recompensa propia, gamma 0,9: la red aprende sola a usar la información si llega a 1 punto o
#      menos de la regla D con la misma información.
#   nohup sh experimentos/e9.sh > salidas/registros/e9.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python
M=salidas/modelos/e9; R=salidas/registros; mkdir -p $M $R
export ASRS_INFO_SALIDA=anticipacion
entrenar() {  # entrenar <nombre> <recuperación> <argumentos...>
  v=$1; rec=$2; shift 2
  for intento in 1 2 3; do
    "$PY" scripts/experimentos.py entrenar --pasos 300000 --escenarios todos --recuperacion $rec --puntos-control --atribuir --propia \
      --gamma 0.9 --cercania-inicial 10 --salida $M/$v.pt "$@" >> $R/e9_$v.log 2>&1 && return 0
    sleep 30
  done
  return 1
}
evaluar() {  # evaluar <nombre> <recuperación>: el punto de ~150 000 y el último
  v=$1; rec=$2
  P=$("$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$M/$v.pt.pc') if n.endswith('.pt'))
print(' '.join(f'{x:07d}' for x in sorted({next(q for q in p if q >= 150000), p[-1]})))")
  MET=""; for p in $P; do MET="$MET agente:$v@$p=$M/$v.pt.pc/$p.pt"; done
  "$PY" scripts/experimentos.py evaluar --bloque e9_$v --escenarios todos --recuperaciones $rec --replicas 2 --semilla-inicial 200001 \
    --tareas 20000 --metodos $MET --procesos 2 >> $R/e9_eval_$v.log 2>&1
}
echo "$(date '+%F %H:%M') inicia e9"
for rec in fcfs fcfs_accesible; do
  (entrenar a_$rec $rec --peso-bloqueo 1.0 && evaluar a_$rec $rec) &
  (entrenar z_$rec $rec --peso-bloqueo 0.0 && evaluar z_$rec $rec) &
done
wait
echo "$(date '+%F %H:%M') termina e9"
