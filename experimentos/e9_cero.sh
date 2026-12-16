#!/bin/sh
# Curva de aprendizaje del agente final desde cero: misma configuración que E9a (pedidos conocidos, recompensa propia, gamma 0,9,
# 300 000 decisiones) con los dos pesos en cero (k = 0 y l = k·w = 0): la red parte de una elección casi uniforme entre candidatas.
# Responde si la red descubre sola la regla de no tapar palés. Se evalúan los puntos de control cercanos a 0, 10, 20, 50, 100, 200 y
# 300 mil decisiones en la validación fija (27 escenarios × semillas 200 001-2, 20 000 tareas), la misma de la escalera y de E9a.
# Espera a que terminen B3, B0 con FCFS estricta y B4 para no competir por la CPU.
#   nohup sh experimentos/e9_cero.sh > salidas/registros/e9_cero.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python
M=salidas/modelos/e9; R=salidas/registros; mkdir -p $M $R
export ASRS_INFO_SALIDA=anticipacion
echo "$(date '+%F %H:%M') espera a B3, B0 estricta y B4"
while pgrep -f "bloque b3f" >/dev/null || pgrep -f "bloque b0f --" >/dev/null || pgrep -f "bloque b4f" >/dev/null; do sleep 120; done
echo "$(date '+%F %H:%M') inicia e9_cero"
entrenar() {  # entrenar <recuperación>
  rec=$1
  for intento in 1 2 3; do
    "$PY" scripts/experimentos.py entrenar --pasos 300000 --escenarios todos --recuperacion $rec --puntos-control --atribuir --propia \
      --gamma 0.9 --cercania-inicial 0 --peso-bloqueo 1.0 --salida $M/cero_$rec.pt >> $R/e9_cero_$rec.log 2>&1 && return 0
    sleep 30
  done
  return 1
}
evaluar() {  # evaluar <recuperación>
  rec=$1
  P=$("$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$M/cero_$rec.pt.pc') if n.endswith('.pt'))
print(' '.join(sorted({f'{min(p, key=lambda q: abs(q - m)):07d}' for m in (0, 10000, 20000, 50000, 100000, 200000, 300000)})))")
  MET=""; for p in $P; do MET="$MET agente:cero_$rec@$p=$M/cero_$rec.pt.pc/$p.pt"; done
  "$PY" scripts/experimentos.py evaluar --bloque e9cero_$rec --escenarios todos --recuperaciones $rec --replicas 2 --semilla-inicial 200001 \
    --tareas 20000 --metodos $MET --procesos 3 >> $R/e9cero_eval_$rec.log 2>&1
}
for rec in fcfs fcfs_accesible; do
  (entrenar $rec && evaluar $rec) &
done
wait
echo "$(date '+%F %H:%M') termina e9_cero"
