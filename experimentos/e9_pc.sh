#!/bin/sh
# Parada temprana del agente E9a: evalúa en la validación fija (27 escenarios × semillas 200 001-2) los puntos de control cercanos a
# 10, 25, 50, 75 y 100 mil decisiones; la duración del entrenamiento del agente final se elige con estos resultados.
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python; M=salidas/modelos/e9
export ASRS_INFO_SALIDA=anticipacion
until grep -q "termina e9" salidas/registros/e9.log; do sleep 60; done
for rec in fcfs fcfs_accesible; do
  P=$("$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$M/a_$rec.pt.pc') if n.endswith('.pt'))
print(' '.join(sorted({f'{min(p, key=lambda q: abs(q - m)):07d}' for m in (10000, 25000, 50000, 75000, 100000)})))")
  MET=""; for p in $P; do MET="$MET agente:a_$rec@$p=$M/a_$rec.pt.pc/$p.pt"; done
  "$PY" scripts/experimentos.py evaluar --bloque e9pc_a_$rec --escenarios todos --recuperaciones $rec --replicas 2 --semilla-inicial 200001 \
    --tareas 20000 --metodos $MET --procesos 3 >> salidas/registros/e9pc_$rec.log 2>&1 &
done
wait
echo "$(date '+%F %H:%M') termina e9_pc"
