#!/bin/sh
# Pruebas A y B (2026-12-07), en omarchy. ¿Qué aportan los términos −θ·d_c y −λ·b̂_c de la puntuación?
#   A: el agente final con sus θ y λ aprendidos frente a la misma red con θ = λ = 0 (solo evaluación), y la heurística en la misma máquina
#      (las diferencias de redondeo entre equipos cambian algunas decisiones del agente: todo A corre aquí).
#   B: el agente entrenado desde cero solo con la red (θ y λ fijos en 0, --congelar-terminos), con la misma semilla y configuración que el
#      agente final, y su curva en la validación (puntos cercanos a 0, 10, 20, 50, 100, 200 y 300 mil decisiones).
# Reanudable: entrenar sigue desde <salida>.estado y evaluar solo corre las filas que faltan. Resultados en archivos nuevos:
#   salidas/experimentos/pruebaA_<rec>.csv, pruebaB_<rec>.csv; modelos en salidas/modelos/pruebas_ab/
#   setsid nohup sh experimentos/pruebas_ab_remoto.sh > salidas/registros/pruebas_ab.log 2>&1 &
cd ~/asrs-trabajador-b3f/simulador-asrs || exit 1
export ASRS_INFO_SALIDA=anticipacion OMP_NUM_THREADS=1
PY=.venv/bin/python; M=salidas/modelos/pruebas_ab; R=salidas/registros
mkdir -p $M $R
VAL="--escenarios todos --replicas 2 --semilla-inicial 200001 --tareas 20000"
CFG="--atribuir --propia --gamma 0.9 --cercania-inicial 0 --peso-bloqueo 1.0 --puntos-control --escenarios todos --congelar-terminos"
completo() { "$PY" -c "import json, sys; c = json.load(open('$1.json'))['curva']; sys.exit(0 if c and c[-1]['pasos'] >= $2 else 1)" 2>/dev/null; }

echo "$(date '+%F %H:%M') inicia B (entrenamientos)"
for rec in fcfs fcfs_accesible; do
  ( until completo $M/solo_red_$rec.pt 300000; do
      $PY scripts/experimentos.py entrenar --pasos 300000 --salida $M/solo_red_$rec.pt --recuperacion $rec --semilla 0 $CFG >> $R/pruebaB_entrenar_$rec.log 2>&1 || sleep 60
    done ) &
done

echo "$(date '+%F %H:%M') inicia A"
for rec in fcfs fcfs_accesible; do
  $PY scripts/experimentos.py evaluar --bloque pruebaA_$rec --recuperaciones $rec $VAL --procesos 3 \
    --metodos mas_cercana_grua "agente:con_terminos=salidas/modelos/final_cero/agente_$rec.pt" "agente:sin_terminos=$M/agente_${rec}_sin_terminos.pt" \
    >> $R/pruebaA_$rec.log 2>&1
done
echo "$(date '+%F %H:%M') termina A"

wait
echo "$(date '+%F %H:%M') terminan los entrenamientos de B"
for rec in fcfs fcfs_accesible; do
  P=$("$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$M/solo_red_$rec.pt.pc') if n.endswith('.pt'))
print(' '.join(sorted({f'{min(p, key=lambda q: abs(q - m)):07d}' for m in (0, 10000, 20000, 50000, 100000, 200000, 300000)})))")
  MET=""; for p in $P; do MET="$MET agente:solo_red_$rec@$p=$M/solo_red_$rec.pt.pc/$p.pt"; done
  $PY scripts/experimentos.py evaluar --bloque pruebaB_$rec --recuperaciones $rec $VAL --procesos 7 --metodos $MET >> $R/pruebaB_$rec.log 2>&1
done
echo "$(date '+%F %H:%M') termina pruebas_ab"
