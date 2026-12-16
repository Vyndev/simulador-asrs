#!/bin/sh
# Entrenamientos con PPO del recálculo desde cero, para correr en el segundo equipo (omarchy) mientras este equipo termina otros bloques:
# el agente (semilla 0, cada regla) y PPO semillas 1 y 2 del B0 (cada regla). Misma configuración que experimentos/e9_cero.sh y
# experimentos/recalculo_cero.sh. Un hilo de torch por entrenamiento para no sobresuscribir los 8 núcleos.
# Se puede relanzar: un entrenamiento completo no se repite y uno a medias se reanuda.
#   nohup sh experimentos/entrenar_cero_remoto.sh > salidas/registros/entrenar_cero_remoto.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; R=salidas/registros; mkdir -p $R salidas/modelos/e9 salidas/modelos/final_cero
export ASRS_INFO_SALIDA=anticipacion OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CFG="--atribuir --propia --gamma 0.9 --cercania-inicial 0 --peso-bloqueo 1.0 --puntos-control --escenarios todos"
completo() { "$PY" -c "import json, sys; c = json.load(open('$1.json'))['curva']; sys.exit(0 if c and c[-1]['pasos'] >= $2 else 1)" 2>/dev/null; }
entrenar() {  # entrenar <nombre> <salida.pt> <argumentos...>
  n=$1; salida=$2; shift 2
  for intento in 1 2 3 4 5; do completo "$salida" 300000 && { echo "$(date '+%F %H:%M') termina $n"; return 0; }
    echo "$(date '+%F %H:%M') inicia $n (intento $intento)"
    "$PY" scripts/experimentos.py entrenar --pasos 300000 --salida "$salida" "$@" >> $R/$n.log 2>&1 || sleep 60; done
  completo "$salida" 300000 && echo "$(date '+%F %H:%M') termina $n" || echo "$(date '+%F %H:%M') $n falló"
}
for rec in fcfs fcfs_accesible; do
  entrenar e9_cero_$rec salidas/modelos/e9/cero_$rec.pt --recuperacion $rec $CFG &
  for s in 1 2; do entrenar b0c_ppo_${rec}_s$s salidas/modelos/final_cero/b0_ppo_${rec}_s$s.pt --recuperacion $rec --semilla $s $CFG & done
done
wait
echo "$(date '+%F %H:%M') termina entrenar_cero_remoto"
