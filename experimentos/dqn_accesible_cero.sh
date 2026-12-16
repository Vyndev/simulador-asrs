#!/bin/sh
# DQN del B0 desde cero con FCFS entre accesibles (semillas 0 a 2), de uno en uno en la GPU, después de los de FCFS estricta.
# Separado de recalculo_cero.sh el 2026-12-07: los dos carriles de DQN a la vez (2,5 + 1,4 GB de memoria de repetición, creciendo)
# agotaron la memoria de este equipo. Se reanuda: un entrenamiento completo no se repite.
#   nohup sh experimentos/dqn_accesible_cero.sh > salidas/registros/dqn_accesible_cero.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python; PYG=$(cd ../simulador-asrs && pwd)/.venv-gpu/bin/python
R=salidas/registros; M=salidas/modelos/final_cero; L=salidas/locks
export ASRS_INFO_SALIDA=anticipacion
completo() { "$PY" -c "import json, sys; c = json.load(open('$1.json'))['curva']; sys.exit(0 if c and c[-1]['pasos'] >= $2 else 1)" 2>/dev/null; }
echo "$(date '+%F %H:%M') espera a los DQN de FCFS estricta"
until completo $M/b0_dqn_fcfs_s0.pt 300000 && completo $M/b0_dqn_fcfs_s1.pt 300000 && completo $M/b0_dqn_fcfs_s2.pt 300000; do sleep 120; done
for s in 0 1 2; do
  n=b0c_dqn_fcfs_accesible_s$s
  for intento in 1 2 3 4 5; do completo $M/b0_dqn_fcfs_accesible_s$s.pt 300000 && break
    echo "$(date '+%F %H:%M') inicia $n (intento $intento)"
    flock $L/$n.lock "$PYG" scripts/experimentos.py entrenar --pasos 300000 --salida $M/b0_dqn_fcfs_accesible_s$s.pt --recuperacion fcfs_accesible \
      --semilla $s --algoritmo dqn --dispositivo cuda --cercania-inicial 0 --peso-bloqueo 1.0 --puntos-control --escenarios todos >> $R/$n.log 2>&1 || sleep 60
  done
  completo $M/b0_dqn_fcfs_accesible_s$s.pt 300000 && echo "$(date '+%F %H:%M') termina $n" || echo "$(date '+%F %H:%M') $n falló"
done
echo "$(date '+%F %H:%M') termina dqn_accesible_cero"
