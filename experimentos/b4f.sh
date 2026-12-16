#!/bin/sh
# B4 (generalización) con el agente final: la ventaja en la validación fija (semillas 200 001-2, con la que se eligió la parada) frente a
# la ventaja en semillas nuevas (300 001-2), mismos 27 escenarios × 2 reglas y episodios de 20 000 tareas. Mann-Whitney entre ambas.
#   nohup sh experimentos/b4f.sh > salidas/registros/b4f_cadena.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python; M=salidas/modelos/final
export ASRS_INFO_SALIDA=anticipacion
nice -n 10 "$PY" scripts/experimentos.py evaluar --bloque b4f --escenarios todos --replicas 2 --semilla-inicial 300001 --tareas 20000 \
  --procesos 1 --metodos mas_cercana_grua "agente=$M/agente_{rec}.pt" >> salidas/registros/b4f.log 2>&1
echo "$(date '+%F %H:%M') termina b4f"
