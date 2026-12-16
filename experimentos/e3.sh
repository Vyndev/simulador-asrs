#!/bin/sh
# Prueba rápida de la recompensa atribuida (docs/2026-12-05-comentarios-directores.md, opción 3) en un solo escenario: inventario
# sintético, variabilidad real, llenado 70 %, donde la regla clarividente le gana 22 % a la candidata más cercana con ruido de ±0,1 entre
# semillas. Variantes, 150 000 decisiones cada una (7,5 episodios de 20 000 tareas), en paralelo:
#   A  información perfecta de salida (oráculo) + recompensa atribuida
#   B  información perfecta + recompensa actual (control de A: separa el efecto de la recompensa del de entrenar en un escenario)
#   C  información estimada (fila FCFS / tasa diaria del SKU) + recompensa atribuida
#   D  regla clarividente con la información estimada, sin red (control de C)
# Se puede interrumpir y volver a lanzar: los entrenamientos reanudan y las evaluaciones corren solo lo que falta.
#   nohup sh experimentos/e3.sh > salidas/registros/e3.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python
ESC=inventario_sintetico/real/0.7
M=salidas/modelos/e3; R=salidas/registros; mkdir -p $M $R
VAL="--escenarios $ESC --recuperaciones fcfs --replicas 2 --semilla-inicial 200001 --tareas 20000"
PASOS=150000

entrenar() {  # entrenar <variante> <info> <argumentos...>
  v=$1; info=$2; shift 2
  for intento in 1 2 3; do
    ASRS_INFO_SALIDA=$info "$PY" scripts/experimentos.py entrenar --pasos $PASOS --escenarios $ESC --recuperacion fcfs --puntos-control \
      --salida $M/$v.pt "$@" >> $R/e3_$v.log 2>&1 && return 0
    sleep 30
  done
  return 1
}

evaluar_pc() {  # evaluar_pc <variante> <info>: punto inicial, ~50 000, ~100 000 y el último
  v=$1; info=$2
  PUNTOS=$("$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$M/$v.pt.pc') if n.endswith('.pt'))
print(' '.join(f'{x:07d}' for x in sorted({next(q for q in p if q >= m) for m in (0, 50000, 100000) if m <= p[-1]} | {p[-1]})))")
  METODOS=""; for p in $PUNTOS; do METODOS="$METODOS agente:$v@$p=$M/$v.pt.pc/$p.pt"; done
  ASRS_INFO_SALIDA=$info "$PY" scripts/experimentos.py evaluar --bloque e3_$v $VAL --metodos $METODOS --procesos 2 >> $R/e3_eval_$v.log 2>&1
}

echo "$(date '+%F %H:%M') inicia e3"
ASRS_INFO_SALIDA=estimada "$PY" scripts/experimentos.py evaluar --bloque e3_D $VAL --metodos regla_clarividente --procesos 2 >> $R/e3_eval_D.log 2>&1 &
ASRS_INFO_SALIDA=oraculo "$PY" scripts/experimentos.py evaluar --bloque e3_ref $VAL --metodos mas_cercana_grua cercana_sin_regla regla_clarividente --procesos 2 >> $R/e3_eval_ref.log 2>&1 &
(entrenar A oraculo --atribuir && evaluar_pc A oraculo) &
(entrenar B oraculo && evaluar_pc B oraculo) &
(entrenar C estimada --atribuir && evaluar_pc C estimada) &
wait
echo "$(date '+%F %H:%M') termina e3"
