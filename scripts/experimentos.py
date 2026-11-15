"""Experimentos de la tesis: entrena el agente y evalúa los métodos en réplicas pareadas (bloques B0 a B4 del capítulo 6).

  python scripts/experimentos.py entrenar --recuperacion fcfs --pasos 1000000 --salida salidas/modelos/agente_fcfs.pt
  python scripts/experimentos.py evaluar --bloque b2 --metodos heuristicas agente --modelo-fcfs ... --modelo-fcfs_accesible ...

Cada corrida evaluada es una fila de salidas/experimentos/<bloque>.csv. Si el archivo ya tiene la fila, la corrida se salta, así que una
evaluación interrumpida se retoma con el mismo comando. Las semillas de entrenamiento (1 a 5 000) y de evaluación (100 001 en adelante)
son disjuntas.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del proyecto, para importar asrs
import argparse
import csv
import json
import multiprocessing as mp
import random as rnd
import time

import numpy as np

from asrs.agente.politica import PoliticaAgente
from asrs.config import cargar_configuracion, config_a_json, config_desde_json
from asrs.control.controlador_grua import ControladorGrua
from asrs.dominio.item import Item
from asrs.politicas.registro import POLITICAS_ASIGNACION, crear_politica, crear_politica_recuperacion
from asrs.simulacion.simulacion import Simulacion

FUENTES = ("ecommerce", "calzado", "inventario_sintetico")
VARIABILIDADES = ("baja", "real", "alta")
LLENADOS = (0.5, 0.7, 0.85)
ESCENARIO_BASE = ("ecommerce", "real", 0.85)
RECUPERACIONES = ("fcfs", "fcfs_accesible")
HEURISTICAS = tuple(POLITICAS_ASIGNACION)
SEMILLAS_ENTRENAMIENTO = (1, 5000)
SEMILLA_EVALUACION = 100_001
CARPETA = os.path.join("salidas", "experimentos")
COLUMNAS = ("bloque", "fuente", "variabilidad", "llenado", "recuperacion", "metodo", "semilla", "tiempo_total", "tiempo_almacenamiento",
            "tiempo_recuperacion", "tiempo_reubicacion", "reubicaciones", "operaciones", "tareas", "segundos")


def config_escenario(txt_fuente, txt_variabilidad, escalar_llenado, escalar_semilla):
    datos = config_a_json(cargar_configuracion())
    datos.update(texto_origen_tareas="fuente", texto_fuente_demanda=txt_fuente, texto_variabilidad=txt_variabilidad,
                 escalar_nivel_ocupacion=escalar_llenado, escalar_semilla=escalar_semilla)
    return config_desde_json(datos)


def cercana_sin_regla(vector_estado, matriz_caract, escalar_reloj=None):
    # Referencia sin aprendizaje: la candidata más cercana al punto de referencia, sin la regla de minimización de varianza
    return int(np.argmin(matriz_caract[:, 0]))


def correr(simulacion, SA, S, escalar_semilla, txt_metodo, txt_recuperacion, decidir=None, txt_ablacion="completa", al_terminar_llenado=None):
    """Ejecuta un método en la réplica: llena la estantería con él y procesa la lista de operación. Devuelve las métricas.
    `decidir` es la función de decisión del agente (None para una heurística del registro)."""
    Item.escalar_contador_global_generacion = 0
    rnd.seed(Simulacion.semillaDePolitica(escalar_semilla, txt_metodo))
    E, G, P = simulacion.crearInstancias()
    if decidir is None:
        politica = crear_politica(txt_metodo, E, G, P, simulacion.configPolitica())
    else:
        politica = PoliticaAgente(E, G, P, simulacion.configPolitica(), decidir, txt_ablacion)
    recuperacion = crear_politica_recuperacion(txt_recuperacion)
    ControladorGrua(E, G, P, SA, politica, recuperacion).ejecutarSecuencia()
    controlador = ControladorGrua(E, G, P, S, politica, recuperacion, **simulacion.argumentosOperacion(len(S)))
    if al_terminar_llenado is not None:
        al_terminar_llenado(politica, controlador)
    controlador.ejecutarSecuencia()
    m = controlador.instancia_metricas
    m.recuperarInformcion()  # actualiza los totales
    return {"tiempo_total": m.tiempo_total_operacion, "tiempo_almacenamiento": m.tiempo_total_almacenamiento,
            "tiempo_recuperacion": m.tiempo_total_recuperacion, "tiempo_reubicacion": m.tiempo_total_reubicacion,
            "reubicaciones": m.cantidad_reubicaciones, "operaciones": m.cantidad_operaciones, "tareas": len(S), "reloj": G.escalar_reloj}


def replica(txt_fuente, txt_variabilidad, escalar_llenado, escalar_semilla, escalar_tareas=None):
    simulacion = Simulacion(config_escenario(txt_fuente, txt_variabilidad, escalar_llenado, escalar_semilla))
    rnd.seed(escalar_semilla)
    SA, S = simulacion.generarSecuencias(escalar_semilla)
    return simulacion, SA, S if escalar_tareas is None else S[:escalar_tareas]


def cargar_red(txt_ruta):
    import torch
    from asrs.agente.ppo import RedCandidatas
    torch.set_num_threads(1)
    red = RedCandidatas()
    red.load_state_dict(torch.load(txt_ruta))
    return red


# ---------------------------------------------------------------------------------------------------------------- entrenamiento
def entrenar(argumentos):
    import torch
    from asrs.agente.ppo import Recolector, RedCandidatas, decisor
    torch.set_num_threads(1)
    torch.manual_seed(argumentos.semilla)
    generador = np.random.default_rng(argumentos.semilla)
    red = RedCandidatas()
    if argumentos.algoritmo == "ppo":
        recolector = Recolector(red, semilla=argumentos.semilla, gamma=argumentos.gamma, lr=argumentos.lr, coef_entropia=argumentos.entropia,
                                pasos_totales=argumentos.pasos)
    else:
        from asrs.agente.dqn import RecolectorDQN
        recolector = RecolectorDQN(red, semilla=argumentos.semilla, pasos_totales=argumentos.pasos, gamma=argumentos.gamma)
    escenarios = [ESCENARIO_BASE] if argumentos.escenarios == "base" else [(f, v, l) for f in FUENTES for v in VARIABILIDADES for l in LLENADOS]
    curva, t0 = [], time.time()
    os.makedirs(os.path.dirname(argumentos.salida), exist_ok=True)
    while recolector.escalar_pasos < argumentos.pasos:
        txt_fuente, txt_variabilidad, escalar_llenado = escenarios[generador.integers(len(escenarios))]
        escalar_semilla = int(generador.integers(SEMILLAS_ENTRENAMIENTO[0], SEMILLAS_ENTRENAMIENTO[1] + 1))
        simulacion, SA, S = replica(txt_fuente, txt_variabilidad, escalar_llenado, escalar_semilla, argumentos.tareas)
        # El llenado lo hace la política actual sin explorar y no se aprende de él; la operación se recolecta
        politica_ref = []

        def empezar_operacion(politica, controlador):
            politica.decidir = recolector.decidir
            politica.instancia_metricas = controlador.instancia_metricas
            politica_ref.append(politica)

        dic = correr(simulacion, SA, S, escalar_semilla, "agente", argumentos.recuperacion, decisor(red), argumentos.ablacion, empezar_operacion)
        recolector.terminar_episodio(politica_ref[0].reloj())
        curva.append({"pasos": recolector.escalar_pasos, "segundos": round(time.time() - t0), "fuente": txt_fuente, "variabilidad": txt_variabilidad,
                      "llenado": escalar_llenado, "semilla": escalar_semilla, "tiempo_total": dic["tiempo_total"], "tareas": dic["tareas"]})
        print(json.dumps(curva[-1]), flush=True)
        torch.save(red.state_dict(), argumentos.salida)
        with open(argumentos.salida + ".json", "w", encoding="utf-8") as archivo:
            json.dump({"argumentos": vars(argumentos), "curva": curva}, archivo)


# ---------------------------------------------------------------------------------------------------------------- evaluación
def _escribir_fila(txt_bloque, fila):
    # Cada corrida se agrega al CSV en cuanto termina (una línea por escritura), así una interrupción solo pierde la corrida en curso
    with open(os.path.join(CARPETA, f"{txt_bloque}.csv"), "a", encoding="utf-8", newline="") as archivo:
        csv.writer(archivo).writerow(fila)


def _evaluar_replica(tarea, al_terminar_fila=_escribir_fila):
    # `al_terminar_fila(bloque, fila)` recibe cada corrida terminada: por defecto la escribe en el CSV; el cluster la envía al coordinador
    txt_bloque, (txt_fuente, txt_variabilidad, escalar_llenado), escalar_semilla, lista_metodos, dic_modelos, escalar_tareas = tarea
    simulacion, SA, S = replica(txt_fuente, txt_variabilidad, escalar_llenado, escalar_semilla, escalar_tareas)
    filas = []
    for txt_metodo, txt_recuperacion in lista_metodos:
        t0 = time.time()
        if txt_metodo in HEURISTICAS:
            dic = correr(simulacion, SA, S, escalar_semilla, txt_metodo, txt_recuperacion)
        elif txt_metodo == "cercana_sin_regla":
            dic = correr(simulacion, SA, S, escalar_semilla, txt_metodo, txt_recuperacion, cercana_sin_regla)
        else:
            # 'agente' o 'agente:<etiqueta>': la red sale de dic_modelos[(método, recuperación)] = (ruta, ablación)
            from asrs.agente.ppo import decisor
            txt_ruta, txt_ablacion = dic_modelos[(txt_metodo, txt_recuperacion)]
            dic = correr(simulacion, SA, S, escalar_semilla, txt_metodo, txt_recuperacion, decisor(cargar_red(txt_ruta)), txt_ablacion)
        al_terminar_fila(txt_bloque, [txt_bloque, txt_fuente, txt_variabilidad, escalar_llenado, txt_recuperacion, txt_metodo, escalar_semilla]
                         + [round(float(dic[c]), 3) for c in COLUMNAS[7:14]] + [round(time.time() - t0, 1)])
    return filas


def evaluar(txt_bloque, lista_escenarios, lista_metodos, dic_modelos, escalar_replicas, escalar_procesos, escalar_tareas=None, escalar_semilla_inicial=SEMILLA_EVALUACION,
            lista_pares=None):
    """Evalúa los métodos [(método, recuperación)] en cada escenario y réplica; agrega las filas que falten en el CSV del bloque."""
    tareas = replicas_pendientes(txt_bloque, lista_escenarios, lista_metodos, dic_modelos, escalar_replicas, escalar_tareas, escalar_semilla_inicial, lista_pares)
    print(f"{txt_bloque}: {len(tareas)} réplicas por correr", flush=True)
    txt_ruta = os.path.join(CARPETA, f"{txt_bloque}.csv")
    with mp.Pool(escalar_procesos, maxtasksperchild=1) as bahia:
        for escalar_i, filas in enumerate(bahia.imap_unordered(_evaluar_replica, tareas), 1):
            with open(txt_ruta, "a", encoding="utf-8", newline="") as archivo:
                csv.writer(archivo).writerows(filas)
            print(f"{txt_bloque}: {escalar_i}/{len(tareas)}", flush=True)


def replicas_pendientes(txt_bloque, lista_escenarios, lista_metodos, dic_modelos, escalar_replicas, escalar_tareas=None, escalar_semilla_inicial=SEMILLA_EVALUACION,
                        lista_pares=None):
    """Réplicas que le faltan al CSV del bloque, cada una con los métodos que aún no tiene. Crea el CSV si no existe."""
    os.makedirs(CARPETA, exist_ok=True)
    txt_ruta = os.path.join(CARPETA, f"{txt_bloque}.csv")
    hechas = set()
    if os.path.isfile(txt_ruta):
        with open(txt_ruta, encoding="utf-8") as archivo:
            hechas = {(f["fuente"], f["variabilidad"], float(f["llenado"]), f["recuperacion"], f["metodo"], int(f["semilla"])) for f in csv.DictReader(archivo)}
    else:
        with open(txt_ruta, "w", encoding="utf-8", newline="") as archivo:
            csv.writer(archivo).writerow(COLUMNAS)
    tareas = []
    # Réplicas por evaluar: cada escenario con sus semillas consecutivas, o los pares (escenario, semilla) dados
    if lista_pares is None:
        lista_pares = [(e, s) for e in lista_escenarios for s in range(escalar_semilla_inicial, escalar_semilla_inicial + escalar_replicas)]
    for escenario, escalar_semilla in lista_pares:
        faltan = [(m, r) for m, r in lista_metodos if (escenario[0], escenario[1], float(escenario[2]), r, m, escalar_semilla) not in hechas]
        if faltan:
            tareas.append((txt_bloque, escenario, escalar_semilla, faltan, dic_modelos, escalar_tareas))
    return tareas


def main():
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = analizador.add_subparsers(dest="orden", required=True)
    e = sub.add_parser("entrenar")
    e.add_argument("--recuperacion", choices=RECUPERACIONES, required=True)
    e.add_argument("--algoritmo", choices=("ppo", "dqn"), default="ppo")
    e.add_argument("--pasos", type=int, default=1_000_000)
    e.add_argument("--tareas", type=int, default=20_000, help="tareas de operación por episodio de entrenamiento")
    e.add_argument("--escenarios", choices=("base", "todos"), default="todos")
    e.add_argument("--ablacion", default="completa")
    e.add_argument("--semilla", type=int, default=0)
    e.add_argument("--gamma", type=float, default=0.99)
    e.add_argument("--lr", type=float, default=3e-4)
    e.add_argument("--entropia", type=float, default=0.0)
    e.add_argument("--salida", required=True)
    argumentos_de_evaluar(sub.add_parser("evaluar"))
    argumentos = analizador.parse_args()
    if argumentos.orden == "entrenar":
        return entrenar(argumentos)
    escenarios, lista_metodos, dic_modelos, pares = plan_de_evaluacion(argumentos)
    evaluar(argumentos.bloque, escenarios, lista_metodos, dic_modelos, argumentos.replicas, argumentos.procesos, argumentos.tareas, argumentos.semilla_inicial, pares)


def argumentos_de_evaluar(v):
    # Qué se evalúa: los comparte `evaluar` con el coordinador del cluster (scripts/cluster.py)
    v.add_argument("--bloque", required=True)
    v.add_argument("--escenarios", choices=("base", "todos"), default="base")
    v.add_argument("--metodos", nargs="+", required=True, help="heuristicas, cercana_sin_regla, una clave del registro, o agente[:etiqueta]=ruta[,ablación]")
    v.add_argument("--recuperaciones", nargs="+", default=list(RECUPERACIONES))
    v.add_argument("--replicas", type=int, default=30)
    v.add_argument("--procesos", type=int, default=6)
    v.add_argument("--tareas", type=int, default=None)
    v.add_argument("--semilla-inicial", type=int, default=SEMILLA_EVALUACION)
    v.add_argument("--episodios", default=None, help="curva de un entrenamiento (.pt.json): evalúa los escenarios y las semillas de sus episodios")
    v.add_argument("--desplazar-semilla", type=int, default=0, help="con --episodios, suma este valor a cada semilla (réplicas no vistas)")
    return v


def plan_de_evaluacion(argumentos):
    """De los argumentos de `evaluar` a (escenarios, métodos, modelos, pares): qué se corre y con qué red."""
    lista_metodos, dic_modelos = [], {}
    for txt in argumentos.metodos:
        if txt == "heuristicas":
            lista_metodos += [(h, r) for r in argumentos.recuperaciones for h in HEURISTICAS]
        elif "=" in txt:
            # agente[:etiqueta]=ruta[,ablación]; en la ruta, {rec} se reemplaza por la regla de recuperación
            txt_metodo, txt_resto = txt.split("=", 1)
            txt_ruta, _, txt_ablacion = txt_resto.partition(",")
            for r in argumentos.recuperaciones:
                lista_metodos.append((txt_metodo, r))
                dic_modelos[(txt_metodo, r)] = (txt_ruta.format(rec=r), txt_ablacion or "completa")
        else:
            lista_metodos += [(txt, r) for r in argumentos.recuperaciones]
    escenarios = [ESCENARIO_BASE] if argumentos.escenarios == "base" else [(f, va, l) for f in FUENTES for va in VARIABILIDADES for l in LLENADOS]
    pares = None
    if argumentos.episodios:
        with open(argumentos.episodios, encoding="utf-8") as archivo:
            pares = sorted({((c["fuente"], c["variabilidad"], c["llenado"]), c["semilla"] + argumentos.desplazar_semilla) for c in json.load(archivo)["curva"]})
    return escenarios, lista_metodos, dic_modelos, pares


if __name__ == "__main__":
    main()
