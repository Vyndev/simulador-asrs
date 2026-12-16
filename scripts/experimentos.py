"""Experimentos de la tesis: entrena el agente y evalúa los métodos en réplicas pareadas (bloques B0 a B4 del capítulo 6).

  python scripts/experimentos.py entrenar --recuperacion fcfs --pasos 1000000 --salida salidas/modelos/agente_fcfs.pt
  python scripts/experimentos.py evaluar --bloque b2 --metodos heuristicas agente --modelo-fcfs ... --modelo-fcfs_accesible ...

Cada corrida evaluada es una fila de salidas/experimentos/<bloque>.csv. Si el archivo ya tiene la fila, la corrida se salta, así que una
evaluación interrumpida se retoma con el mismo comando. Las semillas de entrenamiento (1 a 5 000) y de evaluación (100 001 en adelante)
son disjuntas.
"""
import os
# Núcleo fijo de OpenBLAS (2026-12-07): OpenBLAS elige sus rutinas según el procesador (Haswell/Zen en el Ryzen, SkylakeX en el Intel de
# omarchy) y cada una redondea distinto, lo que cambia decisiones casi empatadas del agente entre equipos. Con el mismo núcleo, los dos
# equipos dan tiempos idénticos (comprobado en calzado/baja/0,7, semilla 200 001: 843 570,171 s en ambos). Debe fijarse antes de importar numpy.
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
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


def candidata_al_azar(vector_estado, matriz_caract, escalar_reloj=None):
    # Referencia sin aprendizaje ni cercanía: una candidata al azar (la política de una red sin entrenar con cercanía inicial 0)
    return rnd.randrange(len(matriz_caract))


def regla_clarividente(vector_estado, matriz_caract, escalar_reloj=None):
    # EXPERIMENTO: la candidata más cercana entre las que no bloquean una unidad que sale antes que la nueva (oráculo, columna -1);
    # si todas bloquean, la más cercana. Mide cuánto vale la información perfecta del futuro sin aprendizaje
    vector_tiempo = matriz_caract[:, 0] + 10.0 * matriz_caract[:, -1]
    return int(np.argmin(vector_tiempo))


REFERENCIAS = {"cercana_sin_regla": cercana_sin_regla, "candidata_al_azar": candidata_al_azar, "regla_clarividente": regla_clarividente}


def _regla_salida(escalar_w):
    # EXPERIMENTO E4: la candidata de menor tiempo de viaje + w × marca de bloqueo (w = 10 es la regla clarividente: nunca bloquea si puede)
    def decidir(vector_estado, matriz_caract, escalar_reloj=None):
        return int(np.argmin(matriz_caract[:, 0] + escalar_w * matriz_caract[:, -1]))
    return decidir


for _w in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
    REFERENCIAS[f"regla_salida_{_w}"] = _regla_salida(_w)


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
    if decidir is not None:
        # EXPERIMENTO: el oráculo conoce las recuperaciones futuras de la lista de operación
        dic_oraculo = {}
        for escalar_i, (escalar_actividad, escalar_sku) in enumerate(S):
            if escalar_actividad == 1:
                dic_oraculo.setdefault(escalar_sku, []).append(escalar_i)
        politica.oraculo = dic_oraculo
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
    from asrs.agente.ppo import red_desde_archivo
    torch.set_num_threads(1)
    return red_desde_archivo(txt_ruta)


# ---------------------------------------------------------------------------------------------------------------- entrenamiento
def _guardar_atomico(escribir, txt_ruta):
    # Escribe en un temporal, lo fuerza al disco y lo renombra: un apagón deja el archivo anterior o el nuevo, nunca uno a medias
    txt_tmp = txt_ruta + ".tmp"
    with open(txt_tmp, "wb") as archivo:
        escribir(archivo)
        archivo.flush()
        os.fsync(archivo.fileno())
    os.replace(txt_tmp, txt_ruta)


def lista_de_escenarios(txt):
    # base, todos o un escenario como fuente/variabilidad/llenado (EXPERIMENTO: entrenar y evaluar en un solo escenario)
    if txt == "base":
        return [ESCENARIO_BASE]
    if txt == "todos":
        return [(f, v, l) for f in FUENTES for v in VARIABILIDADES for l in LLENADOS]
    txt_fuente, txt_variabilidad, txt_llenado = txt.split("/")
    escenario = (txt_fuente, txt_variabilidad, float(txt_llenado))
    assert txt_fuente in FUENTES and txt_variabilidad in VARIABILIDADES and escenario[2] in LLENADOS, txt
    return [escenario]


def entrenar(argumentos):
    """Entrena el agente. Al final de cada episodio guarda el estado completo (red, optimizador, memoria o lote en curso y generadores
    aleatorios) en <salida>.estado; si ese archivo existe, el entrenamiento sigue desde él y da el mismo resultado que sin interrupción."""
    import torch
    from asrs.agente.ppo import Recolector, RedCandidatas, decisor
    from asrs.agente.politica import DIM_CANDIDATA
    from asrs.agente.politica import INFO_SALIDA
    argumentos.info_salida = INFO_SALIDA  # queda en los argumentos guardados: no se reanuda con otra fuente de información
    torch.set_num_threads(1)
    torch.manual_seed(argumentos.semilla)
    generador = np.random.default_rng(argumentos.semilla)
    red = RedCandidatas(escalar_oculta=argumentos.oculta, escalar_cercania=argumentos.cercania_inicial,
                        escalar_bloqueo=argumentos.cercania_inicial * argumentos.peso_bloqueo)
    if argumentos.congelar_terminos:
        # EXPERIMENTO (prueba B, 2026-12-07): solo la red; los pesos de cercanía y de bloqueo quedan fijos en su valor inicial
        red.cercania.requires_grad_(False)
        red.bloqueo.requires_grad_(False)
    # Puntos de control: la red después de cada episodio, para la curva de aprendizaje en réplicas de validación fijas
    txt_puntos = argumentos.salida + ".pc" if argumentos.puntos_control else None
    if txt_puntos:
        os.makedirs(txt_puntos, exist_ok=True)
        if not os.path.isfile(os.path.join(txt_puntos, "0000000.pt")):
            _guardar_atomico(lambda f: torch.save(red.state_dict(), f), os.path.join(txt_puntos, "0000000.pt"))
    if argumentos.algoritmo == "ppo":
        recolector = Recolector(red, semilla=argumentos.semilla, gamma=argumentos.gamma, lr=argumentos.lr, coef_entropia=argumentos.entropia,
                                pasos_totales=argumentos.pasos, atribuir=argumentos.atribuir, propia=argumentos.propia)
    else:
        from asrs.agente.dqn import RecolectorDQN
        recolector = RecolectorDQN(red, semilla=argumentos.semilla, pasos_totales=argumentos.pasos, gamma=argumentos.gamma,
                                   dispositivo=argumentos.dispositivo)
    escenarios = lista_de_escenarios(argumentos.escenarios)
    curva, escalar_segundos_previos = [], 0
    os.makedirs(os.path.dirname(argumentos.salida) or ".", exist_ok=True)
    txt_estado = argumentos.salida + ".estado"
    NO_COPIAR = ("red", "red_opt", "red_objetivo", "optimizador", "generador", "hp", "dispositivo")
    if os.path.isfile(txt_estado):
        dic = torch.load(txt_estado, weights_only=False)
        dic_previos = {"dispositivo": "cpu", "congelar_terminos": False, **{k: v for k, v in dic["argumentos"].items() if k != "salida"}}  # antes de --dispositivo todo era CPU
        dic_actuales = {k: v for k, v in vars(argumentos).items() if k != "salida"}
        if dic_previos != dic_actuales:
            sys.exit(f"{txt_estado} es de un entrenamiento con otros argumentos: {dic_previos}. Bórralo para empezar de cero.")
        red.load_state_dict(dic["red"])
        if getattr(recolector, "red_opt", red) is not red:
            recolector.red_opt.load_state_dict(dic["red"])
        recolector.optimizador.load_state_dict(dic["optimizador"])
        if "red_objetivo" in dic:
            recolector.red_objetivo.load_state_dict(dic["red_objetivo"])
        recolector.generador.bit_generator.state = dic["generador_recolector"]
        for k, v in dic["recolector"].items():
            setattr(recolector, k, v)
        generador.bit_generator.state = dic["generador"]
        torch.set_rng_state(dic["torch"])
        curva = dic["curva"]
        escalar_segundos_previos = curva[-1]["segundos"] if curva else 0
        print(f"Reanuda {argumentos.salida} en {recolector.escalar_pasos} decisiones ({len(curva)} episodios)", flush=True)
    t0 = time.time() - escalar_segundos_previos
    while recolector.escalar_pasos < argumentos.pasos:
        txt_fuente, txt_variabilidad, escalar_llenado = escenarios[generador.integers(len(escenarios))]
        escalar_semilla = int(generador.integers(SEMILLAS_ENTRENAMIENTO[0], SEMILLAS_ENTRENAMIENTO[1] + 1))
        simulacion, SA, S = replica(txt_fuente, txt_variabilidad, escalar_llenado, escalar_semilla, argumentos.tareas)
        # El llenado lo hace la política actual sin explorar y no se aprende de él; la operación se recolecta
        politica_ref = []

        def empezar_operacion(politica, controlador):
            politica.decidir = recolector.decidir
            if argumentos.atribuir:
                # Recompensa atribuida: reloj sin la constante por recuperación, cada recuperación se cobra a la decisión que ubicó el ítem
                politica.registro = recolector
            else:
                politica.instancia_metricas = controlador.instancia_metricas
            politica_ref.append(politica)

        dic = correr(simulacion, SA, S, escalar_semilla, "agente", argumentos.recuperacion, decisor(red), argumentos.ablacion, empezar_operacion)
        recolector.terminar_episodio(politica_ref[0].reloj())
        curva.append({"pasos": recolector.escalar_pasos, "segundos": round(time.time() - t0), "fuente": txt_fuente, "variabilidad": txt_variabilidad,
                      "llenado": escalar_llenado, "semilla": escalar_semilla, "tiempo_total": dic["tiempo_total"], "tareas": dic["tareas"]})
        print(json.dumps(curva[-1]), flush=True)
        dic_red = red.state_dict()
        if txt_puntos:
            _guardar_atomico(lambda f: torch.save(dic_red, f), os.path.join(txt_puntos, f"{recolector.escalar_pasos:07d}.pt"))
        _guardar_atomico(lambda f: torch.save(dic_red, f), argumentos.salida)
        txt_json = json.dumps({"argumentos": vars(argumentos), "curva": curva})
        _guardar_atomico(lambda f: f.write(txt_json.encode("utf-8")), argumentos.salida + ".json")
        # El estado completo va al final: si el apagón llega antes, se repite el episodio, que da exactamente lo mismo
        dic_estado = {"argumentos": vars(argumentos), "red": dic_red, "optimizador": recolector.optimizador.state_dict(),
                      "generador_recolector": recolector.generador.bit_generator.state, "generador": generador.bit_generator.state,
                      "torch": torch.get_rng_state(), "curva": curva,
                      "recolector": {k: v for k, v in vars(recolector).items() if k not in NO_COPIAR}}
        if hasattr(recolector, "red_objetivo"):
            dic_estado["red_objetivo"] = recolector.red_objetivo.state_dict()
        _guardar_atomico(lambda f: torch.save(dic_estado, f), txt_estado)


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
        elif txt_metodo.startswith("costo_"):
            # EXPERIMENTO E7: costo_<nombre> = la red de costo salidas/modelos/e7/<nombre>_<recuperación>.pt (experimentos/e7_costo.py)
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimentos"))
            from e7_costo import decisor_costo
            txt_ruta = os.path.join("salidas", "modelos", "e7", f"{txt_metodo[6:]}_{txt_recuperacion}.pt")
            dic = correr(simulacion, SA, S, escalar_semilla, txt_metodo, txt_recuperacion, decisor_costo(txt_ruta))
        elif txt_metodo in REFERENCIAS:
            dic = correr(simulacion, SA, S, escalar_semilla, txt_metodo, txt_recuperacion, REFERENCIAS[txt_metodo])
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


def _reparar_csv(txt_ruta):
    # Un apagón puede dejar la última fila cortada (y la siguiente escritura pegada a ella): se quitan las filas con otra cantidad de
    # campos o con valores que no se leen, y esas corridas vuelven a quedar pendientes
    with open(txt_ruta, encoding="utf-8", newline="") as archivo:
        filas = list(csv.reader(archivo))
    if not filas:
        return
    validas = [filas[0]]
    for fila in filas[1:]:
        try:
            if len(fila) == len(COLUMNAS):
                float(fila[3]); int(fila[6]); float(fila[7]); float(fila[-1])
                validas.append(fila)
        except ValueError:
            pass
    if len(validas) != len(filas):
        print(f"{txt_ruta}: se quitan {len(filas) - len(validas)} filas incompletas", flush=True)
        with open(txt_ruta + ".tmp", "w", encoding="utf-8", newline="") as archivo:
            csv.writer(archivo).writerows(validas)
        os.replace(txt_ruta + ".tmp", txt_ruta)


def replicas_pendientes(txt_bloque, lista_escenarios, lista_metodos, dic_modelos, escalar_replicas, escalar_tareas=None, escalar_semilla_inicial=SEMILLA_EVALUACION,
                        lista_pares=None):
    """Réplicas que le faltan al CSV del bloque, cada una con los métodos que aún no tiene. Crea el CSV si no existe."""
    os.makedirs(CARPETA, exist_ok=True)
    txt_ruta = os.path.join(CARPETA, f"{txt_bloque}.csv")
    hechas = set()
    if os.path.isfile(txt_ruta):
        _reparar_csv(txt_ruta)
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
    e.add_argument("--escenarios", default="todos", help="base, todos o fuente/variabilidad/llenado (EXPERIMENTO)")
    e.add_argument("--ablacion", default="completa")
    e.add_argument("--semilla", type=int, default=0)
    e.add_argument("--gamma", type=float, default=0.99)
    e.add_argument("--lr", type=float, default=3e-4)
    e.add_argument("--entropia", type=float, default=0.0)
    e.add_argument("--cercania-inicial", type=float, default=50.0, help="valor inicial de k en -k por el tiempo de viaje (0: desde cero)")
    e.add_argument("--oculta", type=int, default=64, help="neuronas de cada capa oculta")
    e.add_argument("--puntos-control", action="store_true", help="guarda la red después de cada episodio en <salida>.pc/")
    e.add_argument("--atribuir", action="store_true", help="cobra la recuperación y las reubicaciones de cada ítem a la decisión que lo ubicó")
    e.add_argument("--congelar-terminos", action="store_true", help="θ y λ fijos en su valor inicial: solo aprende la red (EXPERIMENTO prueba B)")
    e.add_argument("--propia", action="store_true", help="con --atribuir: cada decisión recibe solo lo que se le cobró (EXPERIMENTO E4)")
    e.add_argument("--peso-bloqueo", type=float, default=0.0, help="w: la red parte de la regla de la salida, -k·(tiempo + w·marca de bloqueo) (EXPERIMENTO E4)")
    e.add_argument("--dispositivo", default="cpu", help="cpu o cuda: dónde se hacen las actualizaciones de la red (las decisiones van en CPU)")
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
    v.add_argument("--escenarios", default="base", help="base, todos o fuente/variabilidad/llenado (EXPERIMENTO)")
    v.add_argument("--metodos", nargs="+", required=True, help="heuristicas, cercana_sin_regla, candidata_al_azar, una clave del registro, o agente[:etiqueta]=ruta[,ablación]")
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
    escenarios = lista_de_escenarios(argumentos.escenarios)
    pares = None
    if argumentos.episodios:
        with open(argumentos.episodios, encoding="utf-8") as archivo:
            pares = sorted({((c["fuente"], c["variabilidad"], c["llenado"]), c["semilla"] + argumentos.desplazar_semilla) for c in json.load(archivo)["curva"]})
    return escenarios, lista_metodos, dic_modelos, pares


if __name__ == "__main__":
    main()
