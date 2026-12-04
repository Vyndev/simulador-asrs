"""Herramienta visual de la simulación.

Sin opciones genera visualizacion.html con la carrera de políticas (archivo autónomo).
Con --servir abre una herramienta interactiva: cambias los parámetros en el navegador, la simulación se ejecuta en esta máquina y ves el resultado.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del proyecto, para importar asrs
import argparse
import webbrowser

from asrs.config import cargar_configuracion, cargar_configuracion_archivo
from asrs.utilidades import ruta_salida
from asrs.visualizacion.generador import escribir_html, generar_datos


if __name__ == "__main__":
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    analizador.add_argument("--servir", action="store_true", help="abre la herramienta interactiva con parámetros editables")
    analizador.add_argument("--puerto", type=int, default=8765, help="puerto de la herramienta interactiva (por defecto 8765)")
    analizador.add_argument("--sin-abrir", action="store_true", help="con --servir, no abre el navegador automáticamente")
    analizador.add_argument("--semilla", type=int, default=None, help="semilla de la primera réplica (por defecto la de la configuración)")
    analizador.add_argument("--replicas", type=int, default=3, help="cantidad de réplicas a incluir (por defecto 3)")
    analizador.add_argument("--salida", default="visualizacion.html", help="archivo HTML de salida (un nombre suelto se guarda en salidas/)")
    analizador.add_argument("--config", default="", help="experimento en JSON (ver experimentos/); sin él se usa asrs/config.py. Con --servir, son los valores iniciales del formulario")
    analizador.add_argument("--agente", action="store_true", help="añade el agente entrenado (salidas/modelos/agente_<regla>.pt) a la carrera")
    analizador.add_argument("--estadistica", type=int, default=0, help="réplicas de la estadística que se incrustan en el archivo autónomo (0 la omite)")
    analizador.add_argument("--abrir", action="store_true", help="abrir el resultado en el navegador")
    argumentos = analizador.parse_args()

    if argumentos.servir:
        from asrs.visualizacion.servidor import servir
        config_inicial = None
        if argumentos.config or argumentos.agente:
            # El formulario arranca con el experimento dado (y el agente en la carrera, con --agente)
            config_inicial = cargar_configuracion_archivo(argumentos.config) if argumentos.config else cargar_configuracion()
            if argumentos.agente and "agente" not in config_inicial["vector_politicas_asignacion"]:
                config_inicial["vector_politicas_asignacion"] = tuple(config_inicial["vector_politicas_asignacion"]) + ("agente",)
            if argumentos.semilla is not None:
                config_inicial["escalar_semilla"] = argumentos.semilla
            if argumentos.estadistica > 0:
                config_inicial["escalar_cantidad_replicas"] = argumentos.estadistica
        servir(argumentos.puerto, booleano_abrir=not argumentos.sin_abrir, config_inicial=config_inicial)
    else:
        config = cargar_configuracion_archivo(argumentos.config) if argumentos.config else cargar_configuracion()
        if argumentos.agente and "agente" not in config["vector_politicas_asignacion"]:
            config["vector_politicas_asignacion"] = tuple(config["vector_politicas_asignacion"]) + ("agente",)
        escalar_semilla = argumentos.semilla if argumentos.semilla is not None else config["escalar_semilla"]
        vector_semillas = [escalar_semilla + escalar_replica for escalar_replica in range(argumentos.replicas)]

        diccionario_datos = generar_datos(config, vector_semillas)
        if argumentos.estadistica > 0:
            # Las mismas réplicas pareadas de la herramienta interactiva, en paralelo; el resumen queda dentro del archivo
            import multiprocessing as mp
            from asrs.simulacion.estadistica import resumir
            from asrs.simulacion.simulacion import Simulacion
            with mp.Pool(processes=max(1, min(mp.cpu_count(), argumentos.estadistica))) as bahia:
                vector_resultados = bahia.map(Simulacion.cargarReplica, [(config, escalar_semilla + i) for i in range(argumentos.estadistica)])
            diccionario_datos["estadistica"] = resumir(vector_resultados)
        txt_ruta = os.path.abspath(ruta_salida(argumentos.salida))
        escribir_html(diccionario_datos, txt_ruta)
        print(f"Visualización generada: {txt_ruta}")
        if argumentos.abrir:
            webbrowser.open("file:///" + txt_ruta.replace("\\", "/"))
