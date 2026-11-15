"""Agente ya entrenado como una política más de la simulación (clave 'agente' en `vector_politicas_asignacion`).

Carga la red de `salidas/modelos/agente_<regla de recuperación>.pt`, la que entrena `scripts/experimentos.py entrenar`, o la versionada en
`experimentos/modelos/` si aún no se ha entrenado. Necesita torch
(extra [rl]) solo para leer el archivo; las decisiones se calculan con NumPy.
"""
import os

from asrs.agente.politica import PoliticaAgente
from asrs.utilidades import DIR_SALIDAS, RAIZ_PROYECTO

CLAVE_AGENTE = "agente"
_decisores = {}  # un decisor por archivo de modelo, para no leerlo en cada réplica


def ruta_modelo(txt_clave_recuperacion):
    # El modelo recién entrenado (salidas/modelos) o, si no hay, el evaluado en la tesis, que está versionado en experimentos/modelos
    txt_archivo = f"agente_{txt_clave_recuperacion}.pt"
    txt_ruta = os.path.join(DIR_SALIDAS, "modelos", txt_archivo)
    return txt_ruta if os.path.isfile(txt_ruta) else os.path.join(RAIZ_PROYECTO, "experimentos", "modelos", txt_archivo)


def _decisor(txt_ruta):
    if txt_ruta not in _decisores:
        if not os.path.isfile(txt_ruta):
            raise ValueError(f"Agente: no existe el modelo entrenado {txt_ruta}. Entrénalo con 'python scripts/experimentos.py entrenar' "
                             "(ver experimentos/bloques.sh).")
        try:
            import torch
        except ImportError:
            raise ValueError("Agente: falta torch para leer el modelo. Instálalo con 'pip install -e .[rl]'.")
        from asrs.agente.ppo import RedCandidatas, decisor
        torch.set_num_threads(1)
        red = RedCandidatas()
        red.load_state_dict(torch.load(txt_ruta))
        _decisores[txt_ruta] = decisor(red)
    return _decisores[txt_ruta]


def crear_politica_agente(instancia_estanteria, instancia_grua, instancia_puntoES, config, txt_clave_recuperacion):
    # El agente se entrena para cada regla de recuperación (supuesto E4), así que el modelo depende de ella
    if config.get("escenario_demanda") is None:
        raise ValueError("Agente: necesita una lista de tareas con días (lista generada, una fuente de demanda o datos reales con la columna Dia).")
    return PoliticaAgente(instancia_estanteria, instancia_grua, instancia_puntoES, config, _decisor(ruta_modelo(txt_clave_recuperacion)))
