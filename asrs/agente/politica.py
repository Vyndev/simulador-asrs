"""Política de asignación del agente (capítulo 9): en cada decisión arma el estado y las candidatas y delega la elección.

`decidir(estado, candidatas, reloj) -> posición de la candidata elegida`. Con una red entrenada, la función es `ppo.decisor(red)`;
al entrenar, es el recolector de `ppo.py`, que además guarda la transición. No necesita torch.
"""
import numpy as np

from asrs.agente.candidatos import celdas_candidatas
from asrs.agente.perfil import perfil_de_skus
from asrs.politicas.asignacion import PoliticaAsignacion

DIM_PERFIL = 3
DIM_ESTADO = DIM_PERFIL + 4     # perfil del SKU, fracción ocupada, posición de la grúa (fila y columna) y 1 si es una reubicación
DIM_CANDIDATA = 4 + DIM_PERFIL  # ver `celdas_candidatas`
# Grupos de variables de la ablación (bloque B1): columnas del estado y de las candidatas que se ponen en cero
# Segundos que se descuentan del reloj por cada recuperación ejecutada al calcular la recompensa de entrenamiento. La cantidad de
# recuperaciones entre dos decisiones la fija la lista y no depende del agente, así que descontar una constante por cada una reduce la
# varianza de la recompensa y desplaza el retorno de todas las políticas en la misma cantidad: la política óptima no cambia
SEGUNDOS_POR_RECUPERACION = 45.0
ABLACIONES = {
    "completa": ((), ()),
    "sin_rotacion": ((0, 1), (4, 5)),      # nivel y tendencia, del SKU y de la unidad de atrás
    "sin_historia": ((2,), (6,)),          # días de historia
    "sin_estanteria": ((3, 4, 5), ()),     # fracción ocupada y posición de la grúa
}


class PoliticaAgente(PoliticaAsignacion):
    nombre = "Agente"

    def __init__(self, instancia_estanteria, instancia_grua, instancia_puntoES, config, decidir, txt_ablacion="completa"):
        super().__init__(instancia_estanteria, instancia_grua, instancia_puntoES, config)
        self.decidir = decidir
        self.escenario = config["escenario_demanda"]
        self.escalar_ventana = config["escalar_dias_ventana_popularidad"]
        self.vector_columnas_estado, self.vector_columnas_candidata = (list(v) for v in ABLACIONES[txt_ablacion])
        self.escalar_celdas = instancia_estanteria.matriz_contenedor_items.size
        self.vector_extension = np.maximum(np.array(instancia_estanteria.matriz_contenedor_items.shape[:2], dtype=float)
                                           * np.asarray(instancia_estanteria.vector_cotas[:2], dtype=float), 1e-9)
        self.instancia_metricas = None  # las del controlador de la operación, si se quiere el reloj de entrenamiento (ver `reloj`)
        self.iniciarDia(0)

    def reloj(self):
        # Reloj de la grúa; con las métricas del controlador se le descuenta una constante por recuperación ejecutada
        if self.instancia_metricas is None:
            return self.instancia_grua.escalar_reloj
        return self.instancia_grua.escalar_reloj - SEGUNDOS_POR_RECUPERACION * self.instancia_metricas.cantidad_recuperaciones

    def iniciarDia(self, escalar_dia):
        # El perfil solo cambia de un día a otro
        self.matriz_perfil = perfil_de_skus(self.escenario, escalar_dia, self.escalar_ventana).astype(np.float32)

    def matrizCriterio(self, vector_posicion_referencia=None):
        raise NotImplementedError("El agente puntúa las candidatas con su red.")

    def observar(self, escalar_sku, matriz_extra, vector_posicion_referencia):
        E = self.instancia_estanteria
        matriz_tiempos_es = self.tiempoChebyshevXY(self.instancia_puntoES.vector_posicion)
        matriz_tiempos = matriz_tiempos_es if vector_posicion_referencia is None else self.tiempoChebyshevXY(vector_posicion_referencia)
        matriz_indices, matriz_caract = celdas_candidatas(E, matriz_tiempos, self.matriz_perfil, matriz_extra, matriz_tiempos_es, escalar_sku)
        vector_perfil = self.matriz_perfil[escalar_sku - 1] if escalar_sku <= len(self.matriz_perfil) else np.zeros(DIM_PERFIL)
        escalar_ocupacion = np.count_nonzero(E.matriz_contenedor_items != 0) / self.escalar_celdas
        vector_grua = (np.asarray(self.instancia_grua.vector_posicion_actual[:2], dtype=float) - np.asarray(E.vector_posicion[:2], dtype=float)) / self.vector_extension
        vector_estado = np.concatenate([vector_perfil, [escalar_ocupacion], np.clip(vector_grua, -1, 2),
                                        [0.0 if vector_posicion_referencia is None else 1.0]]).astype(np.float32)
        matriz_caract = matriz_caract.astype(np.float32)
        vector_estado[self.vector_columnas_estado] = 0.0
        matriz_caract[:, self.vector_columnas_candidata] = 0.0
        return vector_estado, matriz_caract, matriz_indices

    def asignar(self, escalar_sku, matriz_extra=None, booleano_restringir_zona=True, vector_posicion_referencia=None):
        vector_estado, matriz_caract, matriz_indices = self.observar(escalar_sku, matriz_extra, vector_posicion_referencia)
        if not len(matriz_indices):
            return ()
        escalar_eleccion = int(self.decidir(vector_estado, matriz_caract, self.reloj()))
        return tuple(int(v) for v in matriz_indices[escalar_eleccion])
