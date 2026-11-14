"""Celdas candidatas para almacenar una unidad y sus características: lo que el agente puntúa para decidir."""
import numpy as np

from asrs.dominio.item import Item
from asrs.politicas.restriccion import MatricesRestriccion


def mascara_candidatas(instancia_estanteria, matriz_extra=None):
    # Celdas entre las que elige el agente: la celda libre más profunda de cada canal
    #   1. libre y accesible, es decir, sin unidades delante;
    #   2. con la celda de atrás ocupada o sin celda atrás, de modo que cada canal se llena desde el fondo y ningún fondo queda inaccesible;
    #   3. dentro de la restricción adicional, si la hay (al reubicar se excluye el canal que se despeja).
    # Hay a lo sumo una candidata por canal. Las heurísticas eligen siempre una de ellas: la regla de minimización de varianza se queda con
    # las de la capa más profunda. El agente aprende cuándo conviene esa capa y cuándo un frente cercano (docs/decisiones.md, 2026-11-13)
    matriz_ocupacion = MatricesRestriccion().ocupacion(instancia_estanteria)
    matriz_libre = np.logical_not(matriz_ocupacion)
    matriz_candidatas = matriz_libre & MatricesRestriccion().accesibilidad(matriz_ocupacion)
    matriz_candidatas[:, :, 1:] &= matriz_ocupacion[:, :, :-1]
    if matriz_extra is not None:
        matriz_candidatas = matriz_candidatas & matriz_extra
    return matriz_candidatas


def celdas_candidatas(instancia_estanteria, matriz_tiempos, matriz_perfil, matriz_extra=None, matriz_tiempos_es=None, escalar_sku=None):
    # Devuelve (índices, características) de las celdas candidatas (ver `mascara_candidatas`)
    #   índices: matriz (M, 3) con la fila, la columna y la capa de cada celda
    #   características: matriz (M, 4 + d) con, por cada celda,
    #     0  tiempo de viaje desde el punto de referencia (`matriz_tiempos`) dividido entre el máximo de la estantería
    #     1  tiempo de viaje desde el E/S (`matriz_tiempos_es`; si es None, el de referencia) dividido entre el máximo
    #     2  capa normalizada: 0 en la más profunda y 1 en la delantera
    #     3  1 si la unidad de atrás es del mismo SKU que la unidad por ubicar (`escalar_sku`), 0 en otro caso
    #     4… perfil del SKU de la unidad de atrás (ceros si no hay), de largo d: la unidad que la nueva bloquearía
    # matriz_perfil: perfil de cada SKU (una fila por SKU - 1), del que sale el perfil de la unidad vecina
    matriz_indices = np.argwhere(mascara_candidatas(instancia_estanteria, matriz_extra))
    escalar_capas = instancia_estanteria.matriz_contenedor_items.shape[2]
    escalar_dim_perfil = matriz_perfil.shape[1]
    if matriz_tiempos_es is None:
        matriz_tiempos_es = matriz_tiempos

    vector_filas, vector_columnas, vector_capas = matriz_indices.T
    vector_tiempo = matriz_tiempos[vector_filas, vector_columnas, vector_capas] / max(float(matriz_tiempos.max()), 1e-12)
    vector_tiempo_es = matriz_tiempos_es[vector_filas, vector_columnas, vector_capas] / max(float(matriz_tiempos_es.max()), 1e-12)
    vector_capa = vector_capas / max(escalar_capas - 1, 1)

    matriz_perfil_vecino = np.zeros((len(matriz_indices), escalar_dim_perfil))
    vector_mismo_sku = np.zeros(len(matriz_indices))
    for escalar_i in np.flatnonzero(vector_capas > 0):
        instancia_item = instancia_estanteria.matriz_contenedor_items[vector_filas[escalar_i], vector_columnas[escalar_i], vector_capas[escalar_i] - 1]
        if isinstance(instancia_item, Item):
            vector_mismo_sku[escalar_i] = float(instancia_item.escalar_sku == escalar_sku)
            if instancia_item.escalar_sku <= len(matriz_perfil):
                matriz_perfil_vecino[escalar_i] = matriz_perfil[instancia_item.escalar_sku - 1]

    matriz_caracteristicas = np.column_stack([vector_tiempo, vector_tiempo_es, vector_capa, vector_mismo_sku, matriz_perfil_vecino])
    return matriz_indices, matriz_caracteristicas
