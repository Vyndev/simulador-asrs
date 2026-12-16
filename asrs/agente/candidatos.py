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


DIAS_ESCALA_SALIDA = 30.0  # días: la escala logarítmica de las características de salida llega a 1 con un mes


def caracteristicas_salida(instancia_estanteria, matriz_indices, escalar_sku, vector_tasa):
    # Cuándo se espera que salgan la unidad nueva y la unidad de atrás de cada candidata, con la regla FCFS y la tasa de demanda de su SKU
    #   vector_tasa: recuperaciones por día de cada SKU (una por SKU - 1), ya acotada por debajo
    # Con FCFS una unidad sale cuando se han pedido todas las más antiguas de su SKU: si hay k más antiguas y se piden r por día, sale en
    # unos (k + 1) / r días. La unidad nueva es la más reciente de su SKU, así que k es todo su inventario en la estantería.
    # Devuelve una matriz (M, 3) con, por cada candidata,
    #   0  días hasta la salida de la unidad nueva, ln(1 + días) / ln(1 + 30)
    #   1  días hasta la salida de la unidad de atrás, en la misma escala (0 si no hay)
    #   2  1 si la unidad de atrás se espera que salga antes que la nueva, es decir, si la nueva la bloquearía; 0 en otro caso
    lista_items = [it for it in instancia_estanteria.matriz_contenedor_items.ravel().tolist() if isinstance(it, Item)]
    vector_skus = np.fromiter((it.escalar_sku for it in lista_items), dtype=np.int64, count=len(lista_items))
    vector_etiquetas = np.fromiter((it.escalar_etiqueta_generacion for it in lista_items), dtype=np.int64, count=len(lista_items))
    escalar_escala = np.log1p(DIAS_ESCALA_SALIDA)

    def tasa(escalar_s):
        return vector_tasa[escalar_s - 1] if 1 <= escalar_s <= len(vector_tasa) else float(vector_tasa.min())

    escalar_dias_nueva = (np.count_nonzero(vector_skus == escalar_sku) + 1) / tasa(escalar_sku)
    matriz = np.zeros((len(matriz_indices), 3))
    matriz[:, 0] = min(np.log1p(escalar_dias_nueva) / escalar_escala, 2.0)
    for escalar_i, (f, c, k) in enumerate(matriz_indices.tolist()):
        if k == 0:
            continue
        instancia_atras = instancia_estanteria.matriz_contenedor_items[f, c, k - 1]
        if not isinstance(instancia_atras, Item):
            continue
        escalar_mas_antiguas = np.count_nonzero((vector_skus == instancia_atras.escalar_sku) & (vector_etiquetas < instancia_atras.escalar_etiqueta_generacion))
        escalar_dias_atras = (escalar_mas_antiguas + 1) / tasa(instancia_atras.escalar_sku)
        matriz[escalar_i, 1] = min(np.log1p(escalar_dias_atras) / escalar_escala, 2.0)
        matriz[escalar_i, 2] = float(escalar_dias_atras < escalar_dias_nueva)
    return matriz
