"""Tablas, datos de figuras y resumen del agente final entrenado desde cero (recálculo del 2026-12-07).

Lee los CSV del recálculo (`salidas/experimentos/`, bloques b0c, b1c, e9cero, b3c, b4c y las heurísticas de b3f y b4f) y los de la rama
principal (`../simulador-asrs/salidas/experimentos/`: selección de heurísticas, referencia de la validación). Escribe:
  ../tesis/capitulos/tablas/final-*.tex      filas de las tablas del capítulo 11 y del apéndice del costo computacional
  ../tesis/figuras/fuentes/datos/final-*.dat datos de las figuras del capítulo 11
  salidas/experimentos/resumen_final.json    las cifras que cita la prosa
No modifica ningún CSV.
    ../simulador-asrs/.venv/bin/python scripts/analizar_final.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, page_trend_test, t as dist_t, wilcoxon

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(RAIZ, "salidas", "experimentos")
EP = os.path.join(RAIZ, "..", "simulador-asrs", "salidas", "experimentos")
TESIS = os.path.join(RAIZ, "..", "tesis")
TABLAS = os.path.join(TESIS, "capitulos", "tablas")
DATOS = os.path.join(TESIS, "figuras", "fuentes", "datos")
K = ["fuente", "variabilidad", "llenado", "semilla"]
KR = ["fuente", "variabilidad", "llenado", "recuperacion", "semilla"]
CASO = ["fuente", "variabilidad", "llenado", "recuperacion"]
RECS = ("fcfs", "fcfs_accesible")
NOMBRE_REC = {"fcfs": "FCFS estricta", "fcfs_accesible": "FCFS entre accesibles"}
NOMBRE_FUENTE = {"ecommerce": "Comercio electrónico", "calzado": "Calzado", "inventario_sintetico": "Caso sintético"}
NOMBRE_HEUR = {"mas_cercana_grua": "Más cercana a la grúa", "mas_cercana_es": "Más cercana al E/S", "basada_en_clases": "Basada en clases",
               "aleatoria": "Aleatoria", "full_turnover": "Dedicada por SKU (\\emph{full-turnover})"}
PARADA = {}
R = {}


def num(x, d=1):
    s = f"{abs(x):,.{d}f}".replace(",", "X").replace(".", "{,}").replace("X", "\\,")
    return ("$-$" + s) if round(x, d) < 0 else s


def pval(p):
    if p < 0.001:
        e = int(np.floor(np.log10(p)))
        return f"${num(p / 10 ** e, 1)} \\cdot 10^{{{e}}}$"
    return f"${num(p, 3)}$"


def ic95(x):
    x = np.asarray(x, float)
    h = dist_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def escribir(nombre, filas):
    with open(os.path.join(TABLAS, nombre), "w") as f:
        f.write("% Escrito por simulador-asrs-experimento/scripts/analizar_final.py; no editar a mano\n" + "\n".join(filas) + "\n")


def ventaja(df, col_h="h"):
    return (df[col_h] - df.tiempo_total) / df[col_h] * 100


def ref_validacion(rec):
    ref = pd.read_csv(os.path.join(EP, "aprendizaje_ref.csv"))
    return ref[(ref.recuperacion == rec) & (ref.metodo == "mas_cercana_grua")][K + ["tiempo_total"]].rename(columns={"tiempo_total": "h"})


# ---------- curva de aprendizaje (validación) y parada ----------
for linea in open(os.path.join(RAIZ, "salidas", "modelos", "final_cero", "parada.txt")):
    rec, pasos, _ = linea.split()
    PARADA[rec] = int(pasos)
R["curva"] = {}
for rec in RECS:
    c = pd.read_csv(os.path.join(E, f"e9cero_{rec}.csv")).merge(ref_validacion(rec), on=K)
    c["v"] = ventaja(c)
    c["pasos"] = c.metodo.str.split("@").str[1].astype(int)
    g = c.groupby("pasos").v
    tabla = pd.DataFrame({"media": g.mean(), "gana": c.assign(w=c.v > 0).groupby("pasos").w.sum(), "n": g.size()})
    R["curva"][rec] = {int(p): {"media": round(float(r.media), 2), "gana": int(r.gana), "n": int(r.n)} for p, r in tabla.iterrows()}
    with open(os.path.join(DATOS, f"final-curva-{rec}.dat"), "w") as f:
        f.write("miles ventaja\n" + "".join(f"{p / 1000:.1f} {r.media:.2f}\n" for p, r in tabla.iterrows()))
R["parada"] = PARADA

# ---------- error de los episodios de entrenamiento ----------
d = pd.read_csv(os.path.join(E, "entreno_cero_ref.csv"))
d["e"] = (d.tiempo_agente - d.tiempo_heuristica) / d.tiempo_heuristica * 100
R["entrenamiento"] = {}
for rec, g in d.groupby("recuperacion"):
    g = g.sort_values("pasos")
    m = g.e.rolling(5, min_periods=1).mean()
    with open(os.path.join(DATOS, f"final-entreno-{rec}.dat"), "w") as f:
        f.write("miles error media\n" + "".join(f"{p / 1000:.1f} {e:.2f} {mm:.2f}\n" for p, e, mm in zip(g.pasos, g.e, m)))
    R["entrenamiento"][rec] = {"episodios": len(g), "primeros5": round(float(g.e.head(5).mean()), 2), "ultimos5": round(float(g.e.tail(5).mean()), 2)}

# ---------- B0: PPO frente a DQN ----------
filas, R["b0"] = [], {}
for rec, archivo in (("fcfs", "b0c"), ("fcfs_accesible", "b0c_accesible")):
    b = pd.read_csv(os.path.join(E, f"{archivo}.csv")).merge(ref_validacion(rec), on=K)
    b["v"] = ventaja(b)
    b["alg"] = b.metodo.str.extract(r"agente:(ppo|dqn)_s(\d)")[0]
    b["s"] = b.metodo.str.extract(r"agente:(ppo|dqn)_s(\d)")[1].astype(int)
    medias = b.groupby(["alg", "s"]).v.mean()
    por_lista = b.groupby(K + ["alg"]).tiempo_total.mean().unstack()
    vl = b.groupby(K + ["alg"]).v.mean().unstack()
    p = wilcoxon(por_lista.ppo, por_lista.dqn).pvalue
    gana = int((por_lista.ppo < por_lista.dqn).sum())
    R["b0"][rec] = {"ppo": [round(float(medias["ppo", s]), 2) for s in range(3)], "dqn": [round(float(medias["dqn", s]), 2) for s in range(3)],
                    "media_ppo": round(float(vl.ppo.mean()), 2), "media_dqn": round(float(vl.dqn.mean()), 2), "ppo_gana": gana, "listas": len(por_lista), "p": float(p)}
    filas.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{NOMBRE_REC[rec]}}}}} \\\\")
    for alg, nom in (("ppo", "PPO"), ("dqn", "DQN")):
        filas.append(f"{nom} & " + " & ".join(num(medias[alg, s]) for s in range(3)) + f" & {num(vl[alg].mean())} & " +
                     (f"{gana} de {len(por_lista)} & {pval(p)}" if alg == "ppo" else " & ") + " \\\\")
    if rec == "fcfs":
        filas.append("\\addlinespace")
escribir("final-b0.tex", filas)
R["b0"]["ppo_gana_total"] = R["b0"]["fcfs"]["ppo_gana"] + R["b0"]["fcfs_accesible"]["ppo_gana"]

# ---------- B1: con y sin pedidos conocidos ----------
filas, R["b1"] = [], {}
for rec in RECS:
    h = ref_validacion(rec)
    c = pd.read_csv(os.path.join(E, f"e9cero_{rec}.csv"))
    c = c[c.metodo.str.endswith("@%07d" % PARADA[rec])][K + ["tiempo_total"]].rename(columns={"tiempo_total": "con"})
    s = pd.read_csv(os.path.join(E, f"b1c_{rec}.csv"))[K + ["tiempo_total"]].rename(columns={"tiempo_total": "sin"})
    b = c.merge(s, on=K).merge(h, on=K)
    vc, vs = (b.h - b.con) / b.h * 100, (b.h - b.sin) / b.h * 100
    p = wilcoxon(b.con, b.sin).pvalue
    gana = int((b.con < b.sin).sum())
    R["b1"][rec] = {"con": round(float(vc.mean()), 2), "sin": round(float(vs.mean()), 2), "gana_con": gana, "n": len(b), "p": float(p),
                    "dif_puntos": round(float((vc - vs).mean()), 2)}
    filas.append(f"{NOMBRE_REC[rec]} & {num(vc.mean())} & {num(vs.mean())} & {num((vc - vs).mean())} & {gana} de {len(b)} & {pval(p)} \\\\")
escribir("final-b1.tex", filas)

# ---------- B2: selección de la heurística ----------
sel = pd.read_csv(os.path.join(EP, "seleccion.csv"))
b3v = pd.read_csv(os.path.join(EP, "b3.csv"))
sel = pd.concat([sel, b3v[b3v.metodo == "mas_cercana_grua"]])
filas, R["b2"] = [], {}
for rec in RECS:
    x = sel[sel.recuperacion == rec]
    piv = x.pivot_table(index=K, columns="metodo", values="tiempo_total")
    mejor = piv.idxmin(axis=1).value_counts()
    medias = (piv.mean() / 3600).sort_values()
    orden = list(medias.index)
    dif = {m: float(((piv[m] - piv["mas_cercana_grua"]) / piv["mas_cercana_grua"] * 100).mean()) for m in orden}
    p2 = wilcoxon(piv[orden[0]], piv[orden[1]]).pvalue * (len(orden) - 1)
    R["b2"][rec] = {"orden": orden, "gana": {m: int(mejor.get(m, 0)) for m in orden}, "casos": len(piv), "dif": {m: round(v, 2) for m, v in dif.items()},
                    "p_segunda_bonf": float(min(p2, 1.0))}
    filas.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{NOMBRE_REC[rec]}}}}} \\\\")
    for m in orden:
        filas.append(f"{NOMBRE_HEUR[m]} & {num(medias[m], 0)} & {num(dif[m])} & {int(mejor.get(m, 0))} de {len(piv)} \\\\")
    if rec == "fcfs":
        filas.append("\\addlinespace")
escribir("final-b2.tex", filas)

# ---------- B3: agente frente a la mejor heurística, 27 escenarios, un año ----------
h3 = pd.read_csv(os.path.join(E, "b3f.csv"))
h3 = h3[h3.metodo == "mas_cercana_grua"].drop_duplicates(KR)
a3 = pd.read_csv(os.path.join(E, "b3c.csv"))
b = a3.merge(h3[KR + ["tiempo_total", "reubicaciones", "operaciones", "tareas", "tiempo_almacenamiento", "tiempo_recuperacion", "tiempo_reubicacion"]],
             on=KR, suffixes=("", "_h"))
b["v"] = (b.tiempo_total_h - b.tiempo_total) / b.tiempo_total_h * 100
casos = []
for k, g in b.groupby(CASO):
    p = wilcoxon(g.tiempo_total, g.tiempo_total_h).pvalue
    casos.append(dict(zip(CASO, k), v=g.v.mean(), p=p, n=len(g)))
casos = pd.DataFrame(casos)
casos["sig"] = casos.p < 0.05
R["b3"] = {"corridas": len(b), "corridas_ganadas": int((b.v > 0).sum()), "casos": len(casos),
           "casos_ganados": int((casos.v > 0).sum()), "ganados_sig": int(((casos.v > 0) & casos.sig).sum()),
           "perdidos_sig": int(((casos.v < 0) & casos.sig).sum()), "replicas": int(casos.n.min())}
R["b3"]["por_regla"] = {}
for rec in RECS:
    x, cx = b[b.recuperacion == rec], casos[casos.recuperacion == rec]
    lo, hi = ic95(x.groupby("semilla").v.mean()) if False else ic95(cx.v)
    R["b3"]["por_regla"][rec] = {"media": round(float(cx.v.mean()), 2), "ic": [round(lo, 2), round(hi, 2)],
                                 "corridas_ganadas": int((x.v > 0).sum()), "corridas": len(x),
                                 "ganados_sig": int(((cx.v > 0) & cx.sig).sum()), "casos": len(cx),
                                 "por_variabilidad": {v: round(float(cx[cx.variabilidad == v].v.mean()), 2) for v in ("baja", "real", "alta")},
                                 "por_llenado": {str(l): round(float(cx[cx.llenado == l].v.mean()), 2) for l in (0.5, 0.7, 0.85)},
                                 "por_fuente": {f: round(float(cx[cx.fuente == f].v.mean()), 2) for f in NOMBRE_FUENTE}}
    t = cx.pivot_table(index=["fuente", "llenado"], columns="variabilidad", values="v")[["baja", "real", "alta"]]
    r = page_trend_test(t.values)
    R["b3"]["por_regla"][rec]["page_p"] = float(r.pvalue)
t18 = casos.pivot_table(index=["fuente", "llenado", "recuperacion"], columns="variabilidad", values="v")[["baja", "real", "alta"]]
R["b3"]["page_p_18"] = float(page_trend_test(t18.values).pvalue)
R["b3"]["por_variabilidad"] = {v: round(float(casos[casos.variabilidad == v].v.mean()), 2) for v in ("baja", "real", "alta")}
R["b3"]["no_ganados"] = [dict(fuente=r.fuente, variabilidad=r.variabilidad, llenado=r.llenado, recuperacion=r.recuperacion, v=round(r.v, 2), p=round(r.p, 3))
                         for r in casos[~((casos.v > 0) & casos.sig)].itertuples()]
filas = []
for rec in RECS:
    filas.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{NOMBRE_REC[rec]}}}}} \\\\")
    for fu in NOMBRE_FUENTE:
        for ll in (0.5, 0.7, 0.85):
            celdas = []
            for va in ("baja", "real", "alta"):
                r = casos[(casos.recuperacion == rec) & (casos.fuente == fu) & (casos.llenado == ll) & (casos.variabilidad == va)].iloc[0]
                celdas.append(num(r.v, 2) + ("*" if r.sig else ""))
            filas.append(f"{NOMBRE_FUENTE[fu]} & {num(ll, 2)} & " + " & ".join(celdas) + " \\\\")
    if rec == "fcfs":
        filas.append("\\addlinespace")
escribir("final-b3.tex", filas)
with open(os.path.join(DATOS, "final-b3-variabilidad.dat"), "w") as f:
    f.write("nivel fcfs fcfs_accesible\n")
    for i, va in enumerate(("baja", "real", "alta")):
        f.write(f"{i} " + " ".join(f"{casos[(casos.recuperacion == rec) & (casos.variabilidad == va)].v.mean():.2f}" for rec in RECS) + "\n")

# Desglose del tiempo y reubicaciones (horas al año por réplica)
R["b3"]["desglose"] = {}
filas = []
for rec in RECS:
    x = b[b.recuperacion == rec]
    dd = {}
    for quien, suf in (("agente", ""), ("heuristica", "_h")):
        dd[quien] = {c: round(float(x[f"tiempo_{c}{suf}"].mean() / 3600), 1) for c in ("almacenamiento", "recuperacion", "reubicacion")}
        dd[quien]["reubicaciones"] = round(float(x[f"reubicaciones{suf}"].mean()), 0)
    R["b3"]["desglose"][rec] = dd
    filas.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{NOMBRE_REC[rec]}}}}} \\\\")
    for quien, nom in (("heuristica", "Más cercana a la grúa"), ("agente", "Agente")):
        q = dd[quien]
        filas.append(f"{nom} & {num(q['almacenamiento'], 0)} & {num(q['recuperacion'], 0)} & "
                     f"{num(q['reubicacion'], 0)} & {num(q['reubicaciones'], 0)} \\\\")
escribir("final-b3-desglose.tex", filas)
filas = []
for quien, suf, nom in (("heuristica", "_h", "Más cercana a la grúa"), ("agente", "", "Agente")):
    for rec in RECS:
        x = b[b.recuperacion == rec]
        celdas = [num((x[x.llenado == l][f"reubicaciones{suf}"] / x[x.llenado == l][f"operaciones{suf}"] * 100).mean(), 2) for l in (0.5, 0.7, 0.85)]
        filas.append(f"{nom if rec == 'fcfs' else ''} & {NOMBRE_REC[rec]} & " + " & ".join(celdas) + " \\\\")
escribir("final-b3-reubicaciones.tex", filas)
# Tareas sin ejecutar (iguales para los dos métodos de una réplica)
b["sin_ejecutar"] = (b.tareas - b.operaciones) / b.tareas * 100
R["b3"]["mismas_operaciones"] = bool((b.operaciones == b.operaciones_h).all())
R["b3"]["sin_ejecutar"] = {str(l): {"casos": int((b[b.llenado == l].sin_ejecutar > 0).sum()), "de": int((b.llenado == l).sum()),
                                    "media": round(float(b[b.llenado == l].sin_ejecutar.mean()), 2), "max": round(float(b[b.llenado == l].sin_ejecutar.max()), 2)}
                           for l in (0.5, 0.7, 0.85)}

# ---------- B4: listas nuevas ----------
a4 = pd.read_csv(os.path.join(E, "b4c.csv"))
h4 = pd.read_csv(os.path.join(E, "b4f.csv"))
h4 = h4[h4.metodo == "mas_cercana_grua"]
b4 = a4.merge(h4[KR + ["tiempo_total"]], on=KR, suffixes=("", "_h"))
b4["v"] = (b4.tiempo_total_h - b4.tiempo_total) / b4.tiempo_total_h * 100
filas, R["b4"] = [], {}
for rec in RECS:
    c = pd.read_csv(os.path.join(E, f"e9cero_{rec}.csv"))
    c = c[c.metodo.str.endswith("@%07d" % PARADA[rec])].merge(ref_validacion(rec), on=K)
    c["v"] = ventaja(c)
    n = b4[b4.recuperacion == rec]
    p = mannwhitneyu(c.v, n.v).pvalue
    iv, inu = ic95(c.v), ic95(n.v)
    R["b4"][rec] = {"validacion": round(float(c.v.mean()), 2), "nuevas": round(float(n.v.mean()), 2), "gana_nuevas": int((n.v > 0).sum()), "n": len(n), "p": float(p)}
    filas.append(f"{NOMBRE_REC[rec]} & {len(c)} y {len(n)} & {num(c.v.mean())} ({num(iv[0])} a {num(iv[1])}) & {num(n.v.mean())} ({num(inu[0])} a {num(inu[1])}) & {pval(p)} \\\\")
escribir("final-b4.tex", filas)

# ---------- parámetros aprendidos ----------
import torch  # noqa: E402
R["pesos"] = {}
for rec in RECS:
    sd = torch.load(os.path.join(RAIZ, "salidas", "modelos", "final_cero", f"agente_{rec}.pt"), map_location="cpu", weights_only=False)
    sd = sd.get("estado", sd)
    sd = sd.get("red", sd)
    R["pesos"][rec] = {"theta": round(float(sd["cercania"]), 3), "lambda": round(float(sd["bloqueo"]), 3)}

# ---------- costo computacional ----------
def horas_csv(ruta, filtro=None):
    x = pd.read_csv(ruta)
    if filtro is not None:
        x = x[filtro(x)]
    return len(x), x.segundos.sum() / 3600, x.segundos.mean()

bloques = [
    ("B0", "PPO y DQN, 6 agentes por regla", [os.path.join(E, "b0c.csv"), os.path.join(E, "b0c_accesible.csv")], None),
    ("Curva", "Puntos de control del agente", [os.path.join(E, "e9cero_fcfs.csv"), os.path.join(E, "e9cero_fcfs_accesible.csv")], None),
    ("B1", "Agente sin pedidos conocidos", [os.path.join(E, "b1c_fcfs.csv"), os.path.join(E, "b1c_fcfs_accesible.csv")], None),
    ("B2", "Cinco heurísticas, 90 días", [os.path.join(EP, "seleccion.csv"), os.path.join(EP, "b3.csv")], lambda x: x.metodo != "agente"),
    ("B3", "Agente (un año)", [os.path.join(E, "b3c.csv")], None),
    ("B3", "Más cercana a la grúa (un año)", [os.path.join(E, "b3f.csv")], lambda x: x.metodo == "mas_cercana_grua"),
    ("B4", "Agente y heurística, listas nuevas", [os.path.join(E, "b4c.csv"), os.path.join(E, "b4f.csv")], lambda x: x.metodo != "agente" if "agente" in set(x.metodo) and "mas_cercana_grua" in set(x.metodo) else x.metodo == x.metodo),
]
filas, R["costo"] = [], {"bloques": [], "entrenamientos": []}
for blo, desc, rutas, filtro in bloques:
    n = hs = 0.0
    for ruta in rutas:
        nn, hh, _ = horas_csv(ruta, filtro)
        n += nn
        hs += hh
    R["costo"]["bloques"].append({"bloque": blo, "desc": desc, "corridas": int(n), "horas": round(hs, 1)})
    filas.append(f"{blo} & {desc} & {num(n, 0)} & {num(hs, 1)} & {num(hs * 3600 / n, 0)} \\\\")
escribir("final-costo-bloques.tex", filas)
filas = []
M = os.path.join(RAIZ, "salidas", "modelos")
entrenos = [("Agente final (PPO, semilla 0)", f"{M}/e9/cero_{{rec}}.pt.json"),
            ("PPO, semillas 1 y 2", f"{M}/final_cero/b0_ppo_{{rec}}_s{{s}}.pt.json"),
            ("DQN, semillas 0 a 2", f"{M}/final_cero/b0_dqn_{{rec}}_s{{s}}.pt.json"),
            ("Agente sin pedidos conocidos", f"{M}/final_cero/b1_sin_pedidos_{{rec}}.pt.json")]
for desc, patron in entrenos:
    hs, dec, n, disp = 0.0, 0, 0, set()
    for rec in RECS:
        for s in ((0,) if "{s}" not in patron else ((1, 2) if "ppo" in patron else (0, 1, 2))):
            ruta = patron.format(rec=rec, s=s)
            j = json.load(open(ruta))
            hs += j["curva"][-1]["segundos"] / 3600
            dec += j["curva"][-1]["pasos"]
            n += 1
            disp.add(j["argumentos"].get("dispositivo", "cpu"))
    R["costo"]["entrenamientos"].append({"desc": desc, "n": n, "horas": round(hs, 1), "decisiones": dec, "dispositivo": sorted(disp)})
    filas.append(f"{desc} & {n} & {num(dec / 1000, 0)} mil & {'GPU' if 'cuda' in disp else 'CPU'} & {num(hs, 1)} \\\\")
escribir("final-costo-entrenamientos.tex", filas)

json.dump(R, open(os.path.join(E, "resumen_final.json"), "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(R, indent=1, ensure_ascii=False, default=float))
