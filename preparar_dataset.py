#!/usr/bin/env python3
"""
preparar_dataset.py - Limpia y divide el dataset de imágenes para entrenar YOLO.

Dos pasos (subcomandos):

  limpiar : quita imágenes casi duplicadas (frames seguidos del mismo video) y,
            opcionalmente, las borrosas. Copia las únicas a una carpeta plana con
            el nombre del grupo como prefijo:  camara06__frame_0001.jpg
            Ese prefijo sobrevive a Roboflow/CVAT y sirve después para dividir por video.
            -> Esta carpeta es la que subes a Roboflow o CVAT para etiquetar.

  dividir : toma las imágenes YA etiquetadas (formato YOLO: un .txt por imagen) y las
            separa en train/val POR GRUPO (video/cámara), no al azar. Así el mismo
            momento del video nunca queda en entrenamiento y en validación a la vez.
            Genera data.yaml listo para:  yolo detect train data=.../data.yaml

Cómo se define el grupo en "limpiar":
  --grupos carpeta : cada subcarpeta de --entrada es un grupo (RECOMENDADO:
                     una subcarpeta por video o por cámara).
  --grupos regex   : el grupo sale del nombre con --regex (primer grupo de captura).
  --grupos ninguno : todo es un solo grupo.

Ejemplos:
  python preparar_dataset.py limpiar --entrada capturas --salida limpias
  python preparar_dataset.py limpiar --entrada capturas --salida limpias --umbral 8 --min-nitidez 40
  python preparar_dataset.py dividir --entrada export_roboflow --salida dataset --clases prenda_en_mano,mano,pila_salida
"""

import argparse
import csv
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------------------- utilidades
def leer_imagen(ruta):
    # imdecode soporta rutas con tildes y espacios en Windows (cv2.imread no siempre)
    data = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def limpiar_nombre(s):
    s = re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE).strip("_")
    return s or "sin_nombre"


def dhash(img, tam=16):
    """Hash perceptual de 256 bits: parecido visual -> hashes parecidos."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (tam + 1, tam), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def hamming(h, lista):
    """Distancia de Hamming de h contra una matriz de hashes (n, 32)."""
    return np.unpackbits(np.bitwise_xor(lista, h), axis=1).sum(axis=1)


def nitidez(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def listar_imagenes(carpeta):
    return sorted(p for p in Path(carpeta).rglob("*") if p.suffix.lower() in EXT_IMG and p.is_file())


# ----------------------------------------------------------------------------- limpiar
def grupo_de(ruta, base, modo, regex):
    if modo == "carpeta":
        rel = ruta.relative_to(base)
        return limpiar_nombre("_".join(rel.parts[:-1])) if len(rel.parts) > 1 else "general"
    if modo == "regex":
        m = re.search(regex, ruta.name)
        return limpiar_nombre(m.group(1)) if m else "general"
    return "general"


def cmd_limpiar(args):
    base = Path(args.entrada)
    salida = Path(args.salida)
    imagenes = listar_imagenes(base)
    if not imagenes:
        sys.exit(f"No hay imágenes en {base}")
    salida.mkdir(parents=True, exist_ok=True)
    dir_dup = salida.parent / (salida.name + "_descartadas") if args.guardar_descartadas else None
    if dir_dup:
        dir_dup.mkdir(parents=True, exist_ok=True)

    # El umbral se da sobre 64 bits (intuitivo); internamente el hash tiene 256
    umbral = args.umbral * 4
    hashes = defaultdict(list)   # grupo -> lista de hashes de las conservadas
    nombres = defaultdict(list)  # grupo -> nombres de las conservadas
    filas = []
    usados = set()
    cont = defaultdict(int)

    for i, ruta in enumerate(imagenes, 1):
        img = leer_imagen(ruta)
        if img is None:
            filas.append([str(ruta), "", "ilegible", "", ""])
            cont["ilegible"] += 1
            continue
        g = grupo_de(ruta, base, args.grupos, args.regex)
        nit = nitidez(img)
        h = dhash(img)

        estado, parecida, dist = "conservada", "", ""
        if args.min_nitidez and nit < args.min_nitidez:
            estado = "borrosa"
        elif hashes[g]:
            d = hamming(h, np.array(hashes[g]))
            j = int(d.argmin())
            if d[j] <= umbral:
                estado, parecida, dist = "duplicada", nombres[g][j], f"{d[j] / 4:.1f}"

        if estado == "conservada":
            nuevo = f"{g}__{limpiar_nombre(ruta.stem)}{ruta.suffix.lower()}"
            k = 1
            while nuevo in usados:
                nuevo = f"{g}__{limpiar_nombre(ruta.stem)}_{k}{ruta.suffix.lower()}"
                k += 1
            usados.add(nuevo)
            shutil.copy2(ruta, salida / nuevo)
            hashes[g].append(h)
            nombres[g].append(nuevo)
        elif dir_dup:
            shutil.copy2(ruta, dir_dup / f"{estado}__{g}__{limpiar_nombre(ruta.stem)}{ruta.suffix.lower()}")

        cont[estado] += 1
        filas.append([str(ruta), g, estado, parecida, dist, f"{nit:.1f}"])
        if i % 100 == 0:
            print(f"  {i}/{len(imagenes)} revisadas...")

    reporte = salida / "reporte_limpieza.csv"
    with open(reporte, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo_original", "grupo", "estado", "parecida_a", "distancia_bits64", "nitidez"])
        w.writerows(filas)

    print("\n=== Resultado ===")
    print(f"Revisadas:   {len(imagenes)}")
    print(f"Conservadas: {cont['conservada']}  -> {salida}")
    print(f"Duplicadas:  {cont['duplicada']}")
    if args.min_nitidez:
        print(f"Borrosas:    {cont['borrosa']}")
    if cont["ilegible"]:
        print(f"Ilegibles:   {cont['ilegible']}")
    print("Por grupo:")
    for g in sorted(nombres):
        print(f"  {g}: {len(nombres[g])}")
    if len(nombres) < 2:
        print("[AVISO] Solo hay 1 grupo. Para dividir bien, pon cada video o cámara en su propia subcarpeta.")
    print(f"Reporte: {reporte}")
    print("Siguiente paso: sube la carpeta de conservadas a Roboflow o CVAT y etiqueta.")


# ----------------------------------------------------------------------------- dividir
def buscar_etiqueta(img, dir_etiquetas):
    candidatos = [
        img.with_suffix(".txt"),
        img.parent.parent / "labels" / (img.stem + ".txt"),  # estructura images/ labels/ (Roboflow)
    ]
    if dir_etiquetas:
        candidatos.append(Path(dir_etiquetas) / (img.stem + ".txt"))
    for c in candidatos:
        if c.exists():
            return c
    return None


def leer_clases(args):
    if args.clases:
        return [c.strip() for c in args.clases.split(",") if c.strip()]
    for yml in Path(args.entrada).rglob("data.yaml"):
        try:
            import yaml
            data = yaml.safe_load(yml.read_text(encoding="utf-8"))
            names = data.get("names")
            if isinstance(names, dict):
                names = [names[k] for k in sorted(names)]
            if names:
                print(f"[INFO] Clases tomadas de {yml}: {names}")
                return list(names)
        except Exception:
            pass
    sys.exit("No encontré las clases. Pásalas con --clases prenda_en_mano,mano,...")


def cmd_dividir(args):
    clases = leer_clases(args)
    imagenes = [p for p in listar_imagenes(args.entrada) if "_descartadas" not in str(p)]
    if not imagenes:
        sys.exit(f"No hay imágenes en {args.entrada}")

    por_grupo = defaultdict(list)
    sin_etiqueta = 0
    for img in imagenes:
        lab = buscar_etiqueta(img, args.etiquetas)
        if lab is None:
            sin_etiqueta += 1
            if not args.incluir_sin_etiqueta:
                continue
        m = re.match(r"^(.+?)__", img.name)
        g = m.group(1) if m else "general"
        por_grupo[g].append((img, lab))

    total = sum(len(v) for v in por_grupo.values())
    if total == 0:
        sys.exit("Ninguna imagen tiene etiqueta .txt. ¿Exportaste en formato YOLO?")

    random.seed(args.semilla)
    grupos = list(por_grupo)
    asignacion = {}
    if len(grupos) >= 2:
        random.shuffle(grupos)
        objetivo, en_val = args.val * total, 0
        # grupos más pequeños primero a val, hasta llegar al porcentaje
        for g in sorted(grupos, key=lambda x: len(por_grupo[x])):
            if en_val < objetivo and len(asignacion) < len(grupos) - 1:
                asignacion[g] = "val"
                en_val += len(por_grupo[g])
            else:
                asignacion[g] = "train"
    else:
        print("[AVISO] Solo hay 1 grupo: divido al azar. La validación va a salir optimista.")

    salida = Path(args.salida)
    if salida.exists() and any(salida.iterdir()) and not args.sobrescribir:
        sys.exit(f"{salida} ya tiene archivos. Usa --sobrescribir o elige otra carpeta.")
    for s in ("train", "val"):
        (salida / "images" / s).mkdir(parents=True, exist_ok=True)
        (salida / "labels" / s).mkdir(parents=True, exist_ok=True)

    conteo = defaultdict(lambda: defaultdict(int))
    inst = defaultdict(lambda: defaultdict(int))
    fuera_rango = 0
    for g, items in por_grupo.items():
        for img, lab in items:
            split = asignacion.get(g) or ("val" if random.random() < args.val else "train")
            shutil.copy2(img, salida / "images" / split / img.name)
            destino_lab = salida / "labels" / split / (img.stem + ".txt")
            if lab:
                lineas = []
                for ln in lab.read_text(encoding="utf-8").splitlines():
                    partes = ln.split()
                    if not partes:
                        continue
                    c = int(float(partes[0]))
                    if c >= len(clases):
                        fuera_rango += 1
                        continue
                    inst[split][clases[c]] += 1
                    lineas.append(ln.strip())
                destino_lab.write_text("\n".join(lineas) + ("\n" if lineas else ""), encoding="utf-8")
            else:
                destino_lab.write_text("", encoding="utf-8")  # imagen de fondo (sin objetos)
            conteo[split][g] += 1

    yaml_txt = (
        f"path: {salida.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(clases))
    )
    (salida / "data.yaml").write_text(yaml_txt, encoding="utf-8")

    print("\n=== Resultado ===")
    for s in ("train", "val"):
        n = sum(conteo[s].values())
        print(f"{s}: {n} imágenes ({100 * n / total:.0f}%)  grupos: {dict(conteo[s])}")
        print(f"   objetos: {dict(inst[s])}")
    if sin_etiqueta:
        accion = "incluidas como fondo" if args.incluir_sin_etiqueta else "omitidas"
        print(f"[AVISO] {sin_etiqueta} imágenes sin etiqueta ({accion}).")
    if fuera_rango:
        print(f"[AVISO] {fuera_rango} cajas con clase fuera de rango, omitidas. Revisa --clases.")
    for c in clases:
        if inst["val"][c] == 0:
            print(f"[AVISO] La clase '{c}' no tiene ejemplos en val.")
    print(f"\nListo: {salida / 'data.yaml'}")
    print(f"Entrena con:  yolo detect train data=\"{(salida / 'data.yaml').as_posix()}\" model=yolo11n.pt epochs=100 imgsz=640")


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Limpia y divide el dataset para YOLO")
    sub = p.add_subparsers(dest="cmd", required=True)

    l = sub.add_parser("limpiar", help="Quitar duplicados y borrosas")
    l.add_argument("--entrada", required=True)
    l.add_argument("--salida", required=True)
    l.add_argument("--grupos", choices=["carpeta", "regex", "ninguno"], default="carpeta")
    l.add_argument("--regex", default=r"^([^_]+)_", help="Para --grupos regex")
    l.add_argument("--umbral", type=float, default=6,
                   help="Bits distintos (de 64) para considerar duplicada. Más alto = borra más. Default 6")
    l.add_argument("--min-nitidez", type=float, default=0,
                   help="Descartar si la nitidez es menor (0 = no filtrar). Mira el reporte para elegir")
    l.add_argument("--guardar-descartadas", action="store_true",
                   help="Copiar las descartadas a <salida>_descartadas para revisarlas")
    l.set_defaults(func=cmd_limpiar)

    d = sub.add_parser("dividir", help="Separar train/val por grupo y generar data.yaml")
    d.add_argument("--entrada", required=True, help="Export de Roboflow/CVAT en formato YOLO")
    d.add_argument("--salida", required=True)
    d.add_argument("--clases", default=None, help="Separadas por coma, en el orden de los IDs")
    d.add_argument("--etiquetas", default=None, help="Carpeta aparte con los .txt (ej. export de CVAT)")
    d.add_argument("--val", type=float, default=0.2)
    d.add_argument("--semilla", type=int, default=42)
    d.add_argument("--incluir-sin-etiqueta", action="store_true",
                   help="Incluir imágenes sin .txt como fondo (sin objetos)")
    d.add_argument("--sobrescribir", action="store_true")
    d.set_defaults(func=cmd_dividir)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
