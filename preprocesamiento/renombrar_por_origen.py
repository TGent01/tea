"""Renombra los videos al estilo UCF101 usando el origen de cada clip.

    v_<Clase>_gGG_cCC.<ext>
      gGG = video largo de origen (mismo niño, misma grabación)
      cCC = número de clip dentro de ese origen y esa clase

A diferencia de UCF101, el número de grupo es GLOBAL: si un mismo video largo
tenía balanceo y giro, sus clips quedan como v_Balanceo_g07_c01 y v_Giro_g07_c01,
y la validación cruzada los mantiene juntos.

Lee <input_dir>/origen_videos.csv (columnas video, origen) generado por
detectar_duplicados --proponer-origen y corregido a mano. Renombra los videos
en input_dir y, si existen, las carpetas de fotogramas en frames_dir (así no
hace falta volver a extraer los frames).

Por defecto NO cambia nada (modo prueba). Para aplicar:
    python -m preprocesamiento.renombrar_por_origen --aplicar

Después correr construir_dataset, extraer_features_resnet y
    python -m preprocesamiento.detectar_duplicados --desde-nombres
"""
import argparse
import csv
import os
import re
import sys

from configuracion import CONFIG

INPUT_DIR = CONFIG['input_dir']
FRAMES_DIR = CONFIG['frames_dir']
RUTA_CSV = os.path.join(INPUT_DIR, "origen_videos.csv")
EXTENSIONES = tuple(e.lower() for e in CONFIG['extensiones_video'])


def leer_csv():
    if not os.path.exists(RUTA_CSV):
        sys.exit(f"No existe {RUTA_CSV}. Correr antes detectar_duplicados --proponer-origen.")
    with open(RUTA_CSV, encoding="utf-8-sig", newline="") as f:
        muestra = f.read(2048)
        f.seek(0)
        delim = ";" if muestra.count(";") > muestra.count(",") else ","  # Excel en español usa ';'
        filas = [r for r in csv.DictReader(f, delimiter=delim) if r.get("video")]
    datos = []
    for r in filas:
        video, origen = r["video"].strip(), (r.get("origen") or "").strip()
        if not origen:
            sys.exit(f"El video {video} no tiene origen en el CSV.")
        clase, stem = video.split("/", 1)
        datos.append((clase, stem, origen))
    return datos


def numero(stem):
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else 0


def planificar(datos):
    # Grupo global: g01, g02... en el orden en que aparece cada origen (por clase y número de clip)
    datos = sorted(datos, key=lambda d: (d[0], numero(d[1]), d[1]))
    grupo = {}
    for _, _, origen in datos:
        grupo.setdefault(origen, len(grupo) + 1)
    dig_g = max(2, len(str(len(grupo))))

    plan, contador = [], {}
    for clase, stem, origen in datos:
        g = grupo[origen]
        contador[(clase, g)] = contador.get((clase, g), 0) + 1
        nuevo = f"v_{clase}_g{g:0{dig_g}d}_c{contador[(clase, g)]:02d}"
        plan.append((clase, stem, nuevo, origen))
    return plan, len(grupo)


def buscar_video(clase, stem):
    carpeta = os.path.join(INPUT_DIR, clase)
    for f in os.listdir(carpeta):
        if os.path.splitext(f)[0] == stem and f.lower().endswith(EXTENSIONES):
            return f
    return None


def renombrar_en(carpeta, pares):
    """pares: [(nombre_viejo, nombre_nuevo)] dentro de 'carpeta'. Dos pasos para no pisar nada."""
    pares = [(v, n) for v, n in pares if v != n]
    for i, (viejo, _) in enumerate(pares):
        os.rename(os.path.join(carpeta, viejo), os.path.join(carpeta, f"__tmp_{i}__{viejo}"))
    for i, (viejo, nuevo) in enumerate(pares):
        os.rename(os.path.join(carpeta, f"__tmp_{i}__{viejo}"), os.path.join(carpeta, nuevo))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--aplicar", action="store_true", help="renombrar de verdad (sin esto solo muestra el plan)")
    args = p.parse_args()

    plan, n_grupos = planificar(leer_csv())

    # Videos del CSV que ya no existen (por ejemplo, borrados a mano): se saltan y se
    # numera de nuevo sin ellos, para que no queden huecos en los cCC.
    datos = leer_csv()
    faltan = [(c, s, o) for c, s, o in datos if buscar_video(c, s) is None]
    if faltan:
        print(f"AVISO: {len(faltan)} videos del CSV ya no están en {INPUT_DIR} y se ignoran:")
        for c, s, _ in faltan:
            print(f"   {c}/{s}")
            if os.path.isdir(os.path.join(FRAMES_DIR, c, s)):
                print(f"      -> BORRÁ también su carpeta de fotogramas: {os.path.join(FRAMES_DIR, c, s)}")
                print("         (si no, construir_dataset lo sigue usando)")
        print()
        plan, n_grupos = planificar([d for d in datos if d not in faltan])

    videos, frames = {}, {}
    for clase, stem, nuevo, _ in plan:
        archivo = buscar_video(clase, stem)
        ext = os.path.splitext(archivo)[1].lower()
        videos.setdefault(clase, []).append((archivo, nuevo + ext))
        if os.path.isdir(os.path.join(FRAMES_DIR, clase, stem)):
            frames.setdefault(clase, []).append((stem, nuevo))

    actual = {}
    for clase, stem, nuevo, origen in plan:
        actual.setdefault(origen, []).append(nuevo)
    print(f"{len(plan)} videos en {n_grupos} grupos de origen "
          f"({sum(len(v) > 1 for v in actual.values())} con más de un clip).\n")
    for clase, stem, nuevo, origen in plan:
        print(f"  {clase}/{stem}  ->  {nuevo}   ({origen})")
    n_frames = sum(len(v) for v in frames.values())
    print(f"\nCarpetas de fotogramas que también se renombran: {n_frames} de {len(plan)}")

    if not args.aplicar:
        print("\nModo prueba: no se cambió nada. Agregá --aplicar para renombrar.")
        return

    registro = os.path.join(INPUT_DIR, "renombrado_por_origen.csv")
    with open(registro, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["clase", "nombre_anterior", "nombre_nuevo", "origen"])
        w.writerows(plan)

    for clase, pares in videos.items():
        renombrar_en(os.path.join(INPUT_DIR, clase), pares)
    for clase, pares in frames.items():
        renombrar_en(os.path.join(FRAMES_DIR, clase), pares)

    # El CSV de origen queda con los nombres nuevos, para que siga sirviendo
    with open(RUTA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "origen"])
        w.writerows((f"{c}/{n}", o) for c, _, n, o in plan)

    print(f"\nListo. Registro en {registro}")
    print("Ahora: construir_dataset -> extraer_features_resnet -> detectar_duplicados --desde-nombres")


if __name__ == "__main__":
    main()