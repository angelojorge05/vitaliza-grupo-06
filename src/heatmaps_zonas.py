# -*- coding: utf-8 -*-
"""Zonas de rota com a metodologia do Prof. César — Vitaliza grupo 06 (Objetivo 5).

Implementa o PASSO 1.1 do prompt oficial: contagem heurística de pixels com
regra RGB do professor e dilatação binária de 2 px (scipy.ndimage), gerando
as frações de rota por zona do mapa.

Regras de cor:
    ROTA (Prof. César): r > 190  e  r − b > 70  e  g < 200
    Zonas (cores modais da paleta, tolerância ±6 por canal):
        parque  = (197, 226, 175)   verde
        água    = (170, 207, 230)   azul
        avenida = (250, 236, 190)   amarelo-claro  (+ amarelo vívido ~(254,235,126))
        praia   = (240, 228, 196)   areia

Variáveis por imagem: px_rota_cesar, pct_rota_parque, pct_rota_avenida,
pct_rota_praia, pct_rota_agua (frações da rota dilatada que tocam cada zona)
e qa_overlap_regra_propria (interseção/união com a nossa regra anterior —
controle de divergência entre paletas).

Uso:
    python src/heatmaps_zonas.py <pasta_pngs> <saida.parquet>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation

ESTRUTURA = np.ones((5, 5), dtype=bool)  # dilatação de 2 px (raio 2)

ZONAS = {
    "parque": (197, 226, 175),
    "agua": (170, 207, 230),
    "avenida": (250, 236, 190),
    "praia": (240, 228, 196),
}
AMARELO_VIVO = (254, 235, 126)  # orla/ciclovia; somado à avenida


def zona_mask(px: np.ndarray, cor: tuple, tol: int = 6) -> np.ndarray:
    return (np.abs(px.astype(int) - np.array(cor)).max(axis=-1) <= tol)


def extrair(caminho: Path) -> dict:
    px = np.asarray(Image.open(caminho).convert("RGB"))
    r = px[..., 0].astype(int)
    g = px[..., 1].astype(int)
    b = px[..., 2].astype(int)

    rota = (r > 190) & ((r - b) > 70) & (g < 200)                 # regra do professor
    nossa = (r >= 220) & (g >= 90) & (g <= 210) & (b <= 110)      # regra anterior (QA)
    n_rota = int(rota.sum())

    out = {"user_id": caminho.stem, "px_rota_cesar": n_rota}
    uni = int((rota | nossa).sum())
    out["qa_overlap_regra_propria"] = round(int((rota & nossa).sum()) / uni, 4) if uni else np.nan

    if n_rota:
        rota_d = binary_dilation(rota, structure=ESTRUTURA)
        aven = zona_mask(px, ZONAS["avenida"]) | zona_mask(px, AMARELO_VIVO)
        for nome, mask in [("parque", zona_mask(px, ZONAS["parque"])),
                           ("avenida", aven),
                           ("praia", zona_mask(px, ZONAS["praia"])),
                           ("agua", zona_mask(px, ZONAS["agua"]))]:
            toca = binary_dilation(mask, structure=ESTRUTURA) & rota
            out[f"pct_rota_{nome}"] = round(float(toca.sum()) / n_rota, 4)
        _ = rota_d  # dilatação da rota disponível para extensões
    else:
        for nome in ZONAS:
            out[f"pct_rota_{nome}"] = np.nan
    return out


def main() -> None:
    pasta = Path(sys.argv[1])
    saida = Path(sys.argv[2])
    pngs = sorted(pasta.glob("u_*.png"))
    t0 = time.time()
    df = pd.DataFrame([extrair(p) for p in pngs])
    dt = time.time() - t0
    saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(saida, index=False)
    print(f"{len(df):,} imagens em {dt:.0f}s ({dt/len(df)*1000:.0f} ms/img)")
    print(f"Sem rota (regra César): {(df.px_rota_cesar == 0).sum()}")
    print(f"QA overlap com a regra própria (mediana IoU): "
          f"{df.qa_overlap_regra_propria.median():.3f}")
    print(df[[c for c in df.columns if c.startswith('pct_')]]
          .describe().loc[['mean', '50%']].round(3).to_string())
    print(f"Salvo em {saida}")


if __name__ == "__main__":
    main()
