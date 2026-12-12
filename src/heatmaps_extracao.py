# -*- coding: utf-8 -*-
"""Extração de variáveis de pixel dos heatmaps de treino — Vitaliza grupo 06.

Cada PNG (192×192) é o mapa de calor de treinos ao ar livre de um assinante
no trimestre encerrado no corte (pasta heatmaps_2026-09-30). O mapa é
estilizado com paleta fixa, o que permite classificar cada pixel por cor:

    fundo/ruas  — cinza-claro e branco
    verde       — parques e praças
    azul        — água (lagos, mar)
    amarelo     — avenidas
    TINTA       — a rota do usuário, em laranja/vermelho:
                  fraca (laranja claro) = poucas passagens
                  forte (laranja escuro/vermelho) = muitas passagens

Variáveis extraídas por imagem (todas definidas aqui, sem pacote externo):

| variável | definição |
| --- | --- |
| px_tinta            | nº de pixels de tinta (fraca + forte) |
| share_tinta         | px_tinta ÷ 192² — cobertura da rota no mapa |
| share_tinta_forte   | tinta forte ÷ px_tinta — intensidade de repetição |
| n_componentes       | blocos de tinta separados (rotas distintas), 8-conectividade |
| dispersao           | desvio-padrão médio das coordenadas da tinta ÷ 96 (0 = concentrada) |
| elongacao           | razão PCA dos eixos da nuvem de tinta (1 = traço linear, →0 = mancha) |
| share_tinta_no_verde| fração da tinta a ≤2 px de pixel verde — treino em parque |
| share_verde_mapa    | fração do mapa que é verde (contexto do bairro) |
| share_agua_mapa     | fração do mapa que é água |
| px_nao_classificado | pixels fora da paleta (controle de qualidade da regra) |

Uso:
    python src/heatmaps_extracao.py [pasta_de_pngs] [saida_parquet]
    (padrão: dados/brutos/heatmaps_2026-09-30 → dados/processados/heatmaps_pixel_vars.parquet)

Só leitura dos PNGs; relatório de QA impresso no terminal.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LADO = 192


def classificar(px: np.ndarray) -> dict[str, np.ndarray]:
    """Recebe HxWx3 uint8 e devolve máscaras booleanas por classe de cor."""
    r = px[..., 0].astype(int)
    g = px[..., 1].astype(int)
    b = px[..., 2].astype(int)
    tinta = (r >= 220) & (g >= 90) & (g <= 210) & (b <= 110)
    tinta_forte = tinta & (g < 160)
    verde = (g > r) & (g > b) & (g >= 180)
    agua = (b > r) & (b >= 190) & (g >= 180)
    amarelo = (r >= 230) & (g >= 215) & (b >= 110) & (b <= 200)
    fundo = (~tinta) & (~verde) & (~agua) & (~amarelo) & (r >= 215) & (abs(r - g) <= 25)
    nao_class = ~(tinta | verde | agua | amarelo | fundo)
    return {"tinta": tinta, "tinta_forte": tinta_forte, "verde": verde,
            "agua": agua, "amarelo": amarelo, "nao_class": nao_class}


def n_componentes_8(mask: np.ndarray) -> int:
    """Componentes conexos (8-vizinhança) por varredura iterativa, sem dependências."""
    restante = mask.copy()
    n = 0
    while restante.any():
        n += 1
        ys, xs = np.nonzero(restante)
        semente = np.zeros_like(restante)
        semente[ys[0], xs[0]] = True
        while True:
            # dilata a semente em 1 pixel (8 vizinhos) dentro de 'restante'
            d = semente.copy()
            d[1:, :] |= semente[:-1, :]
            d[:-1, :] |= semente[1:, :]
            d[:, 1:] |= semente[:, :-1]
            d[:, :-1] |= semente[:, 1:]
            d[1:, 1:] |= semente[:-1, :-1]
            d[1:, :-1] |= semente[:-1, 1:]
            d[:-1, 1:] |= semente[1:, :-1]
            d[:-1, :-1] |= semente[1:, 1:]
            d &= restante
            if (d == semente).all():
                break
            semente = d
        restante &= ~semente
    return n


def vizinho_de(mask_alvo: np.ndarray, raio: int = 2) -> np.ndarray:
    """True onde existe pixel de mask_alvo a até `raio` pixels (dilatação simples)."""
    d = mask_alvo.copy()
    for _ in range(raio):
        e = d.copy()
        e[1:, :] |= d[:-1, :]
        e[:-1, :] |= d[1:, :]
        e[:, 1:] |= d[:, :-1]
        e[:, :-1] |= d[:, 1:]
        d = e
    return d


def extrair(caminho: Path) -> dict:
    im = Image.open(caminho).convert("RGB")
    px = np.asarray(im)
    if px.shape[:2] != (LADO, LADO):
        raise ValueError(f"{caminho.name}: tamanho inesperado {px.shape}")
    m = classificar(px)
    total = LADO * LADO
    n_tinta = int(m["tinta"].sum())
    out = {
        "user_id": caminho.stem,
        "px_tinta": n_tinta,
        "share_tinta": round(n_tinta / total, 5),
        "share_tinta_forte": round(float(m["tinta_forte"].sum()) / n_tinta, 4) if n_tinta else np.nan,
        "share_verde_mapa": round(float(m["verde"].sum()) / total, 4),
        "share_agua_mapa": round(float(m["agua"].sum()) / total, 4),
        "px_nao_classificado": int(m["nao_class"].sum()),
    }
    if n_tinta:
        ys, xs = np.nonzero(m["tinta"])
        coords = np.stack([ys, xs]).astype(float)
        out["dispersao"] = round(float(coords.std(axis=1).mean()) / (LADO / 2), 4)
        cov = np.cov(coords)
        autoval = np.sort(np.linalg.eigvalsh(cov))
        out["elongacao"] = round(float(1 - (autoval[0] / autoval[1])) if autoval[1] > 0 else 0.0, 4)
        out["n_componentes"] = n_componentes_8(m["tinta"])
        perto_verde = vizinho_de(m["verde"], raio=2)
        out["share_tinta_no_verde"] = round(float((m["tinta"] & perto_verde).sum()) / n_tinta, 4)
    else:
        out.update({"dispersao": np.nan, "elongacao": np.nan,
                    "n_componentes": 0, "share_tinta_no_verde": np.nan})
    return out


def main() -> None:
    pasta = Path(sys.argv[1] if len(sys.argv) > 1 else "dados/brutos/heatmaps_2026-09-30")
    saida = Path(sys.argv[2] if len(sys.argv) > 2 else "dados/processados/heatmaps_pixel_vars.parquet")
    pngs = sorted(pasta.glob("u_*.png"))
    if not pngs:
        sys.exit(f"Nenhum PNG em {pasta}")
    t0 = time.time()
    linhas = [extrair(p) for p in pngs]
    dt = time.time() - t0
    df = pd.DataFrame(linhas)
    saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(saida, index=False)

    print(f"Imagens processadas: {len(df):,} em {dt:.1f}s ({dt/len(df)*1000:.0f} ms/imagem)")
    print(f"Sem tinta nenhuma: {(df.px_tinta == 0).sum()}")
    qa = df.px_nao_classificado.sum() / (len(df) * LADO * LADO)
    print(f"Pixels fora da paleta: {qa:.3%} do total (controle da regra de cor)")
    print(df[["share_tinta", "share_tinta_forte", "n_componentes", "dispersao",
              "elongacao", "share_tinta_no_verde"]].describe().round(3).to_string())
    print(f"Salvo em {saida}")


if __name__ == "__main__":
    main()
