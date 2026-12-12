# -*- coding: utf-8 -*-
"""Reconciliação imagem × cadastro × atividades — Vitaliza grupo 06.

Pergunta: QUEM tem heatmap, e o que diferencia quem tem de quem não tem?
Se ter imagem já depende de treinar ao ar livre, qualquer "poder preditivo"
da imagem pode ser só o velho sinal de engajamento disfarçado — este script
mede exatamente esse viés de disponibilidade.

Desenho da amostra: as imagens disponíveis no ambiente são TODAS as que têm
user_id até o maior id baixado (uma janela contígua de ids; o id é hash, sem
relação com comportamento, então a janela funciona como amostra aleatória).
A comparação com/sem imagem é feita SÓ dentro dessa janela, para não misturar
"não tem imagem" com "imagem fora da amostra".

Uso:
    python src/heatmaps_reconciliacao.py [pasta_pngs] [dados_brutos]
Saídas: dados/processados/heatmaps_reconciliacao.parquet + resumo no terminal.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CORTE = pd.Timestamp("2026-09-30")
CORTE_FIM = CORTE + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
J90_INI = CORTE - pd.Timedelta(days=89)


def main() -> None:
    pasta = Path(sys.argv[1] if len(sys.argv) > 1 else "dados/brutos/heatmaps_2026-09-30")
    raw = Path(sys.argv[2] if len(sys.argv) > 2 else "dados/brutos")

    ids_img = sorted(p.stem for p in pasta.glob("u_*.png"))
    if not ids_img:
        sys.exit(f"Nenhum PNG em {pasta}")
    id_min, id_max = ids_img[0], ids_img[-1]
    print(f"Imagens na amostra: {len(ids_img):,} (janela {id_min} … {id_max})")

    # Pagantes ativos no corte (regra validada: exclui cortesia)
    ass = pd.read_csv(raw / "assinaturas.csv", parse_dates=["inicio", "data_fim"])
    ass_pag = ass[ass.plano_atual != "cortesia"]
    ativos = ass_pag[(ass_pag.inicio <= CORTE)
                     & (ass_pag.data_fim.isna() | (ass_pag.data_fim > CORTE))].copy()
    print(f"Pagantes ativos no corte: {len(ativos):,}")

    janela = ativos[(ativos.user_id >= id_min) & (ativos.user_id <= id_max)].copy()
    janela["tem_imagem"] = janela.user_id.isin(set(ids_img))
    print(f"Ativos dentro da janela de ids: {len(janela):,}; "
          f"com imagem: {janela.tem_imagem.sum():,} ({janela.tem_imagem.mean():.1%})")
    orfas = set(ids_img) - set(janela.user_id)
    print(f"Imagens sem pagante ativo correspondente (órfãs): {len(orfas)}")
    if orfas:
        contas = ass.set_index("user_id").reindex(sorted(orfas))
        print(contas[["plano_atual", "status_atual"]].value_counts(dropna=False).to_string())

    # Treinos na janela de 90 dias do heatmap (03/07–30/09), por usuário
    atv = pd.read_parquet(raw / "atividades.parquet",
                          columns=["user_id", "inicio", "gps_ok", "duracao_min"])
    atv["dt"] = pd.to_datetime(atv.inicio)
    a90 = atv[atv.dt.between(J90_INI, CORTE_FIM)]
    f90 = a90.groupby("user_id").agg(n_treinos_90d=("dt", "size"),
                                     n_outdoor_90d=("gps_ok", "sum"),
                                     minutos_90d=("duracao_min", "sum"))
    print(f"Treinos 03/07–30/09: {len(a90):,} de {a90.user_id.nunique():,} usuários")

    uso = pd.read_csv(raw / "uso_mensal.csv")
    u3 = (uso[uso.mes.between("2026-07", "2026-09")]
          .groupby("user_id").agg(atividades_ult3m=("atividades", "sum"),
                                  sessoes_ult3m=("sessoes_app", "sum")))

    base = (janela.set_index("user_id")[["plano_atual", "canal_cobranca", "tem_imagem"]]
            .join(f90).join(u3))
    for c in ["n_treinos_90d", "n_outdoor_90d", "minutos_90d",
              "atividades_ult3m", "sessoes_ult3m"]:
        base[c] = base[c].fillna(0)
    print(f"Base reconciliada: {len(base):,} linhas (join 1:1, sem multiplicação)")

    comp = base.groupby("tem_imagem").agg(
        n=("plano_atual", "size"),
        pct_anual=("plano_atual", lambda s: (s == "anual").mean()),
        treinos_90d_med=("n_treinos_90d", "median"),
        outdoor_90d_med=("n_outdoor_90d", "median"),
        pct_com_outdoor=("n_outdoor_90d", lambda s: (s > 0).mean()),
        atividades_3m_med=("atividades_ult3m", "median"),
        sessoes_3m_med=("sessoes_ult3m", "median"),
    ).round(3)
    print("\nCom imagem × sem imagem (dentro da janela):")
    print(comp.to_string())

    out = Path("dados/processados/heatmaps_reconciliacao.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    base.reset_index().to_parquet(out, index=False)
    print(f"\nSalvo em {out}")


if __name__ == "__main__":
    main()
