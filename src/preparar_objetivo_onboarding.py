"""Passo 1 dos embeddings: prepara o objetivo escrito no onboarding dos ativos em 30/09.

Uma linha por assinante ativo (14.753, segmentação de referência, decisão 47).
Nada é removido: cada conta recebe `objetivo_status`:
  - com_conteudo: texto com conteúdo, vai para os embeddings;
  - sem_resposta: vazio ou traço (marca `objetivo_sem_resposta`, decisão 20);
  - sem_conteudo: uma das 9 respostas sem informação listadas em SEM_CONTEUDO.

O texto original não é corrigido (erros de digitação e inglês ficam como estão);
`objetivo_norm` só tira espaços sobrando, para juntar textos iguais antes dos embeddings.

Saídas:
  dados/processados/objetivo_onboarding_ativos.parquet
  saidas/objetivo_onboarding_preparacao.md
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = RAIZ / "dados" / "brutos"
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"

# Respostas sem informação sobre o objetivo, achadas pela contagem de frequência:
# são as únicas formas de 1 a 2 palavras sem conteúdo entre os ativos.
# O traço "-" já é `objetivo_sem_resposta` (decisão 20) e fica naquele status.
SEM_CONTEUDO = {"😂", "x", "asdf", "ok", "sla", "nada", "kkkk", ".", "nao sei"}


def md5(caminho: Path) -> str:
    return hashlib.md5(caminho.read_bytes()).hexdigest()


def fmt(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def main() -> None:
    hash_antes = md5(BRUTOS / "onboarding.csv")
    contagens: list[tuple[str, int]] = []

    seg = pd.read_parquet(PROC / "segmentos_ampliada_30set.parquet")
    contagens.append(("ativos em 30/09 (segmentação de referência)", len(seg)))

    base = pd.read_csv(PROC / "base_conta_onboarding.csv", low_memory=False)
    contagens.append(("base_conta_onboarding.csv (uma linha por conta)", len(base)))

    df = seg.merge(
        base[["user_id", "onboarding_id", "respondido_em", "objetivo_texto",
              "objetivo_sem_resposta", "sem_questionario", "flag_conta_teste"]],
        on="user_id", how="left", validate="1:1",
    )
    contagens.append(("ativos + onboarding (junção esquerda 1:1)", len(df)))
    assert len(df) == len(seg)

    # Conferência: o objetivo da base por conta é o mesmo do arquivo bruto.
    bruto = pd.read_csv(BRUTOS / "onboarding.csv", usecols=["user_id", "objetivo_texto"])
    conf = df[["user_id", "objetivo_texto"]].merge(
        bruto, on="user_id", how="left", suffixes=("", "_bruto"), validate="1:1")
    iguais = (conf.objetivo_texto.fillna("<NA>") == conf.objetivo_texto_bruto.fillna("<NA>")).mean()

    n_teste = int(df.flag_conta_teste.fillna(False).astype(bool).sum())
    n_semq = int(df.sem_questionario.fillna(False).astype(bool).sum())
    n_depois = int((pd.to_datetime(df.respondido_em) > "2026-09-30").sum())

    texto = df.objetivo_texto.astype("string").str.strip()
    norm = texto.str.replace(r"\s+", " ", regex=True)
    sem_resposta = df.objetivo_sem_resposta.fillna(False).astype(bool) | texto.isna() | (texto == "") | (texto == "-")
    sem_conteudo = ~sem_resposta & norm.str.lower().isin(SEM_CONTEUDO)

    df["objetivo_status"] = "com_conteudo"
    df.loc[sem_resposta, "objetivo_status"] = "sem_resposta"
    df.loc[sem_conteudo, "objetivo_status"] = "sem_conteudo"
    df["objetivo_norm"] = norm.where(df.objetivo_status == "com_conteudo")

    n_sr = int(sem_resposta.sum())
    n_sc = int(sem_conteudo.sum())
    com = df[df.objetivo_status == "com_conteudo"]
    contagens.append(("↳ sem_resposta (vazio ou traço)", n_sr))
    contagens.append(("↳ sem_conteudo (9 respostas sem informação)", n_sc))
    contagens.append(("↳ com_conteudo (vão para os embeddings)", len(com)))
    assert n_sr + n_sc + len(com) == len(df)

    n_unicos = com.objetivo_norm.nunique()
    n_unicos_lower = com.objetivo_norm.str.lower().nunique()

    sc_formas = (norm[sem_conteudo].str.lower().value_counts()
                 .rename_axis("resposta").reset_index(name="contas"))

    por_persona = (df.groupby("persona").objetivo_status.value_counts(normalize=True)
                   .unstack(fill_value=0)[["com_conteudo", "sem_resposta", "sem_conteudo"]])
    por_persona.insert(0, "contas", df.persona.value_counts())

    top = com.objetivo_norm.str.lower().value_counts().head(15)

    saida = df[["user_id", "grupo", "persona", "onboarding_id", "respondido_em",
                "objetivo_texto", "objetivo_norm", "objetivo_status"]]
    saida.to_parquet(PROC / "objetivo_onboarding_ativos.parquet", index=False)

    hash_depois = md5(BRUTOS / "onboarding.csv")
    assert hash_antes == hash_depois

    # ---------- relatório ----------
    L: list[str] = []
    L.append("# Objetivo do onboarding dos ativos · preparação para embeddings (passo 1)\n")
    L.append("> **Base:** data room de 30/09/2026 (14.753 ativos), que reproduz o case v1 (decisão 138). "
             "Gerado por `src/preparar_objetivo_onboarding.py`. Nenhuma conta foi removida: "
             "cada uma recebe `objetivo_status`.\n")
    L.append("## 1. Contagens\n")
    L.append("| passo | linhas |\n|---|---|")
    for nome, n in contagens:
        L.append(f"| {nome} | {fmt(n)} |")
    L.append("")
    L.append(f"- Contas de teste entre os ativos: {fmt(n_teste)}. Sem questionário: {fmt(n_semq)}. "
             f"Respostas depois do corte: {fmt(n_depois)}.")
    L.append(f"- Objetivo da base por conta igual ao do `onboarding.csv` bruto em {pct(iguais)} das contas.")
    L.append(f"- Textos diferentes entre os com conteúdo: **{fmt(n_unicos)}** "
             f"({fmt(n_unicos_lower)} ignorando maiúsculas). É o que será transformado em embedding.\n")

    L.append("## 2. Respostas marcadas como sem conteúdo\n")
    L.append("Achadas pela contagem de frequência: são as únicas formas curtas (1 a 2 palavras) "
             "sem informação entre os ativos. O traço `-` já estava em `objetivo_sem_resposta` (decisão 20).\n")
    L.append("| resposta | contas |\n|---|---|")
    for _, r in sc_formas.iterrows():
        L.append(f"| `{r.resposta}` | {fmt(int(r.contas))} |")
    L.append("")

    L.append("## 3. Status por persona (o texto falta mais em algum grupo?)\n")
    L.append("| persona | contas | com conteúdo | sem resposta | sem conteúdo |\n|---|---|---|---|---|")
    for p, r in por_persona.iterrows():
        L.append(f"| {p} | {fmt(int(r.contas))} | {pct(r.com_conteudo)} | {pct(r.sem_resposta)} | {pct(r.sem_conteudo)} |")
    L.append("")

    L.append("## 4. Textos mais frequentes (com conteúdo)\n")
    L.append("| texto | contas |\n|---|---|")
    for t, n in top.items():
        L.append(f"| {t} | {fmt(int(n))} |")
    L.append("")

    L.append("## 5. O que não foi mexido\n")
    L.append("- **Erros de digitação** (\"dorimr melhor\", \"baixaro  colesterol\") ficam como estão: "
             "o modelo de embedding lida com eles, e corrigir à mão seria suposição.")
    L.append("- **Respostas em inglês** (\"stay healthy\", \"lose weight\") ficam: o modelo será multilíngue.")
    L.append("- `objetivo_norm` só tira espaços nas pontas e espaços repetidos.\n")

    L.append("## 6. Limites\n")
    L.append("- O objetivo é escrito uma vez, no cadastro, e pode estar antigo.")
    L.append("- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).\n")
    L.append("---")
    L.append("Conferências: `onboarding.csv` inalterado (md5 igual antes e depois).")

    (SAIDAS / "objetivo_onboarding_preparacao.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    for nome, n in contagens:
        print(f"{nome}: {n}")
    print("teste", n_teste, "semq", n_semq, "depois", n_depois, "iguais", round(iguais, 4))
    print("textos unicos", n_unicos, "ignorando maiusculas", n_unicos_lower)
    print(sc_formas.to_string(index=False))
    print(por_persona.round(3).to_string())


if __name__ == "__main__":
    main()
