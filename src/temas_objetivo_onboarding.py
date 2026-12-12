"""Passo 3 dos embeddings: família do objetivo do onboarding e marca de evento com prazo.

Entradas:
  dados/processados/objetivo_onboarding_ativos.parquet (passo 1, decisão 54)
  dados/processados/objetivo_embeddings.parquet        (passo 2)

Método (opção 2, escolhida pelo usuário em 02/12/2026):
1. RÉGUA definida pelo grupo: os 30 objetivos-base em português e 5 em inglês, cada um numa
   família. Ambíguos decididos pelo usuário: "ter mais disposição" e "dormir melhor" em
   Mente / bem-estar; "ficar em forma de novo" e "get fit" em Corpo / peso; quem só escreveu
   um evento vai para a 6ª família, Evento com prazo.
2. "Só evento": texto que começa com "preciso estar pront..." (com tolerância a erro de
   digitação) ou "run a half marathon". Esses vão para Evento com prazo.
3. Os demais: embedding do texto comparado ao embedding de cada objetivo-base (cosseno);
   o texto herda a família do objetivo-base mais parecido. Só as 5 famílias de motivação
   entram na comparação, para o pedaço do evento não puxar o texto.
4. Gabarito automático: textos cuja forma-base (sem acento, emoji e parte do evento) é
   igual a um objetivo da régua. Mede o acerto do encaixe sem rotular à mão.
5. Marca `objetivo_com_evento` (prazo ou evento citado), independente da família.

Uma tentativa anterior com k-means (k = 4 a 15) foi descartada: nenhum k passou na
regra de estabilidade fixada antes (ARI médio >= 0,90; obtido 0,53 a 0,71). Ver relatório.

Saídas:
  dados/processados/objetivo_tema_ativos.parquet
  saidas/objetivo_temas.md
"""
from __future__ import annotations

import difflib
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"

MODELO = "intfloat/multilingual-e5-small"  # o mesmo do passo 2
PREFIXO = "query: "
EVENTO_FAM = "Evento com prazo"

REGUA: dict[str, list[str]] = {
    "Saúde física": [
        "baixar o colesterol", "controlar a pressão", "parar de sentir dor nas costas",
        "meu médico mandou eu me mexer", "cuidar da saúde, tô sedentário há anos", "stay healthy",
    ],
    "Corpo / peso": [
        "perder peso", "definir o corpo", "secar a barriga", "emagrecer e me sentir bem no espelho",
        "ficar em forma de novo", "quero perder uns 10kg", "lose weight", "get fit",
    ],
    "Desempenho": [
        "correr mais rápido", "subir de nível no pedal", "evoluir na corrida",
        "baixar meu tempo nos 10k", "treinar com planilha de verdade", "melhorar meu pace",
    ],
    "Social": [
        "treinar com o pessoal do trabalho", "treinar junto com meu namorado",
        "achar uma galera pra correr", "ter companhia pra treinar", "fazer parte de um grupo",
        "minha amiga me chamou pra gente treinar junto",
    ],
    "Mente / bem-estar": [
        "ter mais disposição no dia a dia", "dormir melhor", "ter um momento só meu",
        "cuidar da saúde mental", "desligar a cabeça do trabalho", "sair um pouco do celular",
        "aliviar a ansiedade", "feel better",
    ],
}
ORDEM_FAM = list(REGUA) + [EVENTO_FAM]

MES = r"(?:janeiro|fevereiro|mar[cç]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)"
PRAZO = (rf"\bdaqui\b|\bdia \d|\b\d{{1,2}}/\d{{1,2}}\b|\b{MES}\b|\bmeados\b|m[eê]s que vem"
         r"|\b\d+ ?(?:semanas|meses|dias)\b|fim do ano")
EVENTO = (r"formatura|casamento|viagem|mochil[aã]o|anivers[aá]rio|maratona|marathon|prova de|granfondo"
          r"|festa|conven[cç][aã]o|apresenta[cç][aã]o|ver[aã]o|f[eé]rias|r[eé]veillon|desafio de"
          r"|pedal de|\bum 5k\b|evento d")


def fmt(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def dec(x: float, casas: int = 3) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def sem_acento(x: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", x) if unicodedata.category(c) != "Mn")


def so_evento(texto: str) -> bool:
    """Começa com "preciso estar pront..." (tolera erro de digitação) ou é "run a half marathon"."""
    t = sem_acento(texto.lower()).strip()
    if t.startswith("run a half marathon"):
        return True
    inicio = t[:19]
    return difflib.SequenceMatcher(None, inicio, "preciso estar pront").ratio() >= 0.8


def forma_base(texto: str) -> str:
    """Forma-base para o gabarito: sem acento e emoji, sem a parte do evento."""
    s = sem_acento(texto.lower())
    s = pd.Series([s]).str.replace(r"[^\w\s,./]", "", regex=True).str.strip()[0]
    if pd.Series([s]).str.contains(r" e .*, ", regex=True)[0]:  # "<evento> é <prazo>, <objetivo>"
        s = s.split(", ")[-1]
    for sep in (". tenho", " ate ", ". tehno", ". tneho"):
        s = s.split(sep)[0]
    return pd.Series([s.strip()]).str.replace(r"uns \d+kg", "uns 10kg", regex=True)[0]


def main() -> None:
    contas = pd.read_parquet(PROC / "objetivo_onboarding_ativos.parquet")
    emb = pd.read_parquet(PROC / "objetivo_embeddings.parquet")
    cols = [c for c in emb.columns if c.startswith("e_")]
    X = emb[cols].to_numpy(np.float32)
    textos = emb.objetivo_norm.astype(str).to_numpy()
    w = emb.n_contas.to_numpy(int)

    # ---------- régua em vetores ----------
    ancoras = [(a, f) for f, lista in REGUA.items() for a in lista]
    modelo = SentenceTransformer(snapshot_download(MODELO), device="cpu")
    A = modelo.encode([PREFIXO + a for a, _ in ancoras], normalize_embeddings=True,
                      convert_to_numpy=True).astype(np.float32)

    # ---------- encaixe ----------
    S = X @ A.T
    j = S.argmax(axis=1)
    sim1 = S.max(axis=1)
    fam = np.array([ancoras[i][1] for i in j], dtype=object)
    base_mais_perto = np.array([ancoras[i][0] for i in j], dtype=object)
    ev_only = np.array([so_evento(t) for t in textos])
    fam[ev_only] = EVENTO_FAM
    base_mais_perto[ev_only] = "(só evento)"

    # ---------- gabarito automático ----------
    canon = {sem_acento(a.lower()): f for a, f in ancoras}
    fb = np.array([forma_base(t) for t in textos], dtype=object)
    gab = np.array([canon.get(b) for b in fb], dtype=object)
    gab[ev_only] = EVENTO_FAM  # mesma regra: não testa o "só evento", só o encaixe por embedding
    tem_gab = pd.notna(gab)
    certo = fam[tem_gab] == gab[tem_gab]
    acerto_conta = (w[tem_gab] * certo).sum() / w[tem_gab].sum()
    tem_gab_emb = tem_gab & ~ev_only
    certo_emb = fam[tem_gab_emb] == gab[tem_gab_emb]
    acerto_emb = (w[tem_gab_emb] * certo_emb).sum() / w[tem_gab_emb].sum()
    erros = pd.DataFrame({"texto": textos[tem_gab][~certo], "gabarito": gab[tem_gab][~certo],
                          "encaixe": fam[tem_gab][~certo], "contas": w[tem_gab][~certo]})

    # ---------- marca de evento ----------
    baixo = pd.Series(textos).str.lower()
    com_evento = (baixo.str.contains(PRAZO, regex=True) | baixo.str.contains(EVENTO, regex=True)).to_numpy()
    com_evento = com_evento | ev_only

    por_txt = pd.DataFrame({"objetivo_norm": textos, "n_contas": w, "familia": fam,
                            "objetivo_base": base_mais_perto, "similaridade": sim1,
                            "so_evento": ev_only, "com_evento": com_evento, "gabarito": gab})

    # ---------- contas ----------
    mapa = por_txt.set_index("objetivo_norm")[["familia", "objetivo_base", "similaridade", "com_evento"]]
    out = contas[["user_id", "grupo", "persona", "objetivo_status", "objetivo_norm"]].copy()
    out = out.merge(mapa, left_on="objetivo_norm", right_index=True, how="left", validate="m:1")
    assert len(out) == len(contas)
    cc_mask = out.objetivo_status == "com_conteudo"
    assert out.loc[cc_mask, "familia"].notna().all()
    out["familia"] = out.familia.fillna("Sem texto")
    out["objetivo_com_evento"] = out.com_evento.astype("boolean")  # vazio = sem texto
    out = out.drop(columns=["com_evento"])
    out.to_parquet(PROC / "objetivo_tema_ativos.parquet", index=False)
    cc = out[cc_mask]

    # ---------- resumos ----------
    fam_tab = (cc.groupby("familia").agg(contas=("user_id", "size"),
                                         com_evento=("objetivo_com_evento", "mean"))
               .reindex(ORDEM_FAM))
    base_tab = (cc.groupby(["familia", "objetivo_base"]).size().rename("contas").reset_index())
    ordem_tab = ORDEM_FAM + ["Sem texto"]
    ct = pd.crosstab(out.familia, out.persona).reindex(ordem_tab)
    ct_col = ct / ct.sum(axis=0)
    base_col = out.familia.value_counts(normalize=True).reindex(ordem_tab)
    pers = list(ct.columns)
    ev_persona = cc.groupby("persona").objetivo_com_evento.mean()
    n_ev = int(cc.objetivo_com_evento.sum())
    baixa_sim = por_txt[~por_txt.so_evento].nsmallest(15, "similaridade")
    fora = por_txt[~tem_gab]
    amostra_fora = fora.sample(min(25, len(fora)), random_state=1)

    # ---------- relatório ----------
    L: list[str] = []
    L.append("# Objetivo do onboarding · famílias e evento com prazo (passo 3)\n")
    L.append("> **Base:** data room de 30/09/2026 (14.753 ativos), que reproduz o case v1 (decisão 138). "
             "Gerado por `src/temas_objetivo_onboarding.py`. Rodou localmente.\n")

    L.append("## 1. Contagens\n")
    L.append("| passo | linhas |\n|---|---|")
    L.append(f"| ativos | {fmt(len(contas))} |")
    L.append(f"| ↳ com conteúdo (recebem família) | {fmt(len(cc))} |")
    L.append(f"| ↳ sem texto (sem resposta ou sem conteúdo) | {fmt(len(contas) - len(cc))} |")
    L.append(f"| textos diferentes encaixados | {fmt(len(emb))} |")
    L.append(f"| base gravada (`objetivo_tema_ativos.parquet`) | {fmt(len(out))} |\n")

    L.append("## 2. Por que não k-means (tentativa descartada)\n")
    L.append("Primeiro tentamos agrupar os vetores com k-means, k de 4 a 15, com a regra fixada antes de "
             "ver o resultado: ARI médio ≥ 0,90 em 10 bootstraps de contas. **Nenhum k passou** "
             "(ARI médio de 0,53 a 0,71). O motivo: por baixo das variações de escrita há só cerca de "
             "30 objetivos-base, e com 4 a 15 grupos cada rodada os junta de um jeito diferente. "
             "Os grupos só ficam estáveis com k perto de 40 (ARI 0,91), o que apenas separa os "
             "objetivos-base. Por isso a família passou a ser definida por uma régua do grupo "
             "(opção 2), e o embedding faz o encaixe dos textos na régua.\n")

    L.append("## 3. A régua (decisão do grupo)\n")
    L.append("| família | objetivos-base |\n|---|---|")
    for f, lista in REGUA.items():
        L.append(f"| {f} | " + "; ".join(lista) + " |")
    L.append(f"| {EVENTO_FAM} | quem só escreveu o evento: \"preciso estar pronto(a) pra/pro ...\" "
             "(tolerando erro de digitação) e \"run a half marathon\" |\n")
    L.append("Ambíguos decididos pelo usuário em 02/12/2026: \"ter mais disposição no dia a dia\" e "
             "\"dormir melhor\" → Mente / bem-estar; \"ficar em forma de novo\" e \"get fit\" → Corpo / peso; "
             "só evento → 6ª família.\n")

    L.append("## 4. Encaixe e acerto\n")
    L.append("Cada texto é comparado (cosseno entre embeddings) com os objetivos-base das 5 famílias de "
             "motivação e herda a família do mais parecido. A família Evento não entra na comparação: "
             "assim, em \"definir o corpo até a festa da firma\", o pedaço do evento não puxa o texto.\n")
    L.append("**Gabarito automático:** textos cuja forma-base (sem acento, emoji e a parte do evento) é igual "
             "a um objetivo da régua. Cobre "
             f"{fmt(int(tem_gab.sum()))} textos e {fmt(int(w[tem_gab].sum()))} das {fmt(int(w.sum()))} contas.\n")
    L.append("| medida | valor |\n|---|---|")
    L.append(f"| acerto por conta, encaixe por embedding (sem o \"só evento\") | **{pct(acerto_emb)}** |")
    L.append(f"| acerto por conta, tudo | {pct(acerto_conta)} |")
    L.append(f"| contas erradas no gabarito | {fmt(int(erros.contas.sum()))} |\n")
    L.append("Erros (todos são textos com objetivo + evento, em que o evento puxou para outra família):\n")
    L.append("| texto | gabarito | encaixe | contas |\n|---|---|---|---|")
    for r in erros.itertuples():
        L.append(f"| {r.texto} | {r.gabarito} | {r.encaixe} | {r.contas} |")
    L.append("")
    L.append(f"**Fora do gabarito** ({fmt(len(fora))} textos, {fmt(int(fora.n_contas.sum()))} contas): "
             "erros de digitação e moldes que a forma-base não cobre. Amostra de 25 para conferir à mão "
             "(a validação formal é o passo 4):\n")
    L.append("| texto | família | objetivo-base mais parecido |\n|---|---|---|")
    for r in amostra_fora.itertuples():
        L.append(f"| {r.objetivo_norm} | {r.familia} | {r.objetivo_base} |")
    L.append("")
    L.append("**Limiar de \"não classificado\": não aplicado.** O e5 dá cossenos altos para quase tudo "
             f"(menor similaridade ao objetivo-base escolhido: {dec(float(sim1[~ev_only].min()))}), "
             "então um corte fixo não separa \"parecido\" de \"não parecido\". Os 15 textos menos "
             "parecidos com a régua, para conferir:\n")
    L.append("| texto | família | objetivo-base | cosseno |\n|---|---|---|---|")
    for r in baixa_sim.itertuples():
        L.append(f"| {r.objetivo_norm} | {r.familia} | {r.objetivo_base} | {dec(r.similaridade)} |")
    L.append("")

    L.append("## 5. Famílias\n")
    L.append("| família | contas | % das com texto | com evento |\n|---|---|---|---|")
    for f, r in fam_tab.iterrows():
        L.append(f"| {f} | {fmt(int(r.contas))} | {pct(r.contas / len(cc))} | {pct(r.com_evento)} |")
    L.append("")
    L.append("<details><summary>Contas por objetivo-base</summary>\n")
    L.append("| família | objetivo-base | contas |\n|---|---|---|")
    for r in base_tab.sort_values(["familia", "contas"], ascending=[True, False]).itertuples():
        L.append(f"| {r.familia} | {r.objetivo_base} | {fmt(r.contas)} |")
    L.append("\n</details>\n")

    L.append("## 6. Marca de evento com prazo (`objetivo_com_evento`)\n")
    L.append("Independente da família. O texto cita **prazo** (daqui, dia N, data, mês, meados, semanas, "
             "meses, dias, fim do ano) **ou** um **evento** (formatura, casamento, viagem, mochilão, "
             "aniversário, maratona, prova, granfondo, festa, convenção, apresentação, verão, férias, "
             "réveillon, desafio, pedal, 5k, evento da empresa), ou é \"só evento\".\n")
    L.append("Conferência à mão feita antes de fixar a regra: prazo sem nome de evento eram todos eventos "
             "(5k, desafio de 100 km, réveillon, \"30 anos em julho\"); evento sem prazo eram os do verão; "
             "\"quero perder uns 10kg\" e \"baixar meu tempo nos 10k\" sozinhos não são evento.\n")
    L.append(f"- Contas com evento: **{fmt(n_ev)}** de {fmt(len(cc))} com texto ({pct(n_ev / len(cc))}).")
    L.append("- Por persona: " + "; ".join(f"{p} {pct(v)}" for p, v in ev_persona.items()) + ".\n")

    L.append("## 7. Família × persona\n")
    L.append("Percentual de cada persona em cada família (colunas somam 100%); última coluna, a base toda.\n")
    L.append("| família | " + " | ".join(pers) + " | base |\n|---|" + "---|" * (len(pers) + 1))
    for f in ordem_tab:
        L.append(f"| {f} | " + " | ".join(pct(ct_col.loc[f, p]) for p in pers) + f" | {pct(base_col[f])} |")
    L.append("| contas | " + " | ".join(fmt(int(ct[p].sum())) for p in pers) + f" | {fmt(len(out))} |\n")

    L.append("## 8. Limites\n")
    L.append("- A divisão em famílias é decisão do grupo (régua), não dos dados.")
    L.append("- O objetivo é escrito uma vez, no cadastro, e pode estar antigo; o prazo citado pode já ter passado.")
    L.append("- O gabarito automático só cobre textos de forma-base exata; a validação à mão é o passo 4.")
    L.append("- A base parece gerada a partir de poucos moldes de frase: o embedding aqui serve mais para "
             "absorver a escrita (digitação, emoji, inglês) do que para descobrir temas.")
    L.append("- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).\n")
    L.append("---")
    L.append("Conferências: nenhum arquivo de `dados/brutos/` foi lido neste passo.")
    (SAIDAS / "objetivo_temas.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    pd.set_option("display.width", 220, "display.max_colwidth", 100)
    print("gabarito textos", int(tem_gab.sum()), "contas", int(w[tem_gab].sum()),
          "acerto emb", round(acerto_emb, 4), "tudo", round(acerto_conta, 4), "erros", int(erros.contas.sum()))
    print("so evento textos", int(ev_only.sum()), "contas", int(w[ev_only].sum()))
    print(fam_tab.round(3).to_string())
    print("evento", n_ev, ev_persona.round(3).to_dict())
    print((ct_col * 100).round(1).assign(base=(base_col * 100).round(1)).to_string())
    print(amostra_fora[["objetivo_norm", "familia", "objetivo_base"]].to_string())
    print(baixa_sim[["objetivo_norm", "familia", "similaridade"]].to_string())


if __name__ == "__main__":
    main()
