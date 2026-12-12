"""Passo 2 dos embeddings: transforma o objetivo do onboarding em vetores.

Entrada: dados/processados/objetivo_onboarding_ativos.parquet (passo 1, decisão 54).
Só os textos com `objetivo_status == "com_conteudo"`, um vetor por texto diferente
(contas com o mesmo texto recebem o mesmo vetor no passo 3).

Modelo: intfloat/multilingual-e5-small, rodando localmente (os textos não saem da máquina).
O e5 pede o prefixo "query: " em tarefas simétricas como agrupamento; os vetores saem
normalizados (norma 1), então o produto escalar é a similaridade de cosseno.

Saídas:
  dados/processados/objetivo_embeddings.parquet   (objetivo_norm, n_contas, e_000..e_383)
  saidas/objetivo_embeddings.md
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"

MODELO = "intfloat/multilingual-e5-small"
PREFIXO = "query: "
SEMENTE = 42

# Checagem de sanidade: para cada texto, o vizinho mais próximo deve fazer sentido.
# Pares esperados: erro de digitação → forma correta; inglês → português equivalente.
CHECAGEM = [
    "dorimr melhor",
    "baixar o colestreol",
    "lose weight",
    "stay healthy",
    "preciso estar pronta pra meu casamento daqui uns 4 meses",
    "definir o corpo. tenho a formatura daqui uns 4 meses",
    "achar uma galera pra correr",
    "meu médico mandou eu me mexer",
    "aliviar a ansiedade",
]


def fmt(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def dec(x: float, casas: int = 3) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def main() -> None:
    base = pd.read_parquet(PROC / "objetivo_onboarding_ativos.parquet")
    com = base[base.objetivo_status == "com_conteudo"]
    textos = (com.objetivo_norm.value_counts()
              .rename_axis("objetivo_norm").reset_index(name="n_contas")
              .sort_values(["n_contas", "objetivo_norm"], ascending=[False, True])
              .reset_index(drop=True))

    caminho = snapshot_download(MODELO)
    revisao = Path(caminho).name
    modelo = SentenceTransformer(caminho, device="cpu")

    t0 = time.perf_counter()
    vetores = modelo.encode(
        [PREFIXO + t for t in textos.objetivo_norm],
        batch_size=64, normalize_embeddings=True, show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    segundos = time.perf_counter() - t0
    dim = vetores.shape[1]

    normas = np.linalg.norm(vetores, axis=1)
    assert np.allclose(normas, 1, atol=1e-4)
    assert not np.isnan(vetores).any()

    cols = [f"e_{i:03d}" for i in range(dim)]
    saida = pd.concat([textos, pd.DataFrame(vetores, columns=cols)], axis=1)
    saida.to_parquet(PROC / "objetivo_embeddings.parquet", index=False)

    # Vizinho mais próximo dos textos de checagem
    idx = {t: i for i, t in enumerate(textos.objetivo_norm)}
    sim = vetores @ vetores.T
    linhas_chk = []
    for t in CHECAGEM:
        if t not in idx:
            linhas_chk.append((t, "(texto não está na base)", float("nan"), ""))
            continue
        i = idx[t]
        s = sim[i].copy()
        s[i] = -1
        ordem = np.argsort(-s)[:3]
        linhas_chk.append((t, textos.objetivo_norm[ordem[0]], float(s[ordem[0]]),
                           " · ".join(textos.objetivo_norm[j] for j in ordem[1:])))

    # Distribuição da similaridade entre pares aleatórios (referência para ler a checagem)
    rng = np.random.default_rng(SEMENTE)
    a = rng.integers(0, len(textos), 20000)
    b = rng.integers(0, len(textos), 20000)
    m = a != b
    sim_rand = np.einsum("ij,ij->i", vetores[a[m]], vetores[b[m]])
    q = np.quantile(sim_rand, [0.05, 0.5, 0.95])

    # ---------- relatório ----------
    L: list[str] = []
    L.append("# Objetivo do onboarding · embeddings (passo 2)\n")
    L.append("> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/embeddings_objetivo_onboarding.py`. "
             "Rodou localmente: os textos não saíram da máquina.\n")
    L.append("## 1. O que foi feito\n")
    L.append("| item | valor |\n|---|---|")
    L.append(f"| contas com conteúdo (passo 1) | {fmt(len(com))} |")
    L.append(f"| textos diferentes transformados em vetor | {fmt(len(textos))} |")
    L.append(f"| modelo | `{MODELO}` (revisão `{revisao[:12]}`) |")
    L.append(f"| prefixo | `{PREFIXO.strip()}` (pedido pelo e5 para agrupamento) |")
    L.append(f"| dimensões do vetor | {dim} |")
    L.append("| normalização | norma 1 (produto escalar = cosseno) |")
    L.append(f"| tempo de cálculo (CPU) | {segundos:.0f} s |")
    L.append("")
    L.append("## 2. Checagem de sanidade: vizinho mais próximo\n")
    L.append(f"Referência: entre pares de textos sorteados ao acaso, o cosseno tem mediana "
             f"{dec(q[1])} (5% a 95%: {dec(q[0])} a {dec(q[2])}). O e5 dá cossenos altos para quase tudo; "
             f"o que importa é **quem é o vizinho**, não o valor absoluto.\n")
    L.append("| texto | vizinho mais próximo | cosseno | 2º e 3º vizinhos |\n|---|---|---|---|")
    for t, v, s, outros in linhas_chk:
        L.append(f"| {t} | {v} | {dec(s)} | {outros} |")
    L.append("")
    L.append("## 3. Próximo passo\n")
    L.append("Passo 3: agrupar os vetores por tema, dar nome a cada tema lendo exemplos e "
             "levar o tema para cada conta.\n")
    L.append("---")
    L.append("Conferências: nenhum arquivo de `dados/brutos/` foi lido neste passo.")
    (SAIDAS / "objetivo_embeddings.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("textos", len(textos), "contas", len(com), "dim", dim, "seg", round(segundos, 1), "rev", revisao)
    print("pares aleatorios q05/q50/q95", q.round(3))
    for t, v, s, outros in linhas_chk:
        print(f"{t!r} -> {v!r} ({s:.3f}) | {outros}")


if __name__ == "__main__":
    main()
