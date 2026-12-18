"""Testa a API (api/main.py) e pontua 3 clientes reais de 30/09 pela própria API (frente 7 do plano).

Escolha dos 3 clientes (determinística: o de score mediano dentro de cada grupo):
1. Esfriando mensal dentro do corte  -> deve receber WhatsApp (decisão 53)
2. Parado (anual dormente) dentro do corte -> fica fora do contato mesmo com risco (decisão 52)
3. Engajado no app mensal fora do corte -> sem contato ativo
Requer: modelos/modelo_churn.joblib e dados/processados/score_30set_modelo_final.parquet (src/13).
Usuário e senha de teste são gerados aqui na hora (não vão para arquivo).
Saída: saidas/tres_clientes.md (só user_id, persona, plano, variáveis de uso e o que a API devolveu).
"""
import os
import secrets
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
os.environ["API_USUARIO"] = "teste"
os.environ["API_SENHA"] = secrets.token_urlsafe(16)

from fastapi.testclient import TestClient  # noqa: E402

import joblib  # noqa: E402

from api.main import Assinante, app  # noqa: E402
from config.parametros import ACAO_DESAFIO, acao_do_plano  # noqa: E402

PROC = RAIZ / "dados" / "processados"
cli = TestClient(app)
auth = (os.environ["API_USUARIO"], os.environ["API_SENHA"])

# 0) o modelo congelado carrega fora da API (a versão de 12/12 não carregava: decisão 141)
pacote = joblib.load(RAIZ / "modelos" / "modelo_churn.joblib")
print(f"[modelo] carrega: {pacote['modelo']} · versão {pacote['versao']} · threshold {pacote['threshold']:.4f}")

base = pd.read_parquet(PROC / "base_assinantes_2026-09-30.parquet")
score = pd.read_parquet(PROC / "score_30set_modelo_final.parquet")
print(f"[leitura] base 30/09: {len(base):,} linhas · scores: {len(score):,} linhas")
d = base.merge(score[["user_id", "persona", "score", "dentro_do_corte"]], on="user_id", how="inner")
print(f"[junção] base × scores por user_id: {len(d):,} linhas")
campos = list(Assinante.model_fields)


def corpo_de(c) -> dict:
    """Pedido completo da API com os dados de uma linha da base (binárias True/False viram 0/1)."""
    out = {}
    for k in campos:
        if k not in c.index:
            continue
        v = c[k]
        v = None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
        out[k] = int(v) if isinstance(v, bool) else v
    return out


def mediano(q):
    g = q.sort_values("score").reset_index(drop=True)
    return g.iloc[len(g) // 2]


# 1) testes básicos: saúde, senha e validação da entrada
r = cli.get("/saude"); assert r.status_code == 200, r.text
print("[/saude]", r.json())
corpo_ok = corpo_de(d.iloc[0])
assert cli.post("/prever", json=corpo_ok, auth=auth).status_code == 200
assert cli.post("/prever", json=corpo_ok).status_code == 401
assert cli.post("/prever", json=corpo_ok, auth=("teste", "errada")).status_code == 401
invalidos = {
    "plano inexistente": {**corpo_ok, "plano_atual": "semanal"},
    "pedido incompleto": {"plano_atual": "mensal", "dias_ate_fim_periodo": 10, "tenure_dias": 100},
    "persona inexistente": {**corpo_ok, "persona": "Parado"},
    "categoria fora do treino": {**corpo_ok, "canal_cobranca": "boleto"},
    "binária fora de 0/1": {**corpo_ok, "renovacao_desligada": 2},
    "contagem negativa": {**corpo_ok, "treinos_90d": -1},
    "campo desconhecido": {**corpo_ok, "treinos_90": 3},
}
for nome, corpo in invalidos.items():
    st = cli.post("/prever", json=corpo, auth=auth).status_code
    assert st == 422, f"{nome}: esperado 422, veio {st}"
print(f"[testes] pedido completo 200 · sem senha 401 · senha errada 401 · {len(invalidos)} entradas inválidas 422 "
      f"({', '.join(invalidos)}): ok")

# 2) três clientes reais (o de score mediano de cada grupo)
escolhas = [
    ("Esfriando mensal dentro do corte", d.query("persona == 'Esfriando' and plano_atual == 'mensal' and dentro_do_corte == 1")),
    ("Parado dentro do corte", d.query("persona == 'Parado (anual dormente)' and plano_atual == 'anual' and dentro_do_corte == 1")),
    ("Engajado no app mensal fora do corte", d.query("persona == 'Engajado no app' and plano_atual == 'mensal' and dentro_do_corte == 0")),
]
linhas = []
for rotulo, grupo in escolhas:
    c = mediano(grupo)
    r = cli.post("/prever", json=corpo_de(c), auth=auth); assert r.status_code == 200, r.text
    res = r.json()
    assert abs(res["probabilidade_saida_60d"] - c["score"]) < 1e-3, (res, c["score"])
    esperada = acao_do_plano(c["persona"], c["plano_atual"], bool(c["dentro_do_corte"]))
    assert res["acao"] == esperada, (rotulo, res["acao"], esperada)
    assert res["classe"] == ("risco" if c["dentro_do_corte"] else "sem_risco"), (rotulo, res["classe"])
    print(f"[{rotulo}] {c['user_id']} · {res['probabilidade_saida_60d']:.3f} · {res['classe']} · {res['acao']}")
    linhas.append((rotulo, c, res, len(grupo)))


def br(v, casas=1):
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


md = ["# Três clientes reais pontuados pela API (30/09/2026)", "",
      "> Gerado por `src/14_testar_api.py`, que chama `POST /prever` da API (`api/main.py`) com os dados de 30/09 de cada "
      "cliente. Em cada grupo foi escolhido o cliente de score mediano. Threshold = score do 1.500º assinante contatável em 30/09 (D2, opção B, decisão 146). "
      "A probabilidade devolvida pela API confere com `score_30set_modelo_final.parquet`.", "",
      "| caso | user_id | persona | plano | renovação desligada | dias até fim do período | treinos 90d | recência (dias) | probabilidade | classe | ação devolvida | clientes no grupo |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for rotulo, c, res, n in linhas:
    rec = "sem treino" if pd.isna(c["recencia_dias"]) else br(c["recencia_dias"], 0)
    md.append(f"| {rotulo} | `{c['user_id']}` | {c['persona']} | {c['plano_atual']} | {'sim' if c['renovacao_desligada'] else 'não'} | "
              f"{br(c['dias_ate_fim_periodo'], 0)} | {br(c['treinos_90d'], 0)} | {rec} | {br(100 * res['probabilidade_saida_60d'])}% | "
              f"{res['classe']} | {res['acao']} | {br(n, 0)} |")
md += ["", "Leitura:", "",
       "- O primeiro caso é o público que o plano manda contatar: mensal, perto da renovação e com risco acima do threshold. A mensagem do app para ele é a do Esfriando.",
       "- O segundo mostra que estar dentro do corte não basta: o Parado anual fica fora do contato porque o contato tende a lembrá-lo de cancelar (decisão 52).",
       "- O terceiro está abaixo do threshold: sem cupom por WhatsApp. Como é Engajado, recebe o desafio de 6 semanas por push e e-mail, que vai para todos os Engajados e não depende do score (decisão 143).",
       "", "Como reproduzir: `python src/13_modelo_final.py` e depois `python src/14_testar_api.py` (da raiz do repositório)."]
(RAIZ / "saidas" / "tres_clientes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("[saída] saidas/tres_clientes.md")
