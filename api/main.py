"""API do modelo de saída em 60 dias (decisão 139).

Carrega o modelo congelado em modelos/modelo_churn.joblib (gerado por src/13_modelo_final.py) e expõe:
- GET  /saude   status do modelo, versão e threshold (sem senha, para checagem de disponibilidade)
- POST /prever  recebe os dados de um assinante em 30/09 e devolve probabilidade, classe e ação (com senha)

Senha: usuário e senha vêm do arquivo .env (copie .env.example e preencha); nada de senha no código.
Rodar da raiz do repositório:  uvicorn api.main:app --host 127.0.0.1 --port 8000
"""
import os
import secrets
import sys
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, ConfigDict, Field

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from config.parametros import ACAO_FORA_DO_CORTE, ACAO_POR_PERSONA  # noqa: E402

load_dotenv(RAIZ / ".env")
CAMINHO_MODELO = RAIZ / "modelos" / "modelo_churn.joblib"
PACOTE = joblib.load(CAMINHO_MODELO)
PIPELINE = PACOTE["pipeline"]
THRESHOLD = float(PACOTE["threshold"])

app = FastAPI(title="Vitaliza · risco de saída em 60 dias", version=PACOTE.get("versao", "1"))
seguranca = HTTPBasic()


def autenticar(cred: HTTPBasicCredentials = Depends(seguranca)) -> str:
    usuario, senha = os.getenv("API_USUARIO"), os.getenv("API_SENHA")
    if not usuario or not senha:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API_USUARIO e API_SENHA não definidos no .env")
    ok = secrets.compare_digest(cred.username.encode(), usuario.encode()) and \
        secrets.compare_digest(cred.password.encode(), senha.encode())
    if not ok:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "usuário ou senha inválidos",
                            headers={"WWW-Authenticate": "Basic"})
    return cred.username


Persona = Literal["Engajado no app", "Engajado com relógio", "Esfriando", "Parado (anual dormente)"]
Binaria = Literal[0, 1]


class Assinante(BaseModel):
    """Variáveis do assinante na data da foto (mesmas de base_assinantes_2026-09-30.parquet).

    Todas as variáveis do modelo são obrigatórias e só aceitam os valores que o modelo viu no treino (decisão 141):
    sem valor padrão, um pedido incompleto devolve 422 em vez de um score calculado sobre um perfil que não existe.
    Campos fora desta lista também devolvem 422 (protege contra nome de campo digitado errado).
    """
    model_config = ConfigDict(extra="forbid")

    user_id: Optional[str] = None
    persona: Optional[Persona] = Field(None, description="persona da segmentação de referência (decisão 47); define a ação")
    plano_atual: Literal["mensal", "anual"]
    renovacao_desligada: Binaria
    tem_cancelamento_web: Binaria
    dias_ate_fim_periodo: float = Field(ge=0, le=366)
    tenure_dias: float = Field(ge=0)
    recencia_dias: float = Field(ge=0, le=90, description="dias desde o último treino; 90 = sem treino nos últimos 90 dias")
    tendencia: float = Field(ge=0)
    pct_relogio_90d: float = Field(ge=0, le=100, description="% dos treinos de 90 dias vindos do relógio (0 a 100)")
    treinos_90d: float = Field(ge=0)
    minutos_90d: float = Field(ge=0)
    n_modalidades_90d: float = Field(ge=0)
    sessoes_app_3m: float = Field(ge=0)
    n_seguidores: float = Field(ge=0)
    n_posts_90d: float = Field(ge=0)
    n_tickets_90d: float = Field(ge=0)
    pg_recusas_90d: float = Field(ge=0)
    pg_estornos: float = Field(ge=0)
    canal_cobranca: Literal["app_store", "google_play", "web_cartao", "web_pix"]
    sistema: Literal["android", "ios"]
    relogio_conectado: Literal["nenhum", "garmin", "apple_watch"]
    canal_aquisicao: Literal["organico", "meta_ads", "indicacao", "influenciador", "google_ads", "parceria_corporativa"]
    nivel_declarado: Literal["iniciante", "intermediario", "avancado", "nao_informado"]


def preparar(a: Assinante) -> pd.DataFrame:
    """Mesmo preparo de src/13_modelo_final.py: binárias como 0/1, categóricas sem nulo."""
    x = pd.DataFrame([a.model_dump()])
    x["mensal"] = int(a.plano_atual == "mensal")
    for c in PACOTE["binarias"]:
        x[c] = x[c].fillna(0).astype(int)
    for c in PACOTE["categoricas"]:
        x[c] = x[c].fillna("nao_informado").astype(str)
    num = [c for c in PACOTE["variaveis"] if c not in PACOTE["categoricas"] + PACOTE["binarias"]]
    x[num] = x[num].apply(pd.to_numeric, errors="coerce")
    return x[PACOTE["variaveis"]]


@app.get("/saude")
def saude():
    return {"status": "ok", "modelo": PACOTE["modelo"], "versao": PACOTE.get("versao"),
            "decisao": PACOTE.get("decisao"), "threshold": round(THRESHOLD, 4),
            "top_n_contato": PACOTE.get("top_n_contato"),
            "auc_teste_limpo": round(PACOTE["teste"]["XGBoost · treino 30/04 (sem sobreposição)"]["auc"], 3)}


@app.post("/prever")
def prever(a: Assinante, _usuario: str = Depends(autenticar)):
    prob = float(PIPELINE.predict_proba(preparar(a))[:, 1][0])
    dentro = prob >= THRESHOLD
    if not dentro:
        acao = ACAO_FORA_DO_CORTE
    elif a.persona:
        acao = ACAO_POR_PERSONA[(a.persona, a.plano_atual)]  # persona e plano já validados: toda combinação existe
    else:
        acao = "dentro do corte: informar a persona para definir a ação"
    return {"user_id": a.user_id, "probabilidade_saida_60d": round(prob, 4), "threshold": round(THRESHOLD, 4),
            "classe": "risco" if dentro else "sem_risco", "persona": a.persona, "plano": a.plano_atual,
            "acao": acao}
