# tools/csv_parser.py
"""Preparo dos dados e parâmetros compartilhados pelos métodos."""
from pathlib import Path
import pandas as pd

# ---------- Caminhos ----------
RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
ARQ_BRUTO = DATA / "Wholesale customers data.csv"

# ---------- PARÂMETROS (alterar só aqui) ----------
MIN_CONF = 0.6
MIN_LIFT = 1.2
MAX_LEN = None                      # None = sem limite
SUPORTES = {
    2: [0.10, 0.15, 0.20, 0.30],
    3: [0.04, 0.06, 0.08, 0.10],
}
TOP_N = 20                          # regras exibidas por rodada no resumo.txt
UMA_REGRA_POR_ITEMSET = True        # no ranking, mantém só a melhor direção de cada itemset

# ---------- Preparo ----------
COLS_GASTO = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
LABELS = {2: ["Baixo", "Alto"], 3: ["Baixo", "Medio", "Alto"]}
FAIXAS = tuple(SUPORTES)


def preparar(n_faixas):
    df = pd.read_csv(ARQ_BRUTO)
    df.columns = df.columns.str.strip()
    df = df.dropna()
    assert len(df) == 440, f"esperado 440 clientes, veio {len(df)}"

    df["Channel"] = df["Channel"].map({1: "Horeca", 2: "Retail"})
    df["Region"] = df["Region"].map({1: "Lisboa", 2: "Porto", 3: "Outra"})

    for col in COLS_GASTO:
        df[col] = pd.qcut(df[col].rank(method="first"), q=n_faixas,
                          labels=LABELS[n_faixas])

    itens = df.astype(str).apply(lambda s: s.name + "=" + s)

    onehot = pd.get_dummies(itens.stack()).groupby(level=0).max().astype(bool)
    onehot = onehot.reindex(df.index)
    assert (onehot.sum(axis=1) == 8).all(), "cada cliente deve ter 8 itens"

    onehot.to_csv(DATA / f"itens_{n_faixas}f.csv", index=False)
    itens.to_csv(DATA / f"transacoes_{n_faixas}f.csv", index=False, header=False)
    print(f"[preparo] {n_faixas} faixas: {onehot.shape[0]} clientes, {onehot.shape[1]} itens")


def garantir_dados():
    """Gera os CSVs apenas se algum estiver faltando."""
    for k in FAIXAS:
        if not (DATA / f"itens_{k}f.csv").exists() \
                or not (DATA / f"transacoes_{k}f.csv").exists():
            preparar(k)


# ---------- Leitura ----------
def carregar_onehot(k):
    return pd.read_csv(DATA / f"itens_{k}f.csv").astype(bool)


def carregar_transacoes(k):
    return pd.read_csv(DATA / f"transacoes_{k}f.csv", header=None).values.tolist()


# ---------- Saída ----------
def pasta_saida(metodo):
    base = DATA / metodo
    (base / "itemsets").mkdir(parents=True, exist_ok=True)
    (base / "regras").mkdir(parents=True, exist_ok=True)
    return base


def itemset_para_texto(itens):
    """Formato padrão de comparação: ordem alfabética separada por ' | '."""
    return " | ".join(sorted(itens))