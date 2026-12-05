# tools/apriori.py
import time
import pandas as pd
from mlxtend.frequent_patterns import apriori as mlx_apriori, association_rules

from tools import csv_parser as cfg

COLS_REGRA = ["antecedents", "consequents", "antecedent support",
              "consequent support", "support", "confidence", "lift",
              "leverage", "conviction"]


class Apriori:
    def __init__(self):
        self.base = cfg.pasta_saida("apriori")
        self.resumo = []
        self.blocos = []

    def _rodar(self, df, sup):
        t0 = time.perf_counter()
        freq = mlx_apriori(df, min_support=sup, use_colnames=True, max_len=cfg.MAX_LEN)
        tempo = time.perf_counter() - t0

        if len(freq) > 0 and freq["itemsets"].apply(len).max() > 1:
            regras = association_rules(freq, metric="confidence",
                                       min_threshold=cfg.MIN_CONF)
            regras = regras[regras["lift"] >= cfg.MIN_LIFT]
        else:
            regras = pd.DataFrame(columns=COLS_REGRA)
        return freq, regras, tempo

    def _formatar_regras(self, regras):
        r = regras.copy()
        r["_chave"] = r.apply(lambda x: frozenset(x["antecedents"] | x["consequents"]), axis=1)
        r["antecedents"] = r["antecedents"].apply(cfg.itemset_para_texto)
        r["consequents"] = r["consequents"].apply(cfg.itemset_para_texto)
        # mais associadas primeiro: lift, depois confiança, depois suporte
        return r.sort_values(["lift", "confidence", "support"], ascending=False)

    def _ranking(self, r):
        if cfg.UMA_REGRA_POR_ITEMSET:
            r = r.drop_duplicates(subset="_chave", keep="first")
        return r[COLS_REGRA].head(cfg.TOP_N).round(4)

    def _salvar_rodada(self, k, sup, freq, regras, tempo):
        tag = f"{k}f_sup{sup}"

        it = pd.DataFrame({
            "itemset": freq["itemsets"].apply(cfg.itemset_para_texto),
            "support": freq["support"],
        }).sort_values("itemset")
        it.to_csv(self.base / "itemsets" / f"apriori_itemsets_{tag}.csv", index=False)

        r = self._formatar_regras(regras)
        r[COLS_REGRA].to_csv(self.base / "regras" / f"apriori_regras_{tag}.csv", index=False)

        self.resumo.append({"faixas": k, "min_support": sup,
                            "n_itemsets": len(freq), "n_regras": len(regras),
                            "tempo_s": round(tempo, 4)})
        print(f"[apriori] {self.resumo[-1]}")

        multi = freq[freq["itemsets"].apply(len) >= 2].copy()
        multi["itemset"] = multi["itemsets"].apply(cfg.itemset_para_texto)
        top_it = multi.sort_values("support", ascending=False)[["itemset", "support"]].head(10)

        self.blocos.append(
            f"{'=' * 100}\n"
            f"RODADA: {k} faixas | min_support = {sup} | "
            f"{len(freq)} itemsets | {len(regras)} regras\n"
            f"{'=' * 100}\n"
            f"TOP {cfg.TOP_N} REGRAS (ordem: lift, confiança, suporte)\n"
            f"{self._ranking(r).to_string(index=False) if len(r) else '(nenhuma regra passou nos mínimos)'}\n\n"
            f"TOP 10 ITEMSETS MAIS FREQUENTES (tamanho >= 2)\n"
            f"{top_it.round(4).to_string(index=False) if len(top_it) else '(nenhum)'}\n"
        )

    def _salvar_resumos(self):
        resumo_df = pd.DataFrame(self.resumo)
        resumo_df.to_csv(self.base / "resumo.csv", index=False)

        cabecalho = (
            "RESUMO APRIORI\n"
            f"min_confidence = {cfg.MIN_CONF} | min_lift = {cfg.MIN_LIFT} | "
            f"max_len = {cfg.MAX_LEN} | uma regra por itemset no ranking = {cfg.UMA_REGRA_POR_ITEMSET}\n\n"
            "LEGENDA: support = fração de clientes com antecedente+consequente; "
            "confidence = P(consequente | antecedente);\n"
            "lift = confiança / suporte do consequente (1 = acaso); "
            "leverage = suporte observado - esperado; "
            "conviction = quão errada a regra seria se fosse acaso.\n\n"
            f"VISÃO GERAL\n{resumo_df.to_string(index=False)}\n\n"
        )
        (self.base / "resumo.txt").write_text(cabecalho + "\n".join(self.blocos),
                                              encoding="utf-8")

    def run(self):
        cfg.garantir_dados()
        self.resumo, self.blocos = [], []

        for k in cfg.FAIXAS:
            df = cfg.carregar_onehot(k)
            for sup in cfg.SUPORTES[k]:
                freq, regras, tempo = self._rodar(df, sup)
                self._salvar_rodada(k, sup, freq, regras, tempo)

        self._salvar_resumos()
        print(f"[apriori] resultados em {self.base}")