> Legado da fase de pesquisa; não descreve o serviço atual.

# Models — TODO

## Fase 10 (LightGBM quantílico): status real em 17/10/2026

- **Feito:** LightGBM quantílico (q10/q50/q90) em produção em `src/models/d1.py` (D+1 por tecnologia e por usina) e no conjunto das eólicas (`d1_ensemble.py`); o modelo legado por horizonte (`quantile_forecaster.py`) ordena os quantis na previsão (l.148–151); CRPS pela CDF dos quantis em `src/evaluation/probabilistic.py`; SHAP do q50 do LightGBM de produção no capítulo "Por quê" do site (`scripts/forecast_explain.py`).
- **Pendente:** histograma PIT (não existe no código) e SHAP do q50 do modelo legado por horizonte (`LightGBMPerHorizon.shap_importance` em `forecasting.py` cobre só o modelo pontual).

## Held for Phase 10+ (per Phase 9 scope)

- TFT existe como membro do conjunto das eólicas (`src/models/d1_ensemble.py`, implementação própria). Modelos espaciais de grafo (GNN) não foram feitos.
