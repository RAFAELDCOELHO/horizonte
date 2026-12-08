# Torneio A: TFT, N-HiTS e Analog Ensemble contra o D+1 de produção (Cacimbas e Malhadinha)

Data: 2026-10-14. Script: `scripts/experiments/sota_a.py` (protocolo no docstring). Log de todas as variantes, vencedoras e perdedoras: `docs/results/sota_tournament_a_log.md` (943 variantes). Testes: `tests/experiments/test_sota_a.py`.

## Resultado em uma frase

**Nenhum modelo sozinho bate a produção; a média de três (Analog Ensemble + N-HiTS + TFT) bate, com ou sem a produção na mistura, nas duas usinas, nos dois anos do teste e com IC corrigido por Bonferroni.** O ganho vem da diversidade entre os três, não de um modelo profundo superior.

## 1. O que foi comparado

- **Referência (produção):** `D1QuantileModel` LightGBM com `WIND_PARAMS` + parada antecipada de 28 dias + correção de viés recente (hora, k=14, beta=0,5) + calibrador de produção. GFS + ECMWF IFS + ICON. Reproduzida dentro do script: diferença máxima de q50 contra o log da promoção igual a **0** (17.646 linhas por usina, `final_cand_*.parquet`), e igual a 0 também na validação contra `advanced_d1` (`bias_hour_k14_b0.5_*`).
- **Analog Ensemble** (Delle Monache 2013): para cada linha, os k dias históricos mais parecidos no vetor de vento a 100 m dos 3 modelos (hora-alvo e ±1 h), direção opcional, janela de horas do dia opcional; quantis da distribuição dos análogos (mediana ou média no q50). Busca aleatória de 300 configurações (pesos por modelo, peso da janela ±1 h, peso da direção, k, janela de horas, centro).
- **N-HiTS e TFT**, multi-horizonte (24 horas de D+1), implementações próprias em PyTorch (`neuralforecast` e `pytorch-forecasting` não foram usados: o alinhamento do corte de D-1 23:00 é controlado janela a janela, com teste unitário de vazamento). Covariáveis futuras: 15 colunas de NWP de produção + irradiância de céu claro + calendário; passado: só a geração até o corte, dividida pelo `scale`. Perda pinball q10/q50/q90, média de 3 sementes, nº de épocas por parada antecipada nos últimos 28 dias e depois refit (como a produção). 40 configurações de cada, mais 40 (N-HiTS) e 24 (TFT) com treino conjunto das duas usinas.
- **Misturas:** `(1-w)` produção + `w` candidato(s), pesos 0,2 a 1,0 escolhidos na validação.
- Todos os candidatos recebem a mesma correção de viés (k=14, beta=0,5, fixa, sem reajuste) e o mesmo calibrador na avaliação final. Versões `_raw` (sem viés) estão no log.

### Desvios do plano que o leitor precisa conhecer (todos decididos só com dados de validação)

1. O treino conjunto das duas usinas e a nota de misturas com `w`=1,0 foram acrescentados **depois** de ver os resultados individuais. O treino conjunto não ajudou (média do ganho de RMSE de -5,3 % contra -4,3 % sem juntar).
2. A regra de finalistas ("até 2, famílias distintas") foi refinada **antes** do teste para "no máximo um por categoria: sozinho | mistura com a produção | conjunto sem a produção", porque a regra literal escolheria dois quase idênticos. Não havia candidato sozinho elegível, então os dois finalistas são os melhores das outras duas categorias.
3. A variante com direção do vento (`ae209`) foi descartada por parcimônia (ganho de 0,02 ponto percentual sobre a sem direção, ruído; exigiria baixar a direção de 2025-26 da API, que estava com o limite diário esgotado). O arquivo `data/processed/sota_a/finalists_declared.json` guarda a declaração dos finalistas feita antes do teste.
4. Dados auxiliares: nada foi adicionado a `data/raw` (a tentativa de baixar a direção de 2025-26 foi cancelada).

## 2. Validação (alvos 2024-03-06..2024-12-31; dias de emissão pontuados 2024-06-01..2024-12-29, 7 meses)

Ganhos relativos à produção + viés; positivo = melhor. IC 99 % em blocos de 7 dias (1000 sorteios). Linhas: melhor de cada família pelo pinball agregado (regra declarada), com e sem viés, e as misturas.

| candidato | id | RMSE caci / malh (MW) | pinball caci / malh | ganho de RMSE agregado [IC 99 %] | ganho de pinball | por usina (RMSE) |
|---|---|---|---|---|---|---|
| **produção + viés** | prod_bias | 19,113 / 4,712 | 4,563 / 1,160 | referência | referência | referência |
| Analog Ensemble, melhor de 300, sem viés | ae179_raw | 20,278 / 5,321 | 4,802 / 1,295 | -9,52 % [-15,43; -4,33] | -8,42 % | -6,1 / -12,9 |
| Analog Ensemble, melhor de 300 | ae179 | 19,117 / 4,834 | 4,579 / 1,179 | -1,31 % [-4,22; +0,95] | -0,98 % | -0,0 / -2,6 |
| N-HiTS, melhor de 80, sem viés | nhits35_raw | 20,452 / 4,975 | 4,929 / 1,196 | -6,30 % [-11,52; -1,23] | -5,55 % | -7,0 / -5,6 |
| N-HiTS, melhor de 80 | nhits35 | 19,409 / 4,734 | 4,665 / 1,135 | -1,02 % [-4,69; +2,10] | -0,05 % | -1,5 / -0,5 |
| TFT, melhor de 64, sem viés | tft03_raw | 20,135 / 5,064 | 4,758 / 1,195 | -6,41 % [-12,68; -0,98] | -3,62 % | -5,3 / -7,5 |
| TFT, melhor de 64 | tft03 | 19,239 / 4,752 | 4,581 / 1,125 | -0,76 % [-3,21; +1,92] | **+1,33 %** | -0,7 / -0,9 |
| 0,5 prod + 0,5 AE | mix_ae179_w0.5 | 18,897 / 4,691 | 4,502 / 1,143 | +0,78 % [-0,43; +1,76] | +1,43 % | +1,1 / +0,4 |
| 0,5 prod + 0,5 N-HiTS | mix_nhits35_w0.5 | 18,830 / 4,553 | 4,505 / 1,102 | +2,43 % [+0,70; +4,11] | +3,16 % | +1,5 / +3,4 |
| 0,35 prod + 0,65 TFT | mix_tft03_w0.65 | 18,942 / 4,660 | 4,506 / 1,111 | +1,00 % [-0,57; +2,58] | +2,74 % | +0,9 / +1,1 |
| 0,35 prod + 0,65 média(N-HiTS, TFT) | mix_nhits35+tft03_w0.65 | 18,753 / 4,557 | 4,478 / 1,093 | +2,58 % [+0,96; +4,26] | +3,82 % | +1,9 / +3,3 |
| **0,2 prod + 0,8 média(AE, N-HiTS, TFT)** (finalista A) | mix_ae179+nhits35+tft03_w0.8 | 18,689 / 4,543 | 4,465 / 1,095 | **+2,90 % [+1,54; +4,29]** | +3,87 % | +2,2 / +3,6 |
| **média(AE, N-HiTS, TFT), sem produção** (finalista B) | mix_ae179+nhits35+tft03_w1.0 | 18,726 / 4,546 | 4,483 / 1,096 | **+2,77 % [+0,96; +4,51]** | +3,65 % | +2,0 / +3,5 |

Distribuição das configurações individuais (com viés): AE 300 configurações, mediana de -4,8 % de RMSE, melhor -1,0 %, **0 com ganho positivo**; N-HiTS 80, mediana -4,7 %, melhor -0,9 %, **0 positivas**; TFT 64, mediana -3,2 %, melhor -0,5 %, **0 positivas**. Nenhum candidato individual passa na regra de entrada (ganho de RMSE > 0 nas duas usinas e pinball agregado >= 0): o TFT tem o pinball melhor que a produção (+1,33 %), mas RMSE pior. Os "melhor de N" acima sofrem a maldição do vencedor (a melhor de 300 configurações é otimista); o teste final é que arbitra.

Candidatos individuais **não foram ao teste final** (perderam ou empataram na validação); nada se afirma sobre eles fora da amostra.

## 3. Teste final (2025-01-01..2026-10-12, 647 dias, 15.438 h por usina)

Duas misturas finalistas, Bonferroni sobre m=2 (IC bilateral de 97,5 %), bootstrap pareado em blocos de 7 dias, 2000 sorteios. Produção idêntica à promovida (RMSE 18,007 e 5,014; skill 0,307 e 0,284; CRPS 8,019 e 2,211; cobertura 0,804). Ganho = RMSE (ou pinball) da produção menos o do finalista, em MW (positivo = finalista melhor).

| usina | modelo | RMSE (MW) | ganho de RMSE [IC 95 %, sem correção] | ganho de RMSE [IC corrigido] | ganho 2025 / 2026 | pinball | ganho de pinball [IC corrigido] | CRPS (MW) | skill | cobertura 80 % |
|---|---|---|---|---|---|---|---|---|---|---|
| Cacimbas | produção | 18,007 | | | | 4,327 | | 8,019 | 0,307 | 0,804 |
| Cacimbas | A: 0,2 prod + 0,8 média(AE, N-HiTS, TFT) | **17,608** | +0,398 [+0,237; +0,578] | **+0,398 [+0,215; +0,603]** (+2,2 %) | +0,386 / +0,419 | 4,220 | +0,106 [+0,056; +0,158] | 7,819 | 0,322 | 0,804 |
| Cacimbas | B: média(AE, N-HiTS, TFT) | 17,630 | +0,377 [+0,180; +0,596] | +0,377 [+0,153; +0,623] (+2,1 %) | +0,358 / +0,406 | 4,223 | +0,104 [+0,042; +0,167] | 7,821 | 0,321 | 0,804 |
| Malhadinha | produção | 5,014 | | | | 1,192 | | 2,211 | 0,284 | 0,804 |
| Malhadinha | A | **4,857** | +0,157 [+0,094; +0,218] | **+0,157 [+0,086; +0,226]** (+3,1 %) | +0,085 / +0,265 | 1,154 | +0,038 [+0,021; +0,056] | 2,141 | 0,306 | 0,807 |
| Malhadinha | B | 4,871 | +0,143 [+0,062; +0,219] | +0,143 [+0,053; +0,229] (+2,9 %) | +0,060 / +0,269 | 1,156 | +0,036 [+0,015; +0,058] | 2,144 | 0,304 | 0,806 |

Critério de vitória por usina: IC corrigido do ganho de RMSE > 0, pinball não pior, cobertura calibrada em (0,75; 0,85). **Os dois finalistas passam nas duas usinas.** Robustez: com blocos de um dia (como o `advanced_d1`) os ICs corrigidos também ficam acima de zero; o ganho é positivo em 2025 e em 2026 nas duas usinas (o menor, Malhadinha 2025, +0,06 a +0,085 MW).

Nota: o ganho de 2026 é maior que o de 2025 na Malhadinha e igual na Cacimbas; não há sinal de que o ganho venha de um único período.

## 4. Veredito por candidato

| candidato | veredito |
|---|---|
| Analog Ensemble sozinho | **Perde** na validação (melhor de 300: -1,3 % de RMSE [-4,2; +0,95]; nenhuma configuração positiva). Não foi ao teste. |
| N-HiTS sozinho | **Perde / empata no ruído** (melhor de 80: -1,0 % [-4,7; +2,1]). Não foi ao teste. |
| TFT sozinho | **Perde no RMSE** (melhor de 64: -0,76 % [-3,2; +1,9]), melhor que a produção só no pinball (+1,33 %). Não foi ao teste. |
| Mistura 0,2 produção + 0,8 média(AE, N-HiTS, TFT) | **Vence** no teste, nas duas usinas, com IC corrigido: RMSE -2,2 % (Cacimbas) e -3,1 % (Malhadinha), pinball e CRPS melhores, cobertura calibrada. |
| Média(AE, N-HiTS, TFT) sem produção | **Vence** no teste, ligeiramente abaixo da mistura com a produção (diferença 0,02 MW na Cacimbas e 0,014 MW na Malhadinha, dentro do ruído). |

Leitura: individualmente os três são cerca de 1 % piores que o LightGBM calibrado depois da correção de viés (e 6 a 10 % piores sem ela), mas os erros são pouco correlacionados com os da produção e entre si, e a média ganha 2 a 3 %. O LightGBM continua sendo o melhor componente isolado e a mistura 0,2/0,8 só o usa como estabilizador.

## 5. Plano de promoção da mistura A (0,2 produção + 0,8 média dos três), se o dono decidir promover

Decisão de promoção é do Tier 1 e do dono do produto; o que segue é só o plano.

**Arquivos novos (nada de torch em `src/` de produção; módulo opcional importado só quando o artefato existe):**
- `src/models/d1_ensemble.py`: classes `AnalogEnsemble`, `NHiTS`, `TFT` (copiar `build_net`, `Timeline`, `ae_predict` e a montagem de janelas de `scripts/experiments/sota_a.py`), `EnsembleD1` com `fit(frame, gen)`, `save(path)`, `load(path)`, `predict(frame, gen_until_cut)`.
- Em `scripts/forecast_plants.py`: depois de `D1QuantileModel.predict` + viés da produção, calcular os 3 membros (cada um com a própria correção de viés `WIND_BIAS`, com o próprio histórico de q50 bruto, como `_bias_history`/`append_raw_q50` já fazem para a produção) e misturar com `blend(prod, mean(membros), 0.8)` antes do calibrador conforme já existe. Em `scripts/plants_d1.py`/`operational_d1.py`: estágio de refit dos membros ao lado do refit mensal.
- `requirements-experiments.txt` já registra `torch==2.14.1`; para produção, mover para um extra opcional `[ensemble]` no `pyproject.toml` e no `constraints.txt` (CPU wheel), só depois da decisão.

**Artefato (por usina, refit mensal, mesmo dia do refit atual):** `data/operational/models/plants/{id}_ensemble.json.gz` ou `.npz` com: pesos float32 das 3 sementes do N-HiTS (cerca de 150 mil parâmetros cada) e do TFT (cerca de 92 mil cada), médias e desvios das covariáveis, número de épocas, a piscina do Analog Ensemble (descritores e `y/scale` das linhas de treino, uns 15 mil × 10 floats), hiperparâmetros e `sha256`. Tamanho total estimado de 3 a 4 MB por usina. Os pesos devem vir do artefato, **nunca retreinados no serve**. Usar o arquivo de arquivo mensal `models/archive/` como a produção faz.

**Fallback (em camadas):** (1) membro ausente, `torch` não importa, artefato com `sha256` inválido, idade acima do limite de `check_model_age` ou janela de 24 h de NWP com lacuna (as linhas do D+1 precisam existir para as 24 horas) → remove o membro; (2) sem nenhum membro → produção pura (LightGBM atual com o gêmeo só-GFS que já existe), `meta` registra `ensemble: "fallback"`; (3) o job nunca falha por causa do conjunto. Alerta no `watchdog` se `fallback` por mais de 2 dias seguidos.

**Custo de CPU (medido neste Mac, 1 thread, sem contenção):**
- Refit mensal, por usina: TFT 104 s, N-HiTS 12 s, Analog Ensemble cerca de 1 s (mais o LightGBM atual). Duas usinas em sequência: cerca de 4 min nesta máquina; contar 8 a 12 min no runner de 2 vCPU do GitHub, dentro do orçamento de 90 min do `refit-monthly.yml`.
- Job diário: inferência de 1 dia por modelo (3 sementes) = 1,2 ms (TFT) e 0,2 ms (N-HiTS) por semente, Analog Ensemble da ordem de 10 ms (estimado, não medido); o custo real é o **`import torch` (cerca de 2 a 3 s) e a instalação da roda de CPU (cerca de 190 MB, 1 a 2 min sem cache de pip, 15 a 20 s com `cache: pip`)**. Total estimado de 0,5 a 2,5 min, dentro do orçamento de 5 min, com `actions/setup-python` cache habilitado. A alternativa que elimina o torch no job diário é exportar o N-HiTS (só MLP) para NumPy e rodar o TFT por ONNX; não vale a pena antes de medir no runner.

**Teste de skew necessário (antes de ligar):**
1. Teste offline, sem rede: janelas montadas ao vivo (a partir do quadro de emissão e da geração até D-1 23:00) são idênticas bit a bit às do `Timeline` do backtest para os mesmos dias (mesmo padrão de `tests/data/test_train_serve_skew.py`); assert de que o último instante do passado é `<= obs_cutoff(D)`.
2. Ida e volta do artefato: salvar, carregar e prever dá o mesmo resultado (tolerância de 1e-6) e o mesmo que o backtest do mês.
3. A mistura ao vivo com as mesmas entradas reproduz a coluna `cand` do backtest (diferença máxima de q50 igual a 0 contra um arquivo de referência congelado).
4. Teste de rede (marcado `network`) que compara o D+1 ao vivo com o previous-runs, como os três existentes.
5. Teste do fallback: sem torch, sem artefato, com NWP faltando, com sha errado.
6. Recalcular os dois ganhos com a produção congelada (o ganho de A é de 2,2 % e 3,1 % de RMSE) quando houver novos meses; o ganho é o que o dono deve acompanhar.

## 6. Tempos de execução (esta máquina, 12 núcleos, parte com a outra frente em paralelo)

| etapa | tempo |
|---|---|
| Reprodução da produção na validação | 3 s por usina |
| Reprodução da produção no período do teste (25 refits) | 27 s e 32 s |
| 300 configurações do Analog Ensemble × 2 usinas | cerca de 40 s (11 processos) |
| 40 configurações de N-HiTS × 2 usinas (sem treino conjunto) | cerca de 35 s por configuração |
| 40 configurações de TFT × 2 usinas | cerca de 1 min por configuração em máquina livre, mais de 1 h no total com a máquina disputada |
| Treino conjunto, 40 N-HiTS + 24 TFT | cerca de 12 min + 25 min |
| Teste final, N-HiTS (25 meses × 2 usinas, 11 processos) | 56 s |
| Teste final, TFT (25 meses × 2 usinas, 11 processos) | 882 s |
| Teste final completo (produção já em cache da etapa `repro`, Analog Ensemble 2 s, avaliação) | cerca de 16 min, quase tudo o TFT |

## 7. O que não foi verificado

- Execução no GitHub Actions (tempos, instalação do torch, determinismo entre macOS arm64 e Linux x86).
- Nada de `neuralforecast` nem `pytorch-forecasting`: as redes são implementações próprias; o TFT usa uma GRN compartilhada entre as variáveis no seletor e atenção multi-cabeça padrão (não a "interpretável"). Uma implementação de biblioteca pode render diferente.
- Os membros sozinhos não passaram pelo teste final.
- A direção do vento de 2025-26 não foi baixada (limite diário da API); o Analog Ensemble com direção só foi avaliado na validação.
- O `venv` está com `numpy 2.4.6`, `pandas 3.0.3`, `lightgbm 4.6.0` e `pyarrow 24.0.0`, abaixo do `constraints.txt` (já era assim antes desta frente); a reprodução exata contra o log vale neste ambiente.
- `operational_d1.py` (importado pelo script) está sendo editado pela outra frente; a reprodução de q50 igual a 0 foi conferida nos dois momentos (validação e teste) e deve ser reconferida se o arquivo mudar.

## 8. Reprodução

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage data       # quadro 2024-26
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage repro      # produção == log (diff 0)
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage prod_val
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage ae --n 300
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage nn --kind nhits --n 40
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage nn --kind tft --n 40
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage nn --kind nhits --n 40 --pooled
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage nn --kind tft --n 24 --pooled
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage blend --cands ae179 ae209 nhits35 tft03 ae179+nhits35+tft03 ...
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage select
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage final      # uma vez; recusa rodar de novo
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage log|tables
```

Saídas: `data/processed/sota_a/` (`validation_log.jsonl`, `finalists_declared.json`, `final.json`, `preds/`). Dependência de experimento: `requirements-experiments.txt` (torch 2.14.1; não entra nas dependências de produção).

## 9. Promovido (2026-10-14): a mistura A é o D+1 das usinas eólicas

Código: `src/models/d1_ensemble.py` (membros, mistura, artefatos), `scripts/plants_d1.py` (refit, evaluate), `scripts/forecast_plants.py` (emissão e fallbacks). Testes: `tests/models/test_d1_ensemble.py`, `tests/scripts/test_plants_d1_ensemble.py`. Só as usinas eólicas (Cacimbas, Malhadinha); a solar não muda. O esquema de saída (19 colunas, mesmos dtypes do log travado) é o mesmo em todos os caminhos.

**O que roda.** `q = sort(0,2 · LightGBM_corrigido + 0,8 · média(AE, N-HiTS, TFT))`, quantil a quantil, cada membro com a correção de viés da produção (hora, k=14, beta 0,5) lida do **próprio** histórico de medianas brutas `data/operational/plants/raw_q50_<id>_<membro>.parquet` (o do LightGBM continua em `raw_q50_<id>.parquet`), depois o calibrador conformal de sempre. As configurações são as de `final.json`, copiadas em `d1_ensemble.CONFIGS` (um teste compara com o arquivo). Pesos nunca são retreinados na emissão.

**Corte e emissão real.** A janela de cada membro termina em D-1 23:00 (a 25 h do primeiro alvo, D+1 00:00), o mesmo corte do LightGBM; o histórico de geração entra cortado em `obs_cutoff(D)` e um teste altera tudo depois do corte (geração de D, `y` do alvo) sem mudar nenhuma previsão. A geração do dia anterior chega ao redor das 12 h BRT, antes da emissão das 13 h, e a emissão aborta se o ONS não publicou até D-1 23:00; um replay só enxerga alvos ≤ (dia de emissão − 1) 23:00 e recusa membros treinados depois desse corte.

**Fallback em camadas** (cada uma com frase fixa e grepável no log; nenhuma derruba o job):

| camada | quando | o que sai | frase do log |
|---|---|---|---|
| L1 | falta `torch`, artefato de membro ausente, sha256 diferente do manifesto, membro treinado depois do corte do replay, sem histórico de viés próprio, membro falhou ou devolveu NaN | mistura dos membros que restam (`0,2 · LightGBM + 0,8 · média dos disponíveis`) | `ENSEMBLE-FALLBACK L1 members-degraded` |
| L2 | nenhum membro, ou janela de NWP incompleta (precisa das 24 h) | LightGBM sozinho (a saída de antes) | `ENSEMBLE-FALLBACK L2 lightgbm-only` |
| L3 | IFS ou ICON ao vivo ausente ou com lacuna | gêmeo só-GFS (já existia) | `ENSEMBLE-FALLBACK L3 gfs-only` |

`model_sha256` do log é a identidade do que rodou: `ensemble_sha256(sha do LightGBM, shas dos membros usados)`; no caminho L2 é o sha do LightGBM, no L3 o do gêmeo.

**Artefato.** Por usina e mês: `data/operational/models/plants/<id>_ens_{ae,nhits,tft}.npz` (numpy, `np.load(allow_pickle=False)`, pesos float32 reconstruídos com `load_state_dict`; zip com datas fixas, então o sha256 é reprodutível) e `<id>_ensemble.json` (manifesto com o sha256 de cada membro e o do LightGBM). Cerca de 3,1 MB por usina (AE 0,4, N-HiTS 1,7, TFT 1,1). Determinismo: sementes fixas e 1 thread de torch no treino e na previsão; treinar duas vezes dá pesos idênticos (teste).

**Reuso das previsões do torneio.** O torneio só gravou a mistura final já corrigida (`final_mix_*`), não a mediana bruta de cada membro, que o histórico de viés precisa. Por isso o walk-forward dos membros foi refeito uma vez (25 refits de cada usina, mesmo código do refit e da emissão, em cache por mês em `data/processed/operational_d1_preds_plant_<id>_ensemble.parquet`) e **conferido contra `final_mix_..._w0.8_*`**: `calib_seed_<id>.parquet` (a mistura antes do calibrador) tem as mesmas 17.646 linhas por usina e q50 idêntico (< 1e-6) em 17.211 (Cacimbas) e 17.212 (Malhadinha) delas. As 435 e 434 que diferem (diferença máxima de q50 de 9,0 MW e 4,4 MW, em 26 dias, de 2026-04-08 a 2026-05-06) vêm de uma única causa: 8 dias de abril de 2026 têm horas de NWP ausentes (08, 12, 16 a 21). O torneio previa esses dias com a entrada zerada nas horas faltantes; a produção recusa um dia incompleto (a emissão real também) e usa o LightGBM naquelas linhas, e o erro entra na correção de viés dos 15 dias seguintes. Reproduzi os três membros com o código do torneio em março e abril de 2026 (Cacimbas): diferença máxima 0 nas linhas completas.

**Backtest (2025-01-01..2026-10-12, 647 dias, escolhidos em `backtest.json`).**

| usina | RMSE q50 (MW) | torneio | skill vs persistência [IC 95 %] | cobertura 80 % | CRPSS |
|---|---|---|---|---|---|
| Cacimbas | 17,603 | 17,608 | 0,322 [0,299; 0,342] | 0,803 | 0,505 |
| Malhadinha | 4,858 | 4,857 | 0,306 [0,282; 0,327] | 0,807 | 0,483 |

(A produção anterior: skill 0,289 e 0,252; cobertura 0,800 e 0,801.) Replay de 2026-10-12 com o artefato novo: 48 linhas, esquema e dtypes iguais ao do log travado de 2026-10-14, `model_sha256` = `ensemble_sha256` do manifesto, q50 igual ao do backtest (diferença 0,0 MW; o NWP do replay veio do cache de previous-runs porque a API do Open-Meteo respondia 429).

**Tempos medidos neste Mac (12 núcleos, 1 thread de torch por processo).**

| etapa | tempo |
|---|---|
| refit dos membros, por usina | AE < 1 s, N-HiTS 12 a 13 s, TFT 85 a 103 s; duas usinas em sequência: **3 min 54 s** (o LightGBM do mês fica de fora) |
| `evaluate` com membros (25 + 23 meses de walk-forward, 10 processos) | **16 min** de relógio, 7.511 s de CPU; refaz só os meses que faltam no cache |
| emissão diária das duas usinas | 3,15 s sem os membros, **3,93 s com eles** (+0,8 s, incluindo `import torch` com cache quente de 0,5 s) |

**Instalação no Actions (proposta, não executada).** Roda CPU (`--index-url https://download.pytorch.org/whl/cpu`, cerca de 190 MB), não a CUDA de vários GB; com `cache: pip` do `setup-python` a roda vem do cache. Nos dois workflows (`refit-monthly.yml` e `forecast-daily.yml`), logo depois do `pip install -c constraints.txt -e ".[models,dev]"`:

```yaml
      - name: PyTorch (CPU wheel; the default PyPI wheel drags in several GB of CUDA)
        run: pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1"
```

Sem outras mudanças obrigatórias: o `refit-monthly.yml` já roda `plants_d1.py --stage refit`, que agora também treina os membros (o passo falha cedo, antes de tocar em qualquer artefato, se faltar o torch; o `git add data/operational/models` já cobre os `.npz` e o manifesto), e o `forecast-daily.yml` já faz `git add data/operational/plants` (cobre os `raw_q50_<id>_<membro>.parquet`). Tempo esperado no runner de 2 vCPU: refit de 8 a 12 min a mais dentro dos 90 min; emissão +0,5 a 2,5 min dentro dos 45. Sugestões opcionais: um extra `ensemble = ["torch>=2.14"]` no `pyproject.toml`; mover `torch` de `requirements-experiments.txt` para esse extra; alertar se o log trouxer `ENSEMBLE-FALLBACK` em dois dias seguidos.

**Política do archive (teto marcado com `ponytail:` em `plants_d1.archive_outgoing_ensemble`).** Os pesos pesam cerca de 3,1 MB por usina por mês. No refit, os pesos do conjunto que sai só vão para `data/operational/models/archive/` (por sha256) se algum log travado carrega o sha de uma combinação deles (o completo ou o de um subconjunto, que é o que um dia degradado grava); um conjunto que nunca emitiu nada fica só no histórico do git. Cresce no máximo uns 75 MB por ano para duas usinas; se pesar, podar o archive aos shas dos últimos N meses de log ou mover os pesos para assets de release e manter só o manifesto.

**O que não está verificado.** Execução no GitHub Actions (tempo de instalação do torch, determinismo entre macOS arm64 e Linux x86, onde os pesos treinados no runner podem diferir na última casa decimal); `NETWORK_TESTS=1` do skew (a API respondia 429 hoje); os membros sozinhos continuam sem teste final (só a mistura passou).

## 10. A busca do AE em Linux x86 (2026-11-06)

**Por quê.** O `cf1c84d` (2026-11-04) trocou, na busca de análogos do AE, a distância `|b|² + |a|² − 2 b·a` (BLAS) pela soma par a par. No x86 com OpenBLAS, o produto arredonda conforme a divisão em blocos, e a janela de horas e a linha inteira do pool desempatavam diferente (`test_windowed_search_equals_the_brute_force[2-6]` vermelho no run 41848163141). O CI x86 não rodou depois do fix, então a prova em x86 ficava só na mensagem do commit.

**Como reproduzir.** `bash scripts/dev/ae_x86_check.sh`, que roda no Docker `linux/amd64` (numpy do PyPI com OpenBLAS, o mesmo dos runners x86 do GitHub), com o repo montado só para leitura. Não rodar nas janelas de produção. O script faz três passos e só sai 0 se os três baterem:

1. `tests/models/test_d1_ae_neighbors.py` nesta árvore;
2. o mesmo arquivo na árvore `cf1c84d^`, que precisa dar vermelho (senão a máquina não reproduz o bug e o passo 1 não prova nada);
3. o antigo contra o novo `_predict_ae` nos pools do AE servidos, cada linha do pool como consulta (`scripts/dev/ae_x86_compare.py`).

**Saída** (2026-11-06 17:52, árvore 26a5d69, imagem `python:3.12-slim`, load 40 a 45; o mesmo comparador no Mac, darwin-arm64, também dá 0 linhas):

```
x86_64 numpy 2.5.4 blas scipy-openblas 0.3.34.106.0
== 1. this tree
10 passed in 2.89s
== 2. cf1c84d^ tree
3 failed, 7 passed in 3.10s
== 3. old vs new on the served pools
platform Linux-x86_64, numpy 2.5.4
cacimbas: 22343 queries, 0 rows differ, max |old - new| 0 (ae sha256 306d516373f7)
malhadinha: 22343 queries, 0 rows differ, max |old - new| 0 (ae sha256 95fb91890d01)
total: 44686 queries, 0 rows differ
OK: x86 reproduces the old red, the fix is green, served values unchanged
```

**Leitura.** No x86, o código antigo dá 3 vermelhos e o novo passa nos 10. Os valores servidos não mudam: nas 44.686 consultas, o antigo e o novo dão os mesmos bits. Isso resolve, só para a busca do AE, a parte "determinismo entre macOS arm64 e Linux x86" do "O que não está verificado" acima. Os pesos de N-HiTS e TFT treinados no runner continuam sem essa prova.
