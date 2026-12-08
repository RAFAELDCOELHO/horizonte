# Outras previsões meteorológicas no D+1 por usina (multi-NWP)

Data: 2026-10-14. Usinas: Cacimbas (86,1 MW) e Malhadinha (23,1 MW), CE.
Script: `scripts/experiments/multi_nwp.py`. Saída bruta: `data/processed/multi_nwp_report.md` e `data/processed/multi_nwp_results.json`.

## Resumo

Somar o ECMWF IFS 0,25° e o ICON global ao GFS melhora a previsão nas duas usinas e passou no critério declarado antes de olhar o teste. Foi **promovido ao pipeline D+1 por usina**.

| usina | RMSE do q50, só GFS | RMSE do q50, GFS+IFS+ICON | ganho (IC 95 %) | skill vs persistência |
|---|---|---|---|---|
| Cacimbas | 19,44 MW | 18,46 MW | +0,98 MW, +5,0 % (+0,71 a +1,24 MW) | 0,251 para 0,289 |
| Malhadinha | 5,70 MW | 5,23 MW | +0,47 MW, +8,2 % (+0,37 a +0,57 MW) | 0,185 para 0,252 |

A cobertura de 80 % ficou em 0,800 e 0,801 (faixa exigida: 0,75 a 0,85). O ganho aparece nos dois anos do teste (2025 e 2026) e um "placebo" (as colunas do IFS com os dias embaralhados) não ganha nada, então não é efeito de ter mais colunas. O AIFS parece promissor, mas o histórico dele é curto demais para promover (seção 5).

A semana (`plants_week`) e a manhã (`plants_morning`) **continuam só em GFS** nesta etapa.

## 1. Disponibilidade no Open-Meteo (pesquisa feita antes de codar)

Pontos das usinas, API de previous-runs (`{var}_previous_dayN`), janela 2024-01-01 a 2026-10-14. "Não nulo" é a fração de horas com valor.

| modelo (nome na API) | vento 100 m, 1º valor | radiação / nuvens / temperatura | veredito |
|---|---|---|---|
| `gfs_global` (hoje) | 2024-02-16 | 2024-01-19 | produção |
| `ecmwf_ifs025` (3-horário) | 2024-03-06 18 UTC; 93,5 % não nulo, as lacunas são só a 1ª semana de 2024-03 | desde 2024-02/03 | **usado** |
| `icon_global` (= `icon_seamless`, valores idênticos) | 2024-02-16 | 2024-01-19; 77 h nulas em 2026-04 (radiação) | **usado** |
| `ecmwf_aifs025_single` (6-horário) | **2025-02-18** | 2025-02-18 | só exploratório (seção 5) |
| `ecmwf_aifs025` (nome que se espera) | **sem vento nem radiação** (só nuvens e temperatura, 35 %) | | inútil; o nome certo é `_single` |
| `gfs_graphcast025` | **sem vento nem radiação** | só nuvens e temperatura | inútil |
| `ecmwf_ifs` (9 km, horário) | **2025-10-01** (só 12 meses) | 2025-10-01 | não cobre o teste; candidato futuro |

**Ensembles (GEFS, ECMWF ENS): não testável, pulado.** A Ensemble API só aceita datas de 2026-07-13 em diante (menos de 4 meses); o previous-runs não expõe membros (`_member01` é rejeitado) e a Single Runs API recusa rodadas antigas de ensemble ("model run is not available"). Sem histórico por rodada não há como reconstruir o que existiria às 13:00 de cada dia. Revisitar se o Open-Meteo passar a arquivar membros por rodada.

A Single Runs API só guarda rodadas recentes (a de 2026-10-01 respondeu, a de 2026-01-01 não), por isso o teste de skew compara dias recentes.

## 2. Qual rodada existe às 13:00 BRT, por modelo (anti-vazamento)

**Atraso de publicação** (hora em que a rodada 06z fica disponível no Open-Meteo, lido de `api.open-meteo.com/data/<modelo>/static/meta.json` em 2026-10-14; uma amostra por modelo, a rodada 06z, que é a mais apertada para uma emissão às 16:00 UTC):

| modelo | rodada | disponível | atraso |
|---|---|---|---|
| `ncep_gfs025` | 06z | 12:02 UTC | 6,04 h |
| `ecmwf_ifs025` | 06z | 13:22 UTC | 7,37 h |
| `dwd_icon` | 06z | 10:42 UTC | 4,71 h |
| `ecmwf_aifs025_single` | 06z | 11:46 UTC | 5,77 h |

O ECMWF sai mais tarde que o GFS, como se esperava, mas a regra do projeto (`NWP_AVAILABILITY_DELAY` = 8 h) já cobre os quatro: a rodada 06z de D vale a partir de 14:00 UTC, a 12z só a partir de 20:00 UTC, e a seleção é idêntica para qualquer atraso em (4 h, 10 h]. **Às 13:00 BRT (16:00 UTC) de D a rodada mais nova disponível é a 06z de D, para todos os modelos.** O IFS fica com 2,6 h de folga. As amostras são uma por modelo; se o IFS 06z passar de 10 h o código cai no modelo só-GFS (seção 6) e `test_a_slower_model_would_change_the_selection` mostra que o relógio por modelo é real.

**Mapeamento `_previous_dayN` para a rodada** (medido em 2026-10-14 contra a Single Runs API, 7 dias, versões 1 e 2, 4 variáveis, igualdade a 0,05):

| modelo | resultado |
|---|---|
| `gfs_global`, `icon_global` | 100 % dos valores batem com a rodada `floor_6h(V) − N dias` (n = 168 por variável e versão para vento) |
| `ecmwf_ifs025` | nos passos nativos (hora UTC múltipla de 3) 100 % batem (vento, temperatura, nuvens; radiação com até 9 W/m² de diferença). Nas horas interpoladas é a **mesma** rodada, interpolada de outro jeito pelos dois produtos: diferença média 0,41 km/h no vento (máx. 4,7), 0,08 °C, 2,9 W/m² |
| `ecmwf_aifs025_single` | nos passos nativos (hora UTC múltipla de 6) 100 % batem; nas demais, diferença média de 0,05 a 0,58 km/h |

A observação antiga do código ("às 01 UTC bateu com uma rodada de lead 19 h") não se reproduziu: o mapeamento vale para o IFS. A diferença de interpolação é um **skew de treino/serviço real**, pequeno; o efeito medido está na seção 6.

## 3. Protocolo e critério declarado antes

Igual ao `plants_d1`: emissão em D às 13:00 BRT, alvo D+1 00 a 23 h, observações até D−1 23:00, LightGBM quantílico (q10/q50/q90) com refit mensal, calibração conformal de produção (`mondrian_median_aci`), teste de 2025-01-01 a 2026-10-13 (647 dias, 15.438 horas por usina), mesmos hiperparâmetros. Só muda o conjunto de colunas de NWP: cada modelo contribui 5 colunas (4 variáveis + radiação do rótulo seguinte), cortadas pela rodada **do próprio modelo**. Todas as variantes usam as mesmas linhas (as com GFS, IFS e ICON presentes: 289 linhas de treino saem, a 1ª semana de 2024-03 e as 77 h do ICON em 2026-04).

Variantes: **a** GFS (produção); **b** GFS+IFS; **c** GFS+IFS+ICON; **d** GFS + média e desvio entre (GFS, IFS, ICON) de cada variável (desacordo como proxy de incerteza); **placebo** GFS + colunas do IFS com os dias embaralhados.

Critério, escrito no docstring do script antes de rodar qualquer variante: ganho = RMSE(a) − RMSE(variante) do q50, por usina, IC 95 % por bootstrap pareado em blocos de dias (2000 sorteios). Elegíveis: b, c, d (três comparações, sem correção de multiplicidade). Promove a de maior ganho relativo médio se, nas **duas** usinas: (1) o IC do ganho de RMSE fica inteiro acima de zero; (2) a cobertura calibrada de 80 % fica em 0,75 a 0,85; (3) o pinball não piora de forma significativa. Placebo e AIFS nunca são elegíveis. O recorte por ano (2025 / 2026) é só leitura de robustez.

Não houve ajuste de hiperparâmetros nem de nada no teste. O teste, porém, é o mesmo período olhado por outros estudos do projeto; não é holdout puro.

## 4. Resultados

Cacimbas (86,1 MW), 647 dias, 15.438 horas:

| variante | RMSE q50 (MW) | skill vs persist. (IC 95 %) | ganho de RMSE vs a (IC 95 %) | ganho % | ganho pinball (IC 95 %) | CRPS (MW) | cobertura 80 % (bruta) | largura (MW) | ganho 2025 / 2026 (MW) |
|---|---|---|---|---|---|---|---|---|---|
| a, GFS | 19,438 | 0,251 (0,225, 0,275) | — | — | — | 8,662 | 0,802 (0,670) | 48,02 | — |
| b, +IFS | 18,456 | 0,289 (0,265, 0,311) | +0,982 (+0,730, +1,248) | +5,1 % | +0,236 (+0,177, +0,292) | 8,221 | 0,801 (0,677) | 45,45 | +0,970 / +1,007 |
| **c, +IFS+ICON** | **18,463** | 0,289 (0,264, 0,311) | **+0,975 (+0,710, +1,238)** | +5,0 % | +0,242 (+0,181, +0,301) | 8,222 | 0,800 (0,682) | 45,44 | +0,935 / +1,043 |
| d, médias e desvios | 18,626 | 0,283 (0,258, 0,305) | +0,812 (+0,559, +1,058) | +4,2 % | +0,221 (+0,166, +0,277) | 8,263 | 0,800 (0,685) | 45,82 | +0,749 / +0,915 |
| placebo | 19,356 | 0,255 (0,229, 0,277) | +0,081 (−0,038, +0,197) | +0,4 % | −0,006 (−0,027, +0,016) | 8,661 | 0,801 (0,675) | 47,74 | +0,066 / +0,105 |

Malhadinha (23,1 MW), 647 dias, 15.438 horas:

| variante | RMSE q50 (MW) | skill vs persist. (IC 95 %) | ganho de RMSE vs a (IC 95 %) | ganho % | ganho pinball (IC 95 %) | CRPS (MW) | cobertura 80 % (bruta) | largura (MW) | ganho 2025 / 2026 (MW) |
|---|---|---|---|---|---|---|---|---|---|
| a, GFS | 5,701 | 0,185 (0,156, 0,212) | — | — | — | 2,565 | 0,801 (0,594) | 12,95 | — |
| b, +IFS | 5,380 | 0,231 (0,202, 0,257) | +0,321 (+0,224, +0,417) | +5,6 % | +0,099 (+0,076, +0,123) | 2,391 | 0,802 (0,621) | 12,33 | +0,352 / +0,276 |
| **c, +IFS+ICON** | **5,234** | 0,252 (0,224, 0,277) | **+0,468 (+0,370, +0,570)** | +8,2 % | +0,125 (+0,101, +0,150) | 2,340 | 0,801 (0,620) | 12,18 | +0,524 / +0,383 |
| d, médias e desvios | 5,333 | 0,238 (0,210, 0,265) | +0,368 (+0,275, +0,457) | +6,5 % | +0,111 (+0,090, +0,133) | 2,365 | 0,801 (0,626) | 12,51 | +0,446 / +0,250 |
| placebo | 5,710 | 0,184 (0,154, 0,211) | −0,008 (−0,045, +0,032) | −0,1 % | +0,009 (+0,001, +0,016) | 2,559 | 0,801 (0,611) | 13,02 | +0,029 / −0,067 |

Leitura:

- As três variantes reais passam nos três requisitos nas duas usinas. Pelo critério, o maior ganho relativo médio é o de **c** (6,6 % contra 5,3 % de b e d), então **c foi promovido**.
- Em Cacimbas b e c empatam (a diferença, 0,007 MW, é ruído). O ICON só ajuda de fato em Malhadinha (+0,15 MW sobre b). Como a diferença entre b e c não é testada separadamente aqui, a escolha de c vem do critério, não de um teste c vs b.
- O desacordo entre modelos (d) não supera as colunas individuais. A largura do intervalo cai um pouco (48,0 para 45,4 MW em Cacimbas) porque o erro caiu; a cobertura segue em 0,80 pela calibração.
- O placebo tem ganho de RMSE ~0 nas duas usinas. O pinball dele em Malhadinha mexe +0,009 (IC apenas marginalmente acima de zero), o piso de ruído; os ganhos reais de pinball são de 0,10 a 0,24, dez vezes maior.
- O ganho tem o mesmo tamanho nos dois anos do teste, então não depende de uma estação. Não foi aberto por regime de vento.

## 5. AIFS (exploratório, não elegível)

O vento a 100 m do `ecmwf_aifs025_single` só existe desde 2025-02-18 e a saída é de 6 em 6 h. Pontuado desde 2025-08-01 (≥ 5 meses de treino), contra o GFS treinado nas mesmas linhas (`a_s`), quantis brutos, sem calibração, 438 dias:

| usina | a_s, RMSE (MW) | + AIFS, RMSE (MW) | ganho de RMSE (IC 95 %) | pinball a_s / AIFS |
|---|---|---|---|---|
| Cacimbas | 19,268 | 17,798 | +1,470 (+1,086, +1,879), +7,6 % | 4,686 / 4,267 |
| Malhadinha | 5,715 | 5,072 | +0,643 (+0,526, +0,760), +11,3 % | 1,417 / 1,211 |

O ganho (que não é comparável com o de c: janela e treino diferentes) é do tamanho do do IFS ou maior, mas o modelo de produção treinaria com ~8 meses e o conjunto não é o do critério. **Não promovido.** Já há cerca de 20 meses de histórico do AIFS. Uma próxima etapa pode declarar um novo critério (treino desde 2025-02-19, teste desde 2025-09, AIFS junto com IFS e ICON, calibração igual à de produção) e rodar o experimento de novo; esta rodada não pode ser reaproveitada como evidência de promoção porque o critério foi escrito antes e excluía o AIFS.

## 6. O que mudou no pipeline

Saída e esquema do D+1 por usina **iguais** (as 19 colunas de `data/forecasts/plants/D+1_*.parquet`; conferido contra o arquivo travado de 2026-10-13 e em teste). Nenhuma coluna nova; não quebra `score_realized`, site, `plant_ops`, curtailment, `monthly_report`, `ons_compare`.

- `src/data/sources/open_meteo.py`: parâmetro `model=` (padrão `gfs_global`) em `fetch_previous_runs`, `fetch_single_run`, `live_nwp_for_issue`, `load_or_fetch_year`, `load_nwp`; `NWP_MODELS` (modelo para etiqueta de coluna), `MODEL_AVAILABILITY_DELAY` por modelo (todos 8 h, medidos em 6,0 / 7,4 / 4,7 / 5,8 h); `run_available_at` e `select_version` recebem o modelo e falham (KeyError) para modelo desconhecido.
- `src/data/operational.py`: `build_d1_frame(..., extra_nwp={modelo: frame})` e `nwp_feature_names(site, modelo)`. As colunas do GFS mantêm o nome (`nwp_<var>_<site>`); as outras são `nwp_ifs_<var>_<site>` e `nwp_icon_<var>_<site>`. Cada modelo tem a própria versão por hora e a própria proveniência, e passam pelo mesmo `assert_point_in_time`. Sem `extra_nwp` o resultado é idêntico ao anterior (assinaturas públicas só ganharam parâmetros opcionais, incluindo `plant_frame`).
- `scripts/plants_d1.py`: `stage_evaluate` e `stage_refit` usam GFS+IFS+ICON (`EXTRA_NWP_MODELS`); `stage_nwp` continua devolvendo só o GFS. `complete_rows` tira do treino/teste as linhas com lacuna de arquivo (289) e **falha** se passarem de 3 % (cache velho). O refit grava dois artefatos por usina: `<id>.json.gz` (multi-NWP, `meta["nwp_extra"] = [ecmwf_ifs025, icon_global]`) e `<id>_gfs.json.gz` (só GFS, o fallback), ambos arquivados por sha. O backtest ganhou a linha "(GFS only)" no relatório e o cache `plant_<id>_b` (o que `plants_morning` lê) continua sendo o do GFS-only; o de produção é `plant_<id>_b_mnwp`.
- `scripts/forecast_plants.py`: busca IFS e ICON ao vivo só se o artefato os pede. **Fallback explícito:** se um deles falha ao buscar, ou tem lacuna em qualquer feature do modelo, a usina é emitida com o artefato só-GFS e um `WARNING` ("issuing with the GFS-only fallback model"); `model_sha256` na saída identifica qual modelo foi usado. Sem o artefato de fallback, a emissão falha. Lacuna no GFS continua recusando. Artefato antigo (sem `nwp_extra`) nunca pede IFS/ICON.
- **Fora da lista de arquivos do escopo, mas necessário para não quebrar a rotina diária:** `scripts/forecast_explain.py` refaz o q50 com o artefato e agora busca IFS/ICON ao vivo quando o artefato pede (adia a explicação se faltar); `src/data/explain.py` agrupa as colunas `nwp_ifs_*`/`nwp_icon_*` no mesmo rótulo do GFS (sem isso o texto ao cliente mostraria o nome cru da coluna). Teste em `tests/data/test_explain_core.py`.
- Artefatos e dados já regenerados nesta sessão: `data/operational/models/plants/{cacimbas,malhadinha}{,_gfs}.json.gz` (+ arquivo por sha), `data/operational/plants/backtest.json` e `calib_seed_*.parquet`, caches em `data/raw/open_meteo/{ecmwf_ifs025,icon_global,ecmwf_aifs025_single}/`.

`backtest.json` (lido pelo site) agora reflete o modelo de produção: Cacimbas skill 0,251 para 0,289 (IC 0,264 a 0,311), CRPSS 0,452 para 0,480; Malhadinha 0,190 para 0,252 (IC 0,224 a 0,277), CRPSS 0,386 para 0,435; cobertura 0,800 e 0,801.

### Testes

- `tests/data/test_open_meteo.py`: atraso medido coberto pelo assumido em cada modelo; a rodada escolhida está disponível antes da emissão para cada modelo (duas datas); regra 1/2 por modelo; o relógio por modelo é real; modelo desconhecido falha; a requisição envia o modelo.
- `tests/data/test_operational.py`: colunas por modelo, GFS inalterado, mesma regra de versão por modelo, o gate pega um modelo extra que vaza.
- `tests/scripts/test_plants_d1.py`: refit grava primário multi-NWP e gêmeo só-GFS, arquivados; emissão multi-NWP com esquema igual; fallback quando um modelo falta (3 casos), quando tem lacuna, sem artefato de fallback (falha), lacuna do GFS segue recusando, artefato antigo não pede IFS/ICON; `complete_rows` (lacuna sim, cache velho não); `live_extra_nwp` devolve `None` e loga.
- `tests/data/test_train_serve_skew.py` (`-m network`, já roda no `forecast-daily` antes de emitir): `test_live_single_runs_match_backtest_previous_runs_for_extra_models` para as duas usinas e os dois modelos. ICON exato; IFS exato nos passos nativos e com tolerância de média (2x a medida) nas horas interpoladas.

### Replay e skew

Replay de 2026-10-12 (`scripts/forecast_plants.py --date 2026-10-12 --out <dir>`): 48 linhas, 14 s, IFS e ICON buscados ao vivo, `model_sha256` = artefato multi-NWP, esquema e dtypes iguais ao arquivo travado de 2026-10-13. Para medir o skew de interpolação do IFS, o q50 do modelo de produção com as features do previous-runs (como no treino) contra as da Single Runs (como ao vivo), nos 7 dias de 2026-10-06 a 12: diferença média 0,350 MW (p95 1,83, máx. 7,9) em Cacimbas, contra RMSE de 18,5 MW; 0,099 MW (p95 0,60, máx. 1,7) em Malhadinha, contra RMSE de 5,2 MW.

## 7. Cuidados e o que não foi feito

- A emissão de **2026-10-14 já estava travada** com o modelo só-GFS (artefato antigo); a primeira emissão multi-NWP é a de 2026-10-15, depois que os artefatos novos estiverem no repositório. No dia da troca, `forecast_explain` avisa "q50 refeito difere" e omite as variáveis-chave (comportamento previsto).
- O fallback usa o mesmo histórico de calibração (semente do backtest multi-NWP + emissões passadas); o modelo só-GFS é um pouco pior (menos 5 a 8 % de RMSE), e o conformal adaptativo absorve a diferença com defasagem. Não medi a cobertura do fallback em dias reais.
- Linhas de teste com lacuna de ICON (77 h em 2026-04) ficam fora do backtest multi-NWP; ao vivo, uma lacuna assim cairia no fallback.
- `plants_week` e `plants_morning` seguem em GFS. O `eve_d1` da manhã compara com o D+1 só-GFS do backtest, não com o multi-NWP emitido. Estender é decisão de outra etapa (os ganhos de lead D+2.. podem ser diferentes; o IFS tem saída de 6 em 6 h além de 144 h).
- Nenhuma variante foi testada além de b, c, d, placebo, AIFS. `ecmwf_ifs` 9 km (horário) tem só 12 meses de histórico e é o candidato natural a trocar o `ecmwf_ifs025` dentro de ~1 ano.
- Mesmos dados do teste foram usados por outros estudos do projeto; o ganho de ~5 a 8 % é um bom candidato a confirmar com a série ao vivo (`score_realized`) nas próximas semanas.

## 8. Reprodução e tempos

```
PYTHONPATH=src:scripts python scripts/experiments/multi_nwp.py [--recompute]
PYTHONPATH=src:scripts python scripts/plants_d1.py --stage evaluate   # backtest.json, sementes, relatório
PYTHONPATH=src:scripts python scripts/plants_d1.py --stage refit      # primário + gêmeo só-GFS
```

| etapa | tempo (máquina local, ocupada por outras frentes) |
|---|---|
| download dos caches IFS, ICON, AIFS (2 usinas, 2024 a 2026) | 94 s |
| experimento completo, frio (5 variantes x 2 usinas + AIFS) | 9 min 30 s (~70 s por variante e usina) |
| experimento com cache de walk-forward | 2 min |
| `plants_d1 --stage evaluate` (produção + linha GFS-only, 2 usinas) | 5 min 56 s |
| `plants_d1 --stage refit` (4 artefatos) | 34 s |
| replay `forecast_plants.py --date` (2 usinas, 3 modelos ao vivo) | 14 s |

## 9. O que muda em workflows (não editei `.github/workflows/*`)

- `forecast-daily.yml`: nada obrigatório. O passo de skew (`pytest -m network tests/data/test_train_serve_skew.py`) já pega os testes novos. Cada emissão faz 16 chamadas a mais à Single Runs API (4 rodadas x 2 usinas x 2 modelos); com `OPEN_METEO_API_KEY` não é problema, no plano gratuito há risco de limite por minuto. Se a emissão cair no fallback, aparece o `WARNING` "issuing with the GFS-only fallback model" no log do passo "Issue"; vale um alerta se aparecer em dois dias seguidos.
- `refit-monthly.yml`: nada obrigatório; `git add data/operational/models` já cobre `*_gfs.json.gz` e o arquivo por sha. O passo `plants_d1.py --stage refit` agora baixa 3 modelos em vez de 1 (cerca de 1,5 min a mais, 12 chamadas grandes ao previous-runs); o timeout do job tem folga. Opcional: incluir `python scripts/plants_d1.py --stage evaluate` mensal (≈ 6 min) para renovar `backtest.json` e a semente de calibração, hoje atualizados à mão.
- `ops_watchdog.py` já lê o `issue_month` dos `*.json.gz` de `plants/`, inclusive os `_gfs`; nada a mudar.
