# Nossa previsão D+1 contra a previsão e a programação do ONS

Por usina (Cacimbas, 86,1 MW; Malhadinha 1, 23,1 MW), comparamos a nossa q50 D+1
(emitida às 13:00 do dia D) com o que o ONS publica para o mesmo dia:
`val_previsao` e `val_programado` do dataset `programacao_x_previsao` (semi-horário,
48 patamares; média dos dois patamares = MW médio da hora BRT).

## O que vale ler antes dos números

- **O ONS tem mais informação que nós.** O arquivo do dia D sai na noite de D-1
  (Last-Modified por volta de 19 h BRT), cerca de 6 h depois da nossa emissão. Empatar
  com ele já é um resultado; vencer vale mais.
- **Backtest, não prova.** O histórico (2025-01-01 a 2026-10-13) vem do backtest
  walk-forward (não de logs travados). O placar que vale daqui pra frente é o ao vivo (logs travados desde
  2026-10-13), que hoje está em "acumulando 0 de 30": o realizado de 2026-10-14 ainda
  não saiu.
- **Corte.** O realizado do ONS inclui corte (curtailment). Cerca de 33 % das horas
  têm corte acima de 1 % da capacidade nas duas usinas. O `val_previsao` parece ser
  a geração potencial (viés de +2,9 MW em Cacimbas contra o realizado); o
  `val_programado` já embute corte previsto (é menor que a previsão em 22 % das horas
  em Cacimbas, 17 % em Malhadinha, e tem viés de +0,1 MW). "Sem corte" tira as horas
  com corte conhecido > 1 % da capacidade e as sem dado de corte.
- Os arquivos do ONS podem ser revisados; guardamos a última versão baixada e os
  3 dias mais recentes são baixados de novo a cada rodada. A origem exata de
  `val_previsao` não é documentada. O dicionário não diz que o patamar 1 é 00:00 a
  00:30; conferimos com a geração semi-horária realizada (ago-set/2026): o erro
  mínimo fica com o patamar na hora certa, com folga de no máximo 30 min.

## Critério (fixado antes de olhar os números)

"Ganhamos" = skill da nossa q50 contra `val_previsao` (1 − RMSE nossa / RMSE ONS,
horário) com IC 95 % inteiro acima de 0 (bootstrap por blocos de dias, o mesmo do
restante do projeto, 1000 sorteios). Dia vencido = erro quadrático médio do dia menor
que o do ONS. Só dias com 24 horas e todos os métodos presentes; IC só com ≥ 30 dias.

## Modelo de "nossa" e de onde vêm as previsões

- **nossa** = o modelo que está em produção nas usinas: mistura 0,2 · LightGBM + 0,8 ·
  média(AnEn, N-HiTS, TFT), com a correção de viés dos últimos 14 dias. No backtest é a
  `q0.5` de `data/operational/plants/calib_seed_<id>.parquet` (versionado; a mediana
  que a produção emite no walk-forward). Até a emissão de 14/10 a produção era só GFS;
  a partir da emissão de 15/10 é o modelo novo.
- **modelo anterior** (linha extra, `nossa_anterior`) = LightGBM multi-NWP (GFS + ECMWF
  IFS + ICON) sem o viés de 14 dias e sem a mistura (commit 74b56e3,
  `docs/results/multi_nwp.md`), a `q0.5` de
  `data/processed/operational_d1_preds_plant_<id>_b_mnwp.parquet`. **Até a revisão de
  18/10 esta era a "nossa" do backtest**, o que não correspondia ao que está em
  produção (correção em `docs/results/cacimbas_vs_ons.md`, item 1). Mantida porque
  é a que o histórico (−2,3 % sem corte em Cacimbas) citava.
- **nossa GFS** = o modelo só GFS (`operational_d1_preds_plant_<id>_b.parquet`),
  mantido como linha de referência, igual a antes.
- `plants_d1.py --stage evaluate` escreve os dois `processed/`. Como `data/processed/`
  não é versionado, o `score` deixa um recorte da q50 do modelo anterior em
  `data/operational/ons_forecast/backtest_multi_<id>.parquet`, que serve quando o
  arquivo de `processed` não existe (CI). A semente de produção já é versionada. Sem a
  semente, "nossa" volta a ser o modelo anterior (e sem ele, o GFS), com
  `modelo_nossa` dizendo qual.
- Ao vivo: o modelo de cada linha do log travado vem do `model_sha256` (arquivo
  `data/operational/models/archive/<id>*_<sha12>.json.gz`, campo `nwp_extra`). Os logs de
  13 e 14/10 são do GFS-only (sha `b226dba…` em Cacimbas, `f60c845…` em Malhadinha). Não
  existe referência GFS-only nem modelo anterior travados para os dias do modelo novo,
  então nas janelas ao vivo essas linhas só aparecem quando todos os dias as têm; cada
  janela traz `dias_por_modelo`.
- A receita de produção foi escolhida olhando este mesmo período de teste (ver
  `docs/results/advanced_d1.md`): há uma seleção a favor dela, e o backtest é
  descritivo. Todas as linhas usam os mesmos 638 dias por usina (2025-01-01 a
  2026-10-13).

## Backtest 2025-01-01 a 2026-10-13 (638 dias por usina)

RMSE horário em MW; skill com IC 95 % (bootstrap por blocos móveis de 7 dias, ver
"Notas de reprodução"); energia = erro absoluto médio do dia em MWh, só dias inteiros do
recorte (por isso n pequeno no "sem corte"). **nossa = produção.**

| usina | recorte | RMSE nossa (produção) | modelo anterior | nossa GFS | ONS prev. | ONS prog. | persist. | skill nossa vs prev. (IC 95 %) | skill modelo anterior vs prev. | skill GFS vs prev. | skill nossa vs prog. | dias vencidos | energia/dia nossa / GFS / prev. / prog. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Cacimbas | com corte | 17,61 | 18,45 | 19,45 | 19,72 | 18,75 | 25,99 | **+0,107 (+0,085; +0,131)** | **+0,065 (+0,033; +0,093)** | +0,014 (−0,024; +0,047) | **+0,061 (+0,039; +0,082)** | 64,3 % | 182 / 215 / 207 / 197 |
| Cacimbas | sem corte | 17,35 | 18,27 | 19,44 | 17,86 | 18,13 | 26,68 | **+0,029 (+0,004; +0,052)** | −0,023 (−0,055; +0,008) | −0,088 (−0,125; −0,051) | **+0,043 (+0,020; +0,067)** | 53,0 % | 188 / 223 / 185 / 187 (92 d) |
| Malhadinha | com corte | 4,86 | 5,22 | 5,67 | 5,78 | 5,59 | 7,00 | **+0,159 (+0,132; +0,185)** | **+0,096 (+0,061; +0,126)** | +0,018 (−0,019; +0,053) | **+0,131 (+0,104; +0,160)** | 74,0 % | 53 / 67 / 64 / 65 |
| Malhadinha | sem corte | 4,88 | 5,12 | 5,59 | 5,80 | 5,88 | 7,42 | **+0,160 (+0,125; +0,195)** | **+0,118 (+0,079; +0,159)** | +0,037 (−0,008; +0,084) | **+0,171 (+0,136; +0,205)** | 67,6 % | 66 / 78 / 78 / 79 (103 d) |

Últimos 90 dias do backtest (recorte já previsto no payload; é uma janela curta e
sazonal):

| usina | recorte | RMSE nossa | modelo anterior | nossa GFS | ONS prev. | ONS prog. | skill nossa vs prev. (IC 95 %) | skill modelo anterior vs prev. | skill GFS vs prev. | dias vencidos |
|---|---|---|---|---|---|---|---|---|---|---|
| Cacimbas | com corte | 15,01 | 15,55 | 16,50 | 18,21 | 17,65 | +0,176 (+0,113; +0,214) | +0,146 (+0,079; +0,205) | +0,094 (+0,022; +0,160) | 75,6 % |
| Cacimbas | sem corte | 15,59 | 16,16 | 17,50 | 17,92 | 18,28 | +0,130 (+0,080; +0,174) | +0,098 (+0,021; +0,161) | +0,023 (−0,056; +0,097) | 67,8 % |
| Malhadinha | com corte | 3,57 | 3,62 | 4,03 | 4,66 | 4,30 | +0,234 (+0,185; +0,283) | +0,223 (+0,175; +0,284) | +0,135 (+0,051; +0,192) | 78,9 % |
| Malhadinha | sem corte | 3,49 | 3,56 | 4,13 | 4,37 | 4,54 | +0,201 (+0,137; +0,262) | +0,183 (+0,104; +0,256) | +0,054 (−0,004; +0,088) | 65,6 % |

**Veredito pelo critério (skill nossa vs `val_previsao`, IC 95 % acima de 0, com corte
que é o realizado):** **ganhamos nas duas usinas** no backtest, com o modelo que está em
produção. Cacimbas +10,7 % (IC +8,5 a +13,1 %), Malhadinha +15,9 % (IC +13,2 a
+18,5 %). Com o modelo anterior eram +6,5 % e +9,6 %; com o GFS-only, empate técnico
(+1,4 % e +1,8 %, IC cobrindo 0). Contra o `val_programado` (que já embute corte
previsto) ganhamos nas duas: Cacimbas +6,1 % (IC +3,9 a +8,2 %), Malhadinha +13,1 %
(IC +10,4 a +16,0 %); com o modelo anterior era empate em Cacimbas (+1,6 %).

Sem corte (diagnóstico, mesmo critério): **a produção ganha nas duas usinas**, Cacimbas
+2,9 % (IC +0,4 a +5,2 %) e Malhadinha +16,0 % (IC +12,5 a +19,5 %). O "pior ponto" que
este documento mostrava, Cacimbas −2,3 % sem corte, era do modelo anterior (IC
−5,5 a +0,8 %): nele o alvo realizado explicava o déficit. O modelo anterior aprendia
com o realizado já cortado e subestimava as horas sem corte (viés −3,0 MW), enquanto o
`val_previsao` é a geração potencial (viés +2,9 MW em Cacimbas com corte, −1,5 sem
corte). A produção não tem esse déficit sem corte: o viés de 14 dias e a mistura
fecham o ganho que um alvo potencial daria ao LightGBM sozinho, sem abrir mão das horas
com corte (decomposição e contrafactual em `docs/results/cacimbas_vs_ons.md`). Resta a
faixa 06 a 11 h em Cacimbas, onde a produção ainda fica abaixo do ONS sem corte (−5,9 %,
IC −13,5 a +0,4 %). Tudo isso é período de desenvolvimento, já visto: só o placar ao
vivo prova.

Por mês (`ons_compare.json`, `por_mes`, nossa = produção): o skill vs `val_previsao` é
positivo em 19 dos 22 meses em Cacimbas (negativo em abr e mai/2025 e fev/2026, entre
−0,01 e −0,02) e nos 22 de 22 em Malhadinha; de jul a out/2026 é positivo nas duas
(Cacimbas +0,14 a +0,24; Malhadinha +0,22 a +0,26). Ao vivo só vale o placar travado: ele
começa a ter o modelo novo a partir da emissão de 15/10 e fica em "acumulando N de 30"
até haver 30 dias.

## Notas de reprodução

- **IC sem corte de Cacimbas: (−4,7; −0,1) antes, (−5,5; +0,8) depois, mesmos dados.** A
  causa é o bootstrap, não os dados: em 17/10 (commit f2cb946) `block_bootstrap_skill`
  passou de reamostragem por dia para blocos móveis de 7 dias (`block_days=7`). O
  documento de 14/10 foi gerado com o antigo. Com `block_days=1` o código de hoje devolve
  (−0,047; −0,000) e com 7 devolve (−0,055; +0,008), o mesmo ponto (−0,023). No "com
  corte" é o mesmo efeito: (+0,046; +0,086) por dia contra (+0,033; +0,093) por blocos.
  O de 7 dias é o correto, porque o erro meteorológico é autocorrelacionado; o
  intervalo antigo era estreito demais. O sem corte de Cacimbas do modelo anterior
  deixou de ser "abaixo do ONS com IC abaixo de 0" e passou a cobrir 0.
- **Horas sem corte: 10.051 (arquivo de 14/10), 10.068 (hoje), 10.075 em
  `curtailment_tournament.md`.** De 10.051 para 10.068: o cache `cut_mw` é vivo
  (`--stage fetch` reanexa o corte dos CSV do ONS) e recebeu o corte de 13/10 (17 horas
  sem dado, que "sem corte" descarta) e revisões de 11 e 12/10 (65 horas). Os 7 de
  diferença para 10.075 vêm de outro script (`curtailment_tournament.py` monta o próprio
  conjunto de linhas); não vêm do `ons_compare.py`.

## Como rodar

```
PYTHONPATH=src:scripts python scripts/ons_compare.py --stage fetch      # cache ONS (histórico desde 2024-10-01: ~20 min na 1ª vez)
PYTHONPATH=src:scripts python scripts/ons_compare.py --stage evaluate   # tabelas do backtest
PYTHONPATH=src:scripts python scripts/ons_compare.py --stage score      # data/forecasts/plants/ons_compare.json
```

Cache: `data/operational/ons_forecast/<usina>.parquet` (hora BRT, `prev_mw`, `prog_mw`,
`cut_mw`). Dois dias não existem no ONS (2025-02-14 e 2025-03-26) e Cacimbas só
aparece nos arquivos a partir de 2024-11-01. `programacao_diaria` não foi usado:
`val_programado` já cobre a programação.

O payload (`ons_compare_payload`, função pura em `scripts/ons_compare.py`) traz, por
usina: `backtest` (período, `modelo_nossa`, `com_corte`/`sem_corte`, `ultimos_90_dias`,
`por_mes`; nos blocos `rmse_mw`, `skill_vs_*` aparecem também `nossa_anterior`,
`skill_vs_nossa_anterior` e `skill_anterior_vs_ons_previsao`; `modelo_anterior` traz o
rótulo), `ao_vivo.janelas` (30/90 dias, com `rotulo` "acumulando N de 30" e `dias_por_modelo`),
`serie_diaria` (últimos 60 dias, `origem` backtest ou ao_vivo, `modelo`, `nossa_gfs_mwh`, `nossa_anterior_mwh`) e
`notas`. `schema_version` 2.
