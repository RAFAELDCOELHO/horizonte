# Diagnóstico 2026-10-19: por que a cobertura solar ao vivo ficou em ~0,52 (seguimento de H64)

**Pós-hoc, sem pré-registro, sem veredito, sem p-valor.** Escrito em 2026-10-19 depois de ver os números de H64 (`docs/results/solar_live_coverage.md`, que não foi alterado) e o placar. Não repete o que H64 já mostrou (capacidade, calibrador de nascer do sol, nuvem por faixa de `kt`, viés do mês, janelas de 4 dias): acrescenta a comparação servido x replay x recalculado, a checagem de NWP ao vivo contra o previous-runs, a revisão do ONS, o estado da semente e do ACI, e a posição dos erros ao vivo na janela de resíduos do calibrador.

O n não mudou: o ONS local vai até 2026-10-17 23:00, então só as emissões 13 a 16/10 (alvos 14 a 17/10) têm realizado. As emissões de 17 e 18/10 ainda não. São 4 dias, 52 horas de sol, correlacionadas dentro do dia.

## Resposta curta

Não achei bug. A banda servida é reproduzida pelo código (replay e recálculo a partir do bruto do log, diferenças de 1 a 72 MW em 3 de 4 dias; no dia 13/10 a semente da emissão não é recuperável). O NWP ao vivo é idêntico ao previous-runs (GFS e ICON) ou muito próximo (IFS, -3 a -17 W/m² em média). O realizado do ONS não mudou desde a primeira publicação (no máximo 8 MW nas horas pontuadas). Horas de noite e borda não entram na métrica nem no backtest. O estado do ACI está no normal (alfa entre 0,18 e 0,23).

O que sobra é o próprio erro: nos 4 dias, o realizado caiu fora da janela de 60 resíduos do calibrador com muito mais frequência do que o esperado (41 % das horas do núcleo acima do P90 da janela, contra 10 % esperado; 14 % acima do máximo da janela, contra ~1,6 %; 25 % abaixo do P10, 10 das 11 horas de núcleo do dia nublado de 17/10). São três dias de céu claro com a produção 8 a 15 % acima da mediana (a janela estava centrada em -1 000 MW ao meio-dia, e a metade superior da banda tinha só +600 a +960 MW) e um dia em que o NWP previu céu aberto e veio nuvem (-30 %). O backtest tem episódios do mesmo tipo: 4 episódios distintos com cobertura de 4 dias <= 0,519 em 21 meses (fev, abr, out e dez de 2025) e 15 com <= 0,60. Um episódio assim no início da operação é raro (1,1 % das janelas de 4 dias, 7 de 640) mas não está fora do que o backtest já produziu.

## Tabela por dia

Cobertura de [q10, q90]. "Sol" = `clearsky_ghi > 0`, 13 h por dia (definição do placar e do backtest). "24 h" inclui a noite, com tolerância de 1 MW (sem ela, y = 0 contra q10 = 9e-6 conta como falha: 16/10 cai de 0,542 para 0,417). "Núcleo" = `clearsky_ghi >= 200` (11 h). "Replay" = reemissão do dia com `forecast_daily.replay` (aproximado: não há snapshot de insumos antes de 17/10; usa ONS e NWP de hoje, o artefato do `model_sha256` do log e a semente da emissão). "Recalculada" = só o calibrador, a partir do `raw_q10/q50/raw_q90` do log, da semente da emissão e dos logs anteriores.

| Alvo (emissão) | horas / sol | servida sol | servida 24 h | servida núcleo | bruta sol | replay sol (dif. máx. banda) | recalculada sol (dif. máx.) |
|---|---|---|---|---|---|---|---|
| 14/10 (13/10) | 24 / 13 | 0,538 (7/13) | 0,708 | 0,455 | 0,538 | 0,538 (550 MW) | 0,538 (607 MW) |
| 15/10 (14/10) | 24 / 13 | 0,538 (7/13) | 0,708 | 0,455 | 0,385 | 0,538 (4 MW) | 0,538 (4 MW) |
| 16/10 (15/10) | 24 / 13 | 0,692 (9/13) | 0,792 | 0,636 | 0,692 | 0,615 (72 MW) | 0,692 (9 MW) |
| 17/10 (16/10) | 24 / 13 | 0,308 (4/13) | 0,542 | 0,182 | 0,385 | 0,308 (18 MW) | 0,308 (1 MW) |
| **Total** | 96 / 52 | **0,519 (27/52)** | 0,688 (66/96) | 0,432 (19/44) | 0,500 | 0,500 (26/52) | 0,519 (27/52) |

Leituras: (i) a recalculada reproduz a servida em 3 dos 4 dias (1 a 9 MW, ruído de revisão do ONS na persistência); no dia 13/10 nem a semente antiga nem a atual dão a banda servida (607 e 707 MW de diferença na borda inferior), e a semente daquela emissão não está no git. A cobertura daquele dia é a mesma (0,538) nos dois casos. (ii) O replay erra uma hora de fronteira em 16/10 (72 MW), por isso 26/52 e não 27/52. (iii) O núcleo cobre menos que o dia todo: tirar as horas de borda piora a cobertura (0,432), não melhora.

## Hipóteses

**(a) Horas de noite ou de borda com GHI ~ 0: não.** A métrica do placar (`evaluation/prospective.py`, "Solar coverage counts daytime hours only") e a do backtest (`operational_d1.score`, `_scored`) usam a mesma máscara `clearsky_ghi > 0`; o backtest tem ~12 h de sol por dia (11,98 em média), o vivo 13. Há 3 horas por dia com y > 1 MW e `clearsky_ghi = 0` (horas 4, 18 e 19; y de 5 a 11 MW, bandas de 0 a 126 MW): ficam fora nos dois lados e valem 12 horas de 96. A cobertura de 24 h é maior que a de sol só pela noite trivial, e mesmo assim fica em 0,688.

**(b) Banda servida diferente da do replay: não, no que é recuperável.** Tabela acima. O replay e o recálculo usam as mesmas funções do serviço (`issue_tech`, `conformalize`); diferenças de 1 a 72 MW em 3 dos 4 dias. Dia 13/10: 550 a 707 MW, semente não recuperável (ver (e)).

**(c) NWP ao vivo contra previous-runs: não.** Radiação de onda curta nos 3 sítios solares, horas 7 a 16, na versão (`previous_day1/2`) que `select_version` escolhe, Single Runs (o que a emissão leu) contra Previous Runs (o que o treino e o backtest leem), buscados hoje:

| Modelo | 13/10 | 14/10 | 15/10 | 16/10 (emissão) |
|---|---|---|---|---|
| GFS, viés vivo - previous (W/m²; dif. máx.) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| ICON | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| IFS | +0,03 (4) | -3,1 (45) | -6,3 (76) | -17,1 (185) |

Radiação média 590 a 760 W/m² nesses dias, então o IFS difere até 2,5 % em média. O erro de nível não vem da fonte de NWP. O regime (três dias claros e um nublado) está em H64 M3 e não é repetido aqui.

**(d) Realizado do ONS revisado ou cortado: não.** Realizado da primeira publicação (loja do primeiro commit que contém o dia) contra o de hoje, horas pontuadas: 14/10 e 15/10, 16 horas com mudança, máx. 5,2 e 7,7 MW; 16/10 e 17/10, nenhuma. A cobertura é idêntica nos dois (0,538, 0,538, 0,692, 0,308). A maior revisão do período é um ponto de 160 MW em 12/10 16:00 (o resto de 12 e 13/10 muda no máximo 13 MW; insumo de `same_hour_d1`, aparece na coluna `persistence` do replay), 0,12 a 0,30 % da energia, sem efeito na banda além dos 72 MW. O corte entra no realizado do ONS por construção (H64 e `ons_potential_ne.md`); não há como separá-lo aqui.

**(e) Semente do calibrador e ACI: não explicam.**
- O refit de 14/10 21:19 reescreveu a semente (`calib_seed_sol.parquet`): 17 784 linhas viraram 17 622, e 10 837 mudaram o `q0.5` em mais de 1 MW (máx. 1 910 MW; a última emissão alterada é 11/10, ou seja, a semente toda foi regenerada com o artefato novo). As emissões de 13 e 14/10 leram a antiga, as de 15 e 16/10 a atual: a recalculada só reproduz 14/10 com a antiga (4 MW; com a atual, 332 MW) e 15 e 16/10 com a atual (9 e 1 MW; com a antiga, 337 e 330 MW). Trocar a semente nos quatro dias muda a cobertura por dia (15/10: 0,615 contra 0,692; 16/10: 0,385 contra 0,308) mas o total é 27/52 = 0,519 nos dois casos.
- ACI: alfa por hora (horas 7 a 16) entre 0,189 e 0,224 (13 e 14/10) e 0,176 e 0,231 (15 e 16/10), para um nominal de 0,20 com `gamma = 0,005`. Sem deriva.
- Janela de resíduos ao meio-dia (60 valores, `y - q50`, MW): média -1 105, -1 105, -1 025 e -964 nas quatro emissões; P95 +953, +953, +964 e +1 020; média dos últimos 10 resíduos -1 115, -1 115, -925 e -674. Desvios de offset servidos: inferior -3 000 a -3 088 MW, superior +599, +599, +753 e +963 MW. A janela vinha de um período em que o modelo superestimou (viés de outubro de 2026 até o dia 11: -11,9 % em H64 M4), então a metade superior da banda era fina.

## Onde o erro cai em relação à janela (novo)

Posição de cada resíduo ao vivo (`y - q50`) na janela de 60 resíduos da mesma hora no momento da emissão (PIT da janela), horas de núcleo 7 a 16, n = 44:

| | acima do P90 da janela | acima do máximo da janela | abaixo do P10 | abaixo do mínimo |
|---|---|---|---|---|
| Esperado se calibrado | 10 % | ~1,6 % | 10 % | ~1,6 % |
| Observado (44 h) | **40,9 %** | **13,6 %** | 25,0 % | 9,1 % |
| 14/10 / 15/10 / 16/10 | 55 % / 55 % / 55 % | | 0 / 9 / 0 % | |
| 17/10 | 0 % | | **91 %** | |

Os desvios são nos dois sentidos e cada um está concentrado em dias inteiros (3 dias acima, 1 dia abaixo), e em 14 % das horas o resíduo passou do máximo de toda a janela de 60 dias. Ao meio-dia: resíduo +2 024 MW em 14/10 (y 9 666, q50 7 642), +1 433 em 15/10, +1 263 em 16/10 e -4 221 em 17/10 (y 3 659, q50 7 880), contra um offset superior servido de +600 a +960 MW.

## O quanto isso é raro, olhando o backtest

Backtest do calibrador de produção (2025-01-01 a 2026-10-11, o mesmo de H64; sem trava, a escolha do modelo viu esse período):

- Agrupamento por dia: 7 738 horas de sol em 646 dias, correlação intraclasse da falha 0,146, efeito de desenho 2,60. As 52 horas ao vivo valem cerca de **20 horas independentes**; erro-padrão da cobertura de 4 dias 0,090; 0,519 fica 3,1 desvios abaixo de 0,80 (aproximação normal, a distribuição é assimétrica: o número empírico abaixo é o que vale). O resíduo diário tem autocorrelação de lag 1 de +0,35 (os erros persistem de um dia para o outro).
- Janelas de 4 dias consecutivos: 7 de 640 (1,1 %) têm cobertura <= 0,519; elas formam **4 episódios distintos** (início em 2025-02-13, 2025-04-02, 2025-10-11 e 2025-12-26). Com <= 0,60: 15 episódios (2025-01-01, 01-21, 01-30, 02-13, 04-02, 07-04, 09-03, 09-19, 10-09, 12-25; 2026-01-18, 06-12, 07-05, 07-22, 09-01). Taxa de ~0,19 episódio <= 0,52 por mês: a chance de ver outro nos próximos 30 dias é de ~17 %.
- Os episódios do backtest têm as duas assinaturas do vivo. Dias seguidos de produção cheia com resíduo positivo de 10 a 28 % (fev 2025, out 2025, dez 2025: cobertura 0,44 a 0,58; jun 2026: três dos quatro dias com `y/env` de 1,04 a 1,13) e dias em que o céu previsto aberto virou nuvem (abr 2025: resíduos -0,35 e -0,27 do envelope). O vivo juntou as duas dentro de 4 dias.
- Cobertura por produção do dia, no backtest (post hoc, condiciona em `y`; núcleo): dias com `y/env` > 0,95 (57 dias) cobrem 0,704; de 0,90 a 0,95 (49 dias), 0,773; de 0,80 a 0,90, 0,851; abaixo de 0,50 (58 dias), 0,702. Ou seja, mesmo no backtest a cobertura é mais baixa nos extremos de produção; ao vivo os 3 dias cheios deram 0,455, 0,455 e 0,636 no núcleo.

## Causa mais provável

Um episódio curto de erro grande e persistente, do tipo que o backtest já produz (cerca de um a cada 5 meses para esse nível de cobertura), e não um defeito de código ou de dados: 3 dias de produção cheia com o realizado 8 a 15 % acima da mediana, numa janela de resíduos centrada em -1 000 MW (metade superior da banda fina por construção do calibrador de resíduos com sinal), seguidos de 1 dia em que o NWP previu céu aberto e veio nuvem (resíduo -30 % do envelope, 9 das 13 horas de sol abaixo do q10). Com 4 dias e efeito de desenho 2,6, o n efetivo é ~20 horas.

Não separado aqui, por falta de dado: se o nível dos três dias claros tem componente real (capacidade nova depois de 28/08 que o cadastro ANEEL não mostra, corte menor) ou é só tempo; o pico de 10 436 MW em 15/10 é 6,6 % acima do recorde anterior de 9 788 MW (23/09) e no dia seguinte caiu para 9 078 MW, o que sugere pico de um dia e não mudança de nível.

## O que muda

Nenhuma mudança de código, de log travado ou de produção. Nada foi editado fora de `docs/results/solar_live_coverage_diag.md`, `scripts/experiments/solar_live_coverage_diag.py` e `tests/experiments/test_solar_live_coverage_diag.py`.

Observação fora do escopo (não corrigida): `forecast_daily.replay` falha com `KeyError: 'served_by'` nos logs de 13 a 16/10, porque a coluna só existe a partir de 17/10 (`rows["served_by"] == LAST_RESORT`, em `scripts/forecast_daily.py`), apesar de o docstring prometer replay aproximado de log antigo. O script deste diagnóstico contorna copiando os logs para um diretório temporário com `served_by = "primary"`; os logs travados não são tocados. Correção possível: `"served_by" not in rows or not (rows["served_by"] == LAST_RESORT).all()`, com teste.

Para acompanhar: o placar só vale a partir de 30 emissões; até lá, a cobertura de janelas de 4 dias abaixo de 0,52 deve aparecer em ~17 % dos meses. Dois episódios no primeiro mês seriam sinal.

## Limitações

- n = 4 dias; horas correlacionadas; nada aqui tem poder de veredito.
- Replay aproximado (ONS e NWP de hoje, sem snapshot de insumos); só a emissão 13/10 não é reproduzível na semente. O replay é de GFS, IFS e ICON como o serviço, mas a comparação de NWP foi feita com os mesmos três modelos só nos 3 sítios solares, horas 7 a 16.
- O backtest é o mesmo de H64 (sem trava, calibrador de produção refeito sobre os quantis brutos em cache). A taxa de episódios (~1 a cada 5 meses) vem de 21 meses e 4 episódios.
- A tabela de cobertura por produção do dia condiciona em `y` (post hoc); é descrição, não regra de decisão.
- O PIT da janela usa a janela do calibrador no fim da reconstrução (inclui os resíduos observados até D-1 23:00 da emissão), igual ao que a emissão usou.

## Como rodar

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/solar_live_coverage_diag.py             # offline
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/solar_live_coverage_diag.py --network   # + replay e NWP (~5 min)
.venv/bin/python -m pytest -q --no-cov tests/experiments/test_solar_live_coverage_diag.py
```

Saída fora do git: `data/processed/solar_live_coverage/diag.json` (números do modo `--network` usados acima). A semente antiga vem de `git show a773488:data/operational/calib_seed_sol.parquet`, a revisão do ONS de `git show <commit>:data/operational/ons_hourly.parquet`.
