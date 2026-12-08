# Diagnóstico 2026-10-25: por que a cobertura ao vivo da faixa de 80 % está abaixo do alvo (H112)

**Pós-hoc, descritivo, sem pré-registro, sem veredito, sem p-valor.** Mesmo formato de H64 e H70. Escrito depois de ver o relatório probabilístico de 2026-10-24 (solar 0,641, eólica 0,755, Cacimbas 0,742 no holdout prospectivo, contra 0,800, 0,803 e 0,803 no desenvolvimento). Estende H70 (`solar_live_coverage_diag.md`: só solar, 4 dias) às quatro séries servidas e a todos os dias prospectivos com realizado. Script: `scripts/experiments/live_coverage_diag.py`; testes: `tests/experiments/test_live_coverage_diag.py`.

**Dados.** Logs travados `data/forecasts/D+1_*.parquet` (NE) e `data/forecasts/plants/D+1_*.parquet`, só leitura. Realizado: ONS do cache local (`ons_hourly.parquet` até 2026-10-22 23:00, então NE pontua as emissões 13 a 21/10, 9 dias) e cache das usinas (até 2026-10-23 23:00, emissões 13 a 22/10, 10 dias). Mesma elegibilidade do `eval_report.py`: emissão travada antes da primeira hora-alvo, 24 horas realizadas, solar só com `clearsky_ghi > 0`. Corte do ONS de outubro de 2026: os dois CSVs mensais (`RESTRICAO_COFF_EOLICA_2026_10.csv` e `..._FOTOVOLTAICA_2026_10.csv`, `Last-Modified` 2026-10-24 22:06 GMT) baixados uma vez do bucket do ONS para uma pasta temporária (o arquivo em `data/raw` parava em 12/10); outubros anteriores de `data/processed/ons_curtailment_hourly_{eol,sol}.parquet`; usinas do cache diário `curtailment_daily_<id>.parquet`. O script em si roda com sockets recusados e `NEML_NWP_OFFLINE=1`; nenhuma chamada ao Open-Meteo.

## Resposta curta

- **Defeito de código ou de dados: não.** O replay a partir dos snapshots reproduz a banda servida exatamente (NE, 0 MW nas 7 emissões de 17 a 23/10) ou com diferença de no máximo 7e-6 MW (usinas, 8 emissões). Antes dos snapshots (13 a 16/10), o calibrador refeito sobre os quantis brutos do log dá a mesma cobertura que a servida; as diferenças de banda de 13 e 14/10 vêm da semente reescrita pelo refit de 14/10 (já descrito em H70). Nenhuma linha saiu por `gfs_twin` ou climatologia. O ACI está no estado do fim do backtest (alfa médio 0,21 a 0,25 nos dois momentos).
- **Desvio treino-serviço: não, na média.** Com o NWP ao vivo trocado pelo previous-runs que o treino lê, a q50 muda em média |Δ| 15 MW na solar, 136 MW na eólica, 0,3 MW em Cacimbas e 0,1 MW em Malhadinha. A cobertura reemitida é a mesma na solar (0,769), em Cacimbas (0,681) e em Malhadinha (0,840) e sobe de 0,708 para 0,725 na eólica (2 das 120 horas). O GFS é idêntico, o ICON quase, e o IFS difere pouco. Há uma exceção local: na emissão de 17/10 a eólica muda até 3,2 GW numa hora. Trocar o ONS da emissão pelo de hoje (revisões de até 542 MW na eólica) muda a q50 em média 9 MW (solar) e 30 MW (eólica).
- **Regime: sim, o corte do ONS.** O nível médio do corte nos dias ao vivo é típico de outubro (solar 26 % do potencial contra 26 % na média dos outubros de 2024 a 2026; eólica 16 % contra 20 %). Fora do normal foi a oscilação dele de um dia para o outro. Na solar, o potencial (realizado + corte) ficou 14 a 37 % acima da q50 em **todos** os 9 dias. Os dias "baixos" (alvos 17 e 18/10, realizado 37 e 49 % abaixo da q50) tiveram 47 e 62 % do potencial cortado, e os dias "altos" (alvos 14 a 16/10) quase nenhum corte (1 a 11 %). Por esse dado, o dia 17/10 que H70 atribuiu a nuvem não prevista teve, na verdade, céu aberto e corte forte. Na eólica as falhas são sobretudo acima do q90 (16 %) e nas horas sem corte (cobertura 0,64 contra 0,89 nas horas com corte > 5 %). As sombras de viés não cobrem melhor de forma consistente.
- **Raridade.** Solar: 1,6 % das janelas de 9 dias do backtest têm cobertura ≤ 0,632, em 3 episódios em 21 meses. É raro, mas o backtest já produziu episódios assim. Eólica: 26,5 % das janelas (normal; os outubros do backtest já cobriam só 0,748). Cacimbas: 15,9 % (normal). Malhadinha está acima do alvo (0,838). As três abaixo ao mesmo tempo: 0,48 % das janelas (3 de 630, 2 episódios), contra 0,10 % se fossem independentes. A correlação entre as séries no backtest é de 0,03 a 0,10.

## Tabela por série (holdout prospectivo)

Cobertura de [q10, q90]. "Servida" = a do arquivo travado. "Recalculada" = calibrador de produção refeito sobre semente de hoje + logs (o que o `eval_report.py` chama de entregue). "Bruta" = q10–q90 do modelo antes do conformal.

| série | dias / horas | servida | recalculada (eval_report) | bruta | backtest (desenvolvimento) |
|---|---|---|---|---|---|
| NE solar | 9 / 117 | **0,632** | 0,641 | 0,667 | 0,800 |
| NE eólica | 9 / 216 | **0,759** | 0,755 | 0,685 | 0,803 |
| Cacimbas | 10 / 240 | **0,725** | 0,742 | 0,850 | 0,803 |
| Malhadinha | 10 / 240 | **0,838** | 0,804 | 0,850 | 0,807 |

A diferença entre servida e recalculada vem quase toda das emissões de 13 e 14/10, que leram a semente anterior ao refit. Por exemplo, Malhadinha 14/10: servida 0,917, recalculada 0,667. Da emissão de 15/10 em diante as duas coincidem dia a dia, com uma exceção: Malhadinha 21/10, servida 0,875 contra recalculada 0,833 (uma hora na borda; a banda difere em 1,2 MW; causa provável, não isolada: o recálculo usa na janela o realizado revisado de hoje, e Malhadinha teve revisões de até 15,8 MW).

Por dia (servida; emissão → alvo D+1):

| emissão | solar | eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| 13/10 | 0,538 | 0,833 | 0,625 | 0,750 |
| 14/10 | 0,385 | 0,875 | 0,667 | 0,917 |
| 15/10 | 0,615 | 0,750 | 0,917 | 0,792 |
| 16/10 | 0,308 | 0,833 | 0,958 | 0,875 |
| 17/10 | 0,231 | 0,500 | 0,833 | 0,875 |
| 18/10 | 0,692 | 0,792 | 0,417 | 0,750 |
| 19/10 | 1,000 | 0,458 | 0,833 | 1,000 |
| 20/10 | 0,923 | 0,917 | 0,750 | 0,875 |
| 21/10 | 1,000 | 0,875 | 0,750 | 0,875 |
| 22/10 | — | — | 0,500 | 0,667 |

As falhas se concentram em dias inteiros. A solar teve 4 dias ruins seguidos (14 a 17/10) e depois 4 bons. A eólica teve dois dias isolados (17 e 19/10). Cacimbas, dois (18 e 22/10).

## 1. Defeito

**Replay a partir do snapshot** (`forecast_daily.replay`, `forecast_plants.replay`, saída numa pasta temporária, réplicas das sombras desligadas):

| escopo | emissões | máx. \|Δ\| q10 / q50 / q90 / brutos |
|---|---|---|
| NE (solar e eólica) | 17 a 23/10 (7) | 0 / 0 / 0 / 0 MW |
| usinas (Cacimbas, Malhadinha) | 17 a 24/10 (8) | ≤ 7e-6 MW em todas as colunas |

O `replay` informa "NOT bit for bit" neste Mac nos dois escopos. No NE é só por `clearsky_ghi`: o valor absoluto da diferença é 0, então ela é de representação ou de arredondamento de ponto flutuante. Nas usinas, as diferenças são de 1e-6 MW, um ruído de ponto flutuante entre máquinas (o log não é arredondado). Nenhuma das duas mexe na banda nem na cobertura.

**Antes dos snapshots (13 a 16/10)**, a banda foi refeita pelo calibrador de produção a partir de `raw_q10/q50/raw_q90` do log. O `eval_report` faz isso com a semente de hoje; este script refaz 13 e 14/10 também com a semente de `a773488`:

| série | 15 e 16/10 (semente atual) | 14/10 com `a773488` | 14/10 com a atual | 13/10 (as duas sementes) |
|---|---|---|---|---|
| NE solar | 5,6 e 22 MW | 17,9 MW, cobertura 0,385 = servida | 332 MW, 0,462 | 607 / 707 MW, 0,538 = servida |
| NE eólica | 115 MW | 226 MW, 0,875 = servida | 1 042 MW, 0,875 | 658 / 1 298 MW, 0,833 (`a773488`) = servida |
| Cacimbas | 0,0 e 5,9 MW | — | 12,2 MW | 12,2 MW |
| Malhadinha | 0,5 e 0,4 MW | — | 2,9 MW | 2,9 MW |

A emissão de 13/10 (14:19 BRT) rodou antes do commit `a773488` (17:04 BRT): a semente que ela leu não está no git (igual a H70). A de 14/10 é reproduzida com `a773488`. As usinas não guardam a semente por emissão (`publish_seed` só é chamado para o NE), então suas sementes de 13 e 14/10 não foram refeitas aqui.

**`served_by` e artefatos.** Todas as linhas com a coluna (17/10 em diante, 168 do NE e 192 das usinas) são `primary`. Antes de 17/10 a coluna não existe, mas todos os `model_sha256` dos logs são de artefatos primários (`sol_*`, `eol_*`, `cacimbas_*`, `malhadinha_*`, nenhum `*_gfs`). Linhas com o NWP de uma corrida mais antiga que a que `select_version` escolheria: 12 a 14 de 48 nas emissões de 16, 18 e 22/10 (NE e usinas) e de 24/10 (usinas). O replay as reproduz e elas entram no bloco 2.

**ACI e janela.** O calibrador de produção foi refeito sobre semente + logs e lido no fim do desenvolvimento e depois da última emissão ao vivo:

| série | alfa (mín.–máx.; médio), fim do desenvolvimento | depois do vivo | centro médio da janela de resíduos, fim do desenv. → vivo | resíduo ao vivo médio (y − q50) |
|---|---|---|---|---|
| NE solar | 0,158–0,368; 0,256 | 0,159–0,359; 0,245 | −106 → −173 MW | −478 MW |
| NE eólica | 0,173–0,238; 0,211 | 0,184–0,234; 0,210 | −708 → −629 MW | −501 MW |
| Cacimbas | 0,214–0,249; 0,227 | 0,201–0,241; 0,224 | +1,19 → +1,11 MW | −0,86 MW |
| Malhadinha | 0,190–0,279; 0,240 | 0,182–0,281; 0,241 | +0,12 → +0,05 MW | +0,48 MW |

O calibrador ao vivo é o mesmo objeto do backtest continuado (mesma janela de 60 resíduos por hora, só alvos já observados às D-1 23:00: `models.d1.conformalize`). O alfa não derivou.

## 2. Desvio treino-serviço

Cada emissão com snapshot foi reemitida pelo próprio `replay`, trocando no snapshot decodificado (nunca no arquivo) (a) o NWP ao vivo (Single Runs) pelo previous-runs `data/raw/open_meteo/<modelo>/<sítio>/2026.parquet` que o refit lê, (b) a série do ONS da emissão pela loja de hoje, e (c) as duas coisas. Os conjuntos de pontos que só as sombras usam ficam como gravados.

| série | troca | dias | Δq50 médio | \|Δq50\| médio | \|Δq50\| máx. | cobertura servida → reemitida (horas) | viés y − q50 servido → reemitido |
|---|---|---|---|---|---|---|---|
| NE solar | NWP | 7 | −2,5 MW | 15 MW | 288 MW | 0,769 → 0,769 (65) | −913 → −908 MW |
| NE solar | ONS | 7 | −1,2 | 8,8 | 177 | 0,769 → 0,769 | −913 → −910 |
| NE solar | ambos | 7 | −3,7 | 22 | 312 | 0,769 → 0,785 | −913 → −904 |
| NE eólica | NWP | 7 | −61 | 136 | 3 174 | 0,708 → 0,725 (120) | −171 → −85 |
| NE eólica | ONS | 7 | +1,6 | 30 | 576 | 0,708 → 0,708 | −171 → −173 |
| NE eólica | ambos | 7 | −59 | 156 | 2 896 | 0,708 → 0,725 | −171 → −88 |
| Cacimbas | NWP | 7 | −0,13 | 0,34 | 3,7 | 0,681 → 0,681 (144) | −1,75 → −1,63 |
| Cacimbas | ONS | 8 | +0,002 | 0,006 | 0,04 | 0,681 → 0,681 | −1,75 → −1,75 |
| Malhadinha | NWP | 7 | −0,04 | 0,09 | 0,96 | 0,840 → 0,840 (144) | −0,63 → −0,58 |
| Malhadinha | ONS | 8 | +0,21 | 0,21 | 1,3 | 0,840 → 0,826 | −0,63 → −0,84 |

A emissão de 24/10 das usinas não sai com o NWP trocado: o previous-runs de Malhadinha termina em 2026-10-25 20:00 e a emissão pede até 10-26 00:00. Ela ficou de fora, e nenhuma linha reemitida trocou de modelo (`served_by` igual).

**NWP ao vivo contra previous-runs**, nos sítios e horas que a emissão lê, 15 quadros (7 NE + 8 usinas), por modelo:

| modelo | onda curta, Δ médio por emissão (W/m²) | máx. \|Δ\| | vento 100 m, Δ médio (unidade do cache) | máx. \|Δ\| |
|---|---|---|---|---|
| GFS | 0 (14 de 15), +0,1 | 11 | 0 (14 de 15), +0,3 | 6,9 |
| ICON | 0 (12 de 15), −4,5 a +0,3 | 84 | 0 (12 de 15), −2,5 a +2,2 | 17 |
| IFS | −5,2 a +12,3 | 191 | −0,7 a +0,5 | 12,5 |

A radiação média do período fica em 290 W/m² e o vento médio em 30 (unidade do cache). O IFS ao vivo é outra extração da mesma corrida (H70 já tinha visto isso na solar): difere pouco e sem sinal fixo. A maior variação da eólica é concentrada: emissão de 17/10, |Δq50| médio 386 MW, máximo 3,2 GW às 20 h, com a mesma versão de corrida nos dois lados. Nas outras emissões o |Δq50| médio fica entre 47 e 205 MW. As linhas com corrida mais antiga (6 e 7 por série em 18 e 22/10) passam para a corrida nova no previous-runs, e é por isso que esses dias também mudam.

**ONS da emissão contra o de hoje:** a eólica tem até 288 horas revisadas no histórico, com no máximo 542 MW de diferença, e a solar até 122 horas, no máximo 148 MW. Nas usinas, Malhadinha chega a 15,8 MW e Cacimbas a 0,7 MW. O efeito na q50 está na tabela acima.

## 3. Regime

**Viés da mediana e lado das falhas** (servida):

| série | viés y − q50 | % da média de y | P(y < q50) | acima do q90 | abaixo do q10 | backtest: viés % / acima / abaixo | outubros do backtest: cobertura / viés % |
|---|---|---|---|---|---|---|---|
| NE solar | −478 MW | −9,5 % | 0,59 | 15,4 % | 21,4 % | −1,0 % / 10,2 % / 9,8 % | 0,798 / −1,5 % |
| NE eólica | −501 MW | −4,3 % | 0,63 | 16,2 % | 7,9 % | −4,8 % / 10,0 % / 9,8 % | **0,748** / −5,7 % |
| Cacimbas | −0,86 MW | −1,9 % | 0,49 | 8,7 % | 18,8 % | −1,7 % / 9,7 % / 9,9 % | 0,807 / −3,3 % |
| Malhadinha | +0,48 MW | +3,8 % | 0,32 | 7,1 % | 9,2 % | −2,9 % / 9,5 % / 9,8 % | 0,841 / −7,6 % |

Viés diário da solar (% da média de y), por emissão de 13 a 21/10: +14, +12, +9, −58, −95, −28, −21, −6, −1. Na eólica: −6, −6, −12, −13, −36, +7, +5, −3, +2.

**Corte do ONS** (parcela do potencial cortada por dia-alvo):

| série | média dos dias ao vivo | por dia-alvo, 14 a 22/10 (usinas até 23/10) | outubros 2024 / 2025 / 2026-10-01..12 | parcela dos dias de outubro com corte ≤ a média viva |
|---|---|---|---|---|
| NE solar | 26,5 % | 11, 1, 7, **47**, **62**, 32, 29, 31, 19 % | 14,8 / 34,5 / 32,4 % | 54 % |
| NE eólica | 15,8 % | 7, 1, 5, 25, 35, 13, 19, 21, 17 % | 9,2 / 30,6 / 22,6 % | 38 % |
| Cacimbas | 10,1 % | 1, 0, 0, 16, 23, 14, 5, 9, 12, 22 % | 11,4 / 22,6 / 14,7 % | 38 % |
| Malhadinha | 10,3 % | 1, 0, 0, 15, 17, 8, 9, 23, 11, 19 % | 2,1 / 37,3 / 17,5 % | 43 % |

**Solar: banda servida contra o realizado e contra o potencial** (realizado + corte; o arquivo do corte soma 0,995 da geração da loja nas horas pontuadas, então é a mesma frota):

| | cobertura | abaixo do q10 | acima do q90 | viés % |
|---|---|---|---|---|
| realizado | 0,632 | 21,4 % | 15,4 % | −9,5 % |
| realizado + corte | 0,470 | 4,3 % | 48,7 % | +18,3 % |

Soma diária do potencial sobre a soma da q50, emissões de 13 a 21/10: 1,31, 1,15, 1,18, 1,19, 1,35, 1,14, 1,16, 1,37 e 1,23. A do realizado: 1,17, 1,14, 1,10, 0,63, 0,51, 0,78, 0,82, 0,95 e 0,99. O recurso foi forte em todos os dias. O modelo prevê o realizado com o corte médio embutido, então o que move o realizado para fora da banda, para cima e para baixo, é o corte do dia. A conta da eólica: potencial/q50 de 0,93 a 1,29, e realizado/q50 de 0,73 a 1,07.

**Cobertura por corte do dia-alvo** (pós-hoc: o corte está no realizado e condiciona no resultado):

| série | corte do dia | backtest: dias, cobertura, viés % | vivo: dias, cobertura, viés % |
|---|---|---|---|
| NE solar | < 10 % | 135, 0,802, +6,2 % | 2, 0,500, +10,5 % |
| | 10–25 % | 200, 0,817, +3,5 % | 2, 0,769, +7,6 % |
| | 25–40 % | 192, 0,820, −3,4 % | 3, 0,872, −18,1 % |
| | ≥ 40 % | 119, **0,738**, −22,1 % | 2, **0,269**, −71,7 % |
| NE eólica | < 10 % | 174, 0,809, −7,0 % | 3, 0,819, −7,6 % |
| | 10–25 % | 314, 0,808, −2,9 % | 5, 0,775, +0,1 % |
| | 25–40 % | 143, 0,796, −5,3 % | 1, 0,500, −36,2 % |
| | ≥ 40 % | 15, 0,686, −24,0 % | — |
| Cacimbas | < 10 % | 312, 0,810, +10,0 % | 5, 0,758, +8,0 % |
| | 10–25 % | 169, 0,847, −0,3 % | 5, 0,692, −14,0 % |
| | 25–40 % / ≥ 40 % | 99, 0,785 / 67, 0,691 | — |

Na solar, os dois dias ao vivo com corte ≥ 40 % ficaram muito mais longe da mediana (−72 %) do que o dia típico de corte forte do backtest (−22 %). Na hora a hora da eólica ao vivo, a cobertura é 0,89 nas 102 horas com corte > 5 % e 0,64 nas outras 114. As falhas da eólica estão nas horas sem corte e acima do q90: a janela de resíduos vinha centrada em −630 a −710 MW (um período de corte), e a banda ficou baixa quando o corte afrouxou. Na solar a relação é a inversa: 0,60 nas 70 horas com corte > 5 % contra 0,68 nas outras.

**Sombras de viés nos mesmos dias** (descritivo; comparação formal só no placar e com n ≥ 90):

| sombra | dias / horas | cobertura produção → sombra | viés y − q50 produção → sombra |
|---|---|---|---|
| `ne_bias`, solar | 5 / 65 (emissões 17 a 21/10) | 0,769 → 0,754 | −913 → −690 MW |
| `ne_bias`, eólica | 5 / 120 | 0,708 → 0,725 | −171 → +163 MW |
| `ne_bias_hl`, eólica | 3 / 72 (19 a 21/10) | 0,750 → 0,778 | +247 → +704 MW |

A correção de viés reduz o viés da solar mas não a cobertura. Na eólica ela troca o sinal do viés e ganha 2 horas em 72 a 120. Nada disso é sinal com n de 3 a 5 dias.

## 4. Raridade no backtest

Backtest do calibrador de produção no holdout de desenvolvimento (2025-01-01 a 2026-10-12, o frame do `eval_report.py`; sem trava, já visto). Janelas de n dias consecutivos de emissão, com n = os dias ao vivo da série. Para cada série: agrupamento das falhas por dia (correlação intraclasse, efeito de desenho e n efetivo), e ε = erro-padrão da cobertura com esse n efetivo (aproximação normal; o número empírico de janelas é o que vale).

| série | n dias / horas | cobertura viva | ICC | efeito de desenho | n efetivo | ε | z | janelas ≤ vivo | episódios distintos ≤ vivo | janelas ≤ 0,70 |
|---|---|---|---|---|---|---|---|---|---|---|
| NE solar | 9 / 117 | 0,632 | 0,146 | 2,60 | 45 | 0,060 | −2,8 | **10 de 630 (1,6 %)** | 3 (2025-01-16, 2025-02-12, 2025-12-21) | 51 |
| NE eólica | 9 / 216 | 0,759 | 0,172 | 4,93 | 44 | 0,060 | −0,7 | 167 de 630 (26,5 %) | 24 | 74 |
| Cacimbas | 10 / 240 | 0,725 | 0,126 | 3,89 | 62 | 0,051 | −1,6 | 100 de 629 (15,9 %) | 14 | 54 |
| Malhadinha | 10 / 240 | 0,838 | 0,149 | 4,40 | 55 | 0,053 | +0,6 | 365 de 629 (58 %) | 22 | 81 |

**Conjunta** (solar, eólica e Cacimbas nos 9 dias comuns, emissões de 13 a 21/10, coberturas 0,632, 0,759 e 0,750): 3 de 630 janelas (0,48 %) têm as três ≤ as vivas, em 2 episódios (2025-01-16 e 2025-12-21), contra 0,10 % se as séries fossem independentes. A correlação entre as coberturas de janela de 9 dias vai de 0,03 a 0,10 entre os pares. A coincidência é mais frequente que sob independência, mas fraca, e o caso conjunto é dominado pela raridade da solar.

## Causa mais provável

Na solar, um episódio de corte do ONS com oscilação forte de um dia para o outro, sobre um recurso solar acima da mediana em todos os dias. Os dias sem corte saíram acima da banda, e os dois dias com 47 e 62 % do potencial cortado ficaram muito abaixo dela. O backtest tem episódios desse tamanho (1,6 % das janelas de 9 dias, 3 em 21 meses), e o dia de corte forte é o ponto fraco já conhecido da banda (cobertura de 0,74 no backtest). Este episódio foi mais extremo que o típico. Na eólica e em Cacimbas, a cobertura viva está dentro do que o backtest produz em janelas de 9 a 10 dias, e a eólica cobre abaixo do alvo em todos os outubros do backtest (0,748). Não é defeito de código, não é desvio de NWP ou de ONS entre treino e serviço, e não é estado do calibrador.

O critério de H70 ("dois episódios no primeiro mês seriam sinal") não se aplica limpo. A janela de 9 dias da solar contém o episódio de 4 dias de H70 (13 a 16/10) mais os dois dias de corte, e é um episódio só, não dois.

**Correção a H70:** o alvo 17/10 que H70 explicou como "nuvem não prevista" teve 47 % do potencial solar cortado, e o potencial do dia ficou 19 % acima da q50. H70 não tinha o corte do ONS desses dias.

## O que muda

Nada na produção, nos logs travados, na configuração ou nos workflows. O `docs/results/probabilistic_eval.md` não foi regenerado. Se alguma mudança fizer sentido, ela é hipótese nova com pré-registro, e o candidato natural é a família de corte (H81 `plan_cut_state`, H108 `ne_points_cut`), não a calibração.

Observações fora do escopo (não corrigidas):
- `scripts/eval_report.py`, holdout prospectivo: "cobertura do entregue (conformal)" é a do intervalo refeito com a semente e o ONS de hoje (`conf_lo/conf_hi` de `dense_walk_forward`), não a do arquivo travado (`file_q10/file_q90`). Ela difere da servida nas emissões de 13 e 14/10: solar 0,641 contra 0,632 servida, Cacimbas 0,742 contra 0,725, Malhadinha 0,804 contra 0,838. A seção "Verificações da reprodução" do relatório mostra a diferença, mas a tabela de cobertura não. Correção mínima, se desejada: pontuar a cobertura prospectiva com `file_q10/file_q90` ou citar as duas.
- Fora do runner, o `replay` não sai "bit for bit": no NE só por `clearsky_ghi` (|Δ| = 0), nas usinas por diferenças de 1e-6 MW. Isso impede conferir o bit a bit no Mac. A banda é reproduzida.

## Limitações

- n de 9 a 10 dias, horas correlacionadas (n efetivo de 44 a 62); nada aqui tem poder de veredito.
- O corte condiciona no resultado (o realizado é a geração depois do corte); as tabelas por corte descrevem, não decidem. O CSV de outubro de 2026 é a publicação de 24/10 (o ONS reprocessa meses antigos).
- O previous-runs de 2026 foi baixado em 23 e 24/10, depois das emissões. É o que o próximo refit vai ler, não necessariamente o que o refit de 14/10 leu.
- O backtest é o do `eval_report.py` (holdout de desenvolvimento, já visto, sem trava).
- 13/10 sem semente recuperável; usinas sem semente por emissão.

## Como rodar

```
# os CSVs de 2026-10 do ONS numa pasta (RESTRICAO_COFF_EOLICA_2026_10.csv, RESTRICAO_COFF_FOTOVOLTAICA_2026_10.csv)
PYTHONPATH=src:scripts NEML_NWP_OFFLINE=1 nice -n 15 .venv/bin/python scripts/experiments/live_coverage_diag.py --ons-cut-dir <pasta>
.venv/bin/python -m pytest -q --no-cov tests/experiments/test_live_coverage_diag.py
```

Saída fora do git: `data/processed/live_coverage_diag/diag.json`. Duas execuções completas deram o mesmo JSON em todos os campos comuns (a segunda só acrescentou a cobertura por corte do dia e corrigiu a lista de episódios conjuntos). O tempo de execução não foi medido: são 4 rodadas de 15 replays mais o frame de 4 séries do `eval_report`.
