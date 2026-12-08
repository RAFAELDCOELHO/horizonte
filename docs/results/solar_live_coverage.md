# Por que a cobertura da solar do NE ficou abaixo de 80 % ao vivo (H64)

## Pré-registro

Escrito e congelado em 2026-10-18 **antes** de qualquer decomposição. O que já tinha sido visto antes do congelamento: o placar `data/forecasts/scoreboard.md` (solar NE, 4 emissões pontuadas, 96 h: cobertura q10-q90 **0,519**, largura 0,311 da referência de 8 000 MW), o relato do briefing (bin 0,9-1,0 do PIT em 0,385, ou seja, o realizado ficou ACIMA da faixa; pico realizado de ~9,8 GW), o máximo do `q50` por emissão (6,3 a 8,3 GW) e que o `scale` de treino do modelo na emissão de 2026-10-11 é 9 788 MW. Nenhum número de cobertura por hora, por dia, bruto-contra-calibrado, ou do backtest foi visto. A hora e o sha256 do texto desta seção estão em "Processo". Hipótese H64 do `docs/results/hypothesis_ledger.md` (linha entregue ao Tier 1; este estudo não edita o ledger). **Descritivo, sem veredito, sem família de testes, sem p-valor**: o n ao vivo é de 4 dias, 48 horas de sol, autocorrelacionadas.

### Pergunta

O realizado solar ficou acima do q90 em boa parte das horas de sol nos dias ao vivo. Qual das quatro explicações candidatas é compatível com o que se vê, olhando só os logs travados, o realizado do ONS e os caches locais (sem Open-Meteo, sem refit)?

1. **(a) Capacidade.** A capacidade instalada cresceu mais do que o modelo aprendeu (`scale` de 9,8 GW é o máximo móvel de 365 dias; a capacidade ANEEL do NE já passa de 12 GW).
2. **(b) Calibrador.** O intervalo calibrado (`mondrian_median_aci_sunrise`, janela de 60 por hora, ACI) estreita demais ou erra nas horas de nascer/pôr do sol.
3. **(c) Nuvem.** A nuvem prevista foi mais pessimista que a real.
4. **(d) Viés do mês.** Outubro tem viés próprio (a mediana fica abaixo do realizado em outubro) e 4 dias seguidos de cobertura baixa não são raros no backtest.

### Dados e definições (fixadas)

- **Ao vivo:** `data/forecasts/D+1_*.parquet`, `tech == "sol"`, emissões **2026-10-13..16** (alvos 14 a 17/10; as emissões de 17 e 18/10 não têm realizado completo). Colunas usadas: `q10`, `q50`, `q90`, `raw_q10`, `raw_q90`, `clearsky_ghi`, `calibrator`, `target_time`. Realizado: `data/operational/ons_hourly.parquet`, `ne_sol` (MW). A emissão de 13/10 usou o calibrador `mondrian_median_aci` (sem o ajuste de nascer do sol); as de 14 a 16, `mondrian_median_aci_sunrise`.
- **Backtest:** `data/processed/operational_d1_preds_sol_b_mnwp.parquet` (quantis brutos `q0.1`, `q0.5`, `q0.9` em MW, `y`, `scale`, `clearsky_ghi`, emissões 2024-10-01 a 2026-10-11). O intervalo calibrado é refeito com `models.d1.conformalize` e `operational_d1.make_calibrator("mondrian_median_aci_sunrise")` (o de produção; escores só de alvos já observados). Pontuado de 2025-01-01 (o ano de 2024 aquece o calibrador). É backtest sem trava; a escolha do modelo viu esse período.
- **Hora de dia** = `clearsky_ghi > 0` (a definição do placar). **Núcleo** = `clearsky_ghi >= 200` W/m² (usado nas razões, onde nascer e pôr do sol distorcem). **Coberto** = `q10 <= y <= q90`.
- **Envelope** (`env`) de uma hora do dia numa emissão D = percentil 95 do `ne_sol` dessa mesma hora do dia nos 60 dias que terminam em D-1 23:00. `kt_real = y / env`, `kt_q50 = q50 / env` (índices de potência, comparáveis entre períodos porque o envelope acompanha a capacidade).
- **Capacidade ANEEL** = `data/operational/aneel_siga_ne.parquet`, coluna `SOL`, valor vigente por data (último valor conhecido; depois de 2026-08-28 o último valor se estende, 12 147 MW).
- **NWP** = `data/operational/nwp_cache/{gfs_global,ecmwf_ifs025,icon_global}/sidx_{n,c,s}/AAAA-MM.parquet`, coluna `shortwave_radiation_previous_day1` (a previsão do dia anterior ao alvo, a mesma natureza do que o modelo viu), média dos 9 (modelo x ponto). `kt_nwp = rad_media / clearsky_ghi` no núcleo. Fora do ar quando faltar arquivo.

### Medidas (todas descritivas)

**M0, anatomia.** No ao vivo e por dia de alvo, horas de sol: cobertura, parcela acima do q90, parcela abaixo do q10, viés `y - q50` em MW e em % da média de `y`, `max(y)` contra o `scale` (9 788) e contra o 8 000 do placar, `max(q90)`. Cobertura por bloco de horas: nascer/pôr (horas 5, 6, 17, 18), núcleo (8 a 15), borda (7, 16).

**M1, capacidade (a).** `cap_viva` = capacidade ANEEL no dia do alvo; `cap_60` e `cap_365` = capacidade média nos 60 e 365 dias antes da emissão. Contrafactual: `y_adj = y * cap_ref / cap_viva` (o realizado que teria vindo se a frota fosse a de referência) e a cobertura de `y_adj` em `[q10, q90]`, com `cap_ref = cap_60` (primária) e `cap_365` (cota superior, generosa). Leitura: a capacidade é **compatível** se a cobertura contrafactual primária sobe pelo menos **0,15** sobre a observada; senão, pouco compatível. Observação já declarada: o realizado do ONS inclui o corte e o pico da frota (9,8 GW) é bem menor que a capacidade ANEEL (12,1 GW), então fator de capacidade e capacidade não são a mesma coisa.

**M2, calibrador (b).** (i) Cobertura do intervalo bruto `[raw_q10, raw_q90]` contra a do calibrado, ao vivo. (ii) Parcela das falhas (fora de `[q10, q90]`) nas horas de nascer/pôr, no ao vivo. (iii) Cobertura das emissões 14 a 16 (sunrise) contra a da 13 (sem sunrise). (iv) Cobertura por bloco de horas no **backtest** com o calibrador de produção (2025-01-01 a 2026-10-11), para dizer se o ao vivo cai no mesmo bloco que o backtest já mostrava. Leitura: o calibrador é **compatível** se o bruto cobre pelo menos **0,05** mais que o calibrado ao vivo (a calibração estreita) ou se mais da metade das falhas está nas horas de nascer/pôr; senão, o calibrador não é onde está a falha.

**M3, nuvem (c).** No núcleo, por dia: média de `kt_real`, `kt_q50` e `kt_nwp`; `d = kt_real - kt_nwp` por dia. A posição de cada `d` ao vivo (percentil) na distribuição de `d` de todos os dias do backtest (2025-01-01 a 2026-10-11) e dos dias de set a nov do backtest. Por faixa de `kt_q50` (< 0,40; 0,40 a 0,75; >= 0,75): horas, parcela acima do q90 e viés em MW. Leitura: a nuvem é **compatível** se o falho se concentra em `kt_q50 < 0,75` (o modelo previu nuvem que não veio) e o `d` ao vivo fica fora de [P10, P90] do backtest; se o falho se concentra em `kt_q50 >= 0,75` (o modelo já previa céu aberto e o realizado passou do teto), a nuvem **não** é o mecanismo e o problema é o nível.

**M4, viés do mês (d).** No backtest com o calibrador de produção, por mês-calendário (2025-01 a 2026-10): cobertura, parcela acima, viés `y - q50` em % da média de `y`, nº de dias. Outubro de 2025 e 1-11 de outubro de 2026 (isto é, as emissões do próprio mês antes do ao vivo) em destaque. Distribuição da cobertura em **janelas de 4 emissões consecutivas** do backtest (todas as janelas; e as com emissão em set a nov) e a posição da cobertura ao vivo (0,519 recalculada aqui) nela: parcela das janelas com cobertura menor ou igual. Leitura: o viés do mês é **compatível** se a cobertura de out/2025 e de 1-11/out/2026 já está abaixo de 0,70 com viés positivo de `y - q50`; "4 dias baixos são raros" se menos de 5 % das janelas de 4 emissões têm cobertura <= à ao vivo.

### Limitações declaradas antes do resultado

- **n = 4 dias** de alvo (48 horas de sol, correlacionadas dentro do dia). Nada aqui tem poder de veredito; as faixas e limiares acima são só para ler as tabelas.
- **Sem observação de nuvem.** `kt_real` vem do próprio realizado (potência), não de satélite; qualquer queda de produção por corte, indisponibilidade ou sujeira entra como "nuvem". O realizado do ONS inclui o corte (ver `ons_potential_ne.md`).
- **`kt_nwp` e `kt_real` não estão na mesma escala** (irradiância contra potência com teto); só a posição de `d` na distribuição do backtest é lida, nunca o nível.
- **Capacidade ANEEL é cadastro**, com datas esparsas e sem fotovoltaica distribuída; o ONS despachado é um subconjunto. O contrafactual é um exercício de ordem de grandeza.
- **Backtest sem trava**: o calibrador é o de produção refeito sobre os quantis brutos em cache; não reproduz linha a linha o que o ao vivo emitiu (o ao vivo traz a calibração do dia). O 2024 aquece o calibrador.
- **Quatro explicações não são exclusivas**; o estudo não as separa por regressão.

### Como rodar

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/solar_live_coverage.py
.venv/bin/python -m pytest -q --no-cov tests/experiments/test_solar_live_coverage.py
```

O congelamento é a extração `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/solar_live_coverage.md | shasum -a 256` (da linha "## Pré-registro" até antes de "## Resultado").

## Resultado

Calculado depois do congelamento (ver "Processo"). Todos os números: `data/processed/solar_live_coverage/results.json` (fora do git), de `scripts/experiments/solar_live_coverage.py`. Ao vivo: emissões **13, 14, 15 e 16/10** (alvos 14 a 17/10; são 4, não 5: as de 17 e 18/10 não têm realizado), **52 horas de sol**. Descritivo, sem veredito.

### M0, anatomia

Cobertura **0,519** (reproduz o placar), acima do q90 0,288, abaixo do q10 0,192. O pooled esconde dois regimes:

| Alvo | horas | cobertura | acima | abaixo | viés `y - q50` (MW; %) | `max(y)` | `max(q90)` |
|---|---|---|---|---|---|---|---|
| 14/10 | 13 | 0,538 | 0,462 | 0 | +953 (+14,2 %) | 9 666 | 9 189 |
| 15/10 | 13 | 0,538 | 0,385 | 0,077 | +842 (+12,2 %) | 10 436 | 9 477 |
| 16/10 | 13 | 0,692 | 0,308 | 0 | +537 (+8,4 %) | 9 079 | 9 182 |
| 17/10 | 13 | 0,308 | 0 | **0,692** | **-2 170 (-61,5 %)** | 5 279 | 9 194 |

Em três dias o realizado passou do q90 (a mediana ficou 8 a 14 % abaixo), e no quarto, nublado, ficou **abaixo** do q10 em 9 de 13 horas. O viés pooled (+41 MW, +0,7 %) é a soma de +8 a +14 % em três dias com -61 % em um. Pico de 10 436 MW em 15/10 = **1,066 x o `scale`** do modelo (9 788 MW); o maior q90 foi 0,968 x `scale`. **Post hoc** (fora da lista pré-registrada): 3 horas ao vivo (5,8 %) têm `y > scale`, todas fora da faixa; no backtest são 11 horas (0,14 %), nenhuma coberta. O teto do `scale` explica no máximo 3 das 25 falhas.

### M1, capacidade (a)

A capacidade ANEEL do NE solar está parada em **12 147 MW desde 2026-08-28** (último valor do cadastro, snapshot de 2026-10-01): `cap_viva = cap_60 = 12 147`, razão 1,00 e cobertura contrafactual **0,519** (sem mudança). Cota superior com `cap_365` (média 11 419 MW, razão 0,940): cobertura contrafactual **0,596**, +0,077, abaixo do limiar pré-registrado de +0,15. **Pouco compatível pela regra**, com a ressalva de que o cadastro não enxerga o que entrou depois de 28/08 nem a diferença entre capacidade e a frota despachada do ONS: a hipótese não é refutada, só não é visível nos dados locais.

### M2, calibrador (b)

Intervalo bruto `[raw_q10, raw_q90]` cobre **0,500**; o calibrado, 0,519 (a calibração alarga um pouco, não estreita). Das 25 falhas, **22 estão no núcleo (8 a 15 h)**, 2 na borda (7, 16) e 1 no nascer/pôr (5, 6, 17, 18). Cobertura ao vivo por bloco: núcleo **0,313**, borda 0,750, nascer/pôr 0,917; no backtest com o calibrador de produção: 0,798, 0,802, 0,803. Por emissão: 13/10 (sem sunrise) 0,538; 14/10 0,538; 15/10 0,692; 16/10 0,308 (sunrise: 0,513 contra 0,538). **Não compatível pela regra**: o bruto não cobre 0,05 a mais e só 1 de 25 falhas é de nascer/pôr. O ajuste de nascer do sol não é onde a falha está.

### M3, nuvem (c)

| Alvo | `kt_real` | `kt_q50` | `kt_nwp` | `d = kt_real - kt_nwp` | posição de `d` no backtest (todo; set a nov) |
|---|---|---|---|---|---|
| 14/10 | 1,051 | 0,896 | 0,954 | +0,097 | P87; P93 |
| 15/10 | 1,074 | 0,949 | 0,914 | +0,160 | P96; P98 |
| 16/10 | 0,988 | 0,907 | 0,869 | +0,119 | P91; P96 |
| 17/10 | 0,552 | 0,854 | 0,865 | -0,313 | P11; P18 |

`d` no backtest (646 dias): P10 -0,319, mediana -0,079, P90 +0,112. Nos três primeiros dias a potência real foi **acima do envelope de 60 dias** (`kt_real` > 1) e `d` caiu no topo da distribuição (P87 a P98): o índice de irradiância previsto pelo NWP ficou abaixo do que a produção mostra. No dia 17 o NWP e o modelo previam céu aberto (`kt_nwp` 0,87, `kt_q50` 0,85) e a produção veio a 0,55. Por faixa de `kt_q50` (44 horas de núcleo com todas as colunas): **42 horas são "alto" (>= 0,75)**, com acima 0,357, abaixo 0,238, viés +65 MW; 2 são "médio"; nenhuma "baixo". **Não compatível pela regra** (o falho está onde o modelo já previa céu aberto, não onde previu nuvem). Os dois erros de nuvem existem e vão em sentidos opostos: o que o resultado mostra é um erro de nível nos dias claros (a produção real acima do que o modelo e o envelope esperam) e um erro de nebulosidade no dia 17.

### M4, viés do mês (d)

Cobertura mensal do backtest com o calibrador de produção: 0,72 a 0,875, mediana ~0,80. Outubro de 2025: **0,784**, acima 0,144, viés `y - q50` **+3,2 %** (n = 31 dias). Emissões 1 a 11/10/2026 (antes do ao vivo): **0,818**, acima 0,035, viés **-11,9 %** (a mediana ficou ACIMA do realizado; 143 horas). **Não compatível pela regra** (cobertura >= 0,70 nos dois, e o viés de 2026 tem o sinal oposto). Janelas de 4 emissões consecutivas do backtest (640): mediana 0,813, P5 0,604; a parcela com cobertura <= 0,519 é **1,1 %** (0,8 % de 129 janelas em set a nov). **4 dias tão baixos são raros** no backtest (< 5 %).

### Leitura de conjunto (sem veredito)

Nenhuma das quatro explicações passa o limiar fixado antes. O que as tabelas mostram: a cobertura de 0,52 junta (1) três dias de céu claro em que a produção ficou 8 a 14 % acima da mediana do modelo no núcleo do dia, nível acima do envelope de 60 dias e, em 15/10, acima do `scale` do modelo, e (2) um dia nublado em que a produção ficou 61 % abaixo. O calibrador de nascer do sol e o viés de outubro não estão envolvidos; a capacidade do cadastro não mudou (pode ter mudado fora dele). O ponto (1) é um erro de **nível em dia claro**; o ponto (2), um erro de nebulosidade. Com 4 dias, nada separa nível real (capacidade nova, recorde sazonal de irradiância) de acaso.

### Para o ledger (H64)

Linha pronta no relatório do sonnet-lead (o ledger não foi editado neste estudo).

## Processo

| Etapa | Hora | Fato |
|---|---|---|
| congelamento | 2026-10-18 22:10:11 UTC | texto da seção "Pré-registro", sha256 `359201b9bfcde426fea68ae6eb8cef77a05bb117cab600fabe06e55b737030b2`, antes de qualquer decomposição e de escrever o código |
| código e testes | depois das 22:10 UTC | `tests/experiments/test_solar_live_coverage.py` escrito antes do script (TDD); 11 testes |
| cálculo | depois das 22:10 UTC | `scripts/experiments/solar_live_coverage.py`; nenhum texto da seção "Pré-registro" mudou (reconferir com o `awk` de "Como rodar") |

Fora da lista pré-registrada, declarado: as linhas "teto do `scale`" de M0 (post hoc, depois de ver `max(y)` contra `max(q90)`). O resto segue o texto congelado. Desvio de processo, o mesmo de H53 a H61: o ledger pede o commit do critério antes do resultado; esta tarefa não podia commitar; a ordem fica provada só pelo sha256 e pela hora. O Tier 1 deve commitar o ledger, este doc, o script e o teste juntos.

Arquivos: `scripts/experiments/solar_live_coverage.py`, `tests/experiments/test_solar_live_coverage.py`, `docs/results/solar_live_coverage.md`. Saída fora do git: `data/processed/solar_live_coverage/results.json`.
