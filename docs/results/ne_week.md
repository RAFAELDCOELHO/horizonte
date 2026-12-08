# Semana do NE agregado (D+2..D+6), eólica e solar, como produto separado da D+1 (H125)

## Pré-registro

Escrito em 2026-11-03 (BRT) **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento leu-se só código e documentos: `scripts/plants_week.py` e `docs/results/plants_week.md` (a semana das usinas, **com o resultado**), `src/data/operational.py` (`build_d1_frame`, `_add_nwp`), `src/data/sources/open_meteo.py` (`select_version`, `WEEK_VERSIONS`), `scripts/operational_d1.py`, `src/models/d1.py` e `src/evaluation/significance.py`. A única execução foi uma checagem de viabilidade dos dados, sem modelo nem métrica: os quadros do NE de D+1 a D+6 montam com o cache semanal (abaixo), a parte das horas observadas com buraco de NWP fica entre 0,58 % e 0,92 % por antecedência e a geração do NE em `data/raw/ons/` vai até 2026-10-12 23:00. Nenhum modelo foi ajustado e nenhum número de nenhum braço existe.

O estudo tem uma só parte, retrospectiva, no período de desenvolvimento (emissões 2025-01-01..2026-10-12, `config/eval_protocol.toml` v3, `holdout.development.usable_for_promotion = false`). Não é promoção: não troca nenhum modelo servido. A pergunta é se um produto **novo**, separado da D+1, tem valor contra o que o usuário faria sem ele. O rótulo máximo é "produto candidato", e o código de emissão só é escrito se o portão abaixo valer. Colocar o produto no agendamento (workflow) depende do OK do autor.

### Restrição de dados, declarada antes

As versões `_previous_day3..7` do Open-Meteo (as que a semana precisa) estão no Mac **só** no cache semanal das usinas (`data/raw/open_meteo/<modelo>_week/{cacimbas,malhadinha}/`), um ponto no norte do Ceará (as duas usinas ficam a cerca de 10 km uma da outra). Os cinco sítios do NE (`NE_LOCATIONS`) só têm as versões 1 e 2; os ensembles locais (IFS ENS, GEFS) só têm antecedências de 24 a 54 h. Buscar as versões 3..7 nos sítios do NE exige rede, o que está proibido no Mac (a cota do Open-Meteo é a dos runners). Por isso **o braço com tempo usa um único ponto**, o da Cacimbas, como indicador do tempo de todo o NE. Isso é uma limitação conhecida: o resultado mede "a semana do NE com o tempo de um ponto", um limite inferior do que os sítios do NE dariam. Uma vantagem prática: a emissão diária da semana das usinas já busca esse ponto ao vivo (GFS de D+2 a D+6; IFS onde `nwp_variants.json` o pede, hoje D+2 a D+4), então um produto com ele acrescenta no máximo a busca do IFS de D+5 e D+6 nesse ponto.

### Hipótese

**H125:** para a eólica e para a solar do NE agregado, a energia diária prevista para D+k (k = 2..6), emitida em D às 13:00 BRT, erra menos (RMSE da energia diária) do que as três referências que o usuário teria sem o produto: a persistência de ontem, a média dos últimos 7 dias e a climatologia escalada.

### Séries e alvo

`ne_eol` e `ne_sol` (geração horária do ONS em MW, `operational_d1.load_generation`). Emissão em D às 13:00 BRT; medições só até D−1 23:00; alvo = as 24 horas do dia D+k (00 a 23 h, UTC−3). A unidade pontuada é a **energia do dia** (MWh, soma das 24 horas), como na semana das usinas. Dias com menos de 24 horas de `y` ou de q50 ficam fora.

### Braços

| braço | o que é |
|---|---|
| **W** (candidato) | LightGBM quantílico de produção (`models.d1.D1QuantileModel`, parâmetros da D+1 sem ajuste), um modelo por série e por k, sobre `build_d1_frame(..., lead_days=k)` com as `BASE_FEATURES` da D+1 mais o NWP do ponto `cacimbas` de **GFS e ECMWF IFS** (cache semanal, versões `(k, k+1)` por `select_version`, regra de 8 h; buraco da versão escolhida cai na versão seguinte, como na D+1). O ICON fica de fora em todos os k porque a versão 7 dele é nula no arquivo (k = 6 não teria par); a regra é de disponibilidade, não de ajuste. Treino desde `NWP_TRAIN_START` (2024-03-01), refit mensal com o corte de observação do primeiro dia de emissão do mês (`operational_d1.walk_forward`), aquecimento desde `WARMUP_START`. Energia do dia = soma das 24 horas do q0.5 cru. |
| **B0** (descritivo) | o mesmo modelo, as mesmas linhas, só as `BASE_FEATURES` (sem NWP): mede quanto o ponto de tempo acrescenta. Não entra no portão. |
| **P1** (referência) | persistência: a energia do dia D−1 (soma de `same_hour_d1`), o último dia completo conhecido na emissão. |
| **P7** (referência) | a média da energia dos dias D−7..D−1 (só com os 7 dias completos; senão a linha sai das comparações com P7). |
| **C** (referência) | `models.d1.ClimatologyD1` (média de y/escala por hora e mês, vezes a escala do dia de emissão), ajustada nos alvos anteriores a 2025-01-01 e somada no dia, a mesma da semana das usinas. |

Linhas com buraco de NWP em W saem de **todos** os braços (as mesmas linhas em todas as comparações); se a parte passar de 3 % das horas observadas (`MAX_DROPPED_SHARE`), o script falha. O k = 1 roda pelo mesmo caminho só como descritivo (custo de usar um ponto em vez dos sítios do NE), fora do portão.

### Período pontuado e métricas

Dias de emissão de 2025-01-01 até o último com o dia-alvo D+k completo antes de 2026-10-12 23:00 (perto de 2026-10-06 para k = 6). Por série × k:

- skill = 1 − RMSE(W)/RMSE(ref) da energia diária contra P1, P7 e C, com IC 95 % de bloco móvel de 7 dias (`models.d1.block_bootstrap_skill`, 1000 sorteios, semente 0);
- p-valor de Diebold-Mariano com correção HLN (`evaluation.significance.dm_test`) sobre o erro quadrático diário de W contra cada referência, `horizon = k`, `lag` padrão;
- descritivos: MAE e RMSE em MWh e em % da energia média; viés; W contra B0 (skill e IC); a faixa diária de 80 % pelo método da semana das usinas (quantis 10/90 dos resíduos dos 90 dias anteriores ao mês de emissão, `plants_week.band_coverage`) e sua cobertura.

### Portão (fixado aqui)

Família de Holm: 2 séries × 5 antecedências (k = 2..6) × 3 referências = **m = 30**, p-valores bilaterais de DM-HLN, `evaluation.significance.holm_adjust`. Uma célula (série, k) **vale** quando, contra P1, P7 **e** C ao mesmo tempo, o skill pontual é > 0 e o p ajustado é < 0,05. O produto de uma série cobre D+2..D+K, onde K é o maior k tal que todas as células de 2 a K valem (sem buracos). Se a célula k = 2 de uma série não valer, a série não ganha semana. A faixa diária só é publicada nas células com cobertura entre 0,75 e 0,85; fora disso o dia sai sem faixa.

### Leitura (fixada antes)

- **vale:** o retrospectivo autoriza escrever o código de emissão de D+2..D+K da série, como produto separado, sem tocar no caminho da D+1 nem em `config/serving.toml`, e com placar prospectivo próprio. Agendar a emissão continua dependendo do autor.
- **não vale:** nada é emitido; o documento descreve o que se viu. Um estudo com os sítios do NE (versões 3..7 baixadas num runner) é outro registro.
- W contra B0 se descreve como está: se o ponto de tempo não acrescentar, o produto (se valer) é estatístico e isso é dito.

### O que NÃO conta como evidência

Qualquer variante escolhida depois de ver o resultado: outro ponto, o ICON, os sítios do NE, outra janela da faixa, outro conjunto de features, outro modelo, outra referência. É outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a D+1, a sombra nem o site. Não acessa a rede (`NEML_NWP_OFFLINE=1`; o script recusa rodar sem ele). Não reajusta nada depois de ver o resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts nice -n 15 .venv/bin/python scripts/experiments/ne_week.py
```

## Resultado

Gerado por `scripts/experiments/ne_week.py` (sem rede, `NEML_NWP_OFFLINE=1`). Energia diária em MWh; skill = 1 − RMSE(W)/RMSE(ref), IC 95 % de bloco móvel de 7 dias; p = DM-HLN bilateral, `horizon = k`; p Holm com m = 30 (só k = 2..6). k = 1 e as colunas B0 e S7 são descritivos. **S7 (a energia do mesmo dia da semana, D+k−7) é pós-hoc**: entrou depois da primeira execução, para explicar o ganho da solar, e não faz parte do portão.

### Eólica do NE

| k | dias | energia média | RMSE W | MAE W | viés W | skill × P1 [IC] (p Holm) | skill × P7 [IC] (p Holm) | skill × C [IC] (p Holm) | W × B0 [IC] | skill × S7 [IC] (pós-hoc) | cobertura da faixa | célula |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 643 | 286 664 | 52 690 | 39 398 | 12 900 | +15,20 % [+8,19 %; +21,44 %] | +11,03 % [+3,90 %; +17,59 %] | +19,16 % [+13,02 %; +24,90 %] | +8,36 % [+5,29 %; +11,49 %] | +29,04 % [+22,01 %; +35,17 %] | 0,781 | descritivo |
| 2 | 648 | 285 898 | 60 250 | 45 443 | 13 447 | +13,24 % [+3,43 %; +21,82 %] (0,115) | +3,47 % [-4,97 %; +11,06 %] (1) | +7,60 % [+0,52 %; +15,38 %] (0,452) | +7,63 % [+4,86 %; +10,38 %] | +18,94 % [+11,22 %; +26,14 %] | 0,752 | não vale |
| 3 | 647 | 285 870 | 64 585 | 48 471 | 14 105 | +10,71 % [+0,52 %; +19,55 %] (0,452) | -0,43 % [-10,84 %; +7,87 %] (1) | +1,13 % [-6,92 %; +9,10 %] (1) | +8,22 % [+4,53 %; +11,75 %] | +13,16 % [+3,37 %; +21,28 %] | 0,759 | não vale |
| 4 | 646 | 285 906 | 64 550 | 48 933 | 12 771 | +11,54 % [+0,61 %; +20,43 %] (0,344) | +1,80 % [-8,81 %; +10,20 %] (1) | +1,47 % [-6,16 %; +9,84 %] (1) | +14,66 % [+11,78 %; +17,24 %] | +13,22 % [+2,75 %; +21,60 %] | 0,754 | não vale |
| 5 | 645 | 286 001 | 64 149 | 47 858 | 12 689 | +12,98 % [+2,36 %; +22,29 %] (0,193) | +4,31 % [-5,89 %; +12,57 %] (1) | +2,40 % [-5,82 %; +10,75 %] (1) | +11,91 % [+8,63 %; +15,06 %] | +13,77 % [+3,52 %; +22,82 %] | 0,733 | não vale |
| 6 | 642 | 286 415 | 62 365 | 47 075 | 13 609 | +16,22 % [+6,10 %; +24,79 %] (0,042) | +8,40 % [-0,91 %; +16,19 %] (0,598) | +5,35 % [-1,97 %; +12,91 %] (1) | +11,95 % [+7,67 %; +14,85 %] | +16,22 % [+6,10 %; +24,79 %] | 0,759 | não vale |

Produto pela regra do portão: **nenhuma antecedência**.
Dias de emissão 2025-01-01 a 2026-10-06 (k = 6); horas com buraco de NWP descartadas: k = 1: 0,92 %, k = 2: 0,58 %, k = 3: 0,58 %, k = 4: 0,58 %, k = 5: 0,58 %, k = 6: 0,67 %.

### Solar do NE

| k | dias | energia média | RMSE W | MAE W | viés W | skill × P1 [IC] (p Holm) | skill × P7 [IC] (p Holm) | skill × C [IC] (p Holm) | W × B0 [IC] | skill × S7 [IC] (pós-hoc) | cobertura da faixa | célula |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 643 | 50 953 | 9 295 | 7 441 | 898 | +39,62 % [+34,07 %; +44,47 %] | +21,62 % [+16,27 %; +26,78 %] | +39,78 % [+34,67 %; +44,59 %] | +3,84 % [+1,53 %; +6,01 %] | +25,60 % [+19,53 %; +30,99 %] | 0,731 | descritivo |
| 2 | 648 | 50 970 | 9 778 | 7 839 | 890 | +39,38 % [+33,24 %; +44,61 %] (2,23e-14) | +19,37 % [+14,26 %; +24,73 %] (6,75e-08) | +36,83 % [+31,46 %; +41,89 %] (4,34e-19) | +3,65 % [+1,09 %; +6,09 %] | +21,61 % [+15,71 %; +27,62 %] | 0,739 | vale |
| 3 | 647 | 50 955 | 10 035 | 8 053 | 1 397 | +39,49 % [+33,45 %; +44,58 %] (5,33e-16) | +18,38 % [+12,32 %; +24,13 %] (1,12e-06) | +35,31 % [+29,92 %; +40,49 %] (1,52e-18) | +5,50 % [+2,56 %; +8,00 %] | +19,58 % [+12,99 %; +25,77 %] | 0,703 | vale |
| 4 | 646 | 50 947 | 9 973 | 7 950 | 1 266 | +39,87 % [+34,04 %; +44,81 %] (1,14e-18) | +19,47 % [+13,40 %; +25,32 %] (4,79e-07) | +35,89 % [+30,28 %; +40,92 %] (3,43e-18) | +6,27 % [+3,50 %; +8,69 %] | +20,07 % [+14,08 %; +26,32 %] | 0,695 | vale |
| 5 | 645 | 50 964 | 10 167 | 8 195 | 514 | +33,22 % [+26,98 %; +37,92 %] (1,51e-16) | +18,40 % [+11,34 %; +24,55 %] (2,13e-05) | +34,77 % [+28,76 %; +40,19 %] (1,3e-15) | +4,22 % [-0,11 %; +7,75 %] | +18,57 % [+11,73 %; +24,76 %] | 0,695 | vale |
| 6 | 642 | 50 984 | 10 080 | 8 054 | 214 | +19,31 % [+12,32 %; +25,37 %] (8,28e-06) | +19,79 % [+13,49 %; +25,63 %] (7,18e-07) | +35,44 % [+29,73 %; +40,48 %] (3,01e-16) | +4,84 % [+1,93 %; +6,96 %] | +19,31 % [+12,32 %; +25,37 %] | 0,706 | vale |

Produto pela regra do portão: **D+2..D+6**.
Dias de emissão 2025-01-01 a 2026-10-06 (k = 6); horas com buraco de NWP descartadas: k = 1: 0,92 %, k = 2: 0,58 %, k = 3: 0,58 %, k = 4: 0,58 %, k = 5: 0,58 %, k = 6: 0,67 %.

## Leitura

Escrita depois do resultado. O pré-registro acima está no commit `7d4587d`, anterior a todo código deste estudo (o script e o teste entraram depois). Duas execuções, a segunda com `--recompute` (todos os 24 walk-forwards refeitos do zero), deram as colunas pré-registradas **idênticas** nos 12 leads; a carga da máquina era de 7 a 12 (load average), com outras sessões rodando.

- **Eólica do NE: nenhuma antecedência vale.** W ganha da persistência de ontem (P1) em todo k no ponto, de +10,7 % a +16,2 % (IC > 0, mas p Holm < 0,05 só em k = 6), mas não da média dos últimos 7 dias (P7: −0,4 % a +8,4 %, todos os IC incluem 0) nem da climatologia escalada (C) depois de D+2. Em D+2, contra C, o resultado é +7,60 % [+0,52; +15,38], com p Holm de 0,452. Com o tempo de um só ponto no norte do Ceará, a semana da eólica do NE não supera o que o usuário já tem. Pela regra, nada é emitido. O limite está declarado: um ponto não representa o vento da Bahia nem do Rio Grande do Norte.
- **Solar do NE: D+2 a D+6 valem**, contra as três referências ao mesmo tempo, com p Holm ≤ 2,2e−5. O skill vai de +33 % a +40 % contra P1 (+19 % em D+6), de +18 % a +20 % contra P7 e de +34,8 % a +36,8 % contra C. O viés é de +214 a +1.397 MWh por dia, de 0,4 % a 2,7 % de superprevisão.
- **De onde vem o ganho da solar.** Vem quase todo do modelo estatístico, não do tempo: W contra B0 (o mesmo modelo, sem NWP) fica entre +3,6 % e +6,3 %, e o IC de k = 5 inclui 0. A explicação, verificada depois do resultado e por isso descritiva, é o corte por dia da semana. A solar realizada do NE no domingo é 72 % da média móvel de 28 dias, e no sábado 93 % (2025-01..2026-10-12), por causa do corte em carga leve. A diferença de 7 dias tem o menor RMSE de todas (12.503 MWh, contra 15.238 a 16.597 MWh nas defasagens de 2 a 6 e de 8). Isso explica por que P1 melhora em D+6, quando compara o mesmo dia da semana. O modelo tem `dow`; P1, P7 e C não têm. A referência pós-hoc S7 (o mesmo dia da semana da semana anterior) testa isso. W ganha dela também, de +18,6 % a +21,6 %, com todos os IC > 0. Portanto o ganho não é só o calendário, mas o calendário junto com o nível recente e a escala. S7 não entrou no portão e não muda o veredito.
- **Faixa da solar: não validada.** A cobertura da faixa diária de 80 % (quantis dos resíduos dos 90 dias anteriores, o método da semana das usinas) fica entre 0,695 e 0,739 em todos os k, abaixo de 0,75. Pela regra, nenhum dia da solar sai com faixa: o produto, se for emitido, é só a energia pontual (q50) por dia. Outro método de faixa (por dia da semana, por exemplo) seria outro registro.
- **Não verificado:** o desempenho prospectivo (o ONS local termina em 2026-10-12); a referência forte da D+1 (H57) não tem par na semana e não foi rodada; a solar do NE com os sítios solares do NE nas versões 3..7 (exige baixar dados num runner).

**Próximo passo, que depende do autor:** escrever a emissão da solar do NE de D+2 a D+6 (só o q50 diário, sem faixa) como produto separado. Isso exige três coisas que pedem OK: artefatos novos em `data/operational/models/` (hoje só o refit escreve ali), um passo no agendamento e a busca ao vivo do IFS de D+5 e D+6 no ponto da Cacimbas. A eólica fica sem semana.
