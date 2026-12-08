# Faixa de energia do dia por cenários conjuntos das 24 horas (H79)

## Pré-registro

Escrito em 2026-10-21 **antes** de qualquer código e de qualquer número desta hipótese. Nenhum cenário, PIT diário, correlação entre horas, faixa por cenários ou métrica de energia diária foi calculado antes do congelamento do texto desta seção. O que já se via: o método da faixa atual (`src/evaluation/daily_band.py`), a cobertura da faixa diária das usinas em `docs/results/plants_week.md` (73 % na Cacimbas e 75 % na Malhadinha, D+1, método dos resíduos de 90 dias) e o fato de que nenhum código do projeto modela a dependência entre as horas do dia. Tudo o que for medido no período de desenvolvimento vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3; política do ledger de 2026-10-18, itens 1, 6 e 7). Este documento entra num commit **sozinho** (item 7), antes do código.

O estudo tem duas partes, registradas juntas: **H79a**, retrospectiva e de desenvolvimento, que só decide se a faixa por cenários vira candidata; e **H79b**, prospectiva, a única com poder de veredito.

### Origem da hipótese

Item 5 da pesquisa de 2026-10-21 (cópula ou Schaake, energy score, faixa da energia do dia). A faixa de 80 % da energia do dia que o site serve hoje (`energy_band`, e os 19 quantis de `sold_quantiles`) é o q50 do dia somado a quantis dos resíduos diários dos últimos 90 dias fechados: ela **não depende** da incerteza prevista para o dia, só do erro passado. As previsões horárias já trazem uma distribuição por hora (a distribuição alinhada de 99 níveis do protocolo v3), mas somar quantis horários não dá quantil do total, porque as horas de um mesmo dia erram juntas. A cópula empírica (o "Schaake shuffle" de Clark et al. 2004, aplicado aos PITs) é o jeito padrão e sem parâmetro de juntar as marginais horárias com a dependência observada.

### Hipótese

Uma faixa da energia do dia montada por cenários de 24 horas (as marginais horárias de cada dia-alvo, amarradas pela ordem conjunta dos PITs dos últimos 90 dias fechados) tem CRPS da energia diária menor que a faixa atual por resíduos, com cobertura de 80 % próxima do nominal.

### Séries e previsão horária

As quatro séries do protocolo v3: `ne_sol`, `ne_eol`, `cacimbas`, `malhadinha`. A previsão horária de cada série é a **distribuição entregue** que `scripts/eval_report.py` pontua (a matriz de 99 níveis de `evaluation.probabilistic.dense_walk_forward`, com o calibrador de produção de cada fonte, ancorada em `conf_lo`, q50 e `conf_hi`). O q50 do dia é a soma dos 24 q50 dessa previsão. Tudo em UTC−3 (Fortaleza); um dia conta só com as 24 horas.

### Os braços (fixados aqui; mudar qualquer item é outro nome e outro registro)

- **R** (a incumbente) = o método de `daily_band` sobre a série: `band_table` dos resíduos diários `Σ realizado − Σ q50` (janela de 90 dias, mínimo de 60, defasagem `GAP_DAYS = 2`, nível da cauda escolhido pelo passado), a faixa de `energy_band` e os 19 quantis p5..p95 de `sold_quantiles`. É exatamente o código servido no NE; nas usinas é o mesmo código, aplicado à previsão delas (o site das usinas usa `plants_week`, do mesmo método de resíduos, e isso é declarado).
- **PIT de um dia fechado.** Para cada hora `h` de um dia-alvo `d` com o realizado `y` publicado: `PIT = F(y)`, com `F` a interpolação linear de `y` entre os 99 quantis da previsão daquele dia e daquela hora (níveis 0,01..0,99), recortado em [0,005; 0,995]. Uma hora em que os 99 quantis são todos iguais (noite da solar) recebe `PIT = 0,5`.
- **S** (cópula empírica, a candidata). Para o dia-alvo `T`, os dias fechados `d ≤ T − 2` (a mesma defasagem da faixa atual: na emissão de D para D+1, o realizado mais novo é de D−1) com os 24 PITs disponíveis, os 90 mais recentes, no mínimo 60 (abaixo disso, não há S nesse dia e o dia sai de todos os braços). O cenário `k` é `x_h = Q_{T,h}(PIT_{d_k,h})` em cada hora, com `Q` a interpolação linear da matriz de 99 níveis de `T` (o PIT fora de [0,01; 0,99] usa o nível da borda, sem extrapolar); a energia do cenário é `Σ_h x_h`. A distribuição da energia do dia é a empírica dos cenários; os 19 quantis p5..p95 saem de `numpy.quantile` (método linear), e a faixa é p10..p90.
- **Si** (descritivo e controle): a mesma construção com PITs independentes por hora (1000 sorteios uniformes, semente 0), ou seja, sem dependência entre as horas.
- **Sc** (descritivo): dependência total, `u` igual nas 24 horas, nos níveis 0,05..0,95 (soma dos quantis horários).

Mesmos dias em todos os braços (os dias com R, S, Si e Sc definidos e o realizado das 24 horas).

### H79a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias-alvo das emissões **2025-01-01..2026-10-12**, por série. Os PITs anteriores a 2025 (as previsões do aquecimento desde 2024-10) entram só como histórico da cópula e da faixa R, nunca pontuados.

- **Primária, por série:** ganho relativo do **CRPS da energia diária** de S contra R, `1 − CRPS_S / CRPS_R`, com o CRPS dos 19 níveis p5..p95 (média de 2 × pinball nos 19 níveis), IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0).
- **Secundárias:** interval score α = 0,2 da faixa p10..p90 da energia; cobertura e largura média da faixa.
- **Descritivas (não decidem):** os mesmos números de Si e Sc; 2025 e 2026 separados; a cobertura por tercil da largura de S; a correlação média entre horas dos PITs normais (Φ⁻¹) por série e por trimestre; a cobertura de R recalculada (deve bater com a de `daily_band` e de `plants_week`, dentro do arredondamento).

#### Portão G79, por série (vira candidata?)

Calculado por `scripts/experiments/day_scenarios.py --stage describe`, a criar depois do commit deste registro. Vale **numa série** se, ao mesmo tempo:

1. **CRPS da energia diária:** ganho de S contra R ≥ **2 %** (estimativa pontual) **e** IC 95 % de bloco de 7 dias com limite inferior > 0;
2. **Interval score:** ganho de S contra R com estimativa pontual > 0;
3. **Estabilidade:** estimativa pontual do ganho de CRPS > 0 em 2025 e em 2026;
4. **Dependência importa:** ganho de CRPS de S sobre Si com IC 95 % de bloco de 7 dias com limite inferior > 0 (sem isso, o ganho, havendo, viria só das marginais);
5. **Cobertura:** cobertura da faixa p10..p90 de S em 0,80 ± 0,05.

Na Malhadinha, que é controle das usinas, a cópula também não pode piorar: se S tiver ganho de CRPS com IC inteiro abaixo de 0 na Malhadinha, o portão **não vale** para a Cacimbas. O resultado de G79 é gravado na seção "Resultado", por commit, **antes** de qualquer declaração. Sem nenhuma série válida, a hipótese fica **descritiva** e nada é emitido.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho e depois em verde:

1. **Defasagem.** Os cenários do dia-alvo `T` usam só PITs de dias ≤ `T − 2`; trocar o realizado e a previsão de `T − 1` e de `T` (e de qualquer dia posterior) não muda nem os cenários nem os quantis de S de `T`. Envenenar `T − 2` deve mudá-los, para provar que o teste não é vazio.
2. **Controle vermelho permanente.** Uma versão com defasagem 1 (usando `T − 1`) tem de ser apanhada pelo teste 1.
3. **Cópula exata.** Com marginais sintéticas conhecidas e PITs passados todos iguais a 0,5, todos os cenários são a soma dos q50; com PITs passados comonótonos, S coincide com Sc.
4. **Incumbente intacta.** R do estudo é bit a bit a saída de `daily_band.band_table`, `energy_band` e `sold_quantiles` sobre a mesma entrada.

### H79b: prospectiva (a única com poder de veredito)

Só existe para as séries em que G79 valer. Produto: a faixa da energia do dia por cenários (`day_scenarios`), calculada na emissão das 13:00 de D para D+1 só com a previsão travada do dia e os realizados já publicados, e gravada **write-once** em `data/forecasts/dayband/` (p5..p95 de S e de R, o número de dias da cópula e `issued_at`) a partir do dia seguinte ao commit que a declara. Nunca se preenche depois.

**Família de Holm própria** ("faixa do dia"), separada da família de promoção das previsões horárias (como a da H68): m = nº de séries com G79 válido. Ela não altera o m = 11 da promoção.

**Critério de aceitação**, por série, n ≥ 90 dias-alvo com as 24 horas publicadas, todos ao mesmo tempo:

1. diferença média do CRPS da energia diária de S contra R < 0, Diebold-Mariano diário com HAC (lag de 6 dias) e HLN (h = 1), p de Holm < 0,05;
2. cobertura da faixa p10..p90 de S em 0,80 ± 0,05;
3. interval score α = 0,2 de S com média menor que a de R.

Rótulos: 1 a 3 → **candidata a substituir a faixa do dia** (nada muda no site por este estudo; trocar a faixa servida é decisão do Tier 1). CRPS significativamente pior → **rejeitada**. O resto → **inconclusiva**. Com n < 90, nada promove. **Data da leitura:** o 90º dia-alvo válido mais 2 dias, uma vez por série.

**Abandono** (leitura semanal, só para parar a gravação): com pelo menos 60 dias, ganho de CRPS da energia diária ≤ −5 % com limite superior do IC 95 % < 0, ou cobertura fora de 0,80 ± 0,10; ou a previsão horária da série muda de receita.

### O que NÃO conta como evidência

- Qualquer métrica do período de desenvolvimento, inclusive o portão G79.
- Qualquer dia anterior à declaração, por replay ou backfill.
- Os braços Si e Sc, os recortes por ano e por tercil e as correlações: descrevem, não decidem.
- Qualquer variante derivada depois de ver resultado (cópula gaussiana, outra janela, outro mínimo de dias, ponderar dias recentes, cópula por estação ou por regime de vento, cenários dos membros do NWP, defasagem 1): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda nenhuma previsão horária, calibrador, faixa horária, log travado nem a faixa do dia servida no site, nos endpoints, no digest ou nas planilhas antes do veredito. Não muda `config/eval_protocol.toml` nem `src/evaluation/daily_band.py`.

### Fora do escopo

Cenários a partir dos membros dos ensembles de NWP (H76 e `data/nwp_ensembles/`), a dependência entre séries (eólica × solar, usina × NE), a semana (`plants_week` D+1..D+7) e o energy score horário como métrica de veredito.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/day_scenarios.py --stage describe
```

## Resultado

H79a medida em 2026-10-21 com o código do commit 41ae95d (`exp(H79)`), depois dos desvios b12e85d e 51addfb, por `PYTHONPATH=src:scripts python scripts/experiments/day_scenarios.py --stage describe` (saídas em `data/processed/day_scenarios/`, fora do git). Período de desenvolvimento: evidência de desenvolvimento, sem veredito.

**G79 não vale em nenhuma das quatro séries.** A hipótese fica **descritiva**; não há H79b, nada é gravado em `data/forecasts/dayband/` e nada muda no site.

Antes do portão: os 4 testes de vazamento (`tests/experiments/test_day_scenarios.py`) foram vistos vermelhos com defeitos injetados (janela que lê `T − 1`; defasagem ignorada, que faz o controle de defasagem 1 deixar de ser apanhado; marginal da hora errada nos cenários; faixa de R tirada de `sold_quantiles` em vez de `energy_band`) e depois verdes. Na execução real, R é `daily_band` chamado de novo sobre a mesma entrada, igual bit a bit nos dias pontuados das quatro séries (`check_r`). Dias pontuados: 2025-02-01 em diante (608 no NE, 609 nas usinas); janeiro de 2025 sai de todos os braços porque a faixa de R só existe com 60 dias de acertos medidos. Todo dia pontuado teve 90 dias na cópula.

### G79 item a item

Ganhos `1 − Σ perda / Σ perda de R` (positivo = melhor que R), IC 95 % de bloco móvel de 7 dias.

| série | 1. CRPS de S × R ≥ 2 % e IC > 0 | 2. interval score de S × R > 0 | 3. CRPS > 0 em 2025 e 2026 | 4. S × Si, IC > 0 | 5. cobertura de S em 0,80 ± 0,05 | G79 |
|---|---|---|---|---|---|---|
| NE solar | +0,1 % (−1,9; +1,5): não | −0,3 %: não | −0,5 % / +0,7 %: não | +6,4 % (+3,0; +8,9): sim | 0,783: sim | **não** |
| NE eólica | −1,3 % (−3,4; +0,5): não | +0,3 %: sim | −2,5 % / +0,2 %: não | +11,5 % (+8,4; +14,6): sim | 0,793: sim | **não** |
| Cacimbas | −0,4 % (−2,1; +1,0): não | +1,3 %: sim | +1,1 % / −2,6 %: não | +10,7 % (+8,9; +12,5): sim | 0,801: sim | **não** |
| Malhadinha | −0,8 % (−2,7; +1,0): não | +0,7 %: sim | +0,7 % / −3,1 %: não | +10,4 % (+7,4; +13,1): sim | 0,787: sim | **não** |

Condição da Malhadinha para a Cacimbas: o IC do ganho de CRPS de S na Malhadinha (−2,7 %; +1,0 %) não fica inteiro abaixo de 0, então ela não anularia a Cacimbas; não muda nada, porque a Cacimbas já falha os itens 1 e 3.

### Leitura

- S empata com R no CRPS da energia diária (de −1,3 % a +0,1 %, todos os ICs cruzando 0) e na interval score (de −0,3 % a +1,3 %). A cobertura de S fica perto de 0,80 nas quatro séries (0,783 a 0,801), com faixa mais estreita que R em três (solar −6 %, Cacimbas −11 %, Malhadinha −11 %; eólica +2 %), mas sem ganho de CRPS.
- A dependência entre as horas existe e pesa: Si (horas independentes) cobre só 0,33 a 0,41 e perde de 7 % a 15 % no CRPS para R; S ganha de Si com IC acima de 0 em todas as séries e nos dois anos. Sc (dependência total) cobre demais (0,94 a 0,98) e perde 7 % a 10 % no CRPS nas três eólicas; na solar empata com R e S no CRPS e perde 7,6 % na interval score. A correlação média entre horas de Φ⁻¹(PIT) é 0,16 na solar, 0,37 na eólica do NE, 0,26 na Cacimbas e 0,32 na Malhadinha, e cai no 2026T4 (só os primeiros dias do trimestre).
- A cobertura de S sobe com a largura (tercil estreito 0,73 a 0,74 em todas as séries, largo 0,81 a 0,86): a faixa por cenários é estreita demais nos dias que ela acha calmos.
- Cobertura de R recalculada: 0,808 (solar), 0,796 (eólica), 0,829 (Cacimbas), 0,826 (Malhadinha) nos dias pontuados; a coluna `coverage` de `band_table` no último dia (365 dias, como emitida) dá 0,791, 0,774, 0,819 e 0,814; a faixa p10..p90 de `sold_quantiles` (cauda fixa de 10 %, o método de `plants_week`) cobre 0,750, 0,783, 0,785 e 0,788. Em `plants_week.md` (outra execução, faixa refeita por mês) a Cacimbas tem 73 % e a Malhadinha 75 % no D+1: a faixa de cauda fixa sobre esta previsão fica 5 e 4 pontos acima disso, e a cauda adaptativa de `band_table` (média 0,078 nas usinas) leva R a 0,83.

### Tabelas por série

Valores em MWh por dia; CRPS dos 19 níveis p5..p95; interval score α = 0,2 da faixa p10..p90.

#### ne_sol (608 dias, 2025-02-01..2026-10-12)

| braço | CRPS (MWh) | interval score (MWh) | cobertura | largura (MWh) |
|---|---|---|---|---|
| R | 4623.9 | 27382.7 | 0.808 | 21021.2 |
| S | 4620.1 | 27461.4 | 0.783 | 19679.9 |
| Si | 4937.7 | 36430.9 | 0.405 | 8059.5 |
| Sc | 4617.5 | 29453.4 | 0.936 | 27164.1 |

| contra R | ganho CRPS (IC 95 %) | ganho interval score (IC 95 %) |
|---|---|---|
| S | +0.1 % (-1.9; +1.5) | -0.3 % (-3.5; +3.0) |
| Si | -6.8 % (-9.0; -3.8) | -33.0 % (-40.2; -23.2) |
| Sc | +0.1 % (-2.7; +3.7) | -7.6 % (-11.7; -3.3) |

S contra Si (CRPS): +6.4 % (+3.0; +8.9)

| ano | dias | S×R CRPS | Si×R CRPS | Sc×R CRPS | S×R IS | S×Si CRPS | cob. S | cob. R |
|---|---|---|---|---|---|---|---|---|
| 2025 | 334 | -0.5 % (-3.5; +1.7) | -6.6 % (-9.3; -2.6) | +0.7 % (-3.8; +5.6) | -0.7 % (-6.7; +4.9) | +5.8 % (+0.2; +9.3) | 0.778 | 0.820 |
| 2026 | 274 | +0.7 % (-1.6; +2.4) | -7.0 % (-10.8; -3.1) | -0.5 % (-4.3; +4.0) | +0.2 % (-4.1; +3.5) | +7.2 % (+3.4; +10.3) | 0.788 | 0.792 |

Cobertura de S por tercil da largura: estreita 0.729 (n 203); média 0.797 (n 202); larga 0.823 (n 203)

Cobertura de R: dias pontuados 0.808; `band_table` (365 dias, último dia) 0.791; p10..p90 de `sold_quantiles` 0.750; cauda média 0.068

Correlação média entre horas de Φ⁻¹(PIT): all 0.16; 2025Q1 0.24; 2025Q2 0.11; 2025Q3 0.11; 2025Q4 0.24; 2026Q1 0.14; 2026Q2 0.11; 2026Q3 0.18; 2026Q4 0.15


#### ne_eol (608 dias, 2025-02-01..2026-10-12)

| braço | CRPS (MWh) | interval score (MWh) | cobertura | largura (MWh) |
|---|---|---|---|---|
| R | 17690.9 | 111855.7 | 0.796 | 77747.5 |
| S | 17929.3 | 111478.8 | 0.793 | 79391.4 |
| Si | 20248.2 | 159361.9 | 0.354 | 25297.5 |
| Sc | 19500.0 | 127487.5 | 0.952 | 119646.1 |

| contra R | ganho CRPS (IC 95 %) | ganho interval score (IC 95 %) |
|---|---|---|
| S | -1.3 % (-3.4; +0.5) | +0.3 % (-2.2; +2.6) |
| Si | -14.5 % (-18.3; -10.7) | -42.5 % (-52.6; -32.5) |
| Sc | -10.2 % (-15.1; -5.7) | -14.0 % (-20.3; -7.5) |

S contra Si (CRPS): +11.5 % (+8.4; +14.6)

| ano | dias | S×R CRPS | Si×R CRPS | Sc×R CRPS | S×R IS | S×Si CRPS | cob. S | cob. R |
|---|---|---|---|---|---|---|---|---|
| 2025 | 334 | -2.5 % (-6.0; +0.4) | -15.7 % (-20.3; -10.7) | -6.4 % (-12.0; -0.7) | -0.8 % (-4.5; +2.7) | +11.4 % (+6.8; +14.8) | 0.790 | 0.787 |
| 2026 | 274 | +0.2 % (-1.6; +1.9) | -12.7 % (-18.3; -5.9) | -15.5 % (-24.1; -8.0) | +1.7 % (-1.0; +4.0) | +11.5 % (+5.2; +16.0) | 0.796 | 0.807 |

Cobertura de S por tercil da largura: estreita 0.744 (n 203); média 0.827 (n 202); larga 0.808 (n 203)

Cobertura de R: dias pontuados 0.796; `band_table` (365 dias, último dia) 0.774; p10..p90 de `sold_quantiles` 0.783; cauda média 0.094

Correlação média entre horas de Φ⁻¹(PIT): all 0.37; 2025Q1 0.52; 2025Q2 0.46; 2025Q3 0.29; 2025Q4 0.33; 2026Q1 0.48; 2026Q2 0.31; 2026Q3 0.30; 2026Q4 0.17


#### cacimbas (609 dias, 2025-02-01..2026-10-13)

| braço | CRPS (MWh) | interval score (MWh) | cobertura | largura (MWh) |
|---|---|---|---|---|
| R | 136.0 | 807.2 | 0.829 | 629.8 |
| S | 136.6 | 796.7 | 0.801 | 561.2 |
| Si | 153.0 | 1172.7 | 0.328 | 211.0 |
| Sc | 149.8 | 1073.0 | 0.979 | 1057.9 |

| contra R | ganho CRPS (IC 95 %) | ganho interval score (IC 95 %) |
|---|---|---|
| S | -0.4 % (-2.1; +1.0) | +1.3 % (-1.8; +4.1) |
| Si | -12.5 % (-15.5; -9.7) | -45.3 % (-54.3; -36.9) |
| Sc | -10.1 % (-13.4; -7.2) | -32.9 % (-40.9; -26.5) |

S contra Si (CRPS): +10.7 % (+8.9; +12.5)

| ano | dias | S×R CRPS | Si×R CRPS | Sc×R CRPS | S×R IS | S×Si CRPS | cob. S | cob. R |
|---|---|---|---|---|---|---|---|---|
| 2025 | 334 | +1.1 % (-0.3; +2.4) | -11.4 % (-15.0; -8.0) | -8.6 % (-13.4; -4.5) | +3.4 % (-0.2; +7.0) | +11.2 % (+8.6; +13.7) | 0.808 | 0.850 |
| 2026 | 275 | -2.6 % (-5.6; +0.2) | -14.2 % (-19.2; -10.1) | -12.3 % (-16.9; -8.2) | -1.9 % (-7.0; +2.7) | +10.2 % (+7.9; +12.8) | 0.793 | 0.804 |

Cobertura de S por tercil da largura: estreita 0.739 (n 203); média 0.813 (n 203); larga 0.852 (n 203)

Cobertura de R: dias pontuados 0.829; `band_table` (365 dias, último dia) 0.819; p10..p90 de `sold_quantiles` 0.785; cauda média 0.078

Correlação média entre horas de Φ⁻¹(PIT): all 0.26; 2025Q1 0.31; 2025Q2 0.30; 2025Q3 0.30; 2025Q4 0.19; 2026Q1 0.21; 2026Q2 0.30; 2026Q3 0.21; 2026Q4 0.07


#### malhadinha (609 dias, 2025-02-01..2026-10-13)

| braço | CRPS (MWh) | interval score (MWh) | cobertura | largura (MWh) |
|---|---|---|---|---|
| R | 39.7 | 246.2 | 0.826 | 192.8 |
| S | 40.1 | 244.5 | 0.787 | 171.5 |
| Si | 44.7 | 352.6 | 0.346 | 56.4 |
| Sc | 42.6 | 292.5 | 0.962 | 281.9 |

| contra R | ganho CRPS (IC 95 %) | ganho interval score (IC 95 %) |
|---|---|---|
| S | -0.8 % (-2.7; +1.0) | +0.7 % (-2.7; +3.7) |
| Si | -12.6 % (-16.6; -8.6) | -43.2 % (-55.3; -31.1) |
| Sc | -7.2 % (-11.2; -3.7) | -18.8 % (-25.7; -12.6) |

S contra Si (CRPS): +10.4 % (+7.4; +13.1)

| ano | dias | S×R CRPS | Si×R CRPS | Sc×R CRPS | S×R IS | S×Si CRPS | cob. S | cob. R |
|---|---|---|---|---|---|---|---|---|
| 2025 | 334 | +0.7 % (-1.6; +3.4) | -11.5 % (-17.4; -5.6) | -5.2 % (-11.0; -0.1) | +1.0 % (-3.7; +5.3) | +10.9 % (+6.9; +14.7) | 0.769 | 0.808 |
| 2026 | 275 | -3.1 % (-5.9; -0.5) | -14.2 % (-18.7; -9.9) | -10.3 % (-14.6; -6.7) | +0.2 % (-5.0; +4.6) | +9.7 % (+6.4; +13.2) | 0.807 | 0.847 |

Cobertura de S por tercil da largura: estreita 0.739 (n 203); média 0.764 (n 203); larga 0.857 (n 203)

Cobertura de R: dias pontuados 0.826; `band_table` (365 dias, último dia) 0.814; p10..p90 de `sold_quantiles` 0.788; cauda média 0.078

Correlação média entre horas de Φ⁻¹(PIT): all 0.32; 2025Q1 0.40; 2025Q2 0.27; 2025Q3 0.35; 2025Q4 0.33; 2026Q1 0.27; 2026Q2 0.36; 2026Q3 0.28; 2026Q4 0.13

## Desvio do pré-registro

Escrito em 2026-10-21, **antes** de qualquer número do portão (nenhum PIT, cenário, faixa, CRPS, interval score, cobertura ou correlação desta hipótese foi calculado; só se contou, no quadro horário de cada série, quantas horas têm o realizado igual a algum dos 99 quantis, para saber se a regra de empate abaixo importa), num commit sozinho. A seção "## Pré-registro" não muda (sha256 `97599588ba88…697d8`). São leituras que o texto deixou ao código; nenhuma muda os braços, as métricas ou o portão.

1. **Empate no PIT.** O registro fixa `PIT = 0,5` quando os 99 quantis são todos iguais, mas não diz o que fazer quando o realizado é igual a **alguns** deles (a distribuição tem massa num valor, em geral o piso 0). Isso acontece em 26,5 % das horas da solar do NE (noite e bordas do dia), 2,7 % na Malhadinha, 0,7 % na Cacimbas e nunca na eólica do NE. Regra: o PIT é o ponto médio dos níveis empatados com o realizado; com os 99 empatados isso dá exatamente 0,5, a regra registrada. Fora do empate, a interpolação linear do registro. Abaixo de q0,01 o PIT é 0,005 e acima de q0,99 é 0,995 (os limites do recorte); nos cenários isso dá o nível da borda, como registrado, e só pesa na correlação descritiva.
2. **Dias e histórico.** Todas as linhas do quadro são D+1 (dia-alvo = dia de emissão + 1). Dias-alvo pontuados = os das emissões da fase `dev` do quadro de `eval_report.build_series_frame` (2025-01-01..2026-10-12). O histórico de PITs e de resíduos de R usa as linhas `warmup` e `dev`; as linhas prospectivas (emissões desde 2026-10-13) não são lidas. Um dia fechado "com os 24 PITs" é um dia-alvo com as 24 horas de realizado e da matriz de 99 níveis finitos.
3. **Entrada de R.** R recebe o q50 entregue (`q0.5`) e o realizado (`y`) do mesmo quadro que gera S. Nas usinas, isso é a previsão D+1 delas; a cobertura de 73 % e 75 % de `plants_week.md` vem de outra execução (faixa 10/90 fixa, refeita por mês) e é posta ao lado, não igualada. "Dentro da faixa" é `lo ≤ y ≤ hi`, como em `band_table`.
4. **Sorteios de Si.** Um gerador `numpy.random.default_rng(0)` novo por dia-alvo (as mesmas 1000 × 24 uniformes em todo dia), para que o Si de um dia não dependa de quais outros dias entram.
5. **ICs.** O ganho `1 − Σ perda / Σ perda da referência` sobre os mesmos dias e o IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0) saem de `night_blend.crps_block_skill`, a reamostragem de `models.d1.block_bootstrap_skill`, como na H75, na H77 e na H78; o mesmo para o interval score.
6. **Descritivos.** Correlação entre horas: Pearson de Φ⁻¹(PIT) entre cada par de horas sobre os dias-alvo pontuados do trimestre civil, média sobre os pares com variância nas duas horas (as horas da noite da solar, com PIT constante, saem). Tercis da largura de S: tercis da largura p10..p90 de S, em MWh, nos dias pontuados de cada série. A cobertura de R é a dos dias pontuados; ao lado vão a coluna `coverage` de `band_table` no último dia (365 dias, como emitida) e a cobertura de p10..p90 de `sold_quantiles` (cauda fixa de 10 %, o método de `plants_week`).
7. **Condição da Malhadinha.** "IC inteiro abaixo de 0" = limite superior do IC 95 % do ganho de CRPS de S contra R < 0.
8. **Teste 1 de vazamento e a previsão de `T`.** A previsão do próprio dia-alvo `T` é a marginal de S por definição; trocá-la muda S de `T` sempre. O teste 1 é lido assim: trocar o realizado de `T − 1`, de `T` e de qualquer dia posterior e a previsão de `T − 1` e de qualquer dia posterior não muda nem os PITs escolhidos para a cópula de `T` nem os cenários e quantis de S de `T`; trocar também a previsão de `T` não muda os PITs escolhidos (a ordem conjunta vem só de dias ≤ `T − 2`); envenenar o realizado de `T − 2` muda os dois.
