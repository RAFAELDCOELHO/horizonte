# Recalibração da distribuição inteira por PIT, caminhada para frente (H83)

## Pré-registro

Escrito em 2026-10-23 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhuma CDF foi recalibrada, e nenhum CRPS, RMSE, cobertura, PIT ou ganho de qualquer braço recalibrado (definidos abaixo) foi calculado. Os únicos números vistos são os já registrados em `median_reliability.md` (H62) e `ne_bias_hl.md` (H60), citados em "Origem da hipótese, e o que ela já viu". Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7 da política), antes do código. A regra do sha256 do texto é: da linha `## Pré-registro` até a linha anterior a `## Resultado` (ou o fim do arquivo), sem as quebras de linha finais.

O estudo tem uma só parte, **H83a**, retrospectiva e de desenvolvimento, que decide apenas se a recalibração vira candidata a sombra. Não existe H83b neste registro: uma sombra prospectiva exigiria o seu próprio pré-registro, por commit à parte, feito por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

A ideia é a I1 do levantamento de 2026-10-23: transformar a CDF inteira entregue por uma função monótona estimada com os PITs recentes (recalibração estilo Platt/isotônica para regressão: Kuleshov, Fenner e Ermon 2018, arXiv 1807.00263; recalibração via PIT modelado: Graziani et al. 2019, arXiv 1904.02855; recalibração online de previsores arbitrários: Marx, Kuleshov e Ermon, TMLR 2025, arXiv 2409.19157). A implementação deste registro é própria e mais simples que as dos artigos (quantis empíricos dos PITs recentes, encolhidos para a identidade); nenhum código externo é usado.

O que o projeto já viu, e que motiva a hipótese:

- **H62** (`median_reliability.md`): a mediana servida da eólica do NE tem P(y ≤ q50) = 0,614 (0,49 em 2024, 0,59 em 2025, 0,65 em 2026), viés real concentrado de dia. O q50 servido é o q0.5 cru; o conformal só move q10 e q90.
- **H60** (`ne_bias_hl.md`), números do desenvolvimento 2025-01-01..2026-10-12 (15 414 horas), CRPS completo em MW: produção P 1121,7; `ne_bias` (B) 1082,6; `ne_bias_hl` (H) 1101,7. Em 2026 (fora da seleção do H60): P 1078,0; B 1049,5; H 1038,2. P(y ≤ q50): P 0,614; B 0,559; H 0,527. Os dois corretores deslocam q10/q50/q90 antes do conformal; nenhum toca a forma da distribuição. A ACI (H31) corrige só a largura.
- Nenhum estudo do projeto recalibrou a CDF **inteira** (todos os 99 níveis) por uma transformação monótona dos níveis. Isso é o que a H83 testa.

Por isso o baseline da H83 na eólica do NE **inclui as duas sombras que corrigem viés** (B e H), e não só a produção. Qual das duas é a "melhor" depende do recorte (B no total do desenvolvimento, H em 2026), então o registro **não escolhe**: a comparação decisiva usa B (menor CRPS no total do desenvolvimento, o recorte do portão), e H entra como comparação obrigatória adicional no portão (item 2b abaixo).

### Hipótese

Um mapa monótono dos níveis, estimado só com os PITs dos 90 dias de emissão anteriores já fechados (por bloco de 6 horas-alvo) e aplicado aos 99 níveis da CDF entregue, reduz o CRPS completo contra a mesma CDF sem o mapa; na eólica do NE, o faz também sobre a `ne_bias` (o corretor de viés incumbente de menor CRPS no total do desenvolvimento), levando P(y ≤ q50) para perto de 0,50, sem piorar a cobertura de 80 % nem o PIT.

### Séries

Células decisivas (**m = 3**): `ne_eol` (a série do diagnóstico de 0,614), `ne_sol` e `cacimbas` (usina prioritária). `malhadinha` é **controle**: não é célula decisiva, e o portão a exige sem piora. Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, tudo em UTC−3 (Fortaleza). Solar: só horas com `clearsky_ghi` > 0 pontuam, como em `eval_report.eligible`.

### Dados

Nada novo é lido ou buscado; nenhuma chamada à Open-Meteo. O insumo de cada série é o quadro de `scripts/eval_report.build_series_frame` (as linhas de aquecimento 2024-10-01..2024-12-31 e de desenvolvimento 2025-01-01..2026-10-12, com `y`, a grade densa de 99 níveis alinhada ao entregue em `attrs["dense"]`, `conf_lo`, `conf_hi` e `clearsky_ghi`): é a produção entregue, o P do placar. As linhas prospectivas (emissões de 2026-10-13 em diante) **não** são usadas. Os braços B e H são os replays de `scripts/experiments/ne_bias_hl.py` (`recent_bias_correct` com `shadow.NE_BIAS` e `shadow.hl_bias_correct` com `shadow.NE_BIAS_HL`, depois `shadow._frame`, o conformal de produção recalculado com os resíduos corrigidos). B existe nas duas séries do NE; H só na `ne_eol` (a `techs = ["eol"]` da sombra).

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

1. **PIT por linha.** Para toda linha i com `y` observado e grade densa finita, `evaluation.probabilistic.pit_values(y, dense, seed=0)` calculado **uma vez** sobre o quadro ordenado por (`issue_date`, `hour`): PIT aleatorizado (ties no zero ou na capacidade espalhados), em células de massa 1/100. O PIT de uma linha depende só da grade e do `y` dela (o sorteio é a posição na ordem, não o valor de outras linhas). Na solar, só as linhas com `clearsky_ghi` > 0 alimentam o mapa.
2. **Janela, só com o que existe na emissão.** Para o dia de emissão D, as linhas com dia de emissão de **D−2 a D−91** (K = **90 dias**, fixado a priori; o `y` delas existe até D−1 23:00, o `obs_cutoff` da emissão). Nada posterior a D−2 entra no mapa de D. A mesma função serve a todo o desenvolvimento.
3. **Grupos.** `bloco = hour // 6` (00–05, 06–11, 12–17, 18–23 da hora-alvo). O mapa do bloco b usa só os PITs do bloco b na janela. Seu uso na emissão: o bloco da hora-alvo da linha.
4. **Mapa.** Seja n o número de PITs do bloco na janela. Se n < **200**, o mapa é a identidade. Senão, `h_k` = quantil empírico de nível `k/100` dos PITs (`numpy.quantile`, interpolação linear), k = 1..99; `w = n / (n + 90)` (λ = **90**, a pseudo-contagem do encolhimento); `u_k = (1 − w)·(k/100) + w·h_k`; depois recortado a [0,01; 0,99] e tornado não decrescente (`numpy.maximum.accumulate`).
5. **Nova CDF.** Seja Q a função quantílica entregue da linha, linear por partes nos nós `j/100` (j = 1..99) e constante fora deles. A grade recalibrada é `q'_k = Q(u_k)`, k = 1..99. A faixa de 80 % recalibrada é `(q'_10, q'_90)` e a mediana recalibrada é `q'_50`. Como `u` é não decrescente e Q também, `q'` é não decrescente; os valores ficam entre `Q(0,01)` e `Q(0,99)`, dentro de [0, capacidade] por construção. A grade nunca é estendida além dos 1 % e 99 % entregues.
6. **Nenhum parâmetro é escolhido com dados.** K = 90, λ = 90, `n_min` = 200, blocos de 6 h e o recorte [0,01; 0,99] são fixados a priori, sem teste, pela mesma razão que K = 60 e λ = 48 da H60: o período de desenvolvimento já foi visto demais para escolher parâmetros nele (a validação de 2024 não existe para estas séries: o treino começa em 2024-03).

### Braços

Todos sobre as **mesmas linhas** (dia de emissão em 2025-01-01..2026-10-12, `y` observado, grade finita em todos os braços, solar com `clearsky_ghi` > 0).

- **P** = produção entregue (o quadro do `eval_report`). **B** = `ne_bias` (NE). **H** = `ne_bias_hl` (só `ne_eol`). Referências, sem recalibração.
- **RP** = receita acima aplicada à grade de P (todas as séries). **RB** = aplicada à grade de B (NE). **RH** = aplicada à grade de H (`ne_eol`).
- Controles descritivos, fora do portão: **RP_lag** (RP com a janela deslocada 60 dias para trás, dias de D−62 a D−151: um mapa velho) e **RP_pool** (RP com um só mapa para as 24 horas em vez de quatro blocos). Dizem se a recência e o bloco importam.
- **Sem placebo de coluna:** a recalibração não tem coluna a permutar. O contraste "mapa recente contra mapa velho" é o `RP_lag`.

### Métricas

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada, `crps_dense_per_obs`), `1 − CRPS_V / CRPS_ref`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, a reamostragem de `night_blend.crps_block_skill`) a **98,33 %** (Bonferroni, m = 3 células decisivas; percentis 0,833 e 99,167). O IC de 95 % é reportado ao lado. No relato, "IC" sem nível é o de 98,33 %.
- **Secundárias:** ganho do RMSE do q50 (`models.d1.block_bootstrap_skill`, IC 95 %); P(y ≤ q50); cobertura do intervalo de 80 % (da faixa recalibrada nos braços R; de `conf_lo`/`conf_hi` nos demais); largura média; o PIT de 10 classes (`pit_histogram` de `pit_values`, semente 0) e o seu desvio máximo para 0,10; os mesmos números por ano e por bloco de 6 h.
- **Descritivas (não decidem):** todos os ganhos acima nos braços RH, RP_lag e RP_pool; o ganho de RP contra B e contra H na `ne_eol`; o ganho por mês; o skill contra a referência forte R da H57 onde estiver em cache (item 4 da política).

### Portão G83

Calculado por `scripts/experiments/pit_recal.py --stage describe`, a criar depois do commit deste registro. Para cada célula decisiva s, a **comparação decisiva D_s** é: `ne_eol` = **RB contra B**; `ne_sol` e `cacimbas` = **RP contra P**. Vale para s se, ao mesmo tempo:

1. **CRPS contra a referência da célula:** ganho de D_s ≥ **1,0 %** (estimativa pontual) **e** limite inferior do IC (98,33 %) > 0;
2. **Contra a produção e contra a outra sombra:** (a) ganho do candidato da célula contra P com limite inferior do IC > 0 (em `ne_eol`, RB contra P; nas outras, é o item 1); (b) só em `ne_eol`, ganho de RB contra H com limite inferior do IC > 0;
3. **Estabilidade:** estimativa pontual do ganho de D_s > 0 em 2025 e em 2026 separadamente;
4. **RMSE do q50:** ganho pontual de D_s ≥ 0 (a mediana não piora);
5. **Calibração:** cobertura do intervalo de 80 % do candidato em **0,80 ± 0,03**; só na `ne_eol` (a série do diagnóstico), P(y ≤ q50) do candidato em **[0,47; 0,53]**; e o desvio máximo do PIT de 10 classes do candidato **menor ou igual** ao da referência (sem piora);
6. **Controle:** na `malhadinha`, RP contra P com estimativa pontual ≥ −0,5 % **e** limite superior do IC de 95 % > 0 (a controle nunca pode piorar de forma distinguível). Se o controle falha, o portão não vale em nenhuma célula;
7. **Igualdade:** o P do estudo reproduz o quadro do `eval_report` (conf_lo, conf_hi e grade, |Δ| máx. **0**), B e H reproduzem os replays de `ne_bias_hl.py` na `ne_eol`, e a receita com mapa identidade (n_min impossível) devolve a grade de entrada bit a bit.

Se G83 vale em `s`, a recalibração da célula é **candidata a sombra** (rótulo máximo; nada é declarado por este estudo, e uma sombra pede registro prospectivo à parte). Se não vale, fica **descritiva**. O resultado de G83 é gravado na seção "Resultado", por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (com defeito injetado) e depois em verde, no padrão de `test_predictions_ignore_everything_after_the_cutoff`, em `tests/experiments/test_pit_recal.py`:

1. **Corte.** Corromper `y` e grade de todas as linhas com dia de emissão ≥ D−1 não muda a grade recalibrada das linhas de emissão ≤ D (tolerância zero). Corromper D−2 muda a de D, para provar que o teste não é vazio.
2. **Controle vermelho permanente.** Uma versão que estende a janela até D−1 (o `y` de D−1 ainda não existe na emissão) é apanhada pelo teste 1.
3. **Identidade.** Com n < `n_min` o mapa é a identidade e a saída é a entrada bit a bit; com histórico perfeitamente calibrado (PIT sintético uniforme) a saída fica a menos de uma tolerância declarada da entrada.
4. **Monotonia e limites.** `q'` não decrescente em k, entre `Q(0,01)` e `Q(0,99)`, dentro de [0, capacidade]; `u` não decrescente em [0,01; 0,99].
5. **Sentido.** Com histórico sintético de viés conhecido (y sistematicamente acima da mediana entregue), o mapa leva P(y ≤ q50') para perto de 0,5 e reduz o CRPS; com histórico sem viés, não o piora de modo material.
6. **Janela.** Só os dias D−2..D−91 do mesmo bloco entram; o bloco errado não entra; o RP_lag usa D−62..D−151.

### Família de Holm (política do ledger, item 6)

As incumbentes equivalentes na `ne_eol` são as sombras que corrigem viés, `ne_bias` e `ne_bias_hl`, e a produção. A recalibração só entra na família de promoção se vencer a incumbente equivalente (B e H) **fora da seleção**, em 2026-01-01..2026-10-12, com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50. O recorte de 2026 já foi visto pelos diagnósticos H60 e H62 (declarado). Entrando, a família passa de m = 11 para m = 12 (uma célula por série declarada); sem isso, fica descritiva (`family = false`) e m não muda.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive G83); a comparação com RP_lag, RP_pool, RH e os recortes por ano, bloco ou mês (descrevem, não decidem); qualquer variante derivada depois de ver resultado (outro K, outro λ, outro número de blocos, recalibração condicionada a outra variável, isotônica em vez do quantil empírico, mapa por mês): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, o calibrador, o `d1.py`, o `forecast_daily` nem os arquivos de `data/forecasts/`. Não aparece no site, nos endpoints nem em produto nenhum. Não declara sombra. Parâmetros livres escolhidos com dados: **0**.

### Fora do escopo

Recalibração online com atualização por observação (Marx et al.), recalibração condicionada ao regime de nuvem ou ao estado de corte, e qualquer uso do dado prospectivo. A solar das usinas não existe no projeto.

### Leituras que o registro deixa ao código

- Os nomes dos arquivos de saída de `scripts/experiments/pit_recal.py` e do `gate.json`.
- Como o bloco de 6 h é lido da coluna `hour` (a hora-alvo) do quadro.
- A construção dos arrays densos de B e H (as de `ne_bias_hl.arms`) e, na `ne_sol`, a de B por `recent_bias_correct(**NE_BIAS)` seguida de `shadow._frame(raw, "sol")`.
- O arredondamento na comparação de igualdade (a tolerância é exatamente 0 onde o texto diz "bit a bit").

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/pit_recal.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/pit_recal.py --stage describe` em 2026-10-23. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a recalibração vira candidata a sombra (portão G83), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_pit_recal.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. As leituras que o texto deixou ao código estão em "Desvio do pré-registro".

### Verificações

- NE eólica: 15414 horas pontuadas em 646 dias de emissão; mapa identidade devolve a grade de entrada bit a bit: True; B contra `ne_bias_hl.py` max |Δ| = 0.00e+00 MW, H = 0.00e+00 MW.
- NE solar: 7738 horas pontuadas em 646 dias de emissão; mapa identidade devolve a grade de entrada bit a bit: True.
- Cacimbas: 15438 horas pontuadas em 647 dias de emissão; mapa identidade devolve a grade de entrada bit a bit: True.
- Malhadinha: 15438 horas pontuadas em 647 dias de emissão; mapa identidade devolve a grade de entrada bit a bit: True.

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura = intervalo de 80 % entregue, cobertura_g = níveis 0,10 e 0,90 da grade)

**NE eólica**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 0,803 | 5032 | 0,0380 |
| B | 1082.6 | 1968.2 | 0,559 | 0,804 | 0,804 | 4966 | 0,0219 |
| H | 1101.7 | 1996.8 | 0,527 | 0,803 | 0,803 | 5125 | 0,0134 |
| RP | 1102.8 | 1990.6 | 0,525 | 0,794 | 0,794 | 5194 | 0,0119 |
| RB | 1086.1 | 1953.9 | 0,514 | 0,791 | 0,791 | 5007 | 0,0066 |
| RH | 1111.8 | 1997.8 | 0,505 | 0,788 | 0,788 | 5198 | 0,0086 |
| RP_lag | 1105.0 | 2007.4 | 0,541 | 0,795 | 0,795 | 5105 | 0,0161 |
| RP_pool | 1112.3 | 2018.8 | 0,513 | 0,794 | 0,794 | 5129 | 0,0088 |

**NE solar**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,789 | 0,800 | 2208 | 0,0077 |
| B | 488.2 | 910.7 | 0,484 | 0,790 | 0,801 | 2199 | 0,0111 |
| RP | 502.7 | 948.7 | 0,484 | 0,795 | 0,795 | 2286 | 0,0068 |
| RB | 493.2 | 923.0 | 0,491 | 0,798 | 0,798 | 2257 | 0,0070 |
| RP_lag | 512.4 | 967.0 | 0,478 | 0,786 | 0,786 | 2253 | 0,0201 |
| RP_pool | 504.2 | 956.9 | 0,487 | 0,794 | 0,794 | 2286 | 0,0075 |

**Cacimbas**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 9.7 | 17.6 | 0,523 | 0,799 | 0,803 | 43 | 0,0292 |
| RP | 9.7 | 17.8 | 0,502 | 0,796 | 0,796 | 44 | 0,0058 |
| RP_lag | 9.8 | 17.9 | 0,507 | 0,796 | 0,796 | 44 | 0,0080 |
| RP_pool | 9.7 | 17.8 | 0,500 | 0,801 | 0,801 | 44 | 0,0033 |

**Malhadinha**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 2.7 | 4.9 | 0,533 | 0,807 | 0,807 | 12 | 0,0599 |
| RP | 2.7 | 5.0 | 0,515 | 0,802 | 0,802 | 12 | 0,0162 |
| RP_lag | 2.7 | 5.1 | 0,514 | 0,790 | 0,790 | 12 | 0,0223 |
| RP_pool | 2.7 | 5.0 | 0,506 | 0,807 | 0,807 | 12 | 0,0078 |

### Ganhos de CRPS completo (IC 98,33 % de bloco de 7 dias; entre colchetes o IC de 95 %) e de RMSE do q50 (IC 95 %)

**NE eólica**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| RP vs P | +1,69 % [-0,01; +3,24] | +1,69 % [+0,39; +3,04] | +0,87 % | +2,84 % | +5,52 % [+3,59; +7,62] | +4,02 % | +7,73 % |
| RB vs B | -0,33 % [-1,25; +0,46] | -0,33 % [-1,07; +0,36] | -0,49 % | -0,10 % | +0,73 % [-0,25; +1,71] | +0,36 % | +1,26 % |
| RB vs P | +3,17 % [+1,03; +5,69] | +3,17 % [+1,26; +5,26] | +3,61 % | +2,55 % | +7,26 % [+4,63; +9,99] | +6,98 % | +7,66 % |
| RB vs H | +1,41 % [-0,84; +3,66] | +1,41 % [-0,37; +3,28] | +3,20 % | -1,19 % | +2,15 % [+0,16; +4,15] | +3,69 % | -0,25 % |
| RH vs H | -0,92 % [-1,95; -0,03] | -0,92 % [-1,75; -0,16] | -1,27 % | -0,41 % | -0,05 % [-1,02; +0,85] | -0,47 % | +0,62 % |
| RP vs B | -1,87 % [-3,91; -0,26] | -1,87 % [-3,50; -0,49] | -3,35 % | +0,20 % | -1,14 % [-2,85; +0,44] | -2,82 % | +1,34 % |
| RP vs H | -0,10 % [-1,27; +1,18] | -0,10 % [-1,09; +0,92] | +0,44 % | -0,89 % | +0,31 % [-0,77; +1,39] | +0,62 % | -0,17 % |
| RP_lag vs P | +1,49 % [+0,07; +2,81] | +1,49 % [+0,35; +2,61] | +1,29 % | +1,78 % | +4,72 % [+3,07; +6,32] | +3,47 % | +6,57 % |
| RP_pool vs P | +0,84 % [-0,80; +2,43] | +0,84 % [-0,53; +2,22] | -0,46 % | +2,67 % | +4,18 % [+2,16; +6,25] | +2,03 % | +7,37 % |
| RP vs RP_lag | +0,20 % [-1,23; +1,55] | +0,20 % [-0,95; +1,30] | -0,42 % | +1,08 % | +0,84 % [-0,42; +2,13] | +0,57 % | +1,25 % |
| RP vs RP_pool | +0,85 % [+0,18; +1,54] | +0,85 % [+0,32; +1,41] | +1,32 % | +0,17 % | +1,40 % [+0,63; +2,28] | +2,03 % | +0,40 % |

**NE solar**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| RP vs P | -1,54 % [-3,53; +0,51] | -1,54 % [-3,12; +0,11] | -2,00 % | -0,98 % | -1,19 % [-4,32; +1,72] | -1,83 % | -0,48 % |
| RB vs B | -1,04 % [-1,81; -0,18] | -1,04 % [-1,69; -0,32] | -1,25 % | -0,77 % | -1,34 % [-2,60; -0,03] | -1,61 % | -1,03 % |
| RB vs P | +0,36 % [-1,49; +2,60] | +0,36 % [-1,09; +2,21] | -0,45 % | +1,36 % | +1,56 % [-1,03; +4,41] | +0,25 % | +3,01 % |
| RP_lag vs P | -3,52 % [-5,90; -1,31] | -3,52 % [-5,41; -1,64] | -4,71 % | -2,06 % | -3,14 % [-6,24; -0,48] | -4,53 % | -1,60 % |
| RP_pool vs P | -1,85 % [-4,21; +0,39] | -1,85 % [-3,69; -0,01] | -2,62 % | -0,90 % | -2,06 % [-5,64; +1,33] | -3,05 % | -0,98 % |
| RP vs RP_lag | +1,91 % [+0,49; +3,61] | +1,91 % [+0,75; +3,27] | +2,58 % | +1,06 % | +1,89 % [+0,70; +3,42] | +2,59 % | +1,10 % |
| RP vs RP_pool | +0,30 % [-0,12; +0,73] | +0,30 % [-0,07; +0,66] | +0,60 % | -0,08 % | +0,86 % [+0,31; +1,44] | +1,18 % | +0,49 % |

**Cacimbas**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| RP vs P | -0,53 % [-1,25; +0,16] | -0,53 % [-1,13; +0,04] | -0,40 % | -0,72 % | -1,36 % [-2,08; -0,74] | -1,53 % | -1,09 % |
| RP_lag vs P | -1,03 % [-1,78; -0,23] | -1,03 % [-1,67; -0,38] | -1,46 % | -0,39 % | -1,43 % [-2,14; -0,72] | -1,80 % | -0,81 % |
| RP_pool vs P | -0,48 % [-1,23; +0,22] | -0,48 % [-1,07; +0,10] | -0,38 % | -0,64 % | -1,33 % [-2,01; -0,67] | -1,46 % | -1,11 % |
| RP vs RP_lag | +0,50 % [-0,54; +1,49] | +0,50 % [-0,33; +1,33] | +1,05 % | -0,33 % | +0,07 % [-0,88; +0,91] | +0,27 % | -0,28 % |
| RP vs RP_pool | -0,05 % [-0,36; +0,26] | -0,05 % [-0,30; +0,22] | -0,02 % | -0,08 % | -0,03 % [-0,50; +0,44] | -0,06 % | +0,02 % |

**Malhadinha**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| RP vs P | -0,24 % [-1,61; +1,13] | -0,24 % [-1,35; +0,96] | +0,54 % | -1,41 % | -3,49 % [-5,10; -1,96] | -3,35 % | -3,74 % |
| RP_lag vs P | -2,65 % [-4,42; -1,16] | -2,65 % [-4,08; -1,35] | -1,69 % | -4,11 % | -5,26 % [-7,19; -3,58] | -3,88 % | -7,67 % |
| RP_pool vs P | -0,84 % [-2,17; +0,50] | -0,84 % [-1,98; +0,29] | -0,66 % | -1,11 % | -1,95 % [-3,36; -0,58] | -2,40 % | -1,15 % |
| RP vs RP_lag | +2,35 % [+0,95; +3,78] | +2,35 % [+1,20; +3,56] | +2,19 % | +2,59 % | +1,68 % [+0,22; +3,13] | +0,51 % | +3,65 % |
| RP vs RP_pool | +0,60 % [-0,25; +1,44] | +0,60 % [-0,05; +1,27] | +1,19 % | -0,29 % | -1,51 % [-2,76; -0,28] | -0,93 % | -2,55 % |

### P(y ≤ q50) por bloco de 6 h-alvo, NE eólica (ideal 0,50)

| braço | 00–05 | 06–11 | 12–17 | 18–23 |
|---|---|---|---|---|
| P | 0,511 | 0,717 | 0,682 | 0,545 |
| B | 0,503 | 0,609 | 0,599 | 0,523 |
| H | 0,476 | 0,572 | 0,569 | 0,490 |
| RP | 0,504 | 0,543 | 0,532 | 0,522 |
| RB | 0,506 | 0,525 | 0,515 | 0,510 |

### Portão G83

| item | NE eólica | NE solar | Cacimbas |
|---|---|---|---|
| 1 CRPS de D_s ≥ 1,0 % e IC > 0 | não vale | não vale | não vale |
| 2a candidato contra P com IC > 0 | vale | não vale | não vale |
| 2b RB contra H com IC > 0 | não vale | n/a | n/a |
| 3 ganho > 0 em 2025 e 2026 | não vale | não vale | não vale |
| 4 RMSE do q50 ≥ 0 | vale | não vale | não vale |
| 5 cobertura 0,80 ± 0,03 | vale | vale | vale |
| 5 PIT sem piora | vale | vale | vale |
| 5 P(y ≤ q50) em [0,47; 0,53] | vale | n/a | n/a |
| 7 igualdade | vale | vale | vale |
| 6 controle (Malhadinha: RP contra P -0,24 %, IC 95 % [-1,35 %; +0,96 %]) | vale | vale | vale |

- NE eólica: D_s = RB contra B, CRPS -0,33 % [-1,25; +0,46]; **G83 não vale**.
- NE solar: D_s = RP contra P, CRPS -1,54 % [-3,53; +0,51]; **G83 não vale**.
- Cacimbas: D_s = RP contra P, CRPS -0,53 % [-1,25; +0,16]; **G83 não vale**.

**Resultado de G83:** **não vale** em nenhuma célula: a recalibração fica **descritiva**, nada é emitido nem declarado.

<!-- G83 {"cells": {"cacimbas": false, "ne_eol": false, "ne_sol": false}, "control": true, "holds": false} -->

### Família de Holm (relato)

Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, CRPS completo e RMSE do q50 do candidato contra a produção e contra as incumbentes equivalentes (a entrada pede G83 e todos os limites inferiores > 0):

- NE eólica (RB): contra B CRPS -0,10 % [-1,16; +0,93], RMSE +1,26 % [-0,21; +2,69]; contra P CRPS +2,55 % [-0,41; +5,07], RMSE +7,66 % [+3,77; +11,51]; contra H CRPS -1,19 % [-3,52; +0,49], RMSE -0,25 % [-2,97; +1,71] → não entra na família.
- NE solar (RP): contra P CRPS -0,98 % [-2,59; +0,44], RMSE -0,48 % [-2,73; +1,63] → não entra na família.
- Cacimbas (RP): contra P CRPS -0,72 % [-1,23; -0,12], RMSE -1,09 % [-1,71; -0,38] → não entra na família.

### Leitura (descritiva, não é veredito)

1. Na eólica do NE a recalibração faz o que a ideia previa para a mediana: P(y ≤ q50) de P 0,614 vai a 0,525 em RP (por bloco de 6 h, 0,717 e 0,682 de manhã e à tarde vão a 0,543 e 0,532) e o PIT fica mais plano (desvio máximo 0,038 → 0,012). Contra a produção, RP ganha +1,69 % de CRPS (IC 95 % [+0,39; +3,04]; IC 98,33 % [−0,01; +3,24], por pouco não exclui 0) e +5,52 % de RMSE do q50.
2. Mas a `ne_bias` (B) já corrige a mesma coisa melhor: RP contra B é −1,87 % [−3,91; −0,26], e a recalibração **não acrescenta** nada por cima de B (RB contra B −0,33 % [−1,25; +0,46]) nem de H (RH contra H −0,92 % [−1,95; −0,03], pior). O item 1 do portão falha na célula decisiva; RB contra H (+1,41 % [−0,84; +3,66]) também inclui 0.
3. Na solar do NE (RP contra P −1,54 %) e nas usinas (Cacimbas −0,53 %, Malhadinha −0,24 %) a recalibração piora o CRPS apesar de achatar o PIT, porque P já é calibrado nessas séries (desvio de PIT da NE solar 0,008) e o mapa de 90 dias só acrescenta ruído de estimação. A Malhadinha, controle, não piora de modo distinguível (IC 95 % [−1,35; +0,96]).
4. A recência importa: o mapa velho (RP_lag) é pior que o recente em todas as séries (NE solar −3,52 % contra P, RP contra RP_lag +1,91 %) e o mapa único para as 24 horas (RP_pool) perde o ganho do bloco na eólica (RP contra RP_pool +0,85 % [+0,18; +1,54]).
5. Conclusão para a decisão: **descartar** como sombra própria (G83 não vale em nenhuma célula, nada a declarar). O que a H83 deixa é um fato: uma recalibração por PIT de 90 dias recupera quase todo o ganho da correção de viés (+1,69 % contra +3,5 % da `ne_bias` sobre a produção), então o viés da mediana, e não a forma da CDF, é o que sobra a corrigir na eólica do NE.

## Desvio do pré-registro

Escrito em 2026-10-23, **antes** de qualquer número da recalibração (nenhuma grade recalibrada foi pontuada; as únicas leituras de dado real foram as de P, para a escolha das leituras abaixo: a forma do quadro do `eval_report` e a diferença entre a mediana da grade e o `q0.5` do quadro). A seção "## Pré-registro" não muda (sha256 `9f3cb28cc8aa…82638`). São leituras que o texto deixou ao código, ou que ele torna ambíguas; nenhuma muda o método, os braços, as métricas ou o portão.

1. **A mediana de todos os braços é o nível 0,50 da grade.** Na `ne_eol` a mediana da grade de P é o `q0.5` recortado do quadro (|Δ| = 0); na `ne_sol` e nas usinas a grade pode diferir do `q0.5` do quadro (medido antes: até 652,7 MW na `ne_sol`, 0 em Cacimbas e Malhadinha). Para que o candidato e a referência sejam comparados pela mesma definição, o RMSE do q50 e o P(y ≤ q50) de **todos** os braços usam a mediana da grade (`q'_50` nos braços R).
2. **Cobertura.** Nos braços P, B e H é a do intervalo entregue (`conf_lo`, `conf_hi`, recortados a [0, capacidade]), como o texto diz; nos braços R é a da faixa recalibrada (níveis 0,10 e 0,90). O relato traz também a cobertura pelos níveis 0,10 e 0,90 da grade para todos os braços (`cobertura_g`). O item 5 do portão usa a cobertura do candidato contra 0,80 ± 0,03 (a de R, pela grade).
3. **Teste de vazamento 1.** O texto diz "corromper `y` e grade das linhas com dia de emissão ≥ D−1 não muda a grade recalibrada das linhas de emissão ≤ D". A grade das linhas de D−1 e D é a própria entrada delas e muda, por definição. O teste corrompe o `y` de todas as linhas com dia de emissão ≥ D−1 e, à parte, `y` e grade das linhas com dia de emissão ≥ D+1; em ambos, a saída dos dias ≤ D fica idêntica (tolerância zero). A janela que lê D−1 (`lag = −1`) é o controle vermelho e é apanhada.
4. **Linhas pontuadas.** As de 2025-01-01..2026-10-12 com `y` observado, grade finita e intervalo entregue finito em **todos** os braços do quadro da série (P, B, H, RP, RB, RH, RP_lag, RP_pool), solar com `clearsky_ghi` > 0.
5. **Igualdade (item 7).** P é o próprio quadro do `eval_report` (igualdade por construção); na `ne_eol`, B e H são recalculados por `shadow.NE_BIAS` e `shadow.hl_bias_correct` e comparados com as grades de `ne_bias_hl.arms` (|Δ| máx. exatamente 0); a receita com `n_min` = 10^9 devolve a grade de entrada bit a bit em todas as séries.
6. **IC.** O ganho de CRPS usa `algo_gate.block_skill_ci` (a reamostragem de `night_blend.crps_block_skill`, com os percentis de 98,33 % ou de 95 %, 1000 sorteios, semente 0); o de RMSE usa `models.d1.block_bootstrap_skill` (95 %). Os recortes por ano e a "Família de Holm" usam o IC de 95 % do recorte (2026-01-01..2026-10-12).
7. **PIT.** O desvio máximo do PIT de 10 classes de cada braço usa `pit_values` com semente 0 sobre as linhas pontuadas do braço.
8. **Saídas.** `data/processed/pit_recal/gate.json`; a seção "## Resultado" é gerada pelo script e gravada só se o sha256 do pré-registro confere.
