# ECMWF AIFS como 4º modelo no D+1 (eólica e solar)

## Pré-registro

Escrito e commitado em 2026-10-17 **antes** de baixar qualquer dado novo do AIFS e antes de rodar qualquer variante. O hash do commit está na seção "Resultado". Tudo abaixo vale como evidência de **desenvolvimento**: o período 2025-26 já foi visto por vários estudos do projeto, e a promoção exige o placar prospectivo (≥ 90 dias, `config/eval_protocol.toml`), não este teste.

### Hipótese

Acrescentar as previsões do ECMWF AIFS (`ecmwf_aifs025_single`, NWP de aprendizado de máquina, saída de 6 em 6 h) às features de produção (GFS + IFS 0,25° + ICON) reduz o RMSE do q50 do D+1 em pelo menos 2 %, em pelo menos duas das três séries eólicas, sem piorar a solar. H0: o AIFS não traz informação além de GFS+IFS+ICON.

O que já se sabe (`docs/results/multi_nwp.md` §5, exploratório): contra o GFS sozinho, nas mesmas linhas e sem calibração, o AIFS deu RMSE −7,6 % em Cacimbas e −11,3 % em Malhadinha. Isso não responde à pergunta de agora (AIFS **sobre** GFS+IFS+ICON); fica registrado como informação prévia, e não foi usado para escolher nada abaixo. Os caches do AIFS das duas usinas já existiam em `data/raw/open_meteo/ecmwf_aifs025_single/` antes deste estudo; os dos 5 sítios do NE não.

### Séries

| série | alvo | modelo (a "produção" de cada série) |
|---|---|---|
| `ne_eol` | eólica do Nordeste (ONS), sítios Fortaleza, Mossoró, Caetité | LightGBM quantílico padrão, sem correção de viés (`operational_d1`) |
| `ne_sol` | solar do Nordeste (ONS), sítios Juazeiro, Petrolina, Caetité | idem; calibrador `mondrian_median_aci_sunrise` |
| `cacimbas` | usina eólica (86,1 MW) | receita eólica de `plants_d1.recipe`: `WIND_PARAMS` + parada antecipada + correção de viés de 14 dias, antes da calibração |
| `malhadinha` | usina eólica (23,1 MW) | idem |

O **conjunto** em produção das usinas eólicas (mistura LightGBM + Analog Ensemble + N-HiTS + TFT, `d1_ensemble`) **não** é rodado: o teste é sobre o membro LightGBM com a receita de produção. Se o AIFS ajudar só o LightGBM, o ganho no conjunto pode ser menor; isso fica como limitação, não como resultado.

As três séries eólicas não são independentes: Cacimbas e Malhadinha são do mesmo complexo (Ibiapaba, CE) e o NE eólico contém Fortaleza (CE). Dois passes vindos só das duas usinas contam como um efeito regional; o relatório dirá isso.

### Braços (mesmas linhas, mesmo modelo, mesmos hiperparâmetros, mesma calibração)

- **P (produção):** as features de produção, GFS + IFS + ICON (`BASE_FEATURES` + 5 colunas por modelo e por sítio, `nwp_feature_names`).
- **A (produção + AIFS):** P mais as 5 colunas do AIFS por sítio (`nwp_aifs_<var>_<sítio>`: radiação, vento a 100 m, nuvens, temperatura e a radiação do rótulo seguinte), exatamente como os outros modelos entram. Sem seleção de colunas.
- **Controles informativos (não entram no critério):**
  - **placebo:** P mais as colunas do AIFS com os dias embaralhados (`multi_nwp.shuffle_days`, semente 0): o piso de ruído de somar 15 ou 5 colunas.
  - **P_longo:** a produção treinada desde 2024-03-01 (como é hoje), pontuada nas mesmas linhas de teste. Mede quanto a janela curta de treino do experimento custa; o ganho do AIFS só é comparável com o de A contra P (mesma janela).

**Interpolação de 6 h para 1 h.** Nenhuma interpolação própria. O AIFS single só tem saída de 6 em 6 h, e a API do Open-Meteo devolve a série horária já interpolada no servidor (suave no vento; na radiação, preservando o ciclo solar). O mesmo produto vem da Single Runs API na emissão ao vivo, então o treino e o serviço usam o mesmo método. Skew medido em `multi_nwp.md` §2: nos passos nativos (hora UTC múltipla de 6) 100 % iguais; nos demais, diferença média de 0,05 a 0,58 km/h no vento. Alternativas (interpolação linear própria, índice de céu claro para a radiação) **não** são testadas.

**Versão disponível na emissão.** A mesma regra dos outros NWPs: emissão em D às 13:00 BRT, atraso de publicação de 8 h (`MODEL_AVAILABILITY_DELAY["ecmwf_aifs025_single"]`, medido em 5,8 h), `select_version` com `_previous_day1/2` pela rodada do próprio modelo, e o `assert_point_in_time` de `plant_frame`/`build_frames`. O AIFS não ganha nem perde horas em relação a isso.

### Janelas

- Treino a partir de **2025-02-19** (o vento a 100 m do AIFS começa em 2025-02-18). Nenhuma linha anterior entra nos braços P e A.
- Walk-forward com refit mensal (`fit_plant_model` / `fit_month_model`), alvos ≤ D−1 23:00 do primeiro dia do mês, **a partir de 2025-05-01**. Maio a agosto de 2025 são aquecimento do calibrador e da correção de viés, **não pontuados**.
- **Teste (pontuado): dias de emissão a partir de 2025-09-01** até o último com alvo observado (a série do ONS vai até 2026-10-15).
- Linhas: só as em que as 4 NWPs (GFS, IFS, ICON, AIFS) têm todas as colunas presentes; os mesmos para P, A e placebo. Se mais de 3 % das linhas observadas saírem por buraco, o estudo para e investiga (regra de `MAX_DROPPED_SHARE` da produção).
- Sem ajuste de hiperparâmetros, de features ou de janela: tudo vem da produção. Execução única; um erro de código corrigido e re-executado fica registrado em "Desvios", e nada do que está aqui muda depois de ver o resultado.

### Calibração

A da produção de cada série: `CALIBRATOR[tech]` (`mondrian_median_aci` na eólica, `mondrian_median_aci_sunrise` na solar) por `conformalize`, depois da correção de viés nas usinas. Mesma configuração nos dois braços, sem nenhum ajuste.

### Métricas

- **Primária:** RMSE do q50 (MW), sobre todas as horas dos dias de teste (24 h por dia, inclusive a noite da solar), P contra A. Ganho = 1 − RMSE(A)/RMSE(P).
- **IC:** `models.d1.block_bootstrap_skill(y, q50_A, q50_P, dia_de_emissão)` com os padrões (bloco móvel de **7 dias** `block_days=7`, 1000 sorteios, semente 0, IC 95 %). É o IC que a tabela reporta.
- **Secundárias:** CRPS central de 3 pontos (`crps_quantile` com q10/q50/q90 brutos, MW; comparável só entre previsões com os mesmos níveis), cobertura do intervalo calibrado de 80 % (solar: só horas com `clearsky_ghi > 0`) e sua largura. Diagnóstico, não portão. Também o ganho por metade do teste (set/2025 a fev/2026 e mar/2026 em diante).

### Critério de sucesso (fixado aqui)

Para cada série, o ganho é o do RMSE do q50 acima. O **valor-p** de cada série é unilateral (H1: A melhor que P), a fração de 10 000 sorteios (mesmo bloco móvel de 7 dias, semente 0) com ganho ≤ 0, com +1 no numerador e no denominador. A **correção de Holm** é sobre as 4 séries (m = 4). Uma série "melhora de forma significativa" se o valor-p ajustado por Holm for ≤ 0,025 (sem correção isso é equivalente a o IC 95 % bilateral excluir 0).

- **Sucesso:** em **pelo menos 2 das 3 séries eólicas** (`ne_eol`, `cacimbas`, `malhadinha`) o ganho pontual é **≥ 2 %** e a série melhora de forma significativa (Holm), **e** a solar do NE (`ne_sol`) não piora de forma significativa (limite superior do IC 95 % do ganho ≥ 0, IC sem correção, que é mais exigente).
- **Candidato a sombra prospectiva:** o critério de sucesso é cumprido. Nada vira produção por este estudo.
- **Rejeitado:** o critério não é cumprido **e** (a solar piora de forma significativa **ou** em pelo menos 2 das 3 eólicas o limite superior do IC 95 % do ganho é < 2 %, isto é, os dados excluem um ganho de 2 %).
- **Inconclusivo:** o resto (o critério não é cumprido, mas os ICs ainda comportam um ganho de 2 % em pelo menos 2 eólicas; poder insuficiente com cerca de 14 meses de teste).

### Fora do escopo

Ensemble de produção das usinas (ver acima); AIFS no lugar do GFS; AIFS na semana e na manhã; interpolação própria; leads além de D+1; AIFS ensemble (`ecmwf_aifs025_ens`, sem histórico por rodada). Este estudo não toca em `src/`, nos scripts de produção, nos workflows nem em `config/eval_protocol.toml`.

### Como rodar

```
PYTHONPATH=src:scripts python scripts/experiments/aifs_d1.py --stage fetch
PYTHONPATH=src:scripts python scripts/experiments/aifs_d1.py --stage evaluate
```

## Resultado

Executado em 2026-10-17. Ordem dos commits e dos dados:

| passo | quando (BRT) | o quê |
|---|---|---|
| `2423696` | 09:35:48 | pré-registro (esta página, só a seção acima) |
| download | 09:37:53 a 09:38:35 | caches do AIFS dos 5 sítios do NE (`data/raw/open_meteo/ecmwf_aifs025_single/`); 2026 das usinas atualizado às 09:38 |
| `364b1bf` | 09:49:49 | `scripts/experiments/aifs_d1.py` e `tests/experiments/test_aifs_d1.py` |
| execução | 09:40 a 09:49 | `--stage evaluate`, 4 séries (as caminhadas do Cacimbas, P/A/placebo, rodaram às 09:39 numa primeira tentativa que parou antes de qualquer métrica, ver "Desvios") |

Dados e disponibilidade (API de previsões históricas, `previous_day1/2`, conferido por `--stage fetch`, `data/processed/aifs_d1/fetch_report.json`): nos 7 pontos (5 do NE e 2 usinas) o vento a 100 m do `ecmwf_aifs025_single` começa em 2025-02-18 00:00 UTC e a radiação em 2025-02-17 22:00 UTC; 100 % não nulo de 2025-02-19 em diante, até o fim do arquivo (2026-10-19). Em 2024 tudo é nulo, como esperado. Janela efetiva: 14.238 linhas (NE) e 14.310 (usinas) de treino e teste desde 2025-02-19, depois de tirar 162 horas com buraco em alguma das 4 NWPs (1,1 %, abaixo dos 3 % da regra). Teste pontuado: 2025-09-01 a 2026-10-14 nas usinas (406 dias, 9.654 horas) e a 2026-10-11 no NE (403 dias, 9.582 horas; o armazenamento do ONS do NE termina em 2026-10-12). Os mesmos horários nos quatro braços de cada série.

Todos os ICs abaixo são `block_bootstrap_skill` (blocos móveis de 7 dias, 1000 sorteios, IC 95 %); o ganho é 1 − RMSE(braço)/RMSE(P), positivo = melhor que a produção. O CRPS é o central de 3 pontos (q10/q50/q90 brutos).

### ne_eol (eólica do Nordeste, 3 sítios)

| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS (MW) | ganho de CRPS vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |
|---|---|---|---|---|---|---|
| P, GFS+IFS+ICON | 2033,83 | — | 935,84 | — | 0,795 (0,591) | 4958,7 |
| **A, P + AIFS** | **1948,78** | **+4,18 % (+2,40; +5,89)** | 901,49 | +3,67 % (+2,03; +5,11) | 0,793 (0,592) | 4799,4 |
| placebo | 2035,90 | −0,10 % (−1,08; +0,77) | 935,23 | +0,07 % (−0,73; +0,79) | 0,795 (0,592) | 4945,3 |
| P_longo (treino desde 2024-03) | 2062,22 | −1,40 % (−5,84; +2,84) | 933,04 | +0,30 % (−3,41; +3,80) | 0,795 (0,635) | 4800,7 |

A vs P: p unilateral 0,0001, Holm 0,0004. Por metade: +4,88 % (set/2025 a fev/2026), +3,43 % (mar/2026 em diante). A vs P_longo: +5,50 % (+1,76; +9,15).

### ne_sol (solar do Nordeste, 3 sítios)

| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS (MW) | ganho de CRPS vs P (IC 95 %) | cobertura 80 % diurna (bruta) | largura (MW) |
|---|---|---|---|---|---|---|
| P, GFS+IFS+ICON | 663,33 | — | 211,56 | — | 0,798 (0,721) | 2220,4 |
| A, P + AIFS | 660,98 | +0,35 % (−1,32; +1,69) | 211,82 | −0,12 % (−1,31; +0,81) | 0,797 (0,722) | 2218,6 |
| placebo | 660,49 | +0,43 % (−0,71; +1,47) | 211,82 | −0,13 % (−1,08; +0,65) | 0,794 (0,720) | 2213,2 |
| P_longo | 674,06 | −1,62 % (−5,17; +2,17) | 213,49 | −0,91 % (−3,61; +1,84) | 0,796 (0,750) | 2198,7 |

A vs P: p unilateral 0,3555, Holm 0,3555. Por metade: −0,18 %, +0,72 %. O placebo ganha o mesmo que o AIFS: não há efeito do AIFS na solar, nem para melhor nem para pior.

### cacimbas (eólica, 86,1 MW)

| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS (MW) | ganho de CRPS vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |
|---|---|---|---|---|---|---|
| P, GFS+IFS+ICON | 17,100 | — | 7,631 | — | 0,810 (0,767) | 43,6 |
| A, P + AIFS | 16,942 | +0,92 % (+0,10; +1,69) | 7,527 | +1,37 % (+0,52; +2,24) | 0,807 (0,768) | 42,9 |
| placebo | 17,177 | −0,45 % (−0,88; −0,08) | 7,658 | −0,35 % (−0,77; +0,03) | 0,810 (0,771) | 43,7 |
| P_longo | 17,069 | +0,18 % (−1,52; +1,41) | 7,558 | +0,96 % (−0,55; +2,24) | 0,808 (0,794) | 43,1 |

A vs P: p unilateral 0,0207, **Holm 0,0414**. Por metade: +0,40 %, +1,47 %. A vs P_longo: +0,74 % (−0,66; +2,39).

### malhadinha (eólica, 23,1 MW)

| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS (MW) | ganho de CRPS vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |
|---|---|---|---|---|---|---|
| P, GFS+IFS+ICON | 4,743 | — | 2,062 | — | 0,806 (0,742) | 11,9 |
| **A, P + AIFS** | **4,643** | **+2,10 % (+0,91; +3,52)** | 2,012 | +2,43 % (+1,37; +3,65) | 0,809 (0,746) | 11,6 |
| placebo | 4,741 | +0,03 % (−0,31; +0,40) | 2,061 | +0,02 % (−0,28; +0,33) | 0,808 (0,743) | 11,8 |
| P_longo | 4,651 | +1,95 % (−0,04; +3,59) | 2,017 | +2,15 % (+0,23; +3,73) | 0,807 (0,787) | 11,4 |

A vs P: p unilateral 0,0005, Holm 0,0015. Por metade: +0,99 %, +3,29 %. A vs P_longo: +0,16 % (−2,13; +2,89).

### Veredito contra o critério pré-registrado

| série | ganho (IC 95 %) | p unilateral | p com Holm (m = 4) | ganho ≥ 2 % e Holm ≤ 0,025 |
|---|---|---|---|---|
| `ne_eol` | +4,18 % (+2,40; +5,89) | 0,0001 | 0,0004 | **sim** |
| `malhadinha` | +2,10 % (+0,91; +3,52) | 0,0005 | 0,0015 | **sim** (por 0,1 ponto) |
| `cacimbas` | +0,92 % (+0,10; +1,69) | 0,0207 | 0,0414 | não (ganho < 2 % e Holm > 0,025; o limite superior do IC, 1,69 %, é < 2 %) |
| `ne_sol` (guarda) | +0,35 % (−1,32; +1,69) | 0,3555 | 0,3555 | a solar não piora de forma significativa: o limite superior do IC é > 0 |

Duas das três séries eólicas passam e a solar não piora: **o critério de sucesso é cumprido**. Pelas regras do pré-registro, o veredito é **candidato a sombra prospectiva**. Nada vira produção por este estudo.

Leitura honesta do tamanho da evidência:

- O ganho do AIFS **sobre** GFS+IFS+ICON é bem menor que o medido contra o GFS sozinho (−7,6 % e −11,3 % em `multi_nwp.md` §5): a maior parte do que o AIFS trazia já está no IFS e no ICON. Em Cacimbas, a maior usina, sobra quase nada (+0,9 %).
- O Malhadinha passa por uma margem pequena: 2,099 % contra o limiar de 2 %, e o IC 95 % vai de +0,9 a +3,5 %. Um limiar pouco diferente inverteria a contagem para 1 de 3 (o NE eólico, +4,2 %, passa com folga).
- Cacimbas e Malhadinha são o mesmo complexo (Ibiapaba) e tiveram resultados diferentes (+0,9 % e +2,1 %), então o efeito não é uniforme. A evidência independente de maior peso é o NE eólico (3 sítios, +4,2 %, positivo nas duas metades do teste); o Malhadinha é um segundo passe marginal.
- Os placebos ficam entre −0,45 % e +0,43 %, o piso de ruído de somar colunas. Os passes eólicos (+4,2 % e +2,1 %) estão acima dele; Cacimbas (+0,9 %) tem o placebo mais negativo e o contraste com ele é de uns 1,4 ponto.
- `A` contra `P_longo` (a produção como ela é hoje, treino desde 2024-03): o AIFS com a janela curta já supera a produção com a janela longa no NE eólico (+5,5 %, IC +1,8 a +9,2 %), e empata nas usinas (+0,7 % e +0,2 %, ICs cobrindo zero). Isto é informativo: uma produção com AIFS e janela longa só existirá quando o histórico do AIFS tiver crescido (hoje ~20 meses, contra 31 do IFS).
- Cobertura calibrada de 80 % em 0,79 a 0,81 em todas as séries e braços (faixa 0,75 a 0,85), e a largura do intervalo cai um pouco onde o erro cai. O CRPS segue o RMSE (ganhos de 3,7 % no NE eólico, 2,4 % no Malhadinha, 1,4 % no Cacimbas, ~0 na solar).
- Janela de teste: 14 meses, um único ciclo anual quase completo; o ganho por metade do teste é positivo em todas as séries eólicas, mas as metades são curtas (Cacimbas +0,4 %, +1,5 %).
- Este é o resultado de desenvolvimento, sem holdout puro. Não cobre o conjunto de produção das usinas eólicas (LightGBM + Analog Ensemble + N-HiTS + TFT): só o membro LightGBM com a receita.

### Desvios do protocolo

1. **Primeira execução parou antes de qualquer métrica.** `complete_rows` recusou o braço `P_longo` (RuntimeError: "fresh NWP run missing in 13,9 %"), porque o quadro de produção continha as colunas do AIFS, e o início do arquivo do AIFS conta como "rodada mais velha usada" nas linhas anteriores a 2025-02. Correção: `P_longo` usa um quadro construído só com GFS+IFS+ICON (o quadro de produção de verdade; as features são idênticas, conferido por `assert`). Os braços P, A e placebo já tinham rodado, não mudaram e foram reaproveitados do cache. Nenhuma métrica tinha sido calculada nem vista antes dessa correção.
2. **Cacimbas rodou sozinho uma vez** (teste de fumaça do script corrigido) antes das quatro séries; as caminhadas são determinísticas e a execução completa leu os mesmos caches. Depois de ver aquele resultado, nada foi mudado.
3. **Valor-p de Holm por réplica do bootstrap.** `block_bootstrap_skill` só devolve o IC; o valor-p vem de 10.000 sorteios do mesmo esquema de blocos (`block_draws`), cuja equivalência com a função de produção a 1000 sorteios é testada (`tests/experiments/test_aifs_d1.py`). Os ICs reportados são os da função de produção.
4. **Série do NE termina em 2026-10-11** e as usinas em 2026-10-14 (limites dos armazenamentos do ONS), e não há um período comum; os ganhos são comparáveis só dentro de cada série.
5. **Arquivos que existiam antes do pré-registro:** os caches do AIFS das duas usinas para 2024 e 2025 (baixados em 2026-10-14 para `multi_nwp.md` §5) foram reaproveitados; o 2026 foi atualizado. Os dos 5 sítios do NE foram baixados depois do pré-registro. Os caches de GFS, IFS e ICON foram lidos como estavam, sem novo download.
6. **Árvore de trabalho sem commit.** Durante a execução, `scripts/operational_d1.py`, `scripts/plants_d1.py` e `src/models/d1.py` tinham edições de outras frentes, ainda sem commit (portão de promoção do refit, arquivo de modelos, metadados do artefato; hash do diff: `57bbc750e8bc`). Nenhuma toca o caminho de montagem de quadros, ajuste, caminhada, viés ou calibração usado aqui (conferido nos trechos do diff), mas a execução não é a de um commit limpo.

### Recomendação

**Candidato a sombra prospectiva**, com o escopo que a evidência sustenta:

- Rodar o braço `A` (produção + AIFS) em sombra, sem emitir, ao lado da produção, por **no mínimo 90 dias**, como manda `config/eval_protocol.toml`, e decidir pelo placar prospectivo com este mesmo critério (ganho ≥ 2 % de RMSE do q50, Holm, solar sem piora). Prioridade: NE eólico (o sinal mais forte). Malhadinha é marginal; Cacimbas, pelo resultado, provavelmente não passa, mas custa pouco acompanhar. Solar: não vale incluir o AIFS (sem efeito).
- Não promover nem refazer artefatos com base neste teste. O custo de produção a considerar antes da sombra: o AIFS entra na emissão ao vivo pela Single Runs API (mais chamadas por emissão), com o fallback do artefato sem AIFS (como o dos outros modelos) e o treino com histórico curto (~20 meses hoje); o ganho pode mudar com a janela mais longa.
- Para o conjunto das usinas eólicas, repetir o teste com o conjunto completo antes de qualquer promoção.

### Reprodução

```
PYTHONPATH=src:scripts python scripts/experiments/aifs_d1.py --stage fetch      # ~1 min
PYTHONPATH=src:scripts python scripts/experiments/aifs_d1.py --stage evaluate   # ~9 min a frio (NE: ~40 s por caminhada; usina: 11 a 20 s)
```

Saídas brutas (fora do git): `data/processed/aifs_d1_results.json`, `data/processed/aifs_d1_report.md`, caches das caminhadas em `data/processed/aifs_d1/`.
