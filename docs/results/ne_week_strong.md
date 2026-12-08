# A semana da solar do NE (H125) contra uma referência forte com dia da semana (H132)

## Pré-registro

Escrito em 2026-11-04 (BRT) **antes** de qualquer código deste estudo e de qualquer número do braço novo. Antes do congelamento leu-se só código e documentos: `docs/results/ne_week.md` (H125, **com o resultado**), `scripts/experiments/ne_week.py`, `docs/results/strong_baseline.md` (H57, com o resultado), `scripts/experiments/strong_baseline.py`, `docs/results/ne_points_linear_qr.md` (H122, com o resultado), `scripts/plants_week.py` (`daily_table`) e `scripts/operational_d1.py` (`BASE_FEATURES`, `cached_walk_forward`). Nenhum modelo foi ajustado e nenhuma linha do braço novo existe.

**O que já se conhece, e por isso não é evidência nova:** todos os números da H125, inclusive W contra B0 (o mesmo LightGBM sem o tempo, que já tem dia da semana): de +3,65 % a +6,27 % de skill em RMSE da energia diária na solar, com o IC de k = 5 incluindo 0. Também se conhece o resultado da H57 na solar do NE D+1 (o LightGBM ganha da regressão linear por hora com `alpha` 1e-3 por +4,59 % de CRPS e empata com o melhor `alpha`, 1e-2).

### Pergunta

A H125 deu à solar do NE uma semana (D+2..D+6) porque W ganhou das três referências pré-registradas: P1, P7 e C. Nenhuma das três tem dia da semana, e a solar do NE tem corte forte no domingo (72 % da média de 28 dias). A pergunta é se a vitória sobrevive a uma referência forte que tem o calendário e a mesma informação de W.

### Hipótese

**H132:** na solar do NE agregado, para cada k = 2..6, a energia diária de D+k prevista por W (o braço da H125, sem mudança) erra menos (RMSE da energia diária) do que R, uma regressão quantílica linear por hora com as mesmas features de W.

### Braços

| braço | o que é |
|---|---|
| **W** | o braço W da H125, lido do cache gravado (`operational_d1_preds_ne_week_sol_d<k>_W.parquet`), sem re-treino. O script confere que o cache bate com o quadro reconstruído (as mesmas chaves `(issue_date, hour)` e o mesmo `y`). |
| **R** (referência forte, nova) | a regressão quantílica linear por hora da H57, código sem mudança (`strong_baseline.design`, `fit_predict_hour`, `qr_walk_forward`). Uma regressão por hora-alvo e por τ ∈ {0,1; 0,5; 0,9}, `QuantileRegressor(solver="highs")`, alvo `y / scale`. Usa **as mesmas features de W**: `BASE_FEATURES` (sem `hour`, já que é um modelo por hora; `dow` em 6 indicadoras; `doy_sin`, `doy_cos`, `hol_today`, `clearsky_ghi`, as 4 defasagens divididas por `scale`, `kt_d1`, ONI) mais o NWP do ponto `cacimbas` de GFS e IFS nas versões `(k, k+1)`. O quadro é o mesmo da H125 (`ne_week.frames`), com as mesmas linhas. O refit é mensal com o corte `obs_cutoff` do primeiro dia de emissão do mês e treino desde 2024-03-01. Os meses vão de 2025-01 em diante: R não tem calibrador, então não precisa de aquecimento, e o modelo de um mês só depende do corte. A energia do dia é a soma das 24 horas do q0.5 cru, como em W. |
| **B0** (descritivo) | o braço B0 da H125, lido do cache. O ponto e o IC já são conhecidos; aqui entra só o p de DM, como descrição, fora do portão. |

**`alpha` (penalidade L1):** o **primário é 1e-3**, o pré-registrado da H57, sem ajuste. Na sensibilidade entram 1e-2 e 3e-2, a grade da H122. O melhor dos três, escolhido na própria janela, é **otimista para R** de propósito.

### Linhas e métricas

Dias de emissão de 2025-01-01 ao último com o dia-alvo D+k completo até 2026-10-12, só a solar (`ne_sol`). As linhas pontuadas são os dias com as 24 horas de `y` e de q0.5 em W e em todos os R. Se R não tiver um dia que W tem, o script falha.

Por k:

- skill = 1 − RMSE(W)/RMSE(R) da energia diária, com IC 95 % de bloco móvel de 7 dias (`models.d1.block_bootstrap_skill`, 1000 sorteios, semente 0);
- p de Diebold-Mariano com correção HLN (`evaluation.significance.dm_test`) sobre o erro quadrático diário, `horizon = k`;
- descritivos:
  - RMSE, MAE e viés de R;
  - W contra cada `alpha` de R;
  - W contra B0, com o p de DM;
  - R contra P1, P7 e C, para mostrar quanto a referência forte já ganha das ingênuas.

### Portão (fixado aqui)

Família de Holm: 5 antecedências (k = 2..6) × 1 referência (R com `alpha` 1e-3) = **m = 5**, com p bilaterais de DM-HLN e `evaluation.significance.holm_adjust`.

A vitória da H125 **sobrevive** na célula k quando valem ao mesmo tempo:

1. o skill de W contra R com 1e-3 é > 0 e o p Holm é < 0,05;
2. o skill pontual de W contra o melhor R dos três `alpha` é > 0 (a mesma regra de leitura da H57).

A semana que sobrevive é D+2..D+K, onde K é o maior k tal que todas as células de 2 a K sobrevivem (`ne_week.product_leads`). Se a célula k = 2 não sobreviver, a vitória da H125 não sobrevive à referência forte.

### Leitura (fixada antes)

- **sobrevive em D+2..D+6:** a semana da solar do NE ganha também de um modelo linear com a mesma informação e o calendário. A afirmação da H125 passa a ser "ganha da referência forte", não só das ingênuas.
- **sobrevive em D+2..D+K, com K < 6:** a afirmação vale só até D+K. O que está além de K é descrito, mas não se afirma.
- **não sobrevive:** o ganho da H125 sobre P1, P7 e C era, na maior parte, o calendário e um modelo estatístico qualquer, não o LightGBM. Uma emissão futura da semana (que já depende do autor, hoje "Ainda não") teria de citar R como a referência a bater, ou usar R.
- **Nada muda** em produção, na sombra, no site, em `config/` ou na decisão da H125. A H125 não é reaberta.

### Fora do escopo, declarado antes

- **A eólica do NE:** na H125 nenhuma antecedência valeu contra as referências ingênuas, então não há vitória para pôr à prova. R não é rodado para a eólica.
- **A faixa diária:** a da H125 não foi validada (cobertura de 0,695 a 0,739) e não entra aqui.
- **k = 1:** fica de fora; o produto D+1 tem a sua própria referência forte, a H57.

### O que NÃO conta como evidência

Qualquer variante escolhida depois de ver o resultado: outro `alpha`, outras features em R, splines, interações, outro modelo, um calibrador em R, outro período. É outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a D+1, a sombra nem o site. Não acessa a rede: precisa de `NEML_NWP_OFFLINE=1` e recusa rodar sem ele. Não reajusta nada depois de ver o resultado.

### Custo

São 5 antecedências × 3 `alpha` × 22 meses × as horas com sol × 3 níveis de regressão linear com o solver HiGHS. As horas de noite, com alvo todo zero, saem direto em 0. Roda com `nice -n 15` e no máximo 3 processos, fora das janelas de produção dos runners do Mac (06:15–09:00, 13:00–15:30, 20:15–22:00 e 02:45–04:30 BRT).

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_week_strong.py [--workers 3] [--recompute]
```
## Resultado

Gerado por `scripts/experiments/ne_week_strong.py` (sem rede, `NEML_NWP_OFFLINE=1`). Solar do NE, energia diária em MWh; skill = 1 − RMSE(W)/RMSE(ref), IC 95 % de bloco móvel de 7 dias; p = DM-HLN bilateral, `horizon = k`; p Holm com m = 5. W e B0 são os caches da H125; R é a regressão quantílica linear por hora da H57 com as features de W. Carga da máquina (1, 5, 15 min) no início [9.41, 12.66, 11.61] e no fim [9.99, 12.63, 11.62].

### Portão: W contra R

| k | dias | RMSE W | RMSE R 1e-3 | skill × R 1e-3 [IC] | p | p Holm | skill × R 1e-2 [IC] | skill × R 3e-2 [IC] | melhor R | skill × melhor | célula |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 648 | 9 778 | 10 446 | +6,40 % [-0,09 %; +13,47 %] | 0,078 | 0,203 | -0,62 % [-5,06 %; +4,86 %] | +1,35 % [-3,21 %; +6,53 %] | 0,01 | -0,62 % | não sobrevive |
| 3 | 647 | 10 035 | 10 778 | +6,89 % [-2,04 %; +15,75 %] | 0,159 | 0,203 | -3,99 % [-9,10 %; +1,46 %] | -0,73 % [-5,25 %; +4,32 %] | 0,01 | -3,99 % | não sobrevive |
| 4 | 646 | 9 973 | 11 051 | +9,75 % [+0,44 %; +18,71 %] | 0,0677 | 0,203 | -2,64 % [-7,52 %; +2,80 %] | +0,16 % [-4,42 %; +5,52 %] | 0,01 | -2,64 % | não sobrevive |
| 5 | 645 | 10 167 | 11 165 | +8,93 % [+0,74 %; +16,63 %] | 0,0406 | 0,171 | -4,18 % [-8,89 %; +0,30 %] | -1,48 % [-7,17 %; +3,46 %] | 0,01 | -4,18 % | não sobrevive |
| 6 | 642 | 10 080 | 11 039 | +8,69 % [+1,06 %; +16,40 %] | 0,0343 | 0,171 | -3,73 % [-7,45 %; +0,44 %] | -1,59 % [-6,30 %; +3,08 %] | 0,01 | -3,73 % | não sobrevive |

A vitória da H125 sobrevive à referência forte em: **nenhuma antecedência**.
Dias de emissão 2025-01-01 a 2026-10-06 (k = 6).

### Descritivos

| k | MAE W | MAE R 1e-3 | viés W | viés R 1e-3 | W × B0 [IC] (p) | R 1e-3 × P1 [IC] | R 1e-3 × P7 [IC] | R 1e-3 × C [IC] |
|---|---|---|---|---|---|---|---|---|
| 2 | 7 839 | 8 352 | 890 | 410 | +3,65 % [+1,09 %; +6,09 %] (0,00656) | +35,23 % [+27,81 %; +41,10 %] | +13,85 % [+6,59 %; +20,06 %] | +32,51 % [+24,83 %; +38,96 %] |
| 3 | 8 053 | 8 561 | 1 397 | 420 | +5,50 % [+2,56 %; +8,00 %] (0,000203) | +35,01 % [+27,08 %; +41,71 %] | +12,33 % [+3,36 %; +20,08 %] | +30,52 % [+22,10 %; +38,18 %] |
| 4 | 7 950 | 8 733 | 1 266 | 710 | +6,27 % [+3,50 %; +8,69 %] (2,1e-05) | +33,37 % [+24,85 %; +40,69 %] | +10,77 % [+0,30 %; +19,33 %] | +28,96 % [+19,83 %; +37,27 %] |
| 5 | 8 195 | 8 969 | 514 | -141 | +4,22 % [-0,11 %; +7,75 %] (0,0579) | +26,67 % [+18,42 %; +32,75 %] | +10,39 % [+1,51 %; +18,25 %] | +28,38 % [+20,13 %; +35,58 %] |
| 6 | 8 054 | 8 856 | 214 | 96 | +4,84 % [+1,93 %; +6,96 %] (0,000691) | +11,63 % [+2,56 %; +19,15 %] | +12,16 % [+2,95 %; +19,74 %] | +29,29 % [+21,33 %; +36,38 %] |

## Leitura

Escrita à mão depois do resultado; os números são os das tabelas acima. Nada muda em produção, na sombra, no site nem na decisão da H125, e a emissão semanal continua "Ainda não", por decisão do autor.

**A vitória da solar da H125 não sobrevive à referência forte em nenhuma antecedência.** Contra R com `alpha` 1e-3 (o primário), W fica à frente em todo k, de +6,40 % a +9,75 % de skill em RMSE da energia diária. Mas o p Holm vai de 0,171 a 0,203, e o IC de k = 2 e 3 inclui 0. Contra o melhor R, que é o de `alpha` 1e-2 em todos os k, W fica atrás no ponto, de −0,62 % a −4,18 %, sempre com IC que inclui 0. As duas condições do portão falham nos cinco k, cada uma por conta própria. Em português simples: com as mesmas features e as mesmas linhas, uma regressão quantílica linear por hora bem regularizada prevê a energia da semana da solar tão bem quanto o LightGBM.

**O ganho da H125 sobre as referências ingênuas é da informação, não do LightGBM.** R sozinho já ganha das três, com IC acima de 0 em todo k:

- de P1, por +11,63 % a +35,23 %;
- de P7, por +10,39 % a +13,85 %;
- de C, por +28,38 % a +32,51 %.

O que as referências ingênuas não tinham era o calendário (`dow`, feriado, época do ano) junto com o nível recente e a escala, e qualquer modelo com essas features já leva quase todo o ganho. Isso repete na semana o que a H57 viu na solar do NE em D+1: lá, P contra o melhor R deu +0,41 % [−1,55; +2,67], um empate. E repete o que a H122 viu na eólica: o ganho da H50 era das features.

**O ponto de tempo continua acrescentando.** W contra B0 (o mesmo LightGBM, sem NWP) dá de +3,65 % a +6,27 %, com p de DM entre 2,1e−5 e 0,0066 em k = 2, 3, 4 e 6, e 0,058 em k = 5. Esses p são crus, fora de qualquer família, porque B0 é descritivo. O IC e o ponto já eram conhecidos pela H125; o que entra aqui é só o p.

**O viés de R é menor.** Vai de −141 a +710 MWh por dia, contra +214 a +1.397 MWh de W. O MAE de R fica de 6 % a 10 % acima do de W.

**O que fica para o autor, se a semana for emitida um dia:** a referência a bater, e a citar, é R (`alpha` 1e-2), não P1, P7 nem C. Uma semana servida por R em vez de W seria um registro novo.

### Verificações

- **W reproduz a H125:** dias e RMSE de W são os da tabela da `ne_week.md` nos cinco k (9 778, 10 035, 9 973, 10 167 e 10 080 MWh), e W × B0 também (+3,65 % a +6,27 %). O cache de W bate com o quadro reconstruído a partir de 2024-10-01 (`check_cache`: chaves, `y` e as 31 features iguais, NaN igual a NaN).
- **Determinismo:** uma segunda execução com `--recompute` (os 15 walk-forwards de R refeitos do zero) deu os 15 parquets idênticos byte a byte aos da primeira, e o documento ficou igual a menos da linha da carga.
- **Proveniência:** a tabela vem de uma execução com a árvore do script e do teste limpa no commit `cf7af53`. A primeira execução, no código de `0e6a3bc`, calculou os walk-forwards de R, mas parou na conferência do cache antes de calcular qualquer métrica. A conferência comparava o quadro inteiro com o cache, que só guarda as linhas de teste. A correção (`c5472cb`) não muda nenhuma linha pontuada.
- **Revisão independente (Opus, só leitura):** recalculou com pandas, a partir dos parquets, o RMSE de W e dos três R, os skills, os dias, W × B0 e o Holm à mão ([0,203; 0,203; 0,203; 0,171; 0,171]). Tudo bate. Também conferiu que as chaves de R são as linhas de teste de W desde 2025-01-01 e que o treino de R respeita o corte `obs_cutoff`. Não achou bug que mude o veredito. A única diferença de desenho é que W divide `kt_d1` por `scale` e R não; é só uma reparametrização, e é o que o pré-registro descreve.
- **Custo:** os 15 walk-forwards de R levaram cerca de 6 minutos com 3 processos e `nice -n 15`, das 15:59 às 16:05 BRT, fora das janelas de produção.

### Limitações

- O período é o de desenvolvimento, já visto por muitos estudos. O melhor `alpha` foi escolhido na própria janela e é otimista para R. Mesmo assim, o veredito não depende dele: o portão já falha contra R 1e-3, o `alpha` congelado da H57.
- R é uma família linear só (por hora, L1, sem interações nem splines), e W é o LightGBM de produção sem ajuste. Nenhum dos dois foi ajustado para a semana.
- O tempo vem de um único ponto, a Cacimbas, a mesma limitação da H125.
- A métrica é só o RMSE da energia diária do q50, sem CRPS nem faixa (a faixa da H125 não foi validada).

### Linha sugerida para o ledger (H132)

Não foi acrescentada ao `hypothesis_ledger.md`, que quem integra edita; fica aqui:

```
| H132 | 2026-11-04 | `ne_week_strong.md` | A semana da solar do NE (H125, W, D+2..D+6, energia diária) contra uma referência forte com dia da semana: a regressão quantílica linear por hora da H57 (`strong_baseline.qr_walk_forward`, sem mudança) com as mesmas features e linhas de W (`BASE_FEATURES` com `dow` + GFS/IFS da Cacimbas), alpha 1e-3 primário, 1e-2 e 3e-2 de sensibilidade; W e B0 lidos dos caches da H125 e conferidos contra o quadro; sobrevive com skill > 0 e DM-HLN com Holm < 0,05 contra R 1e-3 e skill pontual > 0 contra o melhor alpha (`scripts/experiments/ne_week_strong.py`) | sol | 0 (G132: 5 contas de portão, Holm m = 5 sobre k = 2..6; sem poder de promoção; B0 e as comparações de R com P1/P7/C descritivas) | 0 (alphas herdados da H57/H122; o melhor de 3 é a regra de leitura, otimista para R) | s (commit e8e4f02, só o texto, antes de qualquer código ou número de R; código 0e6a3bc, correção c5472cb antes de qualquer métrica, tabela de cf7af53) | **não sobrevive em nenhum k**: W × R 1e-3 +6,40 % a +9,75 %, p Holm 0,171 a 0,203; W × melhor R (1e-2 em todo k) −0,62 % a −4,18 %, IC incluindo 0; R sozinho ganha de P1 (+11,6 a +35,2 %), P7 (+10,4 a +13,9 %) e C (+28,4 a +32,5 %): o ganho da H125 é da informação (calendário, nível, escala, ponto), não do LightGBM; W × B0 +3,65 a +6,27 % (p cru ≤ 0,0066 exceto k = 5, 0,058); `--recompute` byte a byte igual | nada; a semana segue "Ainda não"; se for emitida, a referência a bater é R 1e-2 |
```
