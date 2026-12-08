# Chronos-2 zero-shot na solar do NE, com os índices regionais de GHI e nuvem da H53 como covariáveis (H131, pré-registro, portão G131)

## Desenho

Este pré-registro foi escrito e commitado **antes de qualquer número do Chronos-2 na solar**. Nenhuma previsão do modelo de fundação na solar foi gerada até este commit, nem para teste de fumaça. Já são conhecidos os números de P e A da solar (H53, `ne_solar_points.md`, dias de emissão de 2025-01-01 a 2026-10-11) e os do Chronos-2 na eólica (H123, `ne_tsfm_chronos2.md`; sombra H126). O período é o de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). Por isso esta hipótese não muda produção nem cria sombra. Se passar, o que ela autoriza é pedir ao autor uma sombra prospectiva.

### Pergunta

Na eólica do NE D+1, o Chronos-2 zero-shot com os 9 índices regionais de vento como covariáveis conhecidas no futuro (C9) ganhou da `ne_points` em CRPS completo, por pouco: +5,70 % [+0,07; +11,96] (H123). A solar é outro problema. A curva do dia é quase determinística e o NWP de 3 sítios já capta boa parte do céu (H53: os 27 índices não melhoraram a mediana, +0,58 % [−1,61; +2,42], e melhoraram o CRPS completo de dia, +2,94 % [+1,20; +4,38]). A pergunta é se o mesmo modelo de fundação, sem nenhum ajuste, com os 27 índices regionais de GHI e nuvem da H53 como covariáveis, erra menos que a receita servida da solar (P) e que a `sol_points` (A, a sombra da H55).

### Modelo (o da sombra H126, sem mudança)

**Chronos-2** `amazon/chronos-2`, revisão `29ec3766d36d6f73f0696f85560a422f50e8498c`, pesos conferidos pelo sha256 de `scripts/shadow_chronos.py` (`FILES`: `model.safetensors` e `config.json`; `verified_weights`, que falha se um arquivo faltar ou diferir). Pacote `chronos-forecasting==2.3.2`, CPU, `torch.set_num_threads(2)`, uma série por chamada, sem `cross_learning`, sem fine-tuning. A entrada é montada por `shadow_chronos.context_input`, a mesma função que a sombra usa na emissão. A chamada é a de `scripts/chronos_infer.py`, feita no mesmo processo com o torch carregado antes do LightGBM (H123), ou num processo filho por `shadow_chronos.run_model`. As duas dão a mesma saída.

### Entrada de cada dia de emissão D (13:00 BRT)

- **Alvo:** geração solar horária do NE do ONS (`operational_d1.load_generation(settings, "sol")`), as últimas **8192 horas** até D-1 23:00 BRT, o corte de medição da produção. Nada do dia D entra. Uma hora sem medição no contexto fica NaN e o modelo a mascara (`context_input`). Sem a medição de D-1 23:00, o dia não é emitido.
- **Horizonte:** 48 passos, de D 00:00 a D+1 23:00. A previsão da D+1 são os passos 25 a 48.
- **Covariáveis:** as **27 colunas** da H53 (`ne_solar_points.index_features()`: 3 regiões × GFS, IFS e ICON × `shortwave_radiation`, `shortwave_radiation_next` e `cloud_cover`), na ordem dessa função. A série c(t) de cada coluna é o valor da linha do quadro da H53 cuja `target_time` é t. Esse valor é a feature da emissão do dia anterior a t, disponível às 13:00 dessa emissão. No contexto, as colunas entram como `past_covariates`. Nas 48 horas do horizonte, entram como `future_covariates`: as horas de D vêm da emissão de D-1 e as de D+1 vêm da emissão de D. Nenhuma informação posterior a D 13:00 entra. Onde o quadro não tem linha, o valor é NaN e o modelo o mascara. Isso vale antes de 2024-03-01 e nas linhas que `drop_nwp_gaps` tira por buraco do arquivo de NWP.
- **O quadro:** o da H53 (`ne_solar_points.build_frame` com `index_specs(read_index())`, depois `drop_nwp_gaps` e o corte em `NWP_TRAIN_START`), montado só de caches locais. As colunas do quadro, de 2024-10-01 em diante, são conferidas contra as do cache do braço A da H53 (chaves, `y` e as 87 features, diferença zero). Se a conferência falhar, o script para antes de chamar o modelo.
- **Saída:** os quantis 0,1, 0,5 e 0,9 em MW, ordenados, para as linhas dos caches da H53 desde o aquecimento (2024-10-01).

### Braços (as mesmas linhas, o mesmo calibrador)

| braço | modelo | entrada |
|---|---|---|
| P | LightGBM, a receita servida da solar (cache da H53, `operational_d1_preds_solpts_h53_P.parquet`) | features de produção (60) |
| A | LightGBM `sol_points` (cache da H53, `operational_d1_preds_solpts_h53_A.parquet`) | produção + 27 índices (87) |
| **C27** | Chronos-2, zero-shot | histórico + os 27 índices regionais da H53 |
| C0 | Chronos-2, zero-shot (descritivo) | só o histórico |

P e A são lidos dos caches da H53, sem retreino. O script não chama `cached_walk_forward`: lê os arquivos e confere o `features_sha` e as linhas contra o quadro. Os quatro braços passam pela entrega da H53 (`ne_solar_points.finish`: `dense_walk_forward` com `CALIBRATOR["sol"]`, `mondrian_median_aci_sunrise` sobre os resíduos do próprio braço, grade de 99 níveis). A comparação isola, assim, o modelo de quantis do calibrador. A entrega da H53 não corta os quantis em [0, capacidade], e aqui também não. Os braços C entram nela com as mesmas linhas e colunas do cache de P, trocando só os três quantis.

### Linhas pontuadas e métricas

As da H53 (`ne_nwp_points.scored`, depois `ne_solar_points.daytime`): dias de emissão de 2025-01-01 a 2026-10-11, só as **horas de dia** (`clearsky_ghi > 0`, `metric.solar_mask`), só onde todos os braços têm intervalo e grade finitos. Por braço, as métricas são:

- CRPS completo de dia, RMSE do q50 de dia, CRPS de 3 pontos;
- cobertura do intervalo entregue de 80 %, com IC de bloco de 7 dias;
- cobertura crua do q0,1–q0,9 antes do calibrador, que mede se o modelo sai calibrado em zero-shot;
- largura do intervalo;
- P(y ≤ q50), com IC de bloco de 7 dias;
- desvio máximo do histograma do PIT, em 10 classes, sobre a grade de 99 níveis (`algo_gate.pit_max_dev`).

As comparações (positivo = o primeiro erra menos) usam ganho de CRPS completo e de RMSE do q50 com IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0, `ne_nwp_points.gain_vs`), no total e por ano.

### Portão G131

Passa só se os cinco itens valerem:

1. **CRPS completo de dia, C27 contra A:** o ganho tem IC 95 % de bloco de 7 dias **> 0**.
2. **CRPS completo de dia, C27 contra P:** o ganho tem IC 95 % **> 0**.
3. **RMSE do q50 de dia, C27 contra A:** C27 não é significativamente pior. Um IC 95 % do ganho inteiro < 0 reprova.
4. **Cobertura** do intervalo entregue de 80 % de C27, de dia, entre **0,77 e 0,83** (a faixa da H53 e da H55).
5. **Por ano:** o ganho pontual de CRPS completo de C27 contra A é **> 0 em 2025 e em 2026**, cada ano isolado. O IC de cada ano é publicado.

Contas de portão: **2** (C27 contra A e C27 contra P, no CRPS completo de dia). Os itens 3 a 5 são condições do mesmo veredito, não comparações novas. A regra é de interseção: os dois itens 1 e 2 precisam passar, cada um a 95 %, e por isso não há correção de Holm entre eles.

**Leitura:** passou, o modelo de fundação com NWP **ganha da `sol_points` na solar**, e a próxima etapa é uma decisão do autor (uma sombra). Não passou, nada muda. A leitura dá o item que falhou primeiro, na ordem 1 a 5.

### Condições de validade (antes do portão)

O resultado só vale se as quatro conferências passarem. Com qualquer uma falhando, o portão não é lido e o estudo fica `BLOCKED`, com a causa escrita.

- **Caches de P e A:** chaves, `y` e features iguais às do quadro, com diferença zero, e `features_sha` igual ao gravado.
- **Reprodução da H53:** P e A pela entrega da H53 dão, nas linhas da H53 (a interseção de P, A e do placebo da H53, os três lidos do cache), o CRPS completo de dia (495,017 e 480,449 MW) e o RMSE do q50 de dia (937,616 e 932,194 MW) da tabela da H53, até a 3ª casa. A conferência é feita só com P e A, antes de pontuar C27 e C0. Se as linhas pontuadas com os quatro braços forem menos que as da H53, a diferença é publicada.
- **Sonda de vazamento, com o controle positivo da H123,** no C27, nos 5 dias da H123 (2025-03-10, 2025-07-15, 2025-11-20, 2026-04-05 e 2026-09-01). Ruído em tudo que só existe depois de D 13:00 (y desde D 00:00 e as linhas das emissões > D) muda a previsão de D em **no máximo 1e-6 MW**. Ruído nas linhas da própria emissão D (o controle positivo) muda a previsão em **pelo menos 1 MW** em cada um dos 5 dias.
- **Determinismo:** duas chamadas do C27 no mesmo dia (2025-07-15) dão diferença máxima de 0,0 MW.

### Descritivo (fora do portão, sem veredito)

- C27 contra C0: o que as covariáveis rendem no modelo de fundação na solar.
- C0 contra P: quanto o zero-shot puro fica longe da receita servida.
- A contra P: a referência da H53, que tem de reproduzir +2,94 % no CRPS.
- Os ganhos de RMSE do q50 de dia por ano.

### O que esta hipótese não faz

- Não muda `config/serving.toml`, nem uma sombra, nem `eval_protocol.toml`, nem um workflow.
- Não baixa NWP nem pesos: lê os caches locais da H53 e os pesos do cache local do Hugging Face (`HF_HUB_OFFLINE=1`, `NEML_NWP_OFFLINE=1`). Faltando um dado ou um peso, o script falha.
- Não retreina P nem A.
- Não testa outra revisão, outro contexto, `cross_learning`, fine-tuning, outro modelo de fundação nem outro conjunto de covariáveis. Os 3 sítios de produção e a curva de céu claro não entram como covariáveis.
- Não calcula as métricas padrão contra o `val_programado` do ONS.

### Limitações declaradas antes

- **Período já visto.** 2025 e 2026 foram vistos pela H53 para P e A, e pela H123 para o Chronos-2 na eólica. A escolha de testar o Chronos-2 na solar foi feita sabendo que ele ganhou na eólica.
- **`y` atual do ONS**, não o publicado às 13:00 de D, como na H53 e na H123. A sonda de vazamento cobre o desenho da entrada, não as revisões da série do ONS.
- **Pré-treino.** Não verifiquei se o corpus de pré-treino do Chronos-2 inclui séries do ONS. O C0 descreve o que o modelo faz sem NWP.
- **Custo.** O C18 da H123 levou 2,5 s por dia de emissão com 18 covariáveis, em 2 threads. São cerca de 740 dias por braço, com `nice -n 15`, fora das janelas de produção dos runners do Mac.

## Como rodar

```
NEML_NWP_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_solar_chronos.py [--recompute]
```

Os quantis crus de C27 e C0 ficam em cache em `data/processed/ne_solar_chronos/`, fora do git. A chave do cache cobre as covariáveis, a revisão do modelo e o conteúdo do quadro. O script reescreve só a seção "## Resultado".

## Resultado

Gerado por `scripts/experiments/ne_solar_chronos.py` no commit `906c28866a7a` (árvore suja em scripts/src). Desenvolvimento (dias de emissão 2025-01-01..2026-10-11), já visto. Horas de dia pontuadas: 7738 em 646 dias, as mesmas nos 4 braços. Carga (1, 5, 15 min) no início [9.59, 10.94, 11.03] e no fim [7.9, 10.05, 10.68].

### Condições de validade

- **Caches de P e A contra o quadro da H53:** P 17622 linhas, |Δ| máx. 0.0e+00, `features_sha` igual; A 17622 linhas, |Δ| máx. 0.0e+00, `features_sha` igual.
- **Reprodução da H53** (7738 horas de dia, P, A e placebo): P CRPS e RMSE (495.017, 937.616) contra (495.017, 937.616); A CRPS e RMSE (480.449, 932.194) contra (480.449, 932.194).
- **Sonda de vazamento, C27, 5 dias:** ruído depois de D 13:00 muda a previsão de D em no máximo 0.0e+00 MW; o controle positivo (ruído nas linhas da emissão D) muda em no mínimo 12388 MW e no máximo 74234 MW.
- **Determinismo:** duas chamadas do C27 em 2025-07-15, diferença máxima 0.0e+00 MW. Contra a execução que gravou o cache (fora do desenho): a chamada de agora contra as linhas de 2025-07-15 do cache C27, diferença máxima 0.0e+00 MW.
- Cache C27 `C27_c29a26f92d2d.parquet`: gerado no commit `3b70e9944caf` (árvore suja em scripts/src), chronos-forecasting 2.3.2, torch 2.14.1; carga ao gravar [10.0, 10.9, 11.0].
- Cache C0 `C0_936e465c7015.parquet`: gerado no commit `3b70e9944caf` (árvore suja em scripts/src), chronos-forecasting 2.3.2, torch 2.14.1; carga ao gravar [9.6, 10.8, 11.0].
- Modelo `amazon/chronos-2` revisão `29ec3766d36d6f73f0696f85560a422f50e8498c`, `model.safetensors` sha256 `ddcda3c7508b…`, contexto 8192 h, 2 threads, chronos-forecasting 2.3.2, torch 2.14.1.

**Todas as condições passaram.**

### Braços (horas de dia)

| braço | CRPS completo (MW) | RMSE q50 (MW) | CRPS 3 pontos (MW) | cobertura 80 % entregue [IC 95 %] | cobertura crua q0,1–q0,9 | largura (MW) | P(y ≤ q50) [IC 95 %] | PIT (desvio máx.) |
|---|---|---|---|---|---|---|---|---|
| P, LightGBM, receita servida da solar | 495.017 | 937.616 | 415.695 | 0.800 [0.785; 0.817] | 0.739 | 2244 | 0.487 [0.452; 0.518] | 0.0077 |
| A, LightGBM `sol_points` (P + 27 índices) | 480.449 | 932.194 | 404.372 | 0.798 [0.783; 0.814] | 0.728 | 2186 | 0.479 [0.444; 0.511] | 0.0108 |
| C27, Chronos-2 zero-shot + 27 índices | 540.630 | 1020.580 | 444.000 | 0.797 [0.779; 0.817] | 0.864 | 2465 | 0.428 [0.400; 0.457] | 0.0230 |
| C0, Chronos-2 zero-shot, só o histórico | 572.470 | 1066.112 | 464.179 | 0.797 [0.778; 0.817] | 0.825 | 2573 | 0.424 [0.392; 0.456] | 0.0228 |

### Comparações (positivo = o primeiro erra menos; IC 95 % de bloco móvel de 7 dias)

| comparação | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|
| C27 contra A | -12.53 % [-17.62; -7.73] | -9.48 % [-15.85; -3.37] | -13.37 % [-21.76; -6.70] | -11.50 % [-17.79; -5.51] | -11.27 % [-21.67; -2.70] | -7.55 % [-14.54; -0.47] |
| C27 contra P | -9.21 % [-13.92; -5.33] | -8.85 % [-14.06; -3.80] | -9.74 % [-16.98; -4.53] | -8.57 % [-14.46; -2.77] | -9.97 % [-18.27; -3.14] | -7.62 % [-13.91; -1.09] |
| C27 contra C0 | +5.56 % [+3.51; +7.35] | +4.27 % [+2.30; +6.25] | +5.10 % [+2.64; +7.61] | +6.13 % [+3.08; +9.10] | +3.96 % [+1.60; +6.42] | +4.62 % [+1.53; +7.73] |
| C0 contra P | -15.65 % [-20.90; -10.84] | -13.70 % [-19.59; -7.94] | -15.64 % [-23.77; -9.00] | -15.65 % [-23.17; -8.84] | -14.49 % [-23.22; -7.18] | -12.84 % [-20.72; -5.25] |
| A contra P | +2.94 % [+1.20; +4.38] | +0.58 % [-1.61; +2.42] | +3.20 % [+0.74; +5.33] | +2.63 % [+0.42; +4.56] | +1.18 % [-1.95; +4.17] | -0.07 % [-2.59; +2.38] |

### Portão G131

| item | passou |
|---|---|
| 1. CRPS completo de dia, C27 contra A, IC > 0 | não |
| 2. CRPS completo de dia, C27 contra P, IC > 0 | não |
| 3. RMSE do q50 de dia, C27 não significativamente pior que A | não |
| 4. cobertura 80 % de C27 em [0,77; 0,83] | sim |
| 5. ganho pontual de CRPS sobre A > 0 em 2025 e em 2026 | não |

**Veredito: não passou** (primeiro item que falhou: 1. CRPS completo de dia, C27 contra A, IC > 0).

## Leitura

Escrita à mão depois do resultado; os números são os das tabelas acima. Nada muda em produção, na sombra ou no protocolo.

**O portão G131 não passou, e com folga.** Em CRPS completo de dia, o C27 perde da `sol_points` (A) por −12,53 % [−17,62; −7,73] e da receita servida (P) por −9,21 % [−13,92; −5,33]. A mediana também erra mais: o RMSE do q50 de dia fica −9,48 % [−15,85; −3,37] contra A. Os dois anos, cada um sozinho, perdem: −13,37 % em 2025 e −11,50 % em 2026. Só o item 4 passa (cobertura 0,797), e é o calibrador compartilhado que o garante. Não se pede sombra.

**O contrário da eólica.** Na eólica, o mesmo modelo com os 9 índices de vento ganhou da `ne_points` (+5,70 %, H123). Na solar, as covariáveis rendem no modelo de fundação, mas pouco: C27 contra C0 dá +5,56 % [+3,51; +7,35], contra +33,82 % na eólica. O C0 fica −15,65 % atrás de P. Sem NWP, o zero-shot da solar fica menos longe da produção que o da eólica (−26,30 %), porque a curva do dia é previsível pelo próprio histórico. Com NWP, porém, ele não chega perto do LightGBM.

**A distribuição.** O q0,1–q0,9 cru do C27 cobre 0,864: largo demais, como o C9 na eólica (0,838). O intervalo entregue é 13 % mais largo que o de A (2465 contra 2186 MW), com a mesma cobertura. A mediana fica baixa: P(y ≤ q50) = 0,428 [0,400; 0,457], contra 0,479 em A. O desvio máximo do PIT é o dobro do de A (0,0230 contra 0,0108).

Uma explicação plausível **não foi testada**. O LightGBM vê a curva de céu claro, o fator de escala da capacidade e os 3 sítios de produção; o Chronos só vê o histórico e os 27 índices. Por isso o Chronos tem de aprender em contexto, nas 8192 h, uma relação GHI → MW que muda com o crescimento da frota.

**As conferências passaram todas, antes do portão:**

- os caches de P e A são iguais ao quadro da H53, com |Δ| = 0;
- P e A reproduzem a tabela da H53 até a 3ª casa, nas mesmas 7.738 horas de dia;
- na sonda de vazamento, o ruído depois de D 13:00 move a previsão em 0,0 MW, e o controle positivo da H123 move entre 12.388 e 74.234 MW;
- o determinismo dá 0,0 MW entre duas chamadas e 0,0 MW contra a execução que gravou o cache.

**Proveniência.**

- Os caches C27 e C0 foram gravados pelo script ainda sem commit, sobre `3b70e99`. O sha256 desse arquivo é `9cfc0993…94c9592`, e a cópia está no scratchpad da sessão.
- O commit do código (`906c288`) difere dessa versão só no relatório e nas conferências: o teste de quantis finitos no `c_raw`, a proveniência lida do `.json` do cache e a chamada contra o cache. `chronos_walk`, `context_input` e a chave do cache não mudaram.
- O relatório desta seção foi regerado do cache a partir de `906c288`. O `results.json` saiu idêntico ao da primeira execução.
- A "árvore suja" do cabeçalho vem de arquivos de outras sessões (`scripts/shadow.py`, `scripts/weekly_digest.py`, `src/api/results_view.py`). Nenhum deles está no caminho deste cálculo: do `shadow.py`, só o import é carregado, e a mudança dele é a sombra de combinação da H134, que não é chamada aqui.

**Revisão independente** do código contra o desenho, por um agente Opus, antes do resultado: nenhum achado bloqueante. Cinco itens menores foram incorporados: o teste de quantis finitos, a proveniência do cache, o determinismo contra o cache, o teste que mata o mutante dos passos da D+1 e a ponta superior da cobertura. Ficou de fora, declarado aqui: a chave do cache não cobre a versão do código nem a das bibliotecas, só as entradas, a revisão e os hiperparâmetros da chamada.

**Custo.** O C27 levou 64 min e o C0 3 min, em 2 threads de CPU, com a máquina em carga de 9 a 17 por outras sessões. Dá cerca de 5,2 s e 0,25 s por dia de emissão.

### Limitações

- **Período já visto.** É o período de desenvolvimento, e a escolha de testar o Chronos-2 na solar foi feita sabendo que ele ganhou na eólica. Um resultado negativo não sofre o viés otimista dessa escolha.
- **Uma configuração.** Um modelo, um contexto (8192 h) e um conjunto de covariáveis, sem céu claro, sem capacidade e sem os 3 sítios. O desenho fixou isso antes. Outro conjunto seria outra hipótese.
- **`y` atual do ONS**, não o publicado às 13:00 de D, igual para todos os braços.

### Linha sugerida para o ledger (H131)

Enviada à sessão que integra o `hypothesis_ledger.md`.
