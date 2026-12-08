# Segundo modelo de fundação (TimesFM 2.5) na eólica do NE, zero-shot e com as covariáveis de NWP da H50 (H130, pré-registro)

## Desenho

Pré-registro escrito e commitado **antes de qualquer número de acurácia do TimesFM**. Os números de P, A, C0 e C9 já são conhecidos (H50, `ne_nwp_points.md`; H123, `ne_tsfm_chronos2.md`, dias de emissão de 2025-01-01 a 2026-10-11). O período é o de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). Por isso esta hipótese não muda produção nem cria sombra. Se o portão valer, o que ela autoriza é pedir ao autor uma sombra prospectiva.

### Pergunta

A H123 mostrou que um modelo de fundação pré-treinado (Chronos-2), sem ajuste nenhum, com os 9 índices de NWP da H50 como covariáveis, empata ou ganha por pouco da `ne_points` (C9 contra A, CRPS completo +5,70 % [+0,07; +11,96]). Um revisor vai perguntar se isso é do Chronos-2 ou de modelos de fundação em geral. A pergunta aqui: um segundo modelo de fundação, de outra família e outro laboratório, no mesmo quadro, nas mesmas linhas e com o mesmo calibrador, (1) faz o mesmo que o C9 sem NWP e com NWP e (2) ganha da `ne_points` e do C9.

### O modelo, e por que este

**TimesFM 2.5** (Google Research; `google/timesfm-2.5-200m-pytorch`, 200 M parâmetros, pacote `timesfm==3.0.2`, que traz o código da 2.5 em `timesfm.timesfm_2p5`), CPU, zero-shot, sem fine-tuning.

- **Licença.** Os pesos do TimesFM 2.5 são Apache-2.0 (cartão do modelo e README do repositório). Os dois candidatos de fronteira com covariáveis nativas têm pesos **não comerciais**: o Moirai 2.0 (`Salesforce/moirai-2.0-R-small`, CC-BY-NC-4.0, na API do Hub em 2026-11-04) e o TimesFM 3.0 (`timesfm-non-commercial-license-v1.0`, "não permitido o uso comercial ou em produção"). Um modelo que não pode ir para o serviço não responde à pergunta do revisor no que interessa ao produto, e não poderia virar sombra.
- **Covariáveis.** O TimesFM 2.5 não tem covariáveis nativas. A biblioteca oferece o **XReg** (`forecast_with_covariates`, outubro de 2025): uma regressão linear ajustada **em contexto**, a cada chamada, sobre as covariáveis do próprio contexto, com o TimesFM prevendo o resíduo. Nada é treinado fora da chamada, então o braço continua zero-shot. É diferente do Chronos-2, que usa as covariáveis dentro da atenção; o desenho registra isso como parte da comparação, não como defeito a corrigir.
- **Pesos fixados:** revisão `1d952420fba87f3c6dee4f240de0f1a0fbc790e3`;
  - `model.safetensors`, 925.181.104 bytes, sha256 `2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8` (igual ao `lfs.sha256` que o Hub publica);
  - `config.json`, sha256 `cd3315b760d5cc7e278d7afdf41b897031ced888fc6c115bd9b3ac0ea2c47408` (blob git `94445b5415c93256bbab9cf759df2ffce2671b16`, igual ao do Hub).
  
  O script confere os dois sha256 antes de carregar e lê os pesos só do cache local (`HF_HUB_OFFLINE=1`). Outra revisão ou outro arquivo é outro estudo.

### Configuração (fixada aqui)

- `ForecastConfig` do cartão do modelo: `normalize_inputs`, `use_continuous_quantile_head`, `force_flip_invariance`, `infer_is_positive` e `fix_quantile_crossing` ligados; `return_backcast` ligado (o XReg exige; vale também para o T0, para que os dois braços rodem no mesmo modelo compilado). `max_context = 8192`, o mesmo contexto da H123 (o TimesFM aceita 16 k; o contexto igual mantém a mesma informação nos dois modelos de fundação). `max_horizon = 48`, que a biblioteca arredonda para 128 ao compilar; usam-se os 48 primeiros passos.
- `torch.set_num_threads(2)`, `torch_compile` desligado, uma série por chamada.
- Saída: a biblioteca devolve a média e os decis 0,1 a 0,9; usam-se os decis 0,1, 0,5 e 0,9, ordenados, em MW. Os passos 25 a 48 são a D+1.
- XReg com os padrões da biblioteca: `xreg_mode = "xreg + timesfm"`, `normalize_xreg_target_per_input = True`, `ridge = 0`, `max_rows_per_col = 0`, `force_on_cpu = True`.

### Entrada de cada dia de emissão D (13:00 BRT)

- **Alvo:** o mesmo da H123 (`day_input` da H123): a geração eólica horária do NE do ONS, as últimas 8192 horas até D-1 23:00. Nada do dia D entra. Lacuna no contexto faz o script falhar.
- **Covariáveis (só T9):** as mesmas séries c(t) da H123: o valor da linha do quadro da H50 cuja `target_time` é t, isto é, a feature da emissão do dia anterior a t. No contexto, c(t) do passado; no horizonte, as horas de D vêm da emissão de D-1 e as de D+1 da emissão de D. Nenhuma informação depois de D 13:00 entra.
- **NaN nas covariáveis.** O Chronos-2 mascara NaN; o XReg não aceita. A regra, fixada aqui, segue a convenção do próprio TimesFM para o alvo (`strip_leading_nans` e `linear_interpolation`):
  1. o contexto do T9 (alvo e covariáveis) começa na primeira hora em que as 9 covariáveis são finitas (no começo do quadro, em 2024-03-06, o contexto de 8192 h ainda não está todo coberto). Contexto menor que 2048 h faz o script falhar;
  2. NaN no meio (as 289 linhas tiradas por lacuna do arquivo, e as horas de D quando falta a emissão de D-1) são preenchidos por interpolação linear no tempo entre os vizinhos finitos, todos de emissões ≤ D. Depois da última hora finita, vale o último valor.
  
  O T0 usa o contexto inteiro, sem corte. As horas interpoladas por dia vão para o cache.

### Braços (as linhas, o quadro e o calibrador da H123)

| braço | modelo | entrada |
|---|---|---|
| P | LightGBM de produção (cache, H50) | features de produção |
| A | LightGBM `ne_points` (cache, H50) | produção + 9 índices |
| C0, C9 | Chronos-2 (caches da H123, conferidos pelo sha256; nada é recalculado) | só o histórico; histórico + 9 índices |
| **T0** | TimesFM 2.5, zero-shot | só o histórico da geração |
| **T9** | TimesFM 2.5, zero-shot + XReg em contexto | histórico + os 9 índices regionais de vento a 100 m da H50 |

Todos os braços passam pela mesma entrega de produção (`ne_ifs_ens.deliver`: `mondrian_median_aci` sobre os resíduos do próprio braço, grade de 99 níveis, corte em [0, capacidade SIGA]). As horas pontuadas são aquelas em que os seis braços têm valor finito (`ne_wind_union.align`); a expectativa é que sejam as 15.414 horas da H123.

### Portão G130 (nos dias de emissão de 2026-01-01 a 2026-10-11, o recorte fora da seleção, como nas H60, H76b, H91, H103 e H129)

Passa só se os quatro itens valerem:

1. **Contra a receita servida:** T9 contra A, ganho de CRPS completo com IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0) **> 0**.
2. **Contra a sombra incumbente equivalente** (item 6 do ledger; a incumbente do modelo de fundação é a `ne_chronos_c9`, o braço C9): T9 contra C9, ganho de CRPS completo **e** de RMSE do q50, os dois com IC 95 % > 0.
3. **Cobertura** do intervalo entregue de 80 % de T9 entre 0,78 e 0,82.
4. **Sonda de vazamento** no caminho real do T9, nos 5 dias da H123: ruído em tudo o que só existe depois de D 13:00 muda a previsão de D em no máximo 1e-6 MW, e o controle positivo (ruído nas linhas da própria emissão D) muda em pelo menos 100 MW em cada dia.

Contas de portão: 1 veredito (T9 em 2026). Os itens 2 a 4 são condições do mesmo veredito. Se o G130 valer, o destino é pedir ao autor uma sombra prospectiva do T9, que entraria na família de Holm do placar (m = 13); nunca produção direta.

### Leitura fixada (janela inteira, 2025-01-01 a 2026-10-11, CRPS completo; descritiva)

- T9 contra C9: IC > 0, **o TimesFM com NWP ganha do Chronos-2 com NWP**; IC com 0, **empata**; IC < 0, **perde**.
- T9 contra A: ganha, empata ou perde da `ne_points`, com a mesma regra.
- T9 contra T0: IC > 0, as covariáveis rendem também no TimesFM.
- T0 contra C0: o zero-shot puro de um modelo contra o do outro.

### Descritivo (fora do portão, sem veredito)

- Por braço: CRPS completo, RMSE do q50, cobertura entregue de 80 % e P(y ≤ q50) com IC de bloco de 7 dias, largura, desvio máximo do PIT, e a cobertura **crua** do q0,1–q0,9 dos braços T.
- Comparações, no total e por ano: T9 contra A, C9, P e T0; T0 contra C0 e P.
- Métricas padrão contra o ONS (`ne_wind_points_plan.standard`): NMAE e NRMSE do q50 de P, A, C9, T0 e T9 e do `val_programado`, todas as horas, com e sem corte.
- Sem correção para múltiplas comparações nas descritivas; só o G130 tem veredito.

### O que já foi visto antes deste commit (teste de fumaça, 2026-11-04 ~16:00 BRT)

Em dois dias de emissão, **2024-12-01 e 2026-06-15**, o T0 e o T9 rodaram duas vezes cada, com a configuração acima, para medir tempo, NaN e determinismo. Foi impresso só:

- carga e compilação do modelo em 2,9 s; T0 de 1,1 a 1,3 s por dia; T9 de 1,5 a 5,9 s (a primeira chamada compila o XReg);
- NaN no alvo: 0 nos dois dias; primeira hora do contexto com as 9 covariáveis finitas: 1736 (2024-12-01) e 0 (2026-06-15); horas interpoladas no meio do contexto: 7 e 162; NaN no horizonte: 0;
- repetição: diferença máxima de 0,0 nos dois braços e nos dois dias;
- formatos de saída; a previsão pontual é igual à coluna do decil 0,5; os decis saem ordenados.

**Não foi lida** a geração depois de D 00:00 desses dias, e **nenhuma métrica ou comparação com y** foi calculada. As saídas do teste de fumaça não entram em nenhum caminho de pontuação: o script do estudo recalcula tudo do zero.

### Dados, cota e custo

**Nenhuma chamada de rede para dados** (`NEML_NWP_OFFLINE=1`, `standard_metrics._forbid_network`): só caches locais. Os pesos foram baixados do Hugging Face uma vez, na revisão fixada. Faltando dado ou peso, ou com o sha256 diferente, o script falha. Custo esperado pelo teste de fumaça: ~1,5 s por dia e por braço, cerca de 750 dias × 2 braços, de 30 a 60 min num processo só, com `nice`. Roda fora das janelas da produção nos runners do Mac (06:15–09:00, 13:00–15:30, 20:15–22:00 e 02:45–04:30 BRT).

Dependências só do experimento, num ambiente próprio (nunca no `.venv` compartilhado): `timesfm==3.0.2`, `jax[cpu]==0.12.0.1` (jaxlib 0.12.0.1, ml-dtypes 0.6.0, opt-einsum 3.4.0), mais o que o serviço já fixa em `constraints.txt` (numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1) e o torch de `requirements-torch.txt`. A lista vai para `requirements-experiments.txt`.

### Como rodar

```
NEML_NWP_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    <venv do experimento>/bin/python scripts/experiments/ne_tsfm_timesfm.py [--recompute]
```

Os quantis crus de T0 e T9 ficam em cache em `data/processed/ne_tsfm_timesfm/` (fora do git), com a chave das covariáveis, da revisão, do conteúdo do quadro e da configuração, e um registro de proveniência por cache. O script reescreve só a seção "## Resultado".
## Resultado

Gerado por `scripts/experiments/ne_tsfm_timesfm.py`. Desenvolvimento (dias de emissão 2025-01-01..2026-10-11), já visto; o portão G130 usa os 281 dias de emissão de 2026.

### Verificações

- **Caches de P e A contra o quadro da H50:** P 17622 linhas, |Δ| máx. 0.0e+00; A 17622 linhas, |Δ| máx. 0.0e+00. C0 e C9 lidos dos caches da H123, conferidos pelo sha256.
- Modelo `google/timesfm-2.5-200m-pytorch` revisão `1d952420fba87f3c6dee4f240de0f1a0fbc790e3`, sha256 dos pesos conferido antes de carregar; contexto 8192 h, horizonte 48 h, 2 threads.
- Cache T0 `T0_b8e4e2a1b78a.parquet`: gerado no commit `dde1109b1c8a`, timesfm 3.0.2, torch 2.14.1, jax 0.12.0.1; carga ao gravar [6.0, 5.5, 7.0].
- Cache T9 `T9_5e0307153315.parquet`: gerado no commit `dde1109b1c8a`, timesfm 3.0.2, torch 2.14.1, jax 0.12.0.1; carga ao gravar [20.0, 11.6, 8.9]; horas de covariável interpoladas: 30041 em 738 dias (máx. 162 num dia).
- **Sonda de vazamento, T9 em 5 dias:** ruído em tudo que só existe depois de D 13:00 muda a previsão de D em no máximo 0.0e+00 MW; ruído nas linhas da própria emissão D (controle positivo) muda em no mínimo 19527 MW.
- Relatório gerado no commit `dde1109b1c8a`. Horas pontuadas: 15414 em 646 dias, as mesmas nos 6 braços. Carga da máquina (1, 5, 15 min) no início [3.99, 5.48, 7.82] e no fim [18.54, 12.42, 9.39].

### Portão G130 (2026-01-01..2026-10-11)

| item | valor | vale |
|---|---|---|
| 1. T9 contra A, CRPS completo, IC > 0 | -22.40 % [-31.28; -13.91] | não |
| 2. T9 contra C9, CRPS completo e RMSE do q50, IC > 0 | CRPS -25.91 % [-32.62; -19.45]; RMSE -29.59 % [-37.77; -21.01] | não |
| 3. cobertura entregue de T9 em [0.78; 0.82] | 0.803 [0.777; 0.824] | sim |
| 4. sonda: depois ≤ 1e-06 MW, controle ≥ 100 MW | 0.0e+00 / 19527 MW | sim |

**G130 não vale.**

### Braços (janela inteira)

| braço | CRPS completo (MW) | RMSE q50 (MW) | cobertura 80 % entregue [IC 95 %] | cobertura crua q0,1–q0,9 [IC 95 %] | largura (MW) | P(y ≤ q50) [IC 95 %] | PIT (desvio máx.) |
|---|---|---|---|---|---|---|---|
| P, LightGBM, features de produção | 1121.7 | 2106.9 | 0.803 [0.783; 0.821] | 0.613 [0.589; 0.638] | 5032 | 0.614 [0.584; 0.646] | 0.0380 |
| A, LightGBM, features da H50 (`ne_points`) | 994.4 | 1918.0 | 0.799 [0.776; 0.819] | 0.606 [0.578; 0.631] | 4376 | 0.623 [0.589; 0.662] | 0.0408 |
| C0, Chronos-2 zero-shot, só o histórico (H123) | 1416.7 | 2594.1 | 0.797 [0.770; 0.823] | 0.749 [0.724; 0.772] | 6326 | 0.453 [0.420; 0.485] | 0.0184 |
| C9, Chronos-2 zero-shot + 9 índices (H123) | 937.7 | 1689.4 | 0.799 [0.781; 0.815] | 0.838 [0.822; 0.852] | 4277 | 0.459 [0.430; 0.489] | 0.0166 |
| T0, TimesFM 2.5 zero-shot, só o histórico | 1447.1 | 2642.2 | 0.801 [0.776; 0.825] | 0.799 [0.776; 0.820] | 6511 | 0.465 [0.432; 0.500] | 0.0155 |
| T9, TimesFM 2.5 zero-shot + XReg com os 9 índices | 1181.4 | 2158.7 | 0.798 [0.778; 0.814] | 0.800 [0.784; 0.815] | 5431 | 0.499 [0.471; 0.528] | 0.0051 |

### Comparações (positivo = o primeiro erra menos; IC 95 % de bloco móvel de 7 dias)

| comparação | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 | RMSE 2026 |
|---|---|---|---|---|---|
| TimesFM com NWP contra a `ne_points`: T9 vs A | -18.81 % [-25.51; -11.70] | -12.55 % [-19.89; -4.85] | -16.31 % [-26.54; -7.65] | -22.40 % [-31.28; -13.91] | -17.47 % [-27.62; -8.18] |
| TimesFM com NWP contra o Chronos-2 com NWP: T9 vs C9 | -25.99 % [-31.08; -21.18] | -27.78 % [-33.82; -22.49] | -26.05 % [-34.03; -19.30] | -25.91 % [-32.62; -19.45] | -29.59 % [-37.77; -21.01] |
| TimesFM com NWP contra a produção antiga: T9 vs P | -5.32 % [-11.03; +0.14] | -2.46 % [-8.24; +3.18] | -4.03 % [-12.10; +2.85] | -7.14 % [-16.90; +0.67] | -4.67 % [-14.88; +3.73] |
| o que as covariáveis rendem no TimesFM: T9 vs T0 | +18.36 % [+12.21; +24.34] | +18.30 % [+11.06; +24.75] | +17.58 % [+8.04; +25.45] | +19.41 % [+10.79; +26.68] | +16.97 % [+6.14; +25.02] |
| zero-shot puro: TimesFM contra Chronos-2: T0 vs C0 | -2.14 % [-4.01; -0.08] | -1.85 % [-3.99; +0.37] | -2.18 % [-4.67; +0.47] | -2.10 % [-4.89; +1.06] | -1.67 % [-5.10; +2.45] |
| TimesFM zero-shot puro contra a produção antiga: T0 vs P | -29.01 % [-36.90; -20.66] | -25.41 % [-34.38; -16.16] | -26.23 % [-38.51; -14.77] | -32.93 % [-43.14; -22.74] | -26.06 % [-36.67; -14.81] |

**Leitura fixada (janela inteira, CRPS completo):** T9 contra C9, o TimesFM com NWP perde do Chronos-2 com NWP; T9 contra A, perde da `ne_points`; T9 contra T0, as covariáveis rendem no TimesFM; T0 contra C0, o TimesFM zero-shot puro perde do Chronos-2 zero-shot puro.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE C9 | NMAE T0 | NMAE T9 | NMAE ONS prog | T9-A | T9-C9 | T9-prog | C9-prog | NRMSE P | NRMSE A | NRMSE C9 | NRMSE T0 | NRMSE T9 | NRMSE ONS prog |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 4.06 % | 6.18 % | 5.16 % | 3.61 % | +0.59 pp [+0.29; +0.85] | +1.10 pp [+0.91; +1.32] | +1.55 pp [+1.30; +1.83] | +0.45 pp [+0.26; +0.66] | 6.61 % | 6.02 % | 5.29 % | 8.27 % | 6.75 % | 4.75 % |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 3.93 % | 5.34 % | 5.30 % | 3.24 % | +0.60 pp [+0.23; +0.94] | +1.37 pp [+1.12; +1.64] | +2.07 pp [+1.76; +2.40] | +0.70 pp [+0.46; +0.93] | 6.39 % | 6.29 % | 5.16 % | 6.93 % | 7.02 % | 4.26 % |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 4.33 % | 7.96 % | 4.86 % | 4.40 % | +0.57 pp [+0.31; +0.82] | +0.54 pp [+0.29; +0.77] | +0.46 pp [+0.18; +0.78] | -0.07 pp [-0.33; +0.20] | 7.06 % | 5.42 % | 5.55 % | 10.57 % | 6.16 % | 5.67 % |

## Leitura

Escrita à mão depois do resultado; os números são os das tabelas acima. Nada muda em produção, na sombra ou no protocolo.

**O G130 não vale.** Em 2026, o TimesFM 2.5 com os 9 índices de NWP (T9) perde da `ne_points` (A) em CRPS completo, −22,40 % [−31,28; −13,91], e da Chronos-2 com os mesmos índices (C9, a sombra `ne_chronos_c9`), −25,91 % [−32,62; −19,45] em CRPS e −29,59 % [−37,77; −21,01] em RMSE do q50. A cobertura entregue (0,803) e a sonda de vazamento (0,0 MW depois de D 13:00; controle positivo ≥ 19.527 MW) valem, mas não salvam o veredito. Não há pedido de sombra: a `ne_chronos_c9` continua sendo a única sombra de modelo de fundação.

**Na janela inteira, a leitura fixada sai "perde" nas duas frentes.** T9 contra C9 dá −25,99 % [−31,08; −21,18], e T9 contra A, −18,81 % [−25,51; −11,70]. O T9 só empata com a produção antiga (P): −5,32 % [−11,03; +0,14].

**Sem NWP, os dois modelos de fundação ficam quase iguais. A diferença está em como cada um usa as covariáveis.** T0 contra C0 dá −2,14 % [−4,01; −0,08]: o TimesFM puro perde da Chronos-2 pura por pouco. As covariáveis rendem nos dois (T9 contra T0: +18,36 % [+12,21; +24,34]), mas rendem cerca de metade do que rendem na Chronos-2 (C9 contra C0: +33,82 %, H123). O XReg do TimesFM 2.5 é uma regressão **linear** nos índices, ajustada no contexto a cada emissão, e o TimesFM prevê só o resíduo. Uma explicação plausível é que a relação entre vento e geração (curva de potência, saturação e corte) é fortemente não linear, e a Chronos-2, que usa as covariáveis dentro da atenção, a representa melhor. **Essa explicação não foi testada.** Nenhuma variante do XReg foi rodada: o outro modo (`"timesfm + xreg"`), `ridge`, contexto de 16 k e transformações não lineares dos índices ficaram fora. Escolher entre elas agora, com os números à vista, seria seleção no período já visto, e só caberia num pré-registro novo.

**O T9 é o braço mais bem calibrado, e mesmo assim não é o melhor.**
- O q0,1–q0,9 cru cobre 0,800 [0,784; 0,815], P(y ≤ q50) dá 0,499 [0,471; 0,528], e o desvio máximo do PIT é 0,0051, o menor da tabela (C9: 0,0166; A: 0,0408).
- O intervalo é largo: 5431 MW, contra 4277 MW no C9 e 4376 MW em A.
- O ponto central erra mais: RMSE de 2158,7 MW, contra 1689,4 MW no C9.

Calibração sem nitidez não ganha em CRPS.

**Contra o ONS.** O NMAE do q50 do T9 é 5,16 %, contra 4,06 % no C9, 4,57 % em A e 3,61 % no `val_programado`. O T9 fica +1,10 pp [+0,91; +1,32] acima do C9, com a maior distância nas horas com corte (+1,37 pp).

**Um bug na primeira execução, corrigido antes desta leitura.**
- **A primeira execução** (16:10 a 16:25 de 2026-11-04, commit `db3eeb2`) pedia ao modelo `horizon = 48` no T0, enquanto o recorte da saída pegava os últimos 128 passos (o horizonte compilado). Com `return_backcast`, a biblioteca devolve o backcast seguido de só `horizon` passos de previsão, então o T0 saiu com 48 passos de **backcast** no lugar da previsão: CRPS de 3349,7 MW, RMSE de 7337,9 MW e cobertura crua de 0,260 (na execução corrigida: 1447,1 MW, 2642,2 MW e 0,799). Esses números do T0 da primeira execução estão errados e ficam substituídos.
- **A correção** (`dde1109`): os dois braços pedem o horizonte compilado, como o próprio `forecast_with_covariates` faz por dentro. Um teste com uma imitação do formato de saída da biblioteca falha no código antigo e passa no novo. No modelo real, o recorte novo é igual aos passos de previsão, e o antigo era igual ao backcast (|Δ| 0,0 nos dois).
- **O T9 não foi afetado:** a biblioteca recorta por dentro, e o T9 da segunda execução reproduz o cache da primeira com |Δ| máx. de **0,0 MW** em 17.712 linhas. É também a prova de determinismo contra uma execução anterior. O portão e todos os números do T9 são os mesmos nas duas execuções.

**Outras conferências.**
- **Horas interpoladas:** pela regra pré-registrada, a soma das horas de covariável interpoladas nas 738 emissões do T9 é 30.041, com no máximo 162 numa emissão. O desenho prometia a contagem por dia no cache, mas a proveniência grava só a soma, o número de emissões e o máximo. O efeito dessa regra no resultado não foi medido à parte.
- **Linhas pontuadas:** 15.414 horas em 646 dias, as mesmas da H123, nos seis braços.

**Custo.** A segunda execução rodou das 16:28 às 16:43 de 2026-11-04 (15 min para T0, T9 e a sonda), em 2 threads, com nice 15. O load average (1, 5, 15 min) foi de [3,99; 5,48; 7,82] no início e de [18,54; 12,42; 9,39] no fim, porque havia outra inferência pesada em paralelo (sessão 43, H131). Isso dá ~0,5 s por dia no T0 e ~0,6 s no T9. Os pesos ocupam 925 MB e foram baixados uma vez.

**Revisão independente** do código contra o desenho, por um agente Opus, no commit `dde1109`, só leitura e sem rodar o modelo. **Nenhum achado bloqueante.** Os sete pontos conferidos dão ok: corte no tempo, regra de NaN, mapeamento dos decis e dos passos, portão, configuração, pesos e mesmas linhas e calibrador da H123. A correção do T0 está certa, e o T9 não tinha o mesmo defeito: os dois caches do T9 têm o mesmo sha256. Os achados menores ficam aqui, sem mudar número nem veredito:

- **`force_on_cpu`:** o desenho chama a configuração do XReg de "padrões da biblioteca", mas o padrão da biblioteca para `force_on_cpu` é `False`. O desenho e o script fixam `True`. Num Mac só com CPU, isso não tem efeito.
- **Contagem de interpolação:** é por emissão, não por dia (corrigido no item acima).
- **Caches obsoletos:** os caches da primeira execução (`T0_8051c5d4e5c2`, o errado, e `T9_ae64171b01c6`) continuam em `data/processed/ne_tsfm_timesfm/`, fora do git. A chave mudou, então não são lidos.
- **Chave do cache:** não inclui as versões de timesfm, torch e jax, que ficam só no registro de proveniência.
- **Contexto cortado no T9:** quando o contexto é menor que 8192 h, o que acontece nas emissões até ~fevereiro de 2025, fora do portão, a biblioteca completa a entrada com zeros à esquerda. A normalização da entrada inclui esses zeros na média e no desvio, e o `infer_is_positive` não age sobre o resíduo do XReg. O efeito desse comportamento da biblioteca não foi medido. A entrega corta os quantis em [0, capacidade].
