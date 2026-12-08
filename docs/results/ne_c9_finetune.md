# Ajuste fino completo da Chronos-2 com NWP (C9) na eólica do NE, H146

## Pré-registro

Escrito em 2026-11-07, **antes** de qualquer código deste estudo e de qualquer treino com dados do NE. Antes deste texto rodou só um teste de tempo (2026-11-06, 23:10): valores sintéticos com o formato exato do C9, 2 passos de `fit`, sem dado do NE e sem pontuar nada. O checkpoint dele foi apagado. O período é o de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`), então o resultado não tem poder de veredito. Nada muda em serving, sombra ou `config/`. O sha256 é o de `algo_gate.prereg_sha` sobre este documento: da linha de título "Pré-registro" até a linha anterior ao título da seção de resultado.

### O que já foi visto

- H123 (`ne_tsfm_chronos2.md`): o C9 zero-shot (`amazon/chronos-2` rev. `29ec3766d36d6f73f0696f85560a422f50e8498c`, contexto 8192 h, horizonte 48 h, os 9 índices de vento a 100 m da H50 como covariáveis conhecidas no futuro, 2 threads), entregue pelo `ne_ifs_ens.deliver`. Em 2026-01-01..2026-10-11 (H129):
  - CRPS completo de 914,8 MW, contra 942,8 MW da `ne_points` (A);
  - P(y ≤ q50) de 0,450 [0,415; 0,484];
  - cobertura de 80 % de 0,804;
  - KS do PIT de 0,053.
- H129 (`ne_c9_a_blend.md`): M = 0,5 · C9 + 0,5 · A tem 843,2 MW em 2026.
- H137 (`ne_c9_a_blend_widen.md`): o controle de alargamento da distribuição entregue.
- Juiz r7, resíduo 8: pede o ajuste fino do C9 com dados do NE. O estudo de viabilidade (2026-11-06) mediu cerca de 23 s por passo, num lote de 2 tarefas, com a máquina em carga 13 a 15.

### Pergunta

Ajustar os pesos da Chronos-2 com a eólica do NE e os seus 9 índices de NWP, só com dados até 2024-12-31, melhora a previsão D+1 do C9 zero-shot em 2026, pela mesma caminhada e pela mesma entrega? E o ganho vem da ligação NWP → geração, ou só da adaptação à forma da série?

**Expectativa honesta, declarada antes:** efeito pequeno. O modelo pré-treinado já vê 341 dias de contexto a cada previsão. São cerca de 300 dias de treino com covariáveis, todos de uma única série, e o C9 zero-shot já ganha da A. O resultado mais provável é "inconclusivo".

### Os dados de treino (só até 2024-12-31 23:00)

- **Itens de treino:** um por dia de emissão D com D ≤ 2024-12-30, de modo que D+1 23:00 ≤ 2024-12-31 23:00. Cada item reproduz exatamente a entrada da caminhada da H123 (`ne_tsfm_chronos2.day_input`):
  - `target`: y nas 8192 h até D−1 23:00, seguidas das 48 h de D 00:00 a D+1 23:00;
  - os 9 índices `c(t)` (`covariate_series`: a linha do quadro cujo `target_time` é t, conhecida às 13:00 da emissão anterior a t) nas mesmas 8240 h, como `past_covariates`;
  - os 9 nomes em `future_covariates` com valor `None`, ou seja, marcados como conhecidos no futuro.
- Com `min_past` = 8192 e 8240 h por item, o `Chronos2Dataset` só pode cortar a janela no início de D. Toda janela de treino é, portanto, a da produção: contexto até D−1 23:00 e horizonte D 00:00..D+1 23:00.
- **Entram** os dias com as 8192 h de contexto de y finitas e as 48 h de covariáveis futuras finitas, o que dá dias a partir de 2024-03 (as covariáveis começam em 2024-03-06). O código publica o número de itens e as datas do primeiro e do último. No contexto passado, a covariável é NaN antes de 2024-03-06, como na caminhada da H123.
- **Validação (só para escolher o checkpoint):** um item por semana de 2025, nos dias de emissão 2025-01-01 + 7k (k = 0..52, 53 dias). Cada item é montado da mesma forma, terminando em D+1 23:00. O `fit` pontua a última janela de cada item, que é exatamente a previsão de D. Nenhum dado de 2026 entra no treino nem na escolha.

### A receita (fixa; sem grade)

- `Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision="29ec3766d36d6f73f0696f85560a422f50e8498c")`, CPU, `chronos-forecasting==2.3.2`;
- `fit(finetune_mode="full", context_length=8192, prediction_length=48, min_past=8192)`;
- **`num_steps` = 150**;
- **`batch_size` = 20 linhas**. Cada item tem 10 linhas (1 alvo + 9 covariáveis), então são 2 dias de emissão por passo e 300 amostras ao todo, cerca de uma passada pelos ~300 dias, sorteados com reposição;
- **`learning_rate` = 1e-5**, com decaimento linear até 0, sem aquecimento, AdamW (`adamw_torch_fused`) e `weight_decay` 0. Esses são os padrões da biblioteca, exceto a taxa. O padrão de 1e-6 é calibrado para 1000 passos com lote de 256 linhas, e esta receita tem 150 passos com lote de 20. Fixado aqui, sem nenhum teste de outra taxa;
- avaliação e checkpoint a cada 25 passos (`eval_steps` = `save_steps` = 25), mais a avaliação do passo final da biblioteca: passos 25, 50, …, 150;
- **semente:** uma só, `seed` = 0 no `TrainingArguments`. O `Trainer` aplica essa semente ao numpy e ao torch, e o numpy sorteia os itens. Não há segunda semente;
- threads: `torch.set_num_threads(4)` no treino e 2 na caminhada, como na H123;
- `nice -n 15` e `NEML_NWP_OFFLINE=1`, sem rede. Os pesos já estão em cache local.

### Regra de escolha do checkpoint (só a perda de validação de 2025)

- **O checkpoint usado é o de menor `eval_loss`** entre os passos 25, 50, …, 150 (`load_best_model_at_end`, `metric_for_best_model = "eval_loss"`). Em empate, vence o passo mais cedo, como faz o `Trainer` (que exige melhora estrita). Não se usa o último passo, nem o modelo sem ajuste.
- A `eval_loss` do modelo pré-treinado (passo 0), no mesmo conjunto de validação, é calculada antes do treino e publicada. Ela não entra na escolha.
- **Nenhum número de 2026** de F ou de Fp é calculado antes de os dois checkpoints estarem fixados e terem o seu sha256 gravado.

### Regra de parada

- **Divergência:** se uma perda de treino registrada for NaN ou infinita, ou se a `eval_loss` de uma avaliação passar de 2 × a `eval_loss` do passo 0, um callback para o treino ali. O checkpoint usado segue a regra acima, entre os passos já avaliados. O motivo e o passo vão para "Desvios". A receita não é rodada de novo com outra taxa ou outro número de passos, porque isso abriria um caminho bifurcado.
- **Relógio:** a rodada pesada só acontece no horário que a b7 der. Se o ajuste de F não terminar até 01:30 BRT, a execução é morta sem pontuar nada e refeita igual no próximo horário. Isso também vai para "Desvios".

### Braços (nas linhas, no quadro e na entrega da H129)

- **C9:** o cache da H123 (`C9_8920ba36bed4.parquet`), sem recálculo.
- **F:** o C9 com o checkpoint ajustado, na mesma caminhada da H123 (`chronos_walk`, dias de emissão de `WARMUP_START` = 2024-10-01 a 2026-10-11, uma série por chamada, 2 threads). Os dias 2024-10-01..2024-12-30 do aquecimento do calibrador estão dentro do treino. A janela do calibrador é de 60 resíduos por hora-alvo, o que dá a 2026 só resíduos de 2025-11 e 2025-12, fora do treino. O estado do ACI (γ = 0,005) carrega uma memória lenta desde 2024, e isso fica declarado.
- **Fp (placebo):** a mesma receita, a mesma semente e a mesma validação de 2025 com y verdadeiro. A diferença está só nos itens de treino: o alvo é y deslocado exatamente 52 semanas, y′(t) = y(t − 364 d), tanto no contexto quanto no horizonte, enquanto as covariáveis continuam c(t). Ele preserva a distribuição marginal de y, os ciclos diário e semanal e a autocorrelação, e quebra só a ligação NWP → y. O y′ usado vai no máximo até 2024-01-02, e os dias de treino que entram são os mesmos de F. O checkpoint é escolhido pela mesma regra.
- **S_s(C9) (controle de alargamento da H137):** a grade entregue de 99 níveis do C9 reescalonada em volta da própria mediana, q′ = m + s · (q − m), recortada em [0, capacidade SIGA do dia]. s ∈ {0,80; 0,90; 1,00; 1,10; 1,20; 1,30; 1,40; 1,50; 1,75; 2,00} é escolhido pelo menor CRPS completo de 2025. Em empate na 4ª casa de MW, vence o s mais perto de 1. O C9 zero-shot não viu 2025, então a escolha é limpa.

Todos passam pelo `ne_ifs_ens.deliver` (`mondrian_median_aci` sobre os resíduos do próprio braço, grade de 99 níveis, corte em [0, capacidade SIGA]). As horas pontuadas são as de `ne_wind_union.align` comuns a A, C9, F, Fp e M.

### Portão G146 (dias de emissão de 2026-01-01 a 2026-10-11)

Passa só se os seis itens valerem:

1. **CRPS completo**, F contra C9: ganho com IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0) com limite inferior **> 0**;
2. **mediana:** |P(y ≤ q50)_F − 0,5| < |P(y ≤ q50)_C9 − 0,5|, na estimativa pontual. O IC de bloco de 7 dias é publicado;
3. **cobertura** do intervalo entregue de 80 % de F entre 0,78 e 0,82;
4. **nenhum mês pior:** em nenhum mês de 2026, F contra C9 tem ganho de CRPS com IC 95 % de bloco de 7 dias inteiro < 0;
5. **placebo:** F contra Fp, com ganho de CRPS e IC 95 % > 0;
6. **alargamento:** F contra S_s*(C9), com ganho de CRPS e IC 95 % > 0.

Contas de portão: 1 veredito, F contra C9 em 2026. Os itens 2 a 6 são condições do mesmo veredito, não comparações novas. A grade de s em 2025 não tem poder de veredito.

Rótulos:

- todos valem → **"o ajuste fino melhora o C9"**;
- o limite superior do IC do item 1 < 0 → **"o ajuste fino piora o C9"**;
- o resto → **"inconclusivo"**, com o item que falhou nomeado.

### Integridade (antes de qualquer número de F)

- O C9 reproduz o CRPS de 2026 publicado na H129 (914,8 MW, |Δ| < 0,05 MW). A e M reproduzem 942,8 e 843,2 MW.
- **Vazamento no treino:** com ruído em todo y a partir de 2025-01-01 00:00 e em todas as linhas do quadro com `target_time` ≥ 2025-01-01, os itens de treino de F e de Fp ficam idênticos byte a byte (sha256 dos arrays), e o último instante de treino é 2024-12-31 23:00. Teste unitário com mutante: deixar entrar D = 2024-12-31 faz o teste falhar.
- **Vazamento na previsão:** a sonda da H123/H138 (`leak_probe`, os 5 dias de `PROBE_DAYS`) aplicada a F. Ruído em tudo o que só existe depois de D 13:00 move a previsão de D em 0,0 MW, e o controle positivo (ruído nas linhas da emissão D) a move.
- **Proveniência:** sha256 dos dois checkpoints; a curva de `eval_loss` (passo 0 e passos 25 a 150) de F e de Fp; o passo escolhido; o tempo de parede e a carga no início e no fim; o HEAD lido no início, com a árvore limpa conferida antes de lançar.

### Descritivo (fora do portão, sem veredito)

- F, Fp e C9 em 2025. Esse ano é marcado como "usado na escolha do checkpoint", porque 53 dias dele entram na `eval_loss`.
- KS do PIT e P(y ≤ q50) por mês em 2026 de C9, F e Fp.
- **M_F = 0,5 · F + 0,5 · A** (a regra da H129, sem reescolher o peso) contra M, em 2026, com IC. É o número que interessa à sombra `ne_c9_a_blend`. Mudar a sombra exigiria outro registro e o OK do autor.
- NMAE e NRMSE do q50 contra o `val_programado` do ONS (`ne_wind_points_plan.standard`).

### O que esta hipótese não faz

- Não muda `config/serving.toml`, nenhuma sombra, `eval_protocol.toml` nem os workflows.
- Não instala nada (sem LoRA, que precisaria do `peft`).
- Não testa outra taxa, outro número de passos, outro lote, outra semente, nem um ajuste por LoRA.
- Não testa C0 nem C18, e não grava o checkpoint no git (456 MB; fica em `data/processed/ne_c9_finetune/`, fora do git).

### Limitações declaradas antes

- **Período já visto.** 2026 foi visto pela H123, H129, H137 e outras, para C9 e A. Nenhum modelo ajustado foi visto.
- **Uma só série** e cerca de 300 dias de treino com covariáveis: risco alto de decorar o trecho. A escolha por `eval_loss` em 2025 é a única proteção, e ela olha só 53 dias.
- **Uma só semente**: a variação entre sementes não é medida. Um ganho pequeno pode ser ruído do sorteio dos itens.
- **`y` atual do ONS**, não o publicado às 13:00 de D, como na H123.
- O treino em CPU pode não ser reproduzível bit a bit em outra máquina. O sha256 do checkpoint é o que fica registrado.

Execução única. Um erro de código corrigido e re-executado fica registrado em "Desvios". Nada acima muda depois de ver um número.

## Resultado

sha256 do pré-registro (`algo_gate.prereg_sha`): `797f28d42a7c5e6652df56cacd1a42903fdfc927e339d636e6d9408ddf65b8cf`.

Gerado por `scripts/experiments/ne_c9_finetune.py` no HEAD `d6a2d133314d` (scripts/src sujos: False), com `NEML_NWP_OFFLINE=1`, `HF_HUB_OFFLINE=1` e niceness 15 (medida). Carga (1, 5, 15 min) no início [4.96, 5.18, 5.49] e no fim [5.22, 5.63, 6.22]. Horas pontuadas 15294 (365 dias de 2025, 278 no portão).

### Treino e escolha do checkpoint

- Dias de treino: 2024-03-08 a 2024-12-30 (298); último instante de treino 2024-12-31 23:00:00.
- Versões: chronos `2.3.2`, torch `2.14.1`, transformers `5.22.1`, model `amazon/chronos-2`, revision `29ec3766d36d6f73f0696f85560a422f50e8498c`.
- **F:** 298 itens de treino, 53 de validação; passo escolhido **150**; `eval_loss` por passo 0: 0.2707; 25: 0.2738; 50: 0.2783; 75: 0.2653; 100: 0.2608; 125: 0.2484; 150: 0.2481; parada: nenhuma; 62.7 min de parede, carga [5.16, 5.2, 5.49] → [7.17, 8.18, 8.68]; sha256 `model.safetensors` `c3d9ef8895da8ad5e1a7c56c9344371141d85cc2545d0a9e0bd35d01cde99754`.
- **Fp:** 298 itens de treino, 53 de validação; passo escolhido **75**; `eval_loss` por passo 0: 0.2707; 25: 0.3988; 50: 0.3847; 75: 0.3825; 100: 0.3907; 125: 0.3835; 150: 0.3865; parada: nenhuma; 60.8 min de parede, carga [7.17, 8.18, 8.68] → [7.5, 6.59, 6.82]; sha256 `model.safetensors` `98c7f1771d03d84ca07c5b52e248548beeb4f3cb597b7a961320f00e3aac7567`.

### Integridade

- A_matches_H129: vale; C9_matches_H129: vale; M_matches_H129: vale.
- Vazamento no treino (ruído a partir de 2025-01-01): itens de F idênticos True, de Fp True.
- Sonda de vazamento na previsão de F: 2025-03-10: depois 0.0 MW, controle 14772.0 MW; 2025-07-15: depois 0.0 MW, controle 24951.1 MW; 2025-11-20: depois 0.0 MW, controle 25176.5 MW; 2026-04-05: depois 0.0 MW, controle 14073.7 MW; 2026-09-01: depois 0.0 MW, controle 18377.2 MW.

### O controle de alargamento (2025)

| s | CRPS completo de S_s(C9) em 2025 (MW) |
|---|---|
| 0.8 | 957.8 |
| 0.9 | 953.0 |
| 1.0 | 953.1 |
| 1.1 | 957.3 |
| 1.2 | 965.1 |
| 1.3 | 975.9 |
| 1.4 | 989.3 |
| 1.5 | 1004.9 |
| 1.75 | 1051.8 |
| 2.0 | 1107.5 |

**s* = 0.9**.

### Portão G146 (2026-01-01..2026-10-11)

| item | número | vale? |
|---|---|---|
| 1. CRPS completo, F contra C9, IC > 0 | +7.29 % [+4.36; +10.49] | vale |
| 2. mediana mais perto de 0,5 que C9 | F 0.483 [0.448; 0.520]; C9 0.450 [0.415; 0.484] | vale |
| 3. cobertura de 80 % de F em [0,78; 0,82] | 0.807 [0.787; 0.828] | vale |
| 4. nenhum mês com F contra C9 inteiro < 0 | 2026-01: -4.80 % [-16.61; +4.01]; 2026-02: +7.20 % [+0.97; +14.26]; 2026-03: +6.57 % [+0.85; +10.83]; 2026-04: +6.24 % [-1.95; +20.07]; 2026-05: +8.15 % [+1.81; +11.73]; 2026-06: +3.11 % [-4.28; +6.45]; 2026-07: +19.02 % [+10.61; +27.92]; 2026-08: +3.27 % [-1.63; +9.09]; 2026-09: +14.17 % [+10.31; +17.82]; 2026-10: +6.19 % [-1.32; +14.15] | vale |
| 5. F contra o placebo Fp, IC > 0 | +36.32 % [+30.23; +41.69] | vale |
| 6. F contra S_s*(C9), IC > 0 | +7.28 % [+4.10; +10.59] | vale |

**G146 vale: o ajuste fino melhora o C9.**

### Descritivo (fora do portão)

| braço | CRPS 2025 (MW, ano da escolha) | CRPS 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 | KS do PIT 2026 |
|---|---|---|---|---|---|
| A | 1032.9 | 942.8 | — | — | — |
| C9 | 953.1 | 914.8 | 0.450 [0.415; 0.484] | 0.804 [0.778; 0.827] | 0.053 |
| S | 953.0 | 914.7 | — | — | 0.052 |
| F | 872.7 | 848.1 | 0.483 [0.448; 0.520] | 0.807 [0.787; 0.828] | 0.022 |
| Fp | 1361.1 | 1331.9 | 0.521 [0.473; 0.568] | 0.802 [0.763; 0.834] | 0.025 |
| M | 906.4 | 843.2 | 0.548 [0.507; 0.586] | 0.805 [0.781; 0.827] | 0.049 |
| MF | 879.2 | 822.5 | 0.572 [0.529; 0.617] | 0.805 [0.782; 0.826] | 0.076 |

- Fp contra C9 em 2026: -45.60 % [-58.71; -32.74]; S_s* contra C9: +0.01 % [-0.31; +0.33]; F contra A: +10.04 % [+4.57; +14.86].
- **M_F (0,5 · F + 0,5 · A) contra M:** 2026 +2.46 % [+0.84; +4.17]; 2025 +2.99 % [+1.21; +5.06]. Mudar a sombra `ne_c9_a_blend` exigiria outro registro e o OK do autor.
- F contra C9 em 2025 (ano usado na escolha do checkpoint): +8.44 % [+4.77; +12.23].

| mês | P(y ≤ q50) C9 | F | Fp | KS do PIT C9 | F | Fp |
|---|---|---|---|---|---|---|
| 2026-01 | 0.391 | 0.414 | 0.461 | 0.120 | 0.103 | 0.076 |
| 2026-02 | 0.491 | 0.458 | 0.670 | 0.044 | 0.059 | 0.187 |
| 2026-03 | 0.441 | 0.460 | 0.462 | 0.079 | 0.047 | 0.088 |
| 2026-04 | 0.461 | 0.543 | 0.402 | 0.048 | 0.101 | 0.168 |
| 2026-05 | 0.384 | 0.429 | 0.491 | 0.134 | 0.089 | 0.094 |
| 2026-06 | 0.461 | 0.556 | 0.506 | 0.060 | 0.087 | 0.052 |
| 2026-07 | 0.401 | 0.478 | 0.585 | 0.127 | 0.051 | 0.093 |
| 2026-08 | 0.462 | 0.477 | 0.528 | 0.062 | 0.036 | 0.058 |
| 2026-09 | 0.540 | 0.561 | 0.565 | 0.099 | 0.078 | 0.096 |
| 2026-10 | 0.530 | 0.481 | 0.481 | 0.060 | 0.073 | 0.052 |

NMAE e NRMSE do q50 contra o `val_programado` do ONS (% da capacidade SIGA):

| horas | n horas (dias) | NMAE A | NMAE C9 | NMAE M | NMAE F | NMAE Fp | NMAE MF | NMAE ONS prog | F-C9 | F-prog | C9-prog | MF-M | NRMSE F | NRMSE ONS prog |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15246 (641) | 4.57 % | 4.06 % | 3.89 % | 3.72 % | 5.80 % | 3.78 % | 3.61 % | -0.34 pp [-0.44; -0.23] | +0.11 pp [-0.08; +0.32] | +0.44 pp [+0.26; +0.65] | -0.11 pp [-0.16; -0.05] | 4.85 % | 4.76 % |
| com corte | 10368 (599) | 4.71 % | 3.93 % | 3.86 % | 3.66 % | 4.73 % | 3.79 % | 3.24 % | -0.27 pp [-0.40; -0.15] | +0.43 pp [+0.20; +0.67] | +0.70 pp [+0.48; +0.93] | -0.07 pp [-0.13; -0.01] | 4.85 % | 4.26 % |
| sem corte | 4878 (458) | 4.29 % | 4.32 % | 3.95 % | 3.83 % | 8.07 % | 3.76 % | 4.41 % | -0.49 pp [-0.70; -0.30] | -0.58 pp [-0.81; -0.34] | -0.09 pp [-0.34; +0.19] | -0.19 pp [-0.31; -0.10] | 4.86 % | 5.68 % |

- O resto dos números: `data/processed/ne_c9_finetune/results.json` (fora do git).

## Desvio do pré-registro

Escrito em 2026-11-08, **depois** de ver os números do portão. A seção "## Pré-registro" não muda (sha256 `797f28d4…65b8cf`, conferido pelo script antes de gravar). Nenhum item abaixo muda o método, os braços, a receita, a escolha do checkpoint ou o portão.

1. **Horas de 2026 na validação.** O último dia de validação, 2025-12-31, pontua as 24 horas de 2026-01-01. Isso contradiz ao pé da letra a frase "Nenhum dado de 2026 entra no treino nem na escolha". Não entra no treino: a checagem de vazamento do treino vale para F e Fp, e o último instante é 2024-12-31 23:00. Na escolha do checkpoint, é 1 dia dos 53 de validação. O portão começa no alvo 2026-01-02, a mesma convenção de dia de emissão da H129. A revisão independente achou isso **antes** do treino, e o código ficou como estava.
2. **Acréscimos ao código antes do treino** (commit `805ffe6`, antes de qualquer número de F ou Fp):
   - o NMAE e o NRMSE do q50 contra o `val_programado` do ONS, pedidos no "Descritivo" e que faltavam no código;
   - o KS do PIT por mês, que atende às duas leituras de "KS do PIT e P(y ≤ q50) por mês";
   - a niceness medida, e não só afirmada;
   - o prazo do F limitado também pelo fim do horário.
3. **Relógio.** Uma rodada só, sem retomada. A rodada começou às 23:00 de 2026-11-07. F terminou às 00:03, antes de 01:30, e Fp às 01:05. As caminhadas e a avaliação terminaram às 01:44, antes de 02:40. A máquina estava carregada por outra sessão: a suíte de testes da rotina diária de ML, das 22:30, e um navegador de teste. As cargas de início e de fim estão acima. A carga só muda o tempo de parede, não o resultado.
4. **Verificação depois do resultado, sem poder de veredito.** Esta checagem não está no pré-registro e entra só porque o resultado contraria a expectativa declarada. A perda quantílica média sobre q0,1, q0,5 e q0,9 das caminhadas **cruas**, antes da entrega, foi calculada à mão e independente de `h137`/`ens.deliver`. Os dados são os parquets das caminhadas de F e o cache do C9 da H129, contra o `y` do ONS, com bootstrap simples por dia (2000 sorteios, semente 0). F contra C9:
   - 2025: +8,09 % [+5,06; +11,03], 365 dias;
   - 2026: +7,48 % [+4,81; +10,09], 281 dias.

   O MAE do q50 em 2026 vai de 1296,7 MW (C9) a 1191,5 MW (F). O sinal e o tamanho concordam com o item 1 do portão (+7,29 %). O ganho já está na previsão crua, não vem da entrega.

### Decisões em aberto para o autor

- **Tabela contra o `val_programado`.** O pré-registro não fixou os braços nem os pares; foram escolhidos sem o OK do autor.
  - braços: A, C9, M, F, Fp, MF;
  - pares: F−C9, F−prog, C9−prog, MF−M;
  - o NRMSE é o de F.
- **O que fazer com o "vale".** Pelo próprio texto, esta hipótese não muda `serving.toml`, nenhuma sombra nem os workflows. Uma sombra de F, ou de M_F no lugar de `ne_c9_a_blend` (+2,46 % [+0,84; +4,17] contra M em 2026), pediria um registro novo e o OK do autor.
- **Ressalvas que continuam valendo.** Uma só semente, uma só série, e 2026 já visto para C9 e A. Antes de qualquer registro de sombra, cabe decidir se se mede a variação entre sementes.
