# Sementes do ajuste fino da Chronos-2 (C9) na eólica do NE, H147

## Pré-registro

Escrito em 2026-11-21, **antes** de qualquer código deste estudo e de qualquer treino com outra semente. O período é o de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`), então o resultado não tem poder de veredito. Nada muda em serving, sombra, workflows ou `config/`. O sha256 é o de `algo_gate.prereg_sha` sobre este documento: da linha de título "Pré-registro" até a linha anterior ao título da seção de resultado.

### O que já foi visto

- **H146** (`ne_c9_finetune.md`, resultado `4db28046`):
  - **o ajuste:** com a semente 0, o ajuste fino completo do C9 (F, passo 150) ganhou do C9 zero-shot em 2026-01-01..2026-10-11 por **+7,29 %** de CRPS completo [+4,36; +10,49], com 848,1 MW contra 914,8 MW;
  - **o portão:** valeram os 6 itens do G146 (mediana, cobertura de 0,807, nenhum mês pior, placebo, alargamento);
  - **2025:** F ganhou +8,44 % sobre o C9. Esse ano foi usado na escolha do checkpoint;
  - **a curva de perda:** a `eval_loss` de validação caiu de 0,2707 (passo 0) para 0,2481 (passo 150) e não tinha parado de cair.
- **O que a H146 declarou não medir:** "Uma só semente: a variação entre sementes não é medida. Um ganho pequeno pode ser ruído do sorteio dos itens." Pela própria H146, essa é a condição a medir antes de qualquer registro de sombra.
- **O que esta hipótese viu antes do texto:** só os números da H146. Nenhum modelo com semente 1 ou 2 foi treinado.

### Pergunta

O ganho do ajuste fino da H146 se repete quando só a semente muda? A semente decide o sorteio e a ordem dos itens de treino e a inicialização de qualquer parte aleatória do `Trainer`. Com uma série só e ~300 dias de treino, um ganho que dependesse da semente seria sorte do sorteio, não uma propriedade da receita.

**Expectativa honesta, declarada antes:** se o ganho da H146 vem da receita, as sementes 1 e 2 também ganham do C9 em 2026, com tamanho parecido (entre +4 % e +10 %). O resultado mais provável é "o ganho se repete". O risco real é uma semente divergir ou escolher um checkpoint cedo e ficar perto do C9.

### O que muda em relação à H146 (só a semente)

- **Braços novos:** **F1** e **F2**, a receita da H146 inteira, item por item: mesma revisão da Chronos-2, mesmos itens de treino (dias de emissão até 2024-12-30, último instante 2024-12-31 23:00), mesma validação (53 dias semanais de 2025), mesmos 150 passos, mesmo lote de 20 linhas, mesma taxa de 1e-5 linear, mesma regra de checkpoint (menor `eval_loss` entre os passos 25..150, com empate para o passo mais cedo, nunca o passo 0) e mesma regra de parada por divergência. A única diferença é `seed` = 1 em F1 e `seed` = 2 em F2, no `TrainingArguments`.
- **F0** é o F da H146, sem retreino. Entra pela sua caminhada gravada (`data/processed/ne_c9_finetune/F_walk_c3d9ef8895da.parquet`, checkpoint sha256 `c3d9ef88…de99754`).
- **Mudança no código da H146:** a função `finetune` ganha um parâmetro `seed`, com padrão 0, gravado na receita do artefato. Com o padrão, a H146 fica idêntica. Um teste confere que a semente chega ao `TrainingArguments`. O reaproveitamento de um `selection.json` já gravado passa a exigir, além do `items_sha`, a mesma semente na receita, e falha alto se ela for outra; um teste com mutante cobre isso.
- **Não há placebo novo.** A H146 já separou a ligação NWP → geração da forma da série (F contra Fp: +36,3 %). Esta hipótese só mede a variação entre sementes.
- **Caminhada e entrega:** as da H146 (`chronos_walk` da H123, dias de emissão de 2024-10-01 a 2026-10-11, 2 threads; `ne_ifs_ens.deliver` com `mondrian_median_aci`, grade de 99 níveis, corte em [0, capacidade SIGA]). As horas pontuadas são as de `ne_wind_union.align` comuns a A, C9, M, F0, F1 e F2.

### Portão G147 (dias de emissão de 2026-01-01 a 2026-10-11)

Passa só se, **para cada uma das sementes 1 e 2**, valerem os três itens:

1. **CRPS completo**, F_s contra C9: ganho com IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0) com limite inferior **> 0**;
2. **cobertura** do intervalo entregue de 80 % de F_s entre 0,78 e 0,82;
3. **nenhum mês pior:** em nenhum mês de 2026, F_s contra C9 tem ganho de CRPS com IC 95 % de bloco de 7 dias inteiro < 0.

O item 2 é herdado do G146 e serve só como condição de sanidade, não como evidência. O `mondrian_median_aci` puxa a cobertura para 0,80 por construção: na H146, F ficou em 0,807 e C9 em 0,804.

Contas de portão: 1 veredito, "o ganho se repete". Os 6 itens (2 sementes × 3) são condições do mesmo veredito, por interseção-união, então m = 1.

Rótulos:

- todos valem → **"o ganho do ajuste fino se repete nas sementes 1 e 2"**;
- para alguma semente, o limite superior do IC do item 1 < 0 → **"o ganho do ajuste fino não se repete"**;
- o resto → **"inconclusivo"**, com a semente e o item que falharam nomeados.

### Integridade (antes de qualquer número de F1 ou F2)

- C9, A e M reproduzem os CRPS de 2026 publicados na H129, arredondados a 0,1 MW (914,8, 942,8 e 843,2 MW, |Δ| < 0,05 MW). F0 reproduz o CRPS de 2026 **não arredondado** gravado em `data/processed/ne_c9_finetune/results.json` da H146 (|Δ| < 0,001 MW).
- **O caminho da caminhada é o mesmo:** o sha256 do parquet de F0 é gravado antes de qualquer número de F1 ou F2. O checkpoint de F0 (`data/processed/ne_c9_finetune/F/checkpoint-150`) prevê de novo os 5 dias de `PROBE_DAYS` pelo caminho de caminhada usado em F1 e F2, e cada linha bate com a do parquet gravado (|Δ| < 0,001 MW). Se não bater, a execução para antes de qualquer número de 2026.
- **A semente mudou alguma coisa:** os sha256 de `model.safetensors` de F0, F1 e F2 são diferentes dois a dois, e a perda de treino do primeiro passo registrado (passo 5) difere entre eles. Se não, a execução para antes de qualquer número de 2026, porque F1 e F2 iguais a F0 passariam no G147 sem provar nada.
- **Vazamento no treino:** a checagem da H146 (`training_leak_check`, ruído em todo y e em todo o quadro a partir de 2025-01-01) nos itens de F1 e F2. Os itens são os mesmos de F0, com sha256 igual ao `items_sha` gravado na H146; a semente não muda os itens, só o sorteio deles.
- **Vazamento na previsão:** a sonda da H123/H138 (`leak_probe`, os 5 dias de `PROBE_DAYS`) em F1 e F2. Ruído em tudo o que só existe depois de D 13:00 move a previsão de D em 0,0 MW, e o controle positivo a move.
- **Proveniência:** o sha256 dos checkpoints; a curva de `eval_loss` (passo 0 e passos 25 a 150) de F1 e F2; o passo escolhido; o tempo de parede; a carga no início e no fim; a niceness medida (≥ 15); o HEAD lido no início, com `scripts/` e `src/` limpos.
- **Nenhum número de 2026** de F1 ou F2 é calculado antes de os dois checkpoints estarem fixados e com o sha256 gravado.

### Relógio

- A rodada pesada só acontece no horário que a nordeste-energy-ml-67 der. A ordem é: F1 treina, depois F2, depois as duas caminhadas.
- Se F1 não terminar o ajuste até 01:30 BRT, a execução é morta sem pontuar nada e refeita igual num horário novo.
- F2 e as caminhadas param em 02:40. Uma retomada é um horário novo e pede o OK da nordeste-energy-ml-67.
- Tudo isso vai para "Desvios" se acontecer.

### Descritivo (fora do portão, sem veredito)

- **A variação entre sementes:** o CRPS de 2026 e de 2025 de F0, F1 e F2; a amplitude (máx − mín) entre os três; o passo escolhido e a curva de `eval_loss` de cada um.
- **F̄, a média das três sementes:** o quantil médio de q0,1, q0,5 e q0,9 das três caminhadas cruas, passado pela mesma entrega, contra C9 e contra F0, com IC. É o candidato natural de uma sombra, mas registrá-lo pediria outro texto e o OK do autor.
- **M_F̄ = 0,5 · F̄ + 0,5 · A** (a regra da H129, sem reescolher o peso) contra M, em 2026, com IC.
- P(y ≤ q50) e KS do PIT de F1 e F2 em 2026, por mês e no total.
- NMAE e NRMSE do q50 contra o `val_programado` do ONS (`ne_wind_points_plan.standard`), para F0, F1, F2, F̄ e C9.

### O que esta hipótese não faz

- Não muda `config/serving.toml`, nenhuma sombra, `eval_protocol.toml` nem os workflows.
- Não testa outra taxa, outro número de passos, outro lote ou mais passos, embora a `eval_loss` de F0 ainda caísse no passo 150. Isso seria outro registro.
- Não testa sementes além de 1 e 2. Não usa a semente para escolher nada: as três entram no descritivo como estão.
- Não grava os checkpoints no git (~456 MB cada; ficam em `data/processed/ne_c9_finetune_seeds/`, fora do git).

### Limitações declaradas antes

- **Três sementes** dão uma ideia da variação, não a sua distribuição. Um "se repete" com 3 sementes não exclui uma semente ruim rara.
- **Período já visto.** 2026 foi visto pela H123, H129, H137, H146 e outras, para C9, A e F0.
- **`y` atual do ONS**, não o publicado às 13:00 de D, como na H123 e na H146.
- O treino em CPU pode não ser reproduzível bit a bit em outra máquina. O sha256 do checkpoint é o que fica registrado.

Execução única. Um erro de código corrigido e re-executado fica registrado em "Desvios". Nada acima muda depois de ver um número.

## Resultado

sha256 do pré-registro (`algo_gate.prereg_sha`): `e688f008ee72e8389b993d87056cd55898015d96f3d92aab36b12d28fa694a40`.

Gerado por `scripts/experiments/ne_c9_finetune_seeds.py` no HEAD `775b32aee66c` (scripts/src sujos: False), com `NEML_NWP_OFFLINE=1`, `HF_HUB_OFFLINE=1` e niceness 15 (medida). Carga (1, 5, 15 min) no início [2.71, 2.48, 2.47] e no fim [5.99, 5.48, 5.3]. Horas pontuadas 15294 (365 dias de 2025, 278 no portão).

### Treino e escolha do checkpoint

- Dias de treino: 2024-03-08 a 2024-12-30 (298); `items_sha` `0f8ada9a6f4a2ee6f6252ed1434bdc28900ef78d9c32663d40e2fd06e4409cef`, igual ao de F0: True.
- **F0** (H146, semente 0, sem retreino): passo 150; caminhada `F_walk_c3d9ef8895da.parquet`, sha256 `b89d37765b21e6be95b9fa56ebe0d15de26e58736a6a07956344781bbd251775`.
- **F1** (semente 1): passo escolhido **75**; `eval_loss` por passo 0: 0.2707; 25: 0.2967; 50: 0.2746; 75: 0.2608; 100: 0.2711; 125: 0.2642; 150: 0.2630; parada: nenhuma; 50.6 min de parede, carga [3.42, 2.64, 2.52] → [4.04, 4.25, 4.22]; sha256 `model.safetensors` `a86a22569fde76a1110e369125c3787760fde810962f91621413a2a04db9cb17`.
- **F2** (semente 2): passo escolhido **75**; `eval_loss` por passo 0: 0.2707; 25: 0.2608; 50: 0.2723; 75: 0.2515; 100: 0.2582; 125: 0.2540; 150: 0.2535; parada: nenhuma; 51.1 min de parede, carga [4.04, 4.25, 4.22] → [5.13, 5.46, 5.13]; sha256 `model.safetensors` `20c6c7c2520c8041814291d39975dc342b5d32e86bdf3d665fdc1bf8bf79c179`.

### Integridade

- A_matches_H129: vale; C9_matches_H129: vale; M_matches_H129: vale; F0_matches_H146: vale.
- **A semente mudou alguma coisa:** vale. Sementes {'F0': 0, 'F1': 1, 'F2': 2}; sha256 F0 `c3d9ef8895da`, sha256 F1 `a86a22569fde`, sha256 F2 `20c6c7c2520c`; perda de treino do passo 5: F0 0.242582, F1 0.292318, F2 0.293926.
- **O caminho da caminhada é o mesmo (F0 de novo nos dias de sonda):** 2025-03-10: |Δ| 0.000000 MW; 2025-07-15: |Δ| 0.000000 MW; 2025-11-20: |Δ| 0.000000 MW; 2026-04-05: |Δ| 0.000000 MW; 2026-09-01: |Δ| 0.000000 MW; vale.
- Sonda de vazamento na previsão de F1: 2025-03-10: depois 0.0 MW, controle 12359.1 MW; 2025-07-15: depois 0.0 MW, controle 22396.2 MW; 2025-11-20: depois 0.0 MW, controle 20273.8 MW; 2026-04-05: depois 0.0 MW, controle 12558.8 MW; 2026-09-01: depois 0.0 MW, controle 15585.2 MW.
- Sonda de vazamento na previsão de F2: 2025-03-10: depois 0.0 MW, controle 13879.2 MW; 2025-07-15: depois 0.0 MW, controle 23980.8 MW; 2025-11-20: depois 0.0 MW, controle 24327.0 MW; 2026-04-05: depois 0.0 MW, controle 14770.2 MW; 2026-09-01: depois 0.0 MW, controle 18197.1 MW.

### Portão G147 (2026-01-01..2026-10-11)

| semente | 1. CRPS contra C9, IC > 0 | 2. cobertura de 80 % em [0,78; 0,82] | 3. nenhum mês com IC inteiro < 0 |
|---|---|---|---|
| F1 | +5.92 % [+2.54; +9.01] (vale) | 0.809 [0.785; 0.829] (vale) | vale |
| F2 | +5.38 % [+2.01; +8.70] (vale) | 0.803 [0.782; 0.824] (vale) | vale |

**G147 vale: o ganho do ajuste fino se repete nas sementes 1 e 2.**

### Descritivo (fora do portão)

| braço | CRPS 2025 (MW, ano da escolha) | CRPS 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 | KS do PIT 2026 |
|---|---|---|---|---|---|
| C9 | 953.1 | 914.8 | 0.450 [0.415; 0.484] | 0.804 [0.778; 0.827] | 0.053 |
| F0 | 872.7 | 848.1 | 0.483 [0.448; 0.520] | 0.807 [0.787; 0.828] | 0.022 |
| F1 | 898.1 | 860.6 | 0.405 [0.371; 0.439] | 0.809 [0.785; 0.829] | 0.095 |
| F2 | 886.3 | 865.6 | 0.575 [0.534; 0.613] | 0.803 [0.782; 0.824] | 0.075 |
| Fbar | 865.9 | 839.1 | 0.487 [0.451; 0.525] | 0.805 [0.783; 0.825] | 0.021 |
| M | 906.4 | 843.2 | 0.548 [0.507; 0.586] | 0.805 [0.781; 0.827] | 0.049 |
| MFbar | 877.5 | 820.4 | 0.576 [0.533; 0.620] | 0.805 [0.782; 0.824] | 0.077 |

- **Amplitude entre as sementes** (máx − mín do CRPS de F0, F1, F2): 2026 17.5 MW; 2025 25.4 MW.
- F0 contra C9 em 2026: +7.29 % [+4.36; +10.49].
- **F̄ (média das três sementes)** contra C9: 2026 +8.27 % [+5.26; +11.16]; 2025 +9.16 % [+5.46; +12.48]. Contra F0: 2026 +1.06 % [-0.11; +2.16].
- **M_F̄ (0,5 · F̄ + 0,5 · A) contra M:** 2026 +2.70 % [+1.03; +4.40]; 2025 +3.18 % [+1.40; +5.15]. Uma sombra pediria outro registro e o OK do autor.
- F0 contra C9 em 2025 (ano usado na escolha do checkpoint): +8.44 % [+4.77; +12.23].
- F1 contra C9 em 2025 (ano usado na escolha do checkpoint): +5.77 % [+2.17; +9.21].
- F2 contra C9 em 2025 (ano usado na escolha do checkpoint): +7.01 % [+2.81; +10.77].

| mês | CRPS F0 contra C9 | F1 | F2 | P(y ≤ q50) C9 | F0 | F1 | F2 | KS do PIT C9 | F0 | F1 | F2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-01 | -4.80 % [-16.61; +4.01] | -1.91 % [-18.59; +7.92] | -2.81 % [-22.01; +7.71] | 0.391 | 0.414 | 0.399 | 0.500 | 0.120 | 0.103 | 0.114 | 0.074 |
| 2026-02 | +7.20 % [+0.97; +14.26] | +3.44 % [-7.91; +13.05] | +3.91 % [-1.48; +11.27] | 0.491 | 0.458 | 0.393 | 0.528 | 0.044 | 0.059 | 0.122 | 0.042 |
| 2026-03 | +6.57 % [+0.85; +10.83] | +6.26 % [-0.26; +10.95] | +6.72 % [-4.56; +14.68] | 0.441 | 0.460 | 0.388 | 0.552 | 0.079 | 0.047 | 0.115 | 0.055 |
| 2026-04 | +6.24 % [-1.95; +20.07] | +6.15 % [-3.60; +22.81] | +1.70 % [-7.93; +23.11] | 0.461 | 0.543 | 0.511 | 0.683 | 0.048 | 0.101 | 0.081 | 0.187 |
| 2026-05 | +8.15 % [+1.81; +11.73] | +4.51 % [-4.34; +9.70] | +5.00 % [-4.21; +10.76] | 0.384 | 0.429 | 0.379 | 0.555 | 0.134 | 0.089 | 0.126 | 0.067 |
| 2026-06 | +3.11 % [-4.28; +6.45] | +3.41 % [-5.19; +7.98] | +1.30 % [-5.20; +6.00] | 0.461 | 0.556 | 0.442 | 0.692 | 0.060 | 0.087 | 0.063 | 0.194 |
| 2026-07 | +19.02 % [+10.61; +27.92] | +12.61 % [+3.36; +20.12] | +15.75 % [+8.41; +25.46] | 0.401 | 0.478 | 0.344 | 0.540 | 0.127 | 0.051 | 0.163 | 0.073 |
| 2026-08 | +3.27 % [-1.63; +9.09] | +3.20 % [-6.17; +13.33] | +4.24 % [-3.07; +10.88] | 0.462 | 0.477 | 0.371 | 0.547 | 0.062 | 0.036 | 0.135 | 0.057 |
| 2026-09 | +14.17 % [+10.31; +17.82] | +12.71 % [+6.97; +19.96] | +7.74 % [+3.79; +14.25] | 0.540 | 0.561 | 0.461 | 0.618 | 0.099 | 0.078 | 0.071 | 0.128 |
| 2026-10 | +6.19 % [-1.32; +14.15] | +9.02 % [+2.79; +18.14] | +8.94 % [+4.25; +17.66] | 0.530 | 0.481 | 0.417 | 0.587 | 0.060 | 0.073 | 0.101 | 0.110 |

NMAE e NRMSE do q50 contra o `val_programado` do ONS (% da capacidade SIGA):

| horas | n horas (dias) | NMAE A | NMAE C9 | NMAE M | NMAE Fbar | NMAE F0 | NMAE F1 | NMAE F2 | NMAE MFbar | NMAE ONS prog | F1-C9 | F2-C9 | Fbar-C9 | Fbar-prog | NRMSE Fbar | NRMSE ONS prog |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15246 (641) | 4.57 % | 4.06 % | 3.89 % | 3.67 % | 3.72 % | 3.83 % | 3.81 % | 3.77 % | 3.61 % | -0.23 pp [-0.34; -0.12] | -0.24 pp [-0.37; -0.11] | -0.39 pp [-0.48; -0.27] | +0.06 pp [-0.13; +0.27] | 4.81 % | 4.76 % |
| com corte | 10368 (599) | 4.71 % | 3.93 % | 3.86 % | 3.58 % | 3.66 % | 3.76 % | 3.68 % | 3.76 % | 3.24 % | -0.18 pp [-0.31; -0.02] | -0.25 pp [-0.41; -0.10] | -0.35 pp [-0.48; -0.22] | +0.34 pp [+0.11; +0.58] | 4.76 % | 4.26 % |
| sem corte | 4878 (458) | 4.29 % | 4.32 % | 3.95 % | 3.86 % | 3.83 % | 3.98 % | 4.10 % | 3.79 % | 4.41 % | -0.34 pp [-0.49; -0.21] | -0.22 pp [-0.39; -0.05] | -0.46 pp [-0.61; -0.31] | -0.55 pp [-0.76; -0.33] | 4.91 % | 5.68 % |

- O resto dos números: `data/processed/ne_c9_finetune_seeds/results.json` (fora do git).

## Desvio do pré-registro

Escrito em 2026-11-24, **depois** de ver os números do portão. A seção "## Pré-registro" não muda (sha256 `e688f008…fa694a40`, recalculado por `algo_gate.prereg_sha` depois da rodada). Nenhum item abaixo muda o método, os braços, a receita, a escolha do checkpoint ou o portão.

1. **Horário.** A nordeste-energy-ml-67 deu primeiro o horário de 2026-11-21, das 23:00 às 02:45. A rodada não aconteceu nessa noite, porque a sessão que ia lançá-la travou das 22:05 às 07:01. Também não aconteceu na noite de 2026-11-22, porque a espera foi desarmada no reinício das sessões. O horário usado, de 2026-11-23 23:00 a 2026-11-24 02:45, foi dado pela orquestração (nordeste-energy-ml-77, o mesmo papel da 67 depois dos dois reinícios de 2026-11-23). Entre um horário e outro, nada mudou no código: o HEAD é o mesmo `775b32ae` do ensaio com dado real de 2026-11-23 15:41, e a pasta de saída `data/processed/ne_c9_finetune_seeds` estava vazia no lançamento. F1 e F2 nunca tinham sido treinadas.
2. **Relógio.** Uma rodada só, sem retomada. Ela começou às 22:59:17 de 2026-11-23. O ajuste de F1 levou 50,6 min e terminou antes de 01:30; o de F2 levou 51,1 min. As caminhadas e a avaliação terminaram às 01:16:47, antes de 02:40. Durante toda a rodada correu também, em nice 0, a suíte de testes da rotina diária de ML, iniciada por volta das 22:51 (`/tmp/dml_2026-11-23/gate`). As cargas de início e de fim estão acima. A carga só muda o tempo de parede, não o resultado.
3. **Entrada travada.** No worktree da rodada, `data/operational/nwp_cache` é a árvore do commit `4db28046`: 681 arquivos, nenhum diferente nem a mais, conferidos por `git hash-object` antes do lançamento. Os refits de novembro reescreveram `sidx` 2026-09/10 com |Δ| ≈ 1,4e-14, o que quebra as checagens exatas dos caches gravados. Com a árvore travada, os itens de integridade A, C9 e M iguais à H129 valem. O `scripts/src sujos: False` do cabeçalho não cobre `data/`, por isso o registro fica aqui.
4. **Herdado da H146: horas de 2026 na validação.** A validação é a mesma da H146, item 1 do desvio dela. O último dia de validação, 2025-12-31, pontua as 24 horas de 2026-01-01, que é 1 dos 53 dias de validação. Não entra no treino: o último instante do treino é 2024-12-31 23:00.
5. **Verificação depois do resultado, sem poder de veredito.** Esta checagem não está no pré-registro. Ela repete o item 4 do desvio da H146: a perda quantílica média sobre q0,1, q0,5 e q0,9 das caminhadas **cruas**, antes da entrega. O cálculo foi feito à mão e não importa nada do código do estudo: lê os parquets das caminhadas e o cache do C9 da H129, contra a série do ONS lida direto de `data/raw/ons/ne_eol`, com bootstrap simples por dia (2000 sorteios, semente 0).
   - **O oráculo reproduz a H146:** o MAE do q50 em 2026 dá 1296,7 MW no C9 e 1191,5 MW em F0, e F0 contra C9 dá +7,48 % [+4,81; +10,09] em 2026 e +8,09 % [+5,06; +11,03] em 2025, os números publicados lá.
   - **F1 contra C9:** 2025 +5,06 % [+2,03; +7,73]; 2026 +5,72 % [+2,65; +8,81], 281 dias.
   - **F2 contra C9:** 2025 +5,64 % [+2,39; +8,62]; 2026 +5,00 % [+1,79; +8,09].
   - **F̄ contra C9 (descritivo):** 2025 +9,23 % [+6,39; +11,82]; 2026 +9,28 % [+6,68; +11,91].
   - O MAE do q50 em 2026 é 1221,4 MW em F1 e 1232,2 MW em F2. O sinal e o tamanho concordam com o item 1 do portão (+5,92 % e +5,38 %): o ganho de cada semente já está na previsão crua, não vem da entrega.
6. **Formato de uma linha do "## Resultado", corrigido depois da rodada.** A linha "A semente mudou alguma coisa" escrevia "sha256" só antes do primeiro prefixo. `tests/docs/test_results_hashes.py` leu o checkpoint de F2 (sha256 `20c6c7c2520c`) como um commit que não existe e ficou vermelho. O `render` passou a escrever "sha256" antes de cada prefixo, no mesmo commit deste resultado. O "## Resultado" foi gerado de novo por esse `render` a partir do `results.json` gravado pela rodada, sem treino nem caminhada de novo. Com o `render` antigo, a regeneração reproduz o texto gravado sem nenhuma diferença; com o novo, só essa linha muda. Nenhum número mudou.

### Decisões em aberto para o autor

- **Sombra.** Pelo próprio texto, esta hipótese não muda `serving.toml`, nenhuma sombra nem os workflows. O OK condicional do autor de 2026-11-22 ("ta, se for uma boa faça ai") cobre declarar o ajuste fino do C9 como sombra da eólica do NE, emitida e pontuada e nunca servida, se o G147 valer nas duas sementes. Ele vale. Falta escolher o braço, o que pede um registro novo:
  - **F** (semente 0), o testado na H146: um checkpoint.
  - **F̄** (média das três sementes): +1,06 % [−0,11; +2,16] contra F0 em 2026, com o IC cobrindo 0; três checkpoints e três caminhadas por emissão.
  - **M_F̄** no lugar de `ne_c9_a_blend`: +2,70 % [+1,03; +4,40] contra M em 2026.
- **A semente pesa.** As duas sementes novas escolheram o passo 75, e F0 o passo 150. O P(y ≤ q50) em 2026 vai de 0,405 (F1) a 0,575 (F2), contra 0,483 em F0. O KS do PIT de F1 é 0,095, e o de F2 é 0,075. A amplitude do CRPS entre as sementes é de 17,5 MW em 2026. O F̄ corrige o viés do q50 (0,487; KS 0,021). Uma sombra de uma semente só herda esse viés.
- **Tabela contra o `val_programado`.** O pré-registro não fixou os braços nem os pares; foram escolhidos sem o OK do autor.
  - braços: A, C9, M, F̄, F0, F1, F2, M_F̄;
  - pares: F1−C9, F2−C9, F̄−C9, F̄−prog;
  - o NRMSE é o de F̄.
- **Ressalvas que continuam valendo.** É uma série só (eólica do NE), e 2026 já foi visto para C9 e A no período de desenvolvimento, então o resultado não tem poder de veredito.
