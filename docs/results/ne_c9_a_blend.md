# Combinação da Chronos-2 (C9) com a `ne_points` (A) na eólica do NE: o viés da mediana (H129, pré-registro)

## Desenho

Pré-registro escrito e commitado **antes de qualquer número da combinação**. Os números de A e de C9, cada um sozinho, já são conhecidos (H123, `ne_tsfm_chronos2.md`, nos dias de emissão de 2025-01-01 a 2026-10-11). Nenhuma combinação dos dois foi calculada até este commit. O período é o de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). Por isso esta hipótese não muda produção nem cria sombra. Se passar, o que ela autoriza é pedir ao autor uma sombra prospectiva.

### Pergunta

A mediana servida da eólica do NE (`ne_points`, A) fica alta: P(y ≤ q50) = 0,623 [0,589; 0,662] (H121, H123). A correção direta desse viés (H124) falhou no próprio portão, e o autor decidiu seguir a regra. A H123 mostrou que a Chronos-2 com os 9 índices de NWP (C9) erra a mediana **para o outro lado**: P(y ≤ q50) = 0,459 [0,430; 0,489]. A pergunta é se a média dos quantis crus de C9 e A, com um peso fixado antes, (1) erra menos que A em CRPS completo e (2) tem a mediana mais perto de 0,5 que A, sem piorar nenhum mês de forma significativa, que foi como a H124 falhou. A H115 (`ne_wind_vincent.md`) mostrou que a média dos quantis das melhores receitas *de LightGBM* não venceu a ACV. Aqui os dois braços são de famílias diferentes, com vieses de sinal oposto, e por isso a pergunta é outra.

### Braços (as linhas, o quadro e o calibrador da H123)

- **A:** o cache da H50 (`operational_d1_preds_points_A.parquet`), conferido contra o quadro como na H123.
- **C9:** o cache da H123 (`data/processed/ne_tsfm_chronos2/C9_8920ba36bed4.parquet`, gerado em `0b6f24b`). Nada é recalculado: sem rede, sem pesos, sem Chronos.
- **M_w:** a combinação, por linha e por quantil cru (0,1, 0,5 e 0,9), `w · C9 + (1 − w) · A`, reordenada se os quantis cruzarem.
- **Mp_w (placebo):** igual a M_w, mas com o C9 da **mesma hora 7 dias antes** (o quantil cru do C9 da linha de D−7). Se o placebo também ganhar de A, o ganho vem da suavização dos quantis, não da informação do C9.

Todos os braços passam pela mesma entrega de produção da H123 (`ne_ifs_ens.deliver`: `mondrian_median_aci` sobre os resíduos do próprio braço, grade de 99 níveis, corte em [0, capacidade SIGA]). As horas pontuadas são as da H123 (`ne_wind_union.align`), nas quais todos os braços têm valor finito.

### O peso (fixado antes do portão, com dados de 2025 só)

`w` é escolhido na grade {0,25; 0,5; 0,75} pelo menor CRPS completo de M_w **nos dias de emissão de 2025**. Em caso de empate na 4ª casa, vence o menor `w`, o mais perto da receita servida. Os extremos 0 (A) e 1 (C9) ficam fora de propósito: a hipótese é sobre a combinação. O C9 sozinho já tem a sua sombra (H126). O mesmo `w` vale para o placebo. Os números de 2025 das três combinações são publicados.

### Portão G129 (nos dias de emissão de 2026-01-01 a 2026-10-11, com o `w` de 2025)

Passa só se os cinco itens valerem:

1. **CRPS completo**, M contra A: ganho com IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0) **> 0**.
2. **Mediana:** |P(y ≤ q50)_M − 0,5| < |P(y ≤ q50)_A − 0,5|, na estimativa pontual. O IC de bloco de 7 dias é publicado.
3. **Cobertura** do intervalo entregue de 80 % de M entre 0,78 e 0,82.
4. **Nenhum mês pior:** em nenhum mês de 2026, M contra A tem ganho de CRPS com IC 95 % de bloco de 7 dias inteiro < 0.
5. **Placebo:** M contra Mp com ganho de CRPS e IC 95 % **> 0**.

Contas de portão: 3 na grade de 2025 (sem poder de veredito) mais 1 veredito, M contra A em 2026. Os itens 2 a 5 são condições do mesmo veredito, não comparações novas.

### Descritivo (fora do portão, sem veredito)

- M contra C9, em 2025 e em 2026: se a combinação não ganhar do C9 sozinho, o que interessa é a sombra da H126.
- Por ano, e nas horas com e sem corte.
- Métricas padrão contra o ONS (`ne_wind_points_plan.standard`): NMAE e NRMSE do q50 de A, C9 e M contra o `val_programado`.

### O que esta hipótese não faz

- Não muda `config/serving.toml`, nem uma sombra, nem `eval_protocol.toml`.
- Não recalcula A nem C9 e não chama a rede.
- Se passar, a próxima etapa é uma decisão do autor: uma sombra da combinação. Os dois insumos já são emitidos e travados todo dia, a `ne_points` servida e a `ne_chronos_c9` (H126) a partir de 2026-11-05, mas os logs guardam os quantis entregues, não os crus. Uma sombra exigiria guardar os crus ou combinar os entregues, e isso seria outro registro.

### Limitações declaradas antes

- **Período já visto.** 2026 foi visto pela H123 para A e C9 separados (C9 contra A em 2026: +2,79 % [−3,20; +8,11]) e pela H124 para A. A combinação em 2026 não foi vista, mas a escolha de combinar foi feita sabendo que as medianas erram em sentidos opostos (H123, "Decisões em aberto").
- **`y` atual do ONS**, não o publicado às 13:00 de D, como na H123.
- **Um só par.** O C18 empata com o C9 (H123) e fica fora.

## Como rodar

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_c9_a_blend.py
```

O script reescreve só a seção "## Resultado".

## Resultado

Gerado por `scripts/experiments/ne_c9_a_blend.py` no commit `1a83bad6dbce` (árvore suja: False). Horas pontuadas 15294 em 643 dias (365 de 2025, 278 no portão). Carga (1, 5, 15 min) no início [12.34, 8.02, 5.12] e no fim [12.8, 8.7, 5.51].

### O peso (2025)

| w | CRPS completo de M_w em 2025 (MW) |
|---|---|
| 0.25 | 949.4 |
| 0.5 | 906.4 |
| 0.75 | 907.4 |

**w = 0.5**. Em 2025, M contra A: CRPS +12.25 % [+8.39; +16.29]; M contra o placebo: +27.27 % [+19.95; +32.67].

### Portão G129 (2026-01-01..2026-10-11)

| item | número | vale? |
|---|---|---|
| 1. CRPS completo, M contra A, IC > 0 | +10.57 % [+7.82; +13.32] | vale |
| 2. mediana mais perto de 0,5 que A | M 0.548 [0.507; 0.586]; A 0.639 [0.586; 0.697] | vale |
| 3. cobertura de 80 % de M em [0,78; 0,82] | 0.805 [0.781; 0.827] | vale |
| 4. nenhum mês com M contra A inteiro < 0 | 2026-01: +1.92 % [-5.00; +10.89]; 2026-02: +11.21 % [-0.70; +19.14]; 2026-03: +7.97 % [+3.90; +12.26]; 2026-04: +8.94 % [+3.53; +17.03]; 2026-05: +13.46 % [+5.42; +21.53]; 2026-06: +12.52 % [+8.53; +16.15]; 2026-07: +12.38 % [+2.41; +18.60]; 2026-08: +19.98 % [+11.40; +25.08]; 2026-09: +3.59 % [-1.54; +5.82]; 2026-10: +14.19 % [+8.02; +18.25] | vale |
| 5. M contra o placebo (C9 de D−7), IC > 0 | +33.62 % [+28.10; +38.44] | vale |

**G129 vale.**

### Descritivo (fora do portão)

| braço | CRPS 2025 (MW) | CRPS 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 |
|---|---|---|---|---|
| A | 1032.9 | 942.8 | 0.639 [0.586; 0.697] | 0.804 [0.777; 0.826] |
| C9 | 953.1 | 914.8 | 0.450 [0.415; 0.484] | 0.804 [0.778; 0.827] |
| M | 906.4 | 843.2 | 0.548 [0.507; 0.586] | 0.805 [0.781; 0.827] |
| Mp | 1246.2 | 1270.2 | — | — |

- M contra C9: 2025 +4.91 % [+0.25; +8.68]; 2026 +7.83 % [+4.99; +10.98].

### PIT e mediana por mês em 2026 (descritivo, depois do resultado: resíduo 2 da r5)

| braço | KS do PIT | p (bloco de 7 dias) | p do χ² (bloco) |
|---|---|---|---|
| A | 0.140 | 0.001 | 0.001 |
| C9 | 0.053 | 0.011 | 0.007 |
| M | 0.049 | 0.032 | 0.058 |

| mês | P(y ≤ q50) A | C9 | M |
|---|---|---|---|
| 2026-01 | 0.469 | 0.391 | 0.417 |
| 2026-02 | 0.408 | 0.491 | 0.438 |
| 2026-03 | 0.578 | 0.441 | 0.508 |
| 2026-04 | 0.721 | 0.461 | 0.594 |
| 2026-05 | 0.766 | 0.384 | 0.587 |
| 2026-06 | 0.776 | 0.461 | 0.639 |
| 2026-07 | 0.773 | 0.401 | 0.593 |
| 2026-08 | 0.766 | 0.462 | 0.644 |
| 2026-09 | 0.556 | 0.540 | 0.536 |
| 2026-10 | 0.500 | 0.530 | 0.504 |

### Item 6 da política para a sombra (H134, `ne_c9_a_blend_shadow.md`)

Nas mesmas linhas de 2026, a combinação contra as duas sombras incumbentes; entra na família só se as quatro contas tiverem IC > 0.

| contra | CRPS completo | RMSE do q50 |
|---|---|---|
| `ne_chronos_c9` (C9) | +7.83 % [+4.99; +10.98] | +4.96 % [+1.28; +8.87] |
| `ne_points` (A) | +10.57 % [+7.82; +13.32] | +14.08 % [+10.39; +17.30] |

**Item 6 vale**: a sombra é declarada na família de Holm.
- Métricas padrão contra o ONS e o resto dos números: `ne_c9_a_blend.json` (em `data/processed/`, fora do git).

## Leitura

Escrita à mão depois do resultado. Os números são os das tabelas acima e os do `ne_c9_a_blend.json`. Nada muda em produção, na sombra ou no protocolo.

**O G129 vale nos cinco itens, com folga.** Em 2026, a combinação meio a meio (w = 0,5, escolhido em 2025, com 0,75 a 1 MW de diferença) erra 10,57 % [+7,82; +13,32] menos que a `ne_points` em CRPS completo. A mediana sai de 0,639 para 0,548 [0,507; 0,586]. A cobertura entregue fica em 0,805, e nenhum mês de 2026 piora: o pior é janeiro, +1,92 % [−5,00; +10,89]. Combinar com o C9 de uma semana antes piora muito (o placebo tem CRPS 1270 MW, contra 943 MW de A). Esse placebo discrimina pouco: misturar meio a meio uma previsão do dia errado piora quase por construção, então ele mostra que a informação do C9 do dia é necessária, mas não exclui que parte do ganho venha de suavizar os quantis de A. A evidência mais forte de que não é só suavização é a próxima: a combinação ganha também do C9 sozinho. Um controle de suavização de verdade (A combinado com uma versão alargada de si mesmo) seria outro registro.

**A combinação ganha também do C9 sozinho:** +7,83 % [+4,99; +10,98] em 2026 e +4,91 % [+0,25; +8,68] em 2025. É o ganho clássico de combinar previsões com erros pouco correlacionados: um LightGBM sobre as features da H50 e um modelo de fundação que aprende em contexto os 341 dias anteriores. As medianas têm vieses de sinal oposto (A +739 MW nas horas com corte, C9 −115 MW), e a média cancela parte do viés sem nenhuma regra de correção. Era o que a H124 tentava fazer, e falhou.

**Contra o ONS** (descritivo, 2025 e 2026 juntos, `val_programado`). Em todas as horas, o NMAE do q50 é 3,89 % na combinação, 4,57 % em A e 3,61 % no ONS. A distância ao ONS cai de +0,96 pp para +0,28 pp [+0,07; +0,51]. **Nas horas sem corte, a combinação ganha do ONS:** 3,95 % contra 4,41 %, −0,46 pp [−0,68; −0,24]. Na H123, nessas horas, A e C9 empatavam com o ONS (−0,11 e −0,07 pp, com IC contendo 0). Com corte, ainda fica +0,62 pp [+0,36; +0,89] acima.

**Conferências, porque o resultado é surpreendente.**

- **Determinismo contra a execução anterior:** uma terceira execução (commit `dd8183b`) deu um `results` idêntico ao da segunda. O doc só difere na linha da carga da máquina.
- **Oráculo independente**, um script próprio fora do código da H129, só com pandas, nos quantis crus e sem o calibrador. Nos 281 dias de 2026 em que A e C9 existem (o portão pontua 278), o pinball médio de 0,1, 0,5 e 0,9 dá A 450,1 MW, C9 408,0 MW e M 381,4 MW, a mesma ordem. Nos 278 dias pontuados, a revisão independente obteve A 449,3, C9 407,2 e M 380,7. A mediana entregue é a crua recortada em [0, capacidade], então a P(y ≤ q50) crua igual à entregue não é uma conferência a mais.
- **As partes batem com a H123:** o CRPS de A e de C9 nas 15.294 horas pontuadas (994,4 e 936,8 MW) reproduz a tabela de braços da H123 (994,4 e 937,7 MW, em 15.414 horas). A diferença de 120 horas são os 5 dias sem a linha de D−7 que o placebo pede, que saem de todos os braços.
- **Vazamento:** a combinação herda a sonda da H123, em que o C9 se move 0,0 MW com ruído no que só existe depois de D 13:00. O calibrador é o walk-forward de produção, que só usa resíduos passados do próprio braço.
- **Revisão independente** (Opus, depois do resultado): reproduziu o `results` bit a bit e refez o `deliver` com as séries cortadas em 2025-12-31, com a mesma grade de 2025 até o último dígito (w não vê 2026). Nenhum vazamento, nenhum bloqueante. Os mutantes que sobreviviam nos testes (a grade em 2026, o sinal da comparação, o início do portão, as fronteiras dos itens) agora morrem: um teste sintético de `evaluate` com CRPS calculado à mão e os casos de fronteira do portão foram acrescentados depois do resultado, sem mudar nenhum número.
- **A primeira execução quebrou no relatório, depois de gravar o JSON** (uma chave errada em `git_state`). A correção (`dd8183b`) não tocou nenhum número e foi feita sem ler o JSON.

**PIT e mediana por mês** (descritivo, acrescentado depois do resultado como pediu a r5). A combinação melhora muito a calibração da distância inteira, mas não a resolve:

- **KS do PIT entregue:** 0,049 em M, contra 0,140 em A e 0,053 no C9. M ainda rejeita a uniformidade no KS com bloco de 7 dias (p = 0,032). Pelo χ² com bloco, não rejeita (p = 0,058).
- **Mediana mês a mês:** o viés de A é sazonal. P(y ≤ q50) fica entre 0,72 e 0,78 de abril a agosto, a safra de vento, e perto de 0,5 em janeiro, setembro e outubro. M corta esse viés pela metade, mas a mediana ainda fica alta nesses meses (0,59 a 0,64). Em janeiro e fevereiro as duas ficam baixas (M 0,42 e 0,44).
- **O que sobra:** um viés de nível que acompanha a estação. O peso fixo de 0,5 não o tira por inteiro. Um peso por estação, ou a correção da H124 sobre M, seria outro registro.

### Limitações

- **Período já visto pelos componentes.** É o que o pré-registro já dizia. A escolha de combinar foi feita sabendo que as medianas erram em sentidos opostos.
- **Prospectivo.** Ao escrever este doc, achei que os logs travados só guardavam os quantis entregues. Na verdade eles também guardam os crus (`raw_q10`, `q50` e `raw_q90`; correção de 2026-11-05, apontada pela r6). A sombra prospectiva é a H134 (`ne_c9_a_blend_shadow.md`), que combina os crus dos dois logs travados do mesmo dia. A `ne_chronos_c9` (H126) começou em 2026-11-05, e a combinação começa em 2026-11-06.
- **Um só peso fixo.** O w = 0,5 vale para todas as horas, meses e regimes de corte. Um peso por regime não foi testado e seria outra hipótese.

### Decisões em aberto para o autor

- **Sombra prospectiva da combinação**, na família de Holm do placar, contra a `ne_points` servida. Duas formas:
  1. combinar os quantis entregues da `ne_points` e da `ne_chronos_c9` todo dia, sem custo novo de CPU, mas a regra seria outra e pediria pré-registro próprio;
  2. gravar também os quantis crus nas duas sombras e combinar antes do calibrador, como aqui.
- **Nada vai para o `serving.toml`** antes de um resultado prospectivo, pela mesma regra que vale para a H126.

### Linha do ledger (H129)

Para a b7 integrar (o veredito da linha já existente):

```
**G129 vale**: M (w = 0,5, de 2025) × A CRPS +10,57 % [+7,82; +13,32] em 2026; P(y ≤ q50) 0,548 [0,507; 0,586] contra 0,639; cobertura 0,805; nenhum mês < 0 (pior: jan +1,92 % [−5,00; +10,89]); × placebo C9 de D−7 +33,62 % [+28,10; +38,44]; × C9 +7,83 % [+4,99; +10,98]; NMAE −0,69 pp contra A, a +0,28 pp do ONS prog, e −0,46 pp [−0,68; −0,24] abaixo do prog nas horas sem corte | nada mudou; proposta: sombra prospectiva da combinação (decisão do autor) |
```
