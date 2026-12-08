# Sombra prospectiva da combinação C9 + `ne_points` na eólica do NE (H134, pré-registro)

## Desenho

Pré-registro escrito e commitado **antes de qualquer código da sombra** e antes de calcular as contas de RMSE do item 6 abaixo. As duas contas de CRPS (M contra C9 e M contra A em 2026) já estavam publicadas na H129. Correção de 2026-11-05, apontada pela r6: o texto original dizia "antes de calcular as contas do item 6". A hipótese retrospectiva é a H129 (`ne_c9_a_blend.md`, G129 vale): no desenvolvimento, a média meio a meio dos quantis crus da Chronos-2 com NWP (C9) e da `ne_points` (A) erra menos que cada uma sozinha e tem a mediana mais perto de 0,5. Esta é a pergunta prospectiva: a mesma regra, emitida todo dia antes da primeira hora-alvo, sem ver o futuro. Declarada com o OK do autor (2026-11-04: "pode fazer os 4", repassado pela b7, e "faz o que você faria" nesta sessão).

### A variante `ne_c9_a_blend`

- **Série:** eólica do NE (`eol`), escopo `ne`.
- **Entradas:** os dois logs travados **do mesmo dia de emissão D**:
  - `data/forecasts/shadow/ne_points/D+1_<D>.parquet`, a receita servida;
  - `data/forecasts/shadow/ne_chronos_c9/D+1_<D>.parquet`, a sombra da H126, emitida a partir de 2026-11-05.

  Cada log já guarda os quantis crus: `raw_q10`, `q50` (a mediana crua, só recortada em [0, capacidade]) e `raw_q90`.
- **Regra:** por hora, `0,5 · C9 + 0,5 · A` em cada um dos três quantis crus, reordenados se cruzarem. O `w = 0,5` é o da H129, fixo e nunca reajustado.
- **Entrega:** o calibrador de produção da eólica (`mondrian_median_aci`), a grade de 99 níveis e o corte em [0, capacidade SIGA], como na H129 e nas outras sombras.
- **Histórico do calibrador:** a mesma combinação aplicada, dia a dia, ao histórico de calibração de cada entrada: a semente walk-forward de cada uma (`eol_points` e `eol_chronos_c9`) mais os logs dela antes de D. Assim a sombra não tem semente própria, e o seu histórico é a combinação dos históricos que as duas entradas já usam.
- **Sem invenção:** se faltar um dos dois logs de D, se as horas não baterem, ou se algum quantil cru for NaN, a variante **não é emitida** naquele dia. Nada é preenchido depois e nada vem de outro dia.
- **Relógio:** emitida no mesmo passo que as outras sombras, depois das duas entradas, antes da primeira hora-alvo. O `issued_at` é o da emissão. Um log de entrada emitido depois desse relógio também conta como faltando.
- **Custo:** nenhuma CPU nova, porque não roda nenhum modelo.

### Métrica, família e comparação

- **Primária:** CRPS completo, DM-HLN, n ≥ 90 dias de emissão (`config/eval_protocol.toml`).
- **`versus = "ne_points"`:** a célula que interessa é a combinação contra a receita servida.
- **Família (item 6 da política):** a sombra só entra na família de Holm da promoção se vencer as duas incumbentes equivalentes no recorte fora da seleção da H129 (dias de emissão de 2026-01-01 a 2026-10-11, as linhas e a entrega da H129), com IC de bloco de 7 dias > 0 **em CRPS completo e em RMSE do q50**:
  - a `ne_chronos_c9` (H126), a sombra com o mesmo modelo de fundação;
  - a `ne_points`, a receita servida.

  O peso foi escolhido em 2025, então 2026 está fora da seleção do `w`. Mas 2026 foi visto pela H123 e pela H124 para os componentes, e isso fica declarado. Se uma das quatro contas não tiver IC > 0, a sombra é **descritiva** (`family = false`) e o m não muda. As contas são feitas no commit do código, com o script da H129, e publicadas no doc antes da declaração.
- **Início (`start`):** o dia seguinte ao merge no `main`.

### O que esta sombra não faz

- Não muda `config/serving.toml` nem a `ne_points` servida.
- Não muda a `ne_chronos_c9` nem a sua emissão. Uma falha da combinação é um `::warning::` e não toca nenhum outro log.
- Não entra no site como previsão. Aparece no placar das sombras com o rótulo da família.

### Regra de abandono

Nenhuma além do protocolo: a leitura com n ≥ 90 dias decide. Se a `ne_chronos_c9` deixar de ser emitida (pesos, pacotes), a combinação também deixa, e os dias faltantes contam como não emitidos.

## Desvio (2026-11-04, antes de qualquer código da sombra e de qualquer número prospectivo)

**O histórico do calibrador** passa a ser a semente da combinação mais os logs da própria combinação, como em toda sombra com semente própria. Não é mais "a combinação dos históricos das duas entradas".

- **A semente** (`shadow_seed("ne_c9_a_blend")`) é `0,5 · C9 + 0,5 · A` linha a linha, sobre as sementes walk-forward das duas entradas (`eol_chronos_c9_seed` e `eol_points_seed`, ambas de 2024-10-01 a 2026-10-11). É a combinação M da H129, nas mesmas linhas.
- **Por quê:** o placar reconstrói a série de cada sombra a partir da semente dela mais os seus logs (`scripts/shadow.py`, `build` do placar, `own_seed`), e o replay compara o log bit a bit. Com o histórico do texto original, os dias de 2026-10-19 em diante em que a `ne_points` já tem log, mas a combinação ainda não, entrariam na emissão e não no placar. A grade reconstruída não bateria com a do log.
- **O que muda:** os logs da `ne_points` de 2026-10-19 até a véspera do `start` não entram no histórico da combinação. Entre 2026-10-12 e o `start` o histórico não tem linhas, e o calibrador usa a janela que existe.
- **O que não muda:** a regra (`w = 0,5`), as entradas de D (os dois logs do mesmo dia), a entrega, a métrica, a família e o `start`. Nenhum número prospectivo existe: a `ne_chronos_c9` emite o primeiro log em 2026-11-05.

## Resultado

### Item 6 (H129, nas linhas de 2026)

Calculado com o script da H129 (`0bf5217`, `ne_c9_a_blend.md`, seção "Item 6"), antes da declaração:

| contra | CRPS completo | RMSE do q50 |
|---|---|---|
| `ne_chronos_c9` (C9) | +7,83 % [+4,99; +10,98] | +4,96 % [+1,28; +8,87] |
| `ne_points` (A) | +10,57 % [+7,82; +13,32] | +14,08 % [+10,39; +17,30] |

**O item 6 vale nas quatro contas.** A sombra é declarada na família de Holm da promoção (`family = true`).

### Prospectivo


Pendente (n = 0 dias; o código vem depois deste desvio).
