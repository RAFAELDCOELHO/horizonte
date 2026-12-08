# Sessão 9: Sombras e o placar prospectivo

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** por que um modelo novo só ganha confiança depois de rodar dias de verdade ao lado da produção, e como o projeto decide, com uma regra exata, se um refit mensal pode entrar. **Antes:** sessão 8 (pré-registro e Holm). A sessão 7 explicou o backtest; aqui ele aparece só como o lado que pode ser enganado.

## 1. A ideia em uma frase

Um **backtest** (testar o modelo em dados do passado) pode ser enganado, porque o autor já viu aqueles dados; o **placar prospectivo** (medir só previsões gravadas antes de o resultado existir) não pode ter sido ajustado ao resultado, porque amanhã ninguém viu ainda. Ele ainda pode enganar pela sorte, e por isso exige muitos dias e a correção de Holm.

## 2. Onde isso mora no código

- `config/shadow.toml:7-8` (`start`): o registro das sombras; uma variante entra com data de início igual ou posterior ao dia do merge (não dá para datar para trás) e, se a receita muda, o nome muda (nunca se edita).
- `scripts/shadow.py:332` (`Variant`): a ficha de uma sombra (nome, escopo, séries, início, status, métrica primária).
- `scripts/shadow.py:2759` (`_locked`): só conta a linha gravada antes da primeira hora-alvo do dia que ela prevê.
- `scripts/shadow.py:3376` (`_verdict`): abaixo de `min_days` dias, o veredito é "ainda não significativo", seja qual for o p.
- `src/evaluation/prospective.py:56` (`join_realized`): junta a previsão travada com o gerado real, só de dias completos e gravados antes da primeira hora-alvo.
- `src/evaluation/promotion.py:204` (`promotion_decision`): o portão do refit mensal e a regra exata de rejeição.

## 3. A intuição

**Avaliação retrospectiva** é medir em dados do passado; **avaliação prospectiva** é medir em dados que ainda não existiam quando a previsão foi gravada. O projeto usa as duas, com papéis diferentes.

**Por que o passado engana.** O projeto reusou a mesma janela, de 2025-01-01 a 2026-10-12, em 6 ou 7 estudos de promoção. O protocolo diz que ela "pode descrever, nunca promover" em `config/eval_protocol.toml:27-32` (`holdout.development`). Quem testa muitas ideias na mesma janela acaba achando uma que "ganha" por sorte. A sessão 8 trata da correção estatística; aqui o remédio é outro: dados novos.

**A sombra.** Uma **sombra** (*shadow*) é um modelo candidato declarado numa data, rodado todo dia junto da produção, com os mesmos insumos, e **nunca servido**: o site e o resumo diário não leem os arquivos dela (docstring de `scripts/shadow.py`). A única exceção é uma decisão do autor: desde 2026-11-04 a receita da `ne_points` é servida na eólica do NE (seção 6); a receita anterior (P) continua emitida, vai para `data/forecasts/shadow/prod_legacy/`, e o placar segue usando P como base de toda comparação (`scripts/shadow.py:2741-2743` (`p_only`)). Cada previsão da sombra é gravada uma vez, antes da primeira hora-alvo do dia previsto, e a linha gravada depois disso não conta (`scripts/shadow.py:2759` (`_locked`)). Ela só é emitida a partir do `start` declarado (`scripts/shadow.py:402-411` (`active`)), e o placar só lê emissões a partir de 2026-10-13 (`config/eval_protocol.toml:38-39` (`start`)). Ninguém escolhe a janela depois de ver o resultado, porque a janela é o futuro.

**O placar das sombras** (`scripts/shadow.py scoreboard`) compara cada sombra com a produção e dá o veredito com um teste estatístico (a sessão 8 trata de Holm). Enquanto há menos de 90 dias, o veredito é "ainda não significativo", mesmo com p pequeno. Ele também confere se cada previsão gravada pode ser refeita com os insumos gravados (a sessão 10 detalha). Uma **FALHA** no placar significa "o que foi gravado não bate com o que o código refaz" ou "a entrada daquele dia era implausível", e o placar reprova (`scripts/shadow.py:3340` (`replay_failures`)).

**O placar prospectivo** é o mesmo espírito para a produção. Ele mede a **habilidade** (*skill*: `1 − RMSE do modelo / RMSE da persistência`) em janelas de 30 e 90 dias, com intervalo de confiança (`src/evaluation/prospective.py:97-102` (`rolling_scoreboard`)). A **persistência** é repetir a geração de ontem (D−1, o último dia observado na hora da emissão) na mesma hora: 48 h antes da hora-alvo. Janela com menos de 90 dias sai com `stable = False`, porque nela a sorte do tempo pesa mais que o modelo (`src/evaluation/prospective.py:28-29` (`STABLE_DAYS`)).

**O portão do refit** é outra coisa. Todo mês o modelo é treinado de novo, e o portão decide se o novo substitui o ativo. Ele é retrospectivo de propósito. O modelo novo treinou com tudo até o corte, então não sobra dia que ele não tenha visto; por isso o portão julga a *receita* dele: treina a mesma receita de novo, com o corte na data até onde a versão ativa foi treinada (um "ajuste-sombra", que não é uma sombra do placar), e compara esse ajuste com o ativo só nos dias que nenhum dos dois viu no treino (`src/evaluation/promotion.py:3-16` (`shadow fits`)). O módulo declara isso entre as suas limitações (`src/evaluation/promotion.py:87-95` (`LIMITATIONS`)). A regra, lida do código:

- Janela: os últimos `WINDOW_DAYS = 90` dias antes do corte. Com menos de `MIN_EVAL_DAYS = 14` dias fora da amostra, não há o que comparar e o candidato é promovido (`src/evaluation/promotion.py:78-85` (`MIN_EVAL_DAYS`)).
- Para o **RMSE** (raiz do erro quadrático médio) e para o **CRPS** (nota de uma previsão em quantis; menor é melhor), calcula-se a **razão de somas**: soma dos erros do candidato dividida pela soma dos erros do ativo, somando por dia e depois somando os dias. Não é a média das razões de cada dia: um dia de erro grande pesa mais.
- No RMSE a razão é de erros ao quadrado; a raiz dela, menos 1, é a **piora relativa** (positivo = pior).
- O **bootstrap em blocos** refaz a conta 1000 vezes (`src/evaluation/promotion.py:85` (`N_BOOT`)), sorteando com reposição pedaços de `BLOCK_DAYS = 7` dias seguidos (dias vizinhos se parecem; sortear dias soltos esconderia isso). O **intervalo de confiança** de 95 % vai do **percentil 2,5** ao **percentil 97,5** das razões sorteadas (o valor abaixo do qual ficam 2,5 % dos sorteios, e o valor abaixo do qual ficam 97,5 %) (`src/evaluation/promotion.py:168` (`nanpercentile`)): ele mostra quanto a piora mudaria só pela sorte de quais dias caíram na janela.
- **Rejeita** se, no RMSE ou no CRPS, o **limite inferior** desse intervalo está acima de 0, isto é, a piora é significativa (`src/evaluation/promotion.py:262-264` (`margin`)). Também rejeita se a cobertura q10-q90 calibrada fica fora de [0,70; 0,90] (só quando a cobertura foi medida com a semente de calibração; sem semente ela é informativa). Caso contrário, promove.
- Rejeitado não significa apagado: o ativo continua servindo e o candidato vai só para o arquivo, marcado como rejeitado (`src/evaluation/promotion.py:35` (`archive`)).

Por que não exigir que o candidato seja melhor? O texto do módulo responde: com cerca de 31 dias fora da amostra o intervalo vai de uns ±4 a ±8 % em torno do ponto central, e exigir ganho travaria quase todo refit, e o modelo envelheceria (`src/evaluation/promotion.py:24-32` (`Rule, exact`)). O portão só barra regressão clara.

**Duas telas, duas perguntas.** O portão responde "este refit é seguro para entrar este mês?" e usa dados retrospectivos, porque o candidato acabou de ser treinado com tudo até o corte. Ele não pega um mês novo de dados ruins: nenhuma linha fora da amostra pode julgar isso na hora do refit, e esse é o trabalho do placar ao vivo (`src/evaluation/promotion.py:53-56` (`What it can catch`)). O placar prospectivo responde "este modelo continua bom em dias que ninguém viu?".

## 4. Exemplo resolvido à mão

**Números de brinquedo.** 4 dias, 2 horas por dia, valor real 10 em todas as horas. Erro = mediana prevista menos 10.

| dia | erros do ativo | erro² do ativo | erros do candidato | erro² do candidato |
|---|---|---|---|---|
| 1 | +1, −1 | 2 | +1, −1 | 2 |
| 2 | +1, −1 | 2 | +2, −2 | 8 |
| 3 | +2, −1 | 5 | +1, −1 | 2 |
| 4 | +1, 0 | 1 | 0, +1 | 1 |

1. Somas: ativo 2+2+5+1 = 10; candidato 2+8+2+1 = 13.
2. Razão de somas = 13/10 = 1,3. Piora relativa = raiz(1,3) − 1 = **+0,140** no ponto central. A média das razões diárias daria (1+4+0,4+1)/4 = 1,6, outro número; por isso a razão é de somas.
3. Bootstrap. Com 4 dias, o bloco tem largura min(7, 4//2) = 2. Blocos possíveis: B0 = dias 1-2 (candidato 10, ativo 4), B1 = dias 2-3 (10, 7), B2 = dias 3-4 (3, 6). Cada sorteio escolhe 2 blocos: 9 pares igualmente prováveis.
4. Razão de cada par = candidato somado / ativo somado. B0+B0 = 20/8 = 2,5. B0+B1 = 20/11 = 1,82 (2 pares). B1+B1 = 20/14 = 1,43. B0+B2 = 13/10 = 1,3 (2 pares). B1+B2 = 13/13 = 1,0 (2 pares). B2+B2 = 6/12 = 0,5.
5. Cada extremo aparece em 1 de 9 sorteios (11 %), bem acima dos 2,5 % da ponta do intervalo. Então o intervalo vai do menor ao maior valor: de raiz(0,5) − 1 = −0,293 a raiz(2,5) − 1 = +0,581.
6. Regra: o limite inferior do RMSE, −0,293, não é maior que 0. O portão confere também o CRPS, com a mesma conta de blocos; neste exemplo a função real dá limite inferior −0,179, também não maior que 0 (essa conta não foi feita à mão). A cobertura não foi medida aqui, então não barra. **Promove**: a piora do ponto central não é significativa com tão poucos dias. (No portão completo, 4 dias ficam abaixo de `MIN_EVAL_DAYS = 14` e o candidato seria promovido sem comparação; aqui o oráculo chama direto a função da regra, `promotion_decision`.)
7. Segundo candidato, pior em todos os dias, com erro² por dia 8, 8, 5, 5 (soma 26; razão 2,6; ponto +0,612). Blocos: B0 = 16/4, B1 = 13/7, B2 = 10/6. O menor par é B2+B2 = 20/12 = 1,667, e o limite inferior é raiz(1,667) − 1 = **+0,291**. Acima de 0: **rejeita**.

## 5. Confira com o código do projeto

```python
import numpy as np
from evaluation.promotion import promotion_decision

y = np.full(8, 10.0)
days = np.array([1, 1, 2, 2, 3, 3, 4, 4])

def band(err):  # mediana = y + erro; q10 e q90 a 2 de distância
    m = y + np.array(err, float)
    return np.column_stack([m - 2, m, m + 2])

act = band([1, -1, 1, -1, 2, -1, 1, 0])
a = promotion_decision(y, band([1, -1, 2, -2, 1, -1, 0, 1]), act, days)
b = promotion_decision(y, band([2, -2, 2, -2, 2, 1, -2, 1]), act, days)
assert abs(a["rmse"]["rel_change"] - (np.sqrt(1.3) - 1)) < 1e-9
assert abs(a["rmse"]["ci95"][0] - (np.sqrt(0.5) - 1)) < 1e-9
assert abs(a["rmse"]["ci95"][1] - (np.sqrt(2.5) - 1)) < 1e-9
assert a["decision"] == "promoted"
assert a["crps"]["ci95"][0] <= 0 and a["coverage"] is None
assert abs(b["rmse"]["ci95"][0] - (np.sqrt(20 / 12) - 1)) < 1e-9
assert b["decision"] == "rejected"
print("ok")
```

Isso prova que a função real do portão (`promotion_decision`, semente 0 por padrão) reproduz as contas à mão: o ponto central, os dois extremos do intervalo e as duas decisões. Os valores esperados vêm do papel, não de uma cópia da fórmula.

## 6. No projeto de verdade

- A sombra `ne_points` (eólica do NE com 9 índices regionais de vento) foi declarada com início em 2026-10-18 (`config/shadow.toml:60-64` (`start`)). No placar gerado em 2026-11-23, com n = 31 dias: CRPS da sombra 0,0305 contra 0,0380 da P (a receita de produção anterior, base do placar mesmo nos dias em que a `ne_points` é servida), diferença de −19,93 %; p de Holm 0,0134; veredito "ainda não significativo (n=31)" (`docs/results/shadow_scoreboard.md`, seção "Resultado"). O p já é pequeno, mas a regra exige n ≥ 90 (`config/eval_protocol.toml:48` (`min_days`)).
- Em 2026-11-03 o autor decidiu servir a `ne_points` na eólica do NE sem esperar os 90 dias, com prova retroativa. O ledger chama isso de "decisão do autor, não um veredito estatístico" (`docs/results/hypothesis_ledger.md`, seção "Desvio da política: promoção por prova retroativa"). A configuração é `config/serving.toml:22-24` (`since`), com valor 2026-11-04; a reversão é apagar o bloco `[eol]`.
- Nem toda sombra entra na família de Holm. A `ne_chronos_c9` (Chronos-2 zero-shot) começou em 2026-11-05 como **descritiva**, fora da família (`config/shadow.toml:160-170` (`family`)). O motivo: no recorte de 2026, o ganho de CRPS dela sobre a `ne_points` foi +2,79 % [−3,20; +8,11] (positivo = ela erra menos), e o intervalo inclui 0 (`docs/results/ne_chronos_shadow.md`, seção "A checagem do item 6 e a família"). Cuidado: o placar usa o sinal contrário (Δ = variante − produção, positivo = pior). No placar de 2026-11-23, com n = 16, o CRPS dela está +31,30 % acima do da P (`docs/results/shadow_scoreboard.md`, "Resultado"); com n < 90 isso é descrição, não veredito.
- O placar também reprova. Em 2026-11-23 ele lista FALHA por entrada implausível, por exemplo "produção / eol 2026-11-14: entrada implausível na emissão: ne_eol 2026-11-13 a 4% da mediana dos 7 dias anteriores" (`docs/results/shadow_scoreboard.md`, seção "Verificações"). Desde 2026-10-22 (`scripts/shadow.py:3539` (`REPLAY_STRICT_FROM`)), uma diferença acima de 3 % da capacidade, refeita com o ONS de hoje, reprova o placar, a não ser que a emissão, refeita com as próprias entradas, volte ao gravado: aí foi revisão do ONS (11 casos em 2026-11-23, que não reprovam). E uma emissão da produção que as próprias entradas refazem diferente reprova mesmo dentro dos 3 % (`scripts/shadow.py:3340` (`replay_failures`)).
- O placar do site só pontua uma emissão se todas as 24 horas-alvo já foram publicadas e se ela foi gravada antes da primeira delas (`src/evaluation/prospective.py:80` (`first_target`)).

## 7. Perguntas de entrevista

**P1.** Por que um backtest excelente não basta para trocar o modelo em produção?
**Resposta curta:** O autor já viu aquelas datas e testou muitas ideias nelas; entre muitas tentativas, algumas "ganham" só por sorte. Só previsões gravadas antes do resultado existir, e avaliadas depois, não podem ter sido ajustadas ao desfecho.

**P2.** O que é uma sombra e por que ela nunca é servida?
**Resposta curta:** É um candidato declarado numa data, emitido todo dia do mesmo snapshot da produção e gravado uma vez, mas que o site não lê. Assim ninguém é exposto a um modelo ainda não provado, e a comparação fica justa: mesmos dias, mesmos insumos, previsões travadas antes do resultado. Quando o autor decidiu servir a receita da `ne_points`, a P continuou emitida e gravada à parte, e o placar segue comparando com ela.

**P3.** O portão do refit exige que o modelo novo seja melhor que o ativo?
**Resposta curta:** Não. Ele rejeita só quando o limite inferior do intervalo da piora está acima de 0, no RMSE ou no CRPS, ou quando a cobertura sai da faixa. Exigir ganho com cerca de 31 dias travaria quase todo refit, e um modelo parado envelhece.

## 8. O que você decidiu aqui

1. Sombra com 90 dias mínimos antes de qualquer veredito: por que 90 e não 30? O que muda no risco de promover por sorte? Onde está registrado: `config/eval_protocol.toml:48` (`min_days`) e `src/evaluation/prospective.py:28-29` (`STABLE_DAYS`).
2. O portão do refit só barra piora significativa e não pede melhora: você defenderia essa regra? O que mudaria se pedisse "não pior que X %"? Onde está registrado: `src/evaluation/promotion.py:24-32` (`Rule, exact`) e `src/evaluation/promotion.py:79` (`MARGIN`).
3. Servir a `ne_points` antes dos 90 dias, por decisão do autor e com reversão em um passo: em que condições isso é defensável e o que precisa ficar escrito? Onde está registrado: `docs/results/hypothesis_ledger.md`, seção "Desvio da política: promoção por prova retroativa", em "O que esta decisão sobrepõe, por escrito".
4. `BLOCK_DAYS = 7`, `WINDOW_DAYS = 90` e `MIN_EVAL_DAYS = 14` são valores fixados no código: você defenderia blocos de 7 dias? O que mudaria com 3 ou com 14? Onde está registrado: `src/evaluation/promotion.py:78-85` (`BLOCK_DAYS`) e `src/evaluation/prospective.py:108` (`7-day blocks`).
