# Sessão 8: Pré-registro, Holm e por que a maioria das hipóteses falha

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** por que testar muitas ideias produz "descobertas" falsas, como o projeto se protege (texto congelado antes do código, correção de Holm, regra de parada) e o que o registro de hipóteses mostra. **Antes:** sessão 7 (backtests que respeitam o tempo).

## 1. A ideia em uma frase

Quem testa muitas ideias acha uma que "funciona" só por sorte; por isso o critério é escrito e congelado antes do código, o limiar de aceitação é corrigido pelo número de testes, e a regra para parar é fixada antes de ver os dados.

## 2. Onde isso mora no código

- `scripts/experiments/algo_gate.py:43` (`prereg_sha`): o sha256 do texto que vai de "## Pré-registro" até a linha anterior a "## Resultado" (ou a "## Desvio do pré-registro").
- `src/evaluation/significance.py:121` (`holm_adjust`): os p-valores ajustados pelo método de Holm, com o tamanho declarado `m` da família.
- `tests/docs/test_ledger_totals.py:252` (`order_violations`): prova, pelo git, que o commit do pré-registro vem antes do código e do resultado.
- `tests/docs/test_ledger_totals.py:138` (`test_header_totals_match_the_table`): o teste que falha se os totais do cabeçalho do registro divergirem da tabela.
- `config/eval_protocol.toml:63` (`holm.promotion`): as duas famílias de Holm do protocolo, a de promoção e a descritiva.
- `config/night_blend.toml:44` (`stop`): a chave que parou a atualização da noite (H68).

## 3. A intuição

**Caminhos bifurcados** (forking paths): cada escolha feita depois de ver os dados (qual série, qual janela, qual métrica) funciona como um teste a mais. Isso vale mesmo que só uma análise tenha sido rodada: com outros dados, a escolha teria sido outra, e o p-valor não conta isso. **p-valor** é a chance de ver uma diferença pelo menos tão grande quanto a observada se, na verdade, não houvesse diferença nenhuma. Com limiar de 0,05, uma ideia sem valor passa por sorte em 5 % das vezes. Com 20 ideias sem valor e independentes, a chance de pelo menos uma passar é 1 − 0,95²⁰ ≈ 64 %, e em média 1 das 20 passa. Um "resultado bonito" é mais provável que improvável.

**Pré-registro** é escrever, antes de rodar qualquer coisa, a hipótese, as séries, a janela, a métrica e a regra de decisão, e congelar esse texto. No projeto:

- o texto vai num commit **antes** do código e do resultado (política item 2 e item 7 do registro, `docs/results/hypothesis_ledger.md:83` (`Todo estudo novo é pré-registrado`) e `docs/results/hypothesis_ledger.md:108` (`dois commits`));
- seu **hash** (uma impressão digital de 64 letras e números que muda se um único caractere mudar) fica no registro. Se alguém trocar uma palavra da regra depois de ver o número, o hash deixa de bater;
- só o texto do pré-registro entra no hash. O resultado é escrito depois, em outra seção, e por isso pode ser acrescentado sem quebrar o hash. Mudanças de rumo vão numa seção separada de "Desvio", à vista de todos.

**Correção de Holm.** Se você faz m testes, o limiar de 0,05 deixa de valer para cada um. O método de Holm corrige isso em passos:

1. ordene os p-valores do menor para o maior;
2. multiplique o menor por m, o segundo por m − 1, o terceiro por m − 2, e assim por diante;
3. mantenha o maior valor visto até ali (o ajustado nunca diminui ao descer a lista) e corte em 1;
4. rejeite a hipótese de "nenhuma diferença" onde o ajustado ficar abaixo de 0,05 (isto é, trate a diferença como distinguível de zero, não como provada ou útil).

O que o Holm controla é a **FWER** (taxa de erro da família): a chance de haver pelo menos um falso positivo entre os m testes, que ele mantém abaixo de 0,05 mesmo com testes dependentes. O **Bonferroni** simples multiplica todos por m e controla a mesma coisa; o Holm rejeita sempre tudo o que o Bonferroni rejeita, e às vezes mais. O **Benjamini-Hochberg** (BH) controla outra coisa, a **FDR**: a fração esperada de falsos entre os que passaram. É mais permissivo, e o registro o usa só para descrever. A **família** é o conjunto de testes que entram na mesma conta, e o m precisa ser declarado antes: se uma célula não tem dado, ela conta como p = 1, para a correção não ficar mais leve por falta de dado (`src/evaluation/significance.py:121-128` (`holm_adjust`)).

**Regra de parada.** Também se escreve antes: "se acontecer X, a ideia para". Parar não é veredito sobre a ideia; é higiene (sessão 9 trata da promoção).

## 4. Exemplo resolvido à mão

Números de brinquedo: 4 testes, com p-valores A = 0,01, B = 0,04, C = 0,03, D = 0,005. Família de m = 4, limiar 0,05.

1. Ordem crescente: D (0,005), A (0,01), C (0,03), B (0,04).
2. Multiplicadores 4, 3, 2, 1: D 0,005 × 4 = 0,020; A 0,01 × 3 = 0,030; C 0,03 × 2 = 0,060; B 0,04 × 1 = 0,040.
3. Valor mais alto visto até ali: 0,020; 0,030; 0,060; e B fica em max(0,060; 0,040) = 0,060.
4. De volta à ordem original: A = 0,03; B = 0,06; C = 0,06; D = 0,02.
5. Com limiar 0,05, **só A e D passam**. B e C tinham p abaixo de 0,05 sem correção (0,04 e 0,03), mas não sobrevivem a 4 testes.
6. Se a família declarada fosse m = 5 (uma célula sem dado, p = 1): os multiplicadores viram 5, 4, 3, 2 e os ajustados A = 0,04; B = 0,09; C = 0,09; D = 0,025. Passam A e D de novo, mas com folga menor.
7. Comparação, m = 4: o Bonferroni dá A 0,04; B 0,16; C 0,12; D 0,02 (passam os mesmos A e D); o BH dá A 0,02; B 0,04; C 0,04; D 0,02 (passam os quatro).

Agora o hash. Imagine um documento de brinquedo com a seção "## Pré-registro" ("A vence B por 5 %.") e a seção "## Resultado" ("ainda não rodado."). O hash cobre só o primeiro trecho. Trocar "5 %" por "9 %" muda o texto do pré-registro, então o hash muda. Escrever o resultado ("A venceu: 7 %") só altera a seção que o hash ignora, então o hash fica igual.

## 5. Confira com o código do projeto

```python
import numpy as np
from evaluation.significance import holm_adjust
from experiments.algo_gate import prereg_sha
from experiments.ledger_fdr import bh_adjust, bonferroni

p = [0.01, 0.04, 0.03, 0.005]  # toy p-values A, B, C, D
adj = holm_adjust(p)
assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])  # step 4, input order
assert [bool(a < 0.05) for a in adj] == [True, False, False, True]  # only A and D
assert np.allclose(holm_adjust(p, m=5), [0.04, 0.09, 0.09, 0.025])  # step 6
assert np.allclose(bonferroni(np.array(p)), [0.04, 0.16, 0.12, 0.02])  # step 7
assert np.allclose(bh_adjust(np.array(p)), [0.02, 0.04, 0.04, 0.02])  # step 7: all four pass

doc = "# T\n\n## Pré-registro\nA vence B por 5 %.\n\n## Resultado\nainda não rodado.\n"
base = prereg_sha(doc)
assert prereg_sha(doc.replace("ainda não rodado", "A venceu: 7 %")) == base  # result edit
assert prereg_sha(doc.replace("5 %", "9 %")) != base  # a word inside the pre-reg
assert prereg_sha(doc.replace("vence", "empata com")) != base
assert len(base) == 64  # sha256 in hex
print("ok")
```

Isso prova que a função do projeto reproduz o seu Holm à mão, inclusive com `m` maior que o número de testes, e o Bonferroni e o BH do passo 7. No hash, mostra três casos: trocar uma palavra do pré-registro muda o hash, e escrever o resultado não muda. Não é um "se e só se": linhas em branco a mais no fim do pré-registro também não mudam o hash, porque o código as remove (`scripts/experiments/algo_gate.py:48` (`rstrip`)).

## 6. No projeto de verdade

Os quatro primeiros itens estão no registro `docs/results/hypothesis_ledger.md`, lidos do arquivo; o último vem do doc da H68.

- **O tamanho do problema.** O cabeçalho conta **249** comparações de veredito (candidato contra referência, numa série) no período de desenvolvimento, **2.867** com as pontuações de seleção e **3.167** contando as 300 contas de portão (`docs/results/hypothesis_ledger.md:11-15` (`3.167`)). Sem correção, um limiar de 0,05 "deixaria passar cerca de 12 delas mesmo se todas fossem nulas"; o limiar de Bonferroni para a família inteira seria 0,05 / 249 ≈ 2,0e-4 (`docs/results/hypothesis_ledger.md:55` (`cerca de 12`)).
- **O pré-registro é minoria.** Das 249, **47** são declaradas pré-registradas, só **25** têm a ordem pré-registro, código, resultado provada por git, e **224** não têm pré-registro verificável no git (`docs/results/hypothesis_ledger.md:16-20` (`Das 249`)). O registro diz isso de si mesmo. A regra "todo estudo novo é pré-registrado" vale a partir de 2026-10-18 (`docs/results/hypothesis_ledger.md:72` (`Vale a partir de 2026-10-18`)).
- **A maioria não termina em produção.** Na coluna "destino" das 147 linhas da tabela (ids de H01 a H149), a primeira palavra é "nada" em 73, "produção" em 19, "sombra" em 16, "descartada" em 14, "descritiva" em 13 e "candidata" em 6; as outras 6 (H66, H81, H94, H117, H118, H119) têm texto livre (`docs/results/hypothesis_ledger.md:345` (`Tabela`)). É uma conta feita para esta sessão, não um total do arquivo, e o destino é o que o autor escreveu em cada linha.
- **A correção sobre o conjunto.** Só 53 das 249 têm p-valor registrado (`docs/results/hypothesis_ledger.md:236` (`53 das 249`)). Contando as 196 sem p como p = 1, sobrevivem 23 de 53 com Bonferroni (m = 249) e 38 de 53 com Benjamini-Hochberg (`docs/results/hypothesis_ledger.md:260-262` (`Bonferroni com m = 249`)). "Sobreviver" quer dizer só que a diferença é distinguível de zero, não que foi promovida (`docs/results/hypothesis_ledger.md:250-251` (`Sobrevive`)). Essa conta é de 2026-10-18 e cobre os p-valores de H06 a H65; não foi refeita depois (`docs/results/hypothesis_ledger.md:39-40` (`não foi refeita`)).
- **Uma regra de parada em ação (H68).** A atualização da noite (reemissão com a previsão do ONS) tinha a regra 1 de abandono escrita antes: mais de 15 % dos últimos 30 dias sem reemissão válida (`docs/results/ons_night_blend.md:124` (`dados`)). Ela disparou em 2026-11-19, com 6 de 30 dias (20 %), mas o mecanismo só avisava: a noite ainda emitiu em 21 e 22/11, e a parada veio por decisão do autor em 2026-11-23, como o texto da regra manda, com 27 dias emitidos e 23 pontuados por série, abaixo dos 90 do veredito. Desde 2026-10-20 foram 7 dias sem reemissão (27 de 34), todos por infraestrutura, não do ONS (`docs/results/ons_night_blend.md:301-306` (`Parada`); `config/night_blend.toml:44` (`stop`)).

## 7. Perguntas de entrevista

**P1.** Por que testar 20 ideias com limiar de 0,05 tende a dar um "positivo" falso?
**Resposta curta:** Se as 20 forem sem valor e independentes, cada uma passa por sorte 5 % das vezes; a chance de pelo menos uma passar é 1 − 0,95²⁰ ≈ 64 %, e em média uma passa. Testes correlacionados (as mesmas séries e as mesmas datas) mudam a conta, mas não removem o problema. Por isso o limiar é corrigido pelo número de testes (Holm) e o critério é escrito antes.

**P2.** O que o hash do pré-registro garante, e o que ele não garante?
**Resposta curta:** O hash garante só que o texto de hoje é idêntico ao texto que gerou aquele hash: trocar um caractere muda o hash. Ele não diz quando o texto foi escrito; um hash calculado depois do resultado não protege nada. A ordem vem do git: o commit do pré-registro precisa ser ancestral dos commits do código e do resultado. Nem isso prova que ninguém rodou uma análise antes, fora do repositório, nem que a análise seguiu o texto.

**P3.** Por que o Holm é preferível a não corrigir, e o que acontece se a família declarada for maior?
**Resposta curta:** Sem correção, a chance de pelo menos um falso positivo cresce com o número de testes. O Holm ordena os p-valores, multiplica o menor por m, o seguinte por m − 1, e assim por diante, sem deixar o ajustado diminuir; isso mantém essa chance (a FWER) abaixo de 0,05. Declarar m maior (células sem dado contam como p = 1) deixa a correção mais dura, nunca mais leve.

## 8. O que você decidiu aqui

1. Você defenderia o limiar de 0,05 depois do Holm? O que mudaria com 0,01? Onde está registrado: `config/eval_protocol.toml:52` (`alpha`) e o bloco `[promotion]` do mesmo arquivo.
2. Por que há duas famílias de Holm, a de promoção e a descritiva, em vez de uma só? O que se perderia misturando? Onde está registrado: `config/eval_protocol.toml:63` (`holm.promotion`), `config/eval_protocol.toml:72` (`holm.descriptive`) e a linha "v3" do `changelog` em `config/eval_protocol.toml:14` (`duas famílias de Holm`).
3. Por que a regra de parada da H68 foi escrita antes e "para a emissão toda", em vez de decidir caso a caso depois? O que se arriscaria se a regra fosse escrita depois de ver o placar? Onde está registrado: `docs/results/ons_night_blend.md:120` (`Critérios de abandono`) e `docs/results/ons_night_blend.md:301` (`Parada`).
4. Você defenderia deixar o resultado fora do hash e as mudanças de rumo numa seção de "Desvio"? O que mudaria se o hash cobrisse o documento inteiro? Onde está registrado: `scripts/experiments/algo_gate.py:31-48` (`_prereg_end`), `scripts/experiments/algo_gate.py:51-57` (`write_result`) e, como exemplo de desvio declarado, `docs/results/ne_week_shadow.md:122` (`Desvio`).
