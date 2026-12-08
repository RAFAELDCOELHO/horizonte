# Sessão 3: Regressão quantílica e a perda pinball

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** como uma única regra de "quanto errar para cada lado" ensina um modelo a prever o q10, o q50 e o q90, e não só a média. **Antes:** sessão 2 (features).

## 1. A ideia em uma frase

Um **quantil** é o valor abaixo do qual cai uma fração dada dos casos; a **perda pinball** é uma regra de custo que cobra pouco por errar para um lado e muito por errar para o outro, e o número que minimiza o custo total é esse quantil.

## 2. Onde isso mora no código

- `src/evaluation/probabilistic.py:39-46` (`_pinball`): a perda pinball, uma conta por par (observação, quantil).
- `src/models/d1.py:48` (`QUANTILES`): os três níveis que o projeto prevê: 0,1, 0,5 e 0,9.
- `src/models/d1.py:250` (`objective="quantile"`): cada modelo LightGBM é treinado com essa perda, e `alpha=q` diz qual quantil ele persegue.
- `src/models/d1.py:287` (`eval_metric="quantile"`): na parada antecipada (sessão 4), a mesma perda decide quantas árvores bastam.
- `scripts/experiments/advanced_d1.py:617-619` (`pinball`): a mesma conta, usada para dar nota aos candidatos; `TAUS` está na linha 491 (`TAUS`).

## 3. A intuição

**Média e mediana são alvos diferentes.** A **média** é a soma dividida pela quantidade. A **mediana** é o valor do meio da lista ordenada. Uma geração de vento tem dias de calmaria e dias de rajada, então a média é puxada pelos extremos e a mediana não.

- O **erro quadrático** eleva o erro ao quadrado: um erro de 10 custa 100, quatro vezes mais que um erro de 5 (25). O número fixo que dá o menor erro quadrático total é a **média**.
- O **erro absoluto** só tira o sinal: erro de 10 custa 10. O número fixo que dá o menor erro absoluto total é a **mediana**.

Trocar a regra de custo muda a resposta "ótima". Esta é a ideia central da sessão: **o modelo aprende o que o custo premia.**

**Quantil.** Ordene os números. O quantil de nível τ (a letra grega "tau") é o menor valor da lista tal que pelo menos a fração τ dos números é menor ou igual a ele. Existem outras regras. A padrão do `np.quantile`, que é também a do LightGBM (sessão 4), interpola entre dois vizinhos da lista e pode dar um valor que não está nela. Esta é a mais simples para fazer à mão, e o valor que ela dá sempre minimiza a pinball da lista (seção 4). Com a lista de brinquedo **2, 4, 6, 8, 20**:

- q10 (τ = 0,1): 1 dos 5 números (20 %) já é ≤ 2. Resposta: **2**.
- q50 (τ = 0,5): 3 dos 5 (60 %) são ≤ 6, e só 2 (40 %) são ≤ 4. Resposta: **6**.
- q90 (τ = 0,9): só 4 dos 5 (80 %) são ≤ 8; é preciso chegar ao 20 para ter 100 %. Resposta: **20**.

**A perda pinball.** Seja `y` o valor real e `q` a previsão (os dois em MW). A diferença `y - q` diz se a previsão ficou baixa (positiva) ou alta (negativa). A perda é:

```text
se y >= q:  perda = (y - q) * τ          (previsão baixa)
se y <  q:  perda = (q - y) * (1 - τ)    (previsão alta)
```

Em palavras: erre para baixo e pague τ por MW; erre para cima e pague (1 − τ) por MW. Para o q10 (τ = 0,1), errar para baixo é barato (0,1) e errar para cima é caro (0,9): o modelo aprende a ficar baixo, de modo que só 10 % dos reais fiquem abaixo dele. Para o q90 é o contrário. Para o q50 os dois lados custam 0,5 e a perda vira metade do erro absoluto.

**Por que o mínimo é o quantil.** Imagine uma previsão constante `c`. Subir `c` em 1 MW custa (1 − τ) em cada ponto que está abaixo de `c` (a previsão alta ficou mais alta) e poupa τ em cada ponto acima de `c`. Enquanto a fração de pontos abaixo de `c` é menor que τ, subir compensa. Quando a fração passa de τ, o saldo troca de sinal e subir passa a custar mais do que poupa: aí está o quantil. (Com poucos pontos, a fração pula de um valor para outro e quase nunca é exatamente τ; o que importa é onde ela passa de τ.)

## 4. Exemplo resolvido à mão

Números de brinquedo: `y = 2, 4, 6, 8, 20` (MW), a mesma lista da seção 3.

**Passo 1: média contra mediana.** Média: (2 + 4 + 6 + 8 + 20) / 5 = 40 / 5 = 8. Mediana: 6.

**Passo 2: cada custo, minimizado em lugar diferente.**

- Erro quadrático total com `c = 6`: 16 + 4 + 0 + 4 + 196 = 220. Com `c = 8`: 36 + 16 + 4 + 0 + 144 = 200. Vence o 8, a média.
- Erro absoluto total com `c = 6`: 4 + 2 + 0 + 2 + 14 = 22. Com `c = 8`: 6 + 4 + 2 + 0 + 12 = 24. Vence o 6, a mediana.

**Passo 3: a pinball de um ponto, nos dois lados.** Real 10 e previsão 6 (previsão baixa, `y - q = 4`):

- τ = 0,1: 4 × 0,1 = **0,4**.
- τ = 0,9: 4 × 0,9 = **3,6**.

Real 6 e previsão 10 (previsão alta, `q - y = 4`):

- τ = 0,1: 4 × (1 − 0,1) = **3,6**.
- τ = 0,9: 4 × (1 − 0,9) = **0,4**.

O mesmo erro de 4 MW custa de 0,4 a 3,6, conforme o lado e o τ.

**Passo 4: τ = 0,1 com três constantes candidatas.** Some a perda dos 5 pontos.

| c | y=2 | y=4 | y=6 | y=8 | y=20 | total |
|---|---|---|---|---|---|---|
| 2 | 0 | 2×0,1 = 0,2 | 4×0,1 = 0,4 | 6×0,1 = 0,6 | 18×0,1 = 1,8 | **3,0** |
| 4 | 2×0,9 = 1,8 | 0 | 2×0,1 = 0,2 | 4×0,1 = 0,4 | 16×0,1 = 1,6 | **4,0** |
| 6 | 4×0,9 = 3,6 | 2×0,9 = 1,8 | 0 | 2×0,1 = 0,2 | 14×0,1 = 1,4 | **7,0** |

O menor total é 3,0, em `c = 2`: o q10 da seção 3.

**Passo 5: τ = 0,9 com `c = 8`, `14` e `20`.** Agora errar para cima é barato (0,1) e para baixo é caro (0,9).

- `c = 8`: 6×0,1 + 4×0,1 + 2×0,1 + 0 + 12×0,9 = 0,6 + 0,4 + 0,2 + 0 + 10,8 = **12,0**.
- `c = 14`: 12×0,1 + 10×0,1 + 8×0,1 + 6×0,1 + 6×0,9 = 1,2 + 1,0 + 0,8 + 0,6 + 5,4 = **9,0**.
- `c = 20`: 18×0,1 + 16×0,1 + 14×0,1 + 12×0,1 + 0 = 1,8 + 1,6 + 1,4 + 1,2 = **6,0**.

O menor total é 6,0, em `c = 20`: o q90. **Resposta: minimizar a pinball sobre uma constante devolve o quantil da lista (q10 = 2, q50 = 6, q90 = 20).**

## 5. Confira com o código do projeto

```python
import numpy as np
from evaluation.probabilistic import _pinball

y = np.array([2.0, 4.0, 6.0, 8.0, 20.0])  # números de brinquedo

def cost(c, tau):  # soma da pinball dos 5 pontos contra a constante c
    return float(_pinball(y, np.full((5, 1), c), np.array([tau])).sum())

def point(real, pred, tau):  # pinball de um ponto só
    return float(_pinball(np.array([real]), np.array([[pred]]), np.array([tau]))[0, 0])

assert np.isclose(point(10, 6, 0.1), 0.4) and np.isclose(point(10, 6, 0.9), 3.6)
assert np.isclose(point(6, 10, 0.1), 3.6) and np.isclose(point(6, 10, 0.9), 0.4)
for c, expected in [(2, 3.0), (4, 4.0), (6, 7.0)]:
    assert np.isclose(cost(c, 0.1), expected), c
for c, expected in [(8, 12.0), (14, 9.0), (20, 6.0)]:
    assert np.isclose(cost(c, 0.9), expected), c
grid = np.linspace(0, 30, 301)  # passo de 0,1, passando do maior valor (20)
for tau in (0.1, 0.5, 0.9):
    totals = _pinball(y, np.tile(grid, (5, 1)), np.full(grid.size, tau)).sum(axis=0)
    best = grid[totals.argmin()]
    assert np.isclose(best, np.quantile(y, tau, method="inverted_cdf")), (tau, best)
print("ok")
```

Isto prova que a conta do passo 3, os totais dos passos 4 e 5 e a varredura de 301 constantes (o menor custo cai no quantil da lista) saem da função de perda de verdade do projeto, não de uma cópia da fórmula.

## 6. No projeto de verdade

- O projeto prevê três níveis, q10, q50 e q90 (`src/models/d1.py:48` (`QUANTILES`)); o par q10 a q90 forma a faixa de 80 % (`src/evaluation/conformal.py:14` (`80%`)).
- No teste final de 2025-01-01 a 2026-10-12, a pinball bruta média (média sobre q10/q50/q90 e sobre as horas, em MW) caiu de 4,451 para 4,327 na Cacimbas e de 1,268 para 1,192 na Malhadinha com a receita eólica nova (`docs/results/advanced_d1.md:102`; a média sobre os três níveis está em `scripts/experiments/advanced_d1.py:617-619` (`pinball`)).
- A pinball também é critério de seleção: o candidato só entra se o pinball agregado não for pior (`docs/results/advanced_d1.md:26`).
- Treinar na pinball não basta para a faixa cobrir o prometido: a cobertura bruta de q10 a q90 foi 0,682 na Cacimbas e 0,620 na Malhadinha com a produção anterior (0,775 e 0,770 com a nova), contra 0,80 depois da calibração (`docs/results/advanced_d1.md:105`). Esse ajuste é a sessão 6.
- Quem junta os quantis numa nota só é a sessão 5 (`src/evaluation/probabilistic.py:49` (`crps_quantile`)).

## 7. Perguntas de entrevista

**P1.** Por que o projeto não prevê só a média da geração?

**Resposta curta:** A média responde "quanto, em média", mas não diz o quanto o real pode ficar acima ou abaixo. Os quantis q10 e q90 dão uma faixa de 80 % em torno do q50. Além disso, a média é puxada por extremos, e o erro quadrático que a persegue pune muito os dias de rajada.

**P2.** O que a perda pinball faz quando a previsão fica baixa e quando fica alta, e por que isso produz um quantil?

**Resposta curta:** Previsão baixa custa τ por MW e previsão alta custa (1 − τ) por MW. Para τ = 0,9, ficar abaixo do real é nove vezes mais caro que ficar acima, então o modelo sobe até que só 10 % dos reais fiquem acima dele. O ponto de equilíbrio é onde a fração de reais abaixo da previsão é τ, que é a definição do quantil.

**P3.** Um modelo de q90 fica abaixo do real em 40 % das horas. O que isso diz?

**Resposta curta:** Um q90 bom fica abaixo do real em cerca de 10 % das horas. Com 40 %, o q90 está baixo demais. Isso sozinho não diz se a faixa é estreita ou se está toda deslocada para baixo: é preciso olhar também quantas vezes o real fica abaixo do q10. Essa conta é a da sessão 5; a correção por erros passados é a sessão 6.

## 8. O que você decidiu aqui

1. **Três níveis (q10, q50, q90) em vez dos onze testados no candidato 5 (0,05 a 0,95)?** Explique em suas palavras o que se ganha e o que se perde com mais níveis. Onde está registrado: `docs/results/advanced_d1.md:78` (candidato 5, 11 quantis, "não adotado") e `src/models/d1.py:48` (`QUANTILES`).
2. **A mediana do projeto é treinada com a pinball (erro absoluto), mas o skill publicado usa o RMSE do q50.** O **RMSE** é a raiz quadrada da média dos erros ao quadrado. Você defenderia essa combinação? O que mudaria se o q50 fosse treinado com erro quadrático? Onde está registrado: `src/evaluation/prospective.py:245` (`skill_vs_persistence`), `docs/results/operational_d1.md:8` (skill = 1 − RMSE/RMSE da persistência), `docs/results/advanced_d1.md:26` (regra de seleção: RMSE do q50 e pinball) e `src/models/d1.py:250` (`objective="quantile"`).
3. **A pinball escolhe os hiperparâmetros (regra de um erro-padrão).** Por que a pinball, e não o RMSE ou a cobertura, para escolher? Onde está registrado: `docs/results/advanced_d1.md:26` e `docs/results/advanced_d1.md:63` (candidato 3).
4. **A faixa bruta cobre menos que 0,80 e é corrigida depois, em vez de forçar o modelo a cobrir 0,80.** Nas usinas (Cacimbas e Malhadinha), a cobertura bruta foi 0,682 e 0,620 com a produção anterior e 0,775 e 0,770 com a receita nova (`docs/results/advanced_d1.md:105`). Você defenderia corrigir depois? O que mudaria com um modelo que já saísse calibrado? Onde está registrado: `docs/results/advanced_d1.md:105` e a sessão 6.
