# Sessão 4: LightGBM quantílico

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** como o projeto transforma árvores de decisão em três previsões por hora (q10, q50, q90), o que acontece quando elas se contradizem e onde moram os botões do modelo. **Antes:** sessão 3 (regressão quantílica e a perda pinball).

## 1. A ideia em uma frase

O **LightGBM** (Ke et al., 2017) é uma biblioteca que soma muitas árvores pequenas, cada uma corrigindo o que as anteriores ainda erram; o projeto treina um modelo separado para cada quantil, com a perda pinball, e depois ordena as três saídas.

## 2. Onde isso mora no código

- `src/models/d1.py:52-62` (`_PARAMS`) e `src/models/d1.py:70-79` (`WIND_PARAMS`): os botões (hiperparâmetros) do modelo padrão e da receita eólica.
- `src/models/d1.py:248-253` (`fit_one`): um `LGBMRegressor` por quantil, com `objective="quantile"` e `alpha=q`; os três treinam lado a lado.
- `src/models/d1.py:262-290` (`_best_iterations`): a parada antecipada que escolhe o número de árvores de cada quantil.
- `src/models/d1.py:383-392` (`predict`): junta os três modelos, **ordena** cada linha, volta a MW e corta em 0.
- `scripts/operational_d1.py:920-938` (`fit_month_model`) e `scripts/plants_d1.py:166-176` (`recipe`): quem chama o ajuste no refit mensal e qual receita cada usina usa.
- `.github/workflows/refit-monthly.yml:38` (`cron`): o agendamento do refit; se o modelo novo entra no ar é questão do portão de promoção (sessão 9).

## 3. A intuição

**Árvore de decisão, em 5 linhas.**

1. Uma **árvore de decisão** é uma sequência de perguntas de sim ou não sobre as features, como "o vento previsto às 15h passa de 8 m/s?" (exemplo de brinquedo).
2. Cada resposta leva a outra pergunta ou a uma **folha**.
3. A folha guarda um número: a previsão para todas as linhas de treino que chegaram até ela.
4. A árvore escolhe as perguntas que mais ajudam a baixar o custo (aqui, a pinball da sessão 3) nas linhas de treino. No LightGBM essa escolha é feita com o "empurrão" de cada linha, explicado logo abaixo.
5. Poucas folhas dão uma árvore grosseira; muitas folhas decoram o treino e erram no que é novo (**sobreajuste**).

**Boosting: cada árvore nova conserta o que ficou.** O **boosting** começa com uma previsão simples e depois acrescenta árvores uma a uma. Cada árvore olha o erro que a soma das anteriores ainda deixa e tenta reduzi-lo. A previsão final é a soma das contribuições. Cada árvore entra multiplicada pela **taxa de aprendizado** (`learning_rate`), um número pequeno: assim nenhuma árvore sozinha manda no resultado.

Com a perda pinball, o "erro que sobrou" vira um empurrão: se o real ficou acima da previsão, sobe, com força τ; se ficou abaixo, desce, com força (1 − τ). O LightGBM usa esses empurrões para escolher as perguntas da árvore. Depois, o número de cada folha é o quantil τ dos resíduos (real menos previsão) das linhas que caíram nela. As duas coisas ligam direto à sessão 3.

**O que muda com `objective="quantile"` e `alpha`.** Sem esses parâmetros, o LightGBM minimiza o erro quadrático e aprende a média. Com eles, minimiza a pinball no nível `alpha`. Cada nível tem um mínimo diferente (sessão 3), e um **booster** (um modelo do LightGBM: a soma de árvores do boosting) persegue um `alpha` só. Por isso **o projeto treina um booster por quantil**. (Outros tipos de modelo, como redes neurais com três saídas, conseguem prever vários quantis de uma vez.)

**Cruzamento de quantis.** Como os três modelos são treinados separados, nada os obriga a concordar. Numa hora, o modelo do q10 pode dizer 0,8 e o do q50 dizer 0,4: o q10 passou do q50. Isso não faz sentido: o q10 marca o ponto com 10 % dos casos abaixo e o q50, o ponto com 50 % abaixo, então o q10 nunca pode ficar acima. Isso é o **cruzamento de quantis** (*quantile crossing*). O projeto o resolve do jeito mais simples: **ordena os três números de cada linha** (o menor vira q10, o do meio q50, o maior q90).

**Hiperparâmetros.** **Hiperparâmetro** é um botão que você fixa antes de treinar. Os principais aqui:

- `num_leaves`: o máximo de folhas por árvore (31 no padrão, 4 na receita eólica).
- `n_estimators`: quantas árvores (300 no padrão; na receita eólica, a parada antecipada decide).
- **Parada antecipada** (*early stopping*): separa os últimos dias do treino (28 na receita eólica, ou um quarto do treino se ele for curto), vai somando árvores (até 1000) e para quando a pinball nesses dias passa 50 árvores seguidas sem melhorar; o ajuste final, no treino inteiro, usa 1,1 vez esse número (`src/models/d1.py:79` (`WIND_EARLY_STOPPING`) e `src/models/d1.py:290` (`1.1`)).
- `min_child_samples`: o mínimo de linhas por folha (20 no padrão, 150 na receita eólica); segura o sobreajuste.
- `subsample`: a fração das linhas que cada árvore vê (0,7 na receita eólica).

## 4. Exemplo resolvido à mão

Números de brinquedo.

**Passo 1: um modelo sem informação prevê o quantil.** Se a única feature é a mesma em todas as linhas, nenhuma pergunta separa nada e a árvore não consegue dividir (aqui, as 11 linhas também são menos que o `min_child_samples` de 20). A previsão, então, é uma constante: o quantil de `y`. Atenção a um detalhe: o LightGBM não usa a regra da sessão 3 ("o menor valor com pelo menos a fração τ"). Ele **interpola**: ordena os `n` valores, conta as posições a partir de 0, vai até a posição (n − 1) × τ e, se ela cair entre dois valores, pega o ponto proporcional entre eles (é a regra padrão do `np.quantile`). Seja `y = 1, 2, ..., 11` (11 linhas, posições 0 a 10):

- q10: 10 × 0,1 = 1, posição 1: **2**.
- q50: 10 × 0,5 = 5, posição 5: **6**.
- q90: 10 × 0,9 = 9, posição 9: **10**.

Com 11 valores as posições dão inteiras e as duas regras coincidem. Na lista da sessão 3 (2, 4, 6, 8, 20) não coincidem: o q10 cai na posição 4 × 0,1 = 0,4, entre 2 e 4, e o LightGBM dá 2 + 0,4 × 2 = **2,8**, e não 2.

**Passo 2: boosting com números de brinquedo.** Um real de 20 e uma previsão inicial de 6 (resíduo 14). Com taxa 0,5, a árvore 1 acerta o resíduo e entra pela metade: 6 + 0,5 × 14 = 13. Sobra 7; a árvore 2: 13 + 0,5 × 7 = 16,5. Sobra 3,5; a árvore 3: 16,5 + 0,5 × 3,5 = 18,25. Cada árvore fecha metade do que falta. (Com a pinball, as perguntas são escolhidas pelo empurrão de força τ ou 1 − τ, e o número de cada folha é o quantil τ dos resíduos que caíram nela, não a média deles; a ideia de somar correções pequenas é a mesma.)

**Passo 3: cruzamento em 3 linhas.** Cada linha traz as saídas brutas (q10, q50, q90) do modelo, antes de multiplicar pela escala. A **escala** (`scale`) é o máximo dos últimos 365 dias, que converte a saída de volta a MW (`src/models/d1.py:2-5` (`scale`)). Seja escala = 10 em todas.

| linha | bruto (q10, q50, q90) | ordenado | × 10 (MW) | cortado em 0 |
|---|---|---|---|---|
| A | 0,8; 0,4; 0,6 | 0,4; 0,6; 0,8 | 4; 6; 8 | 4; 6; 8 |
| B | 0,2; 0,5; 0,9 | 0,2; 0,5; 0,9 | 2; 5; 9 | 2; 5; 9 |
| C | 0,7; −0,2; 0,9 | −0,2; 0,7; 0,9 | −2; 7; 9 | 0; 7; 9 |

As linhas A e C cruzam; a B já vinha em ordem. A linha C ainda tem um valor negativo, e geração negativa não existe: o corte em 0 o troca por 0.

**Resposta:** o modelo sem informação devolve **2, 6, 10** (e **2,8** no q10 da lista da sessão 3); e as três linhas saem, em MW, **(4, 6, 8), (2, 5, 9) e (0, 7, 9)**.

## 5. Confira com o código do projeto

O bloco 1 treina o `D1QuantileModel` de verdade (3 boosters, 1 thread cada, 11 linhas e depois as 5 da sessão 3) e confere o passo 1 contra a conta à mão e contra o `np.quantile`.

```python
import numpy as np
import pandas as pd
from models.d1 import D1QuantileModel

n = 11
frame = pd.DataFrame({
    "x": np.zeros(n),  # a mesma feature em toda linha: nada separa nada
    "y": np.arange(1.0, n + 1),
    "scale": 1.0,
    "target_time": pd.date_range("2025-01-01", periods=n, freq="h"),
})
model = D1QuantileModel(["x"]).fit(frame)
pred = model.predict(frame.head(1)).to_numpy()[0]
assert np.allclose(pred, [2.0, 6.0, 10.0], atol=1e-3), pred
assert np.allclose(pred, np.quantile(frame["y"], [0.1, 0.5, 0.9]), atol=1e-3)  # oráculo: numpy
s3 = frame.head(5).assign(y=[2.0, 4.0, 6.0, 8.0, 20.0])  # a lista da sessão 3
q10 = D1QuantileModel(["x"]).fit(s3).predict(s3.head(1)).to_numpy()[0, 0]
assert abs(q10 - 2.8) < 1e-3, q10  # interpola: 2 + 0,4 × 2, e não o 2 da sessão 3
print("ok")
```

O bloco 2 troca os 3 boosters por números fixos, só para forçar o cruzamento, e deixa o `predict` de verdade ordenar, escalar e cortar (passo 3).

```python
import numpy as np
import pandas as pd
from models.d1 import D1QuantileModel

class Fixed:  # no lugar de um booster: devolve sempre o mesmo vetor
    def __init__(self, values):
        self.values = np.array(values)

    def predict(self, design):
        return self.values

model = D1QuantileModel(["x"])
model._models = {
    0.1: Fixed([0.8, 0.2, 0.7]),
    0.5: Fixed([0.4, 0.5, -0.2]),
    0.9: Fixed([0.6, 0.9, 0.9]),
}
rows = pd.DataFrame({"x": [0.0, 0.0, 0.0], "scale": 10.0})
out = model.predict(rows).to_numpy()
assert np.allclose(out, [[4, 6, 8], [2, 5, 9], [0, 7, 9]]), out
print("ok")
```

Isto prova que o modelo sem informação cai no quantil interpolado de `y` (o mesmo do `np.quantile`, que nem sempre coincide com a regra da sessão 3) e que o `predict` do projeto ordena, escala e corta exatamente como a tabela do passo 3.

## 6. No projeto de verdade

- O padrão são 300 árvores, 31 folhas, taxa 0,05 e `min_child_samples` 20 (`src/models/d1.py:52-56` (`_PARAMS`)); cada booster usa 1 thread (`n_jobs: 1`) porque os ajustes são pequenos e os 3 treinam lado a lado (`src/models/d1.py:58-60` (`n_jobs`)). O ajuste mensal do Nordeste (`fit_month_model`) usa esse padrão (`scripts/operational_d1.py:938` (`D1QuantileModel`)).
- As usinas eólicas usam a receita pequena: 4 folhas, `min_child_samples` 150, `subsample` 0,7 e árvores por parada antecipada; a solar das usinas nunca foi validada e fica no padrão (`scripts/plants_d1.py:166-168` (`recipe`); `src/models/d1.py:70-79` (`WIND_PARAMS`)).
- A busca testou 48 configurações aleatórias e mais 4 com parada antecipada, na validação de 2024. A escolhida (`es_l4_lr0.05`: 4 folhas, taxa 0,05, árvores por parada antecipada) ficou dentro de 1 erro-padrão (a incerteza da nota medida) da melhor em pinball e foi preferida porque o número de árvores se ajusta ao tamanho do treino; no refit de outubro o q10 usa 700 a 1100 árvores e o q50 120 a 290 (`docs/results/advanced_d1.md:63-65`).
- Com 11 quantis independentes, ao menos um par vizinho cruzava em 91 % das linhas da Cacimbas e 94 % da Malhadinha no modelo padrão, e em 26 % e 39 % no regularizado; ordenar os 11 muda os 3 publicados só quando há cruzamento, e o ganho é desprezível (`docs/results/advanced_d1.md:78`; a contagem é `scripts/experiments/advanced_d1.py:781` (`np.diff(raw, axis=1) < 0`)). Para os 3 publicados, `predict` ordena sempre (`src/models/d1.py:386` (`np.sort`)).
- No teste final, o RMSE do q50 foi de 18,463 para 18,007 MW na Cacimbas e de 5,234 para 5,014 MW na Malhadinha (`docs/results/advanced_d1.md:99`), mas o ganho está quase todo em 2025 e em 2026 não se distingue de zero (`docs/results/advanced_d1.md:17`). O ganho é da receita inteira: árvores pequenas mais a correção do viés recente da mediana (soma metade do erro médio das 14 emissões mais recentes já observadas, na mesma hora, `src/models/d1.py:80` (`WIND_BIAS`)). Na validação, só regularizar deu +2,59 % e só a correção +3,80 % (`docs/results/advanced_d1.md:89-90`).
- O refit mensal é só um ponteiro aqui: o agendamento está em `.github/workflows/refit-monthly.yml:38` (`cron`), a regra do portão em `src/evaluation/promotion.py:204` (`promotion_decision`), e `scripts/refit_due.py:8-11` (`promotion gate`) só evita repetir um mês já rejeitado. O portão é a sessão 9.

## 7. Perguntas de entrevista

**P1.** Como funciona o boosting e por que o projeto treina um modelo por quantil?

**Resposta curta:** O boosting soma árvores pequenas, cada uma treinada no erro que as anteriores deixaram, com um passo pequeno (taxa 0,05). Cada booster do LightGBM persegue o mínimo da pinball em um nível só (um `alpha`), então o projeto treina três boosters separados, um para q10, q50 e q90.

**P2.** O que é cruzamento de quantis e como o projeto o trata?

**Resposta curta:** É o modelo do q10 dar um valor maior que o do q50 numa hora, o que é impossível para quantis de verdade. Como os boosters são independentes, acontece. O `predict` ordena os três valores de cada linha e corta em 0; o watchdog ainda confere se q10 ≤ q50 ≤ q90 nas emissões (`scripts/ops_watchdog.py:324` (`crossed`)).

**P3.** O ganho da receita eólica das usinas (árvores pequenas mais a correção do viés recente da mediana) é seguro?

**Resposta curta:** O teste único mediu as duas mudanças juntas, e o intervalo de confiança de 95 % do ganho de RMSE exclui o zero nas duas usinas (`docs/results/advanced_d1.md:100`). Mas o ganho está quase todo em 2025 e em 2026 é indistinguível de zero (+0,05 e −0,002 MW, `docs/results/advanced_d1.md:17`). Dá para dizer que a receita foi melhor no período de teste como um todo, não que ainda é melhor hoje; por isso o documento manda acompanhar a série ao vivo.

## 8. O que você decidiu aqui

1. **Três boosters independentes, ordenados depois, em vez de um modelo que garanta a ordem.** Você defenderia isso? O que se perderia ou ganharia com garantir a ordem já no treino? Onde está registrado: `src/models/d1.py:383-392` (`predict`) e `docs/results/advanced_d1.md:78`.
2. **Padrão de 31 folhas e 300 árvores no Nordeste e na solar, receita pequena só nas eólicas por usina.** Explique por que as duas famílias têm receitas diferentes. Onde está registrado: `scripts/plants_d1.py:166-168` (`recipe`) e `docs/results/advanced_d1.md:63-65`.
3. **Na receita eólica das usinas, o ajuste final usa 1,1 vezes as árvores escolhidas na parada antecipada (e no mínimo 20); o padrão do Nordeste não usa parada antecipada.** Você defenderia 1,1? O que mudaria com 1,0 ou 1,5? Onde está registrado: `src/models/d1.py:290` (`1.1`) e `docs/results/advanced_d1.md:65`.
4. **Uma thread por booster e `deterministic=True`.** O comentário do código dá o motivo da thread única; você saberia explicá-lo com as suas palavras? O que `deterministic=True` garante, e você abriria mão disso para treinar mais rápido? Onde está registrado: `src/models/d1.py:58-61` (`deterministic`) e a sessão 10.
