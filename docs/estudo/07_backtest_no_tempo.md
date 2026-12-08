# Sessão 7: Backtests que respeitam o tempo

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** como testar um modelo no passado sem deixar o futuro vazar, como medir o ganho contra uma referência (o skill score) e quanto confiar no intervalo de confiança dele. **Antes:** sessão 6 (conformal).

## 1. A ideia em uma frase

Um teste honesto treina só com o que existia antes de cada dia e mede o ganho sobre uma referência simples, com um intervalo que admite que dias vizinhos têm o mesmo tipo de tempo.

## 2. Onde isso mora no código

- `scripts/operational_d1.py:11-12` (`monthly-refit walk-forward`): o backtest refaz o modelo todo mês, andando para a frente no tempo, e só pontua a partir de 2025-01-01.
- `src/data/operational.py:91` (`obs_cutoff`): o dado mais novo que um dia de emissão D pode usar é o de D-1 às 23h.
- `src/evaluation/metrics.py:78` (`skill_score`): `1 - score_model / score_reference`.
- `src/models/d1.py:523-559` (`block_bootstrap_skill`): o skill de RMSE e o intervalo de 95 % por blocos móveis de 7 dias.
- `config/eval_protocol.toml:27-33` (`holdout.development`): a janela de desenvolvimento, já vista, que não promove nada.
- `scripts/ons_compare.py:8-9` (`val_previsao`): o placar contra a previsão do ONS, com o mesmo bootstrap.

## 3. A intuição

**Vazamento temporal** é quando o modelo, na hora do treino, enxerga informação que na vida real só existiria depois do dia que ele está prevendo.

**Por que o k-fold aleatório vaza.** O k-fold sorteia linhas para o teste. Numa série de tempo, o dia 10 vai para o teste e os dias 9 e 11 ficam no treino. Mas o tempo de 9, 10 e 11 é parecido (o mesmo sistema de nuvens ou de vento). O modelo "decora" o regime daquela semana e acerta o dia 10 por vizinhança, algo que ele nunca terá em produção, onde o dia 10 só chega depois do 9, e o 11 ainda não existe. O resultado é uma nota otimista.

**A regra do projeto.** Treinar no passado e testar no futuro. Em produção isso vira o **refit mensal**: uma vez por mês o modelo é treinado de novo com tudo o que já foi medido (`obs_cutoff` fixa o corte) e usado sem mudar até o mês seguinte; antes de entrar, cada refit passa por um portão que pode rejeitá-lo e manter o modelo anterior (`scripts/operational_d1.py:847-866` (`refit_artifact`)). O backtest repete o treino mês a mês (`walk-forward`: caminhar para a frente): cada mês de teste é previsto por um modelo treinado só com o que veio antes (`scripts/operational_d1.py:941-953` (`walk_forward`)). Ele imita o ritmo da produção, mas não o portão: no backtest todo refit entra, sem a chance de ser rejeitado.

**Dois períodos.** O **desenvolvimento** (2025-01-01 a 2026-10-12) é a janela em que as ideias foram criadas e ajustadas. Como foi olhada muitas vezes, ela só **descreve**. O **holdout prospectivo** (a partir de 2026-10-13) é feito de previsões gravadas na hora da emissão, antes de o resultado existir, e nunca mais editadas (`config/eval_protocol.toml:34-44` (`holdout.prospective`)): só ele pode promover um modelo (tema da sessão 9). O protocolo foi congelado em 2026-10-17 (`config/eval_protocol.toml:11` (`frozen_on`)), quatro dias depois do início; o que protege o holdout é o arquivo travado na emissão, não a data do congelamento.

**Skill score.** **Skill** é o ganho percentual do modelo sobre uma referência: `1 - RMSE(modelo) / RMSE(referência)`. Vale 0 se empata, é positivo se o modelo erra menos e negativo se erra mais. O **RMSE** é a raiz da média dos erros ao quadrado. As referências do projeto:

- **persistência:** "amanhã será como ontem": a geração da mesma hora em D-1, o último dia medido inteiro na hora da emissão, 48 h antes do alvo (`src/data/operational.py:8` (`same_hour_d1`); `src/models/d1.py:8` (`same_hour_d1`));
- **a previsão do ONS** (`val_previsao`): ela sai por volta das 19h, cerca de 6 horas depois da emissão das 13h do projeto, então nessa comparação o ONS sabe mais (`scripts/ons_compare.py:4-6` (`programacao_x_previsao`));
- o protocolo ainda lista a climatologia por hora e mês e o NWP cru como referências descritivas (`config/eval_protocol.toml:99` (`baselines`)).

**Bootstrap em blocos.** Um skill medido em 30 dias é um número só, e outros 30 dias dariam outro. O **bootstrap** estima essa incerteza sorteando, com reposição, pedaços dos próprios dados e recalculando o skill muitas vezes; os valores que sobram entre o percentil 2,5 e o 97,5 formam o intervalo de 95 % (o **percentil** é o valor abaixo do qual fica certa fração dos sorteios). Se sorteássemos dias soltos, trataríamos dias vizinhos como independentes e o intervalo sairia estreito demais. Por isso se sorteiam **blocos** de 7 dias seguidos: a correlação entre vizinhos fica dentro do bloco (`src/models/d1.py:537-540` (`block_days`)).

**O que o intervalo quer dizer.** "95 %" é uma promessa sobre o método, não sobre este intervalo: se o teste fosse repetido em muitas janelas do mesmo tipo, o intervalo cobriria o skill verdadeiro em cerca de 95 % delas. Não quer dizer "há 95 % de chance de o skill verdadeiro estar aqui". E ele só mede a sorte do tempo dentro da janela: não cobre uma mudança de regime depois da janela, um modelo escolhido como o melhor de muitos, nem um defeito do próprio método.

**Uma ressalva honesta.** Uma simulação feita antes do pré-registro H148, com um processo de erro gaussiano inventado e não com dados reais, mostrou esse intervalo cobrindo menos do que promete em janelas curtas. O estudo H148 em si ainda não rodou. Veja a seção 6.

## 4. Exemplo resolvido à mão

Números de brinquedo: 4 dias, 1 hora por dia. Verdade `y`, modelo `pred`, referência `ref`.

| dia | y | pred | ref | erro² modelo | erro² ref |
|---|---|---|---|---|---|
| d1 | 10 | 11 | 14 | 1 | 16 |
| d2 | 20 | 18 | 16 | 4 | 16 |
| d3 | 30 | 33 | 36 | 9 | 36 |
| d4 | 40 | 39 | 34 | 1 | 36 |

1. Soma dos erros² do modelo: 1 + 4 + 9 + 1 = 15. Média: 3,75. RMSE: √3,75 = 1,936.
2. Soma dos erros² da referência: 16 + 16 + 36 + 36 = 104. Média: 26. RMSE: √26 = 5,099.
3. Skill: 1 - 1,936 / 5,099 = 1 - √(15/104) = 1 - 0,3798 = **0,6202** (o modelo erra 62 % menos).
4. Bootstrap em blocos. Com 4 dias, o código usa blocos de largura min(7, 4 // 2) = 2 (a largura é limitada à metade dos dias, `width` na linha 552). Cada sorteio cola 2 blocos de 2 dias; cada bloco começa na posição 0, 1 ou 2 (posição 0 = d1), então há 3 × 3 = 9 sorteios possíveis.
   - início (0, 0): dias d1, d2, d1, d2. Erro² do modelo 10, da referência 64. Skill 1 - √(10/64) = 0,605.
   - início (1, 1): dias d2, d3, d2, d3. Modelo 26, referência 104. Skill 1 - √(26/104) = 1 - 0,5 = 0,500.
   - início (2, 2): dias d3, d4, d3, d4. Modelo 20, referência 144. Skill 1 - √(20/144) = **0,6273**.
5. Os 9 sorteios ficam entre 0,500 e 0,6273. Cada extremo sai em 1 de cada 9 sorteios (cerca de 11 %), mais que os 2,5 % de cada ponta, então com muitos sorteios o percentil 2,5 cai exatamente em 0,500 e o 97,5 exatamente em 0,6273. Com 4 dias o intervalo é só ilustração: poucos dias, poucas combinações.

## 5. Confira com o código do projeto

```python
import numpy as np
import pandas as pd
from data.operational import obs_cutoff
from evaluation.metrics import rmse
from models.d1 import block_bootstrap_skill

y = np.array([10.0, 20.0, 30.0, 40.0])
pred = np.array([11.0, 18.0, 33.0, 39.0])
ref = np.array([14.0, 16.0, 36.0, 34.0])
days = np.array(["d1", "d2", "d3", "d4"])  # one hour per day, labels sort in time

point, low, high = block_bootstrap_skill(y, pred, ref, days, n_boot=200, seed=0)
assert abs(point - (1 - np.sqrt(15 / 104))) < 1e-12  # step 3 by hand: 0.6202
assert abs(rmse(y, pred) - np.sqrt(3.75)) < 1e-12 and abs(rmse(y, ref) - np.sqrt(26)) < 1e-12  # steps 1-2 by hand
assert abs(low - 0.5) < 1e-9  # step 4: the worst draw, (1, 1)
assert abs(high - (1 - np.sqrt(20 / 144))) < 1e-9  # the best draw, (2, 2): 0.6273

# the time rule: issue day 2026-11-10 may only use observations up to 2026-11-09 23:00
cut = obs_cutoff(pd.Timestamp("2026-11-10"))
assert (cut.day, cut.hour) == (9, 23)
print("ok")
```

Isso prova duas coisas: a função do projeto devolve as RMSE e o skill que você calculou à mão (passos 1 a 3), e os extremos do intervalo são os sorteios que você enumerou. A última linha prova que o corte do dado de observação é "ontem às 23h".

## 6. No projeto de verdade

- **Desenvolvimento não promove.** A janela `2025-01-01` a `2026-10-12` está marcada `status = "seen"` e `usable_for_promotion = false`, com a nota "reused across 6-7 promotion studies" (`config/eval_protocol.toml:27-33` (`holdout.development`)). O prospectivo começa em `2026-10-13` e exige `min_days = 90` (`config/eval_protocol.toml:39-48` (`min_days`)).
- **O IC do site.** O placar prospectivo calcula o skill contra a persistência em janelas de 30 e 90 dias, com `N_BOOT = 1000` sorteios (`src/evaluation/prospective.py:97-104` (`windows`); `src/evaluation/prospective.py:31` (`N_BOOT`)).
- **O IC pode ter limite.** O pré-registro H148 parte de uma tabela já vista antes dele: uma simulação com erros gaussianos (semente 12345, `n_boot = 400`, não os 1000 de produção) em que o intervalo "95 %" de blocos de 7 dias cobriu **0,595** em 14 dias, **0,829** em 30 e **0,913** em 90 (3.000 réplicas cada) e 0,948 em 285 (`docs/results/bootstrap_ci_coverage.md:35-44` (`0,595`)). O estudo em si ainda não rodou: a seção de resultado diz "Ainda não rodado" (`docs/results/bootstrap_ci_coverage.md:93` (`Ainda não rodado`)). Esses números mostram que a subcobertura acontece num processo simulado; não medem a cobertura do IC nos dados reais do projeto.
- **Duas funções com o mesmo nome.** `evaluation.significance.block_bootstrap_skill` usa a razão das médias das perdas; a de `models.d1` usa a razão das RMSE (`src/models/d1.py:542-544` (`ratio of means`)). O nome é igual, o skill é outro.

## 7. Perguntas de entrevista

**P1.** Por que um k-fold aleatório dá uma nota otimista em previsão de geração?
**Resposta curta:** Dias vizinhos têm tempo parecido. Com o sorteio, o modelo treina em dias que cercam o dia de teste e acerta por vizinhança, algo impossível em produção, onde o futuro não existe. Treinar no passado e testar no futuro (walk-forward) remove esse atalho.

**P2.** O que significa um skill de 0,25 contra a persistência, e por que um intervalo de confiança importa para lê-lo?
**Resposta curta:** O modelo tem 25 % menos RMSE que a persistência. Mas esse valor muda de janela para janela com a sorte do tempo; o intervalo mostra quanto. Se ele inclui 0, não dá para dizer que o modelo é melhor que a referência.

**P3.** Por que o bootstrap sorteia blocos de 7 dias e não dias soltos, e qual é o limite do método?
**Resposta curta:** Erros de dias seguidos são correlacionados, e sortear dias soltos subestima a incerteza; blocos mantêm essa correlação dentro de cada pedaço. O limite: a correlação que atravessa a borda do bloco se perde, e com poucos dias há poucos blocos independentes. Numa simulação gaussiana que motivou o pré-registro H148 (o estudo ainda não rodou), o IC "95 %" cobriu só 0,595 em 14 dias.

## 8. O que você decidiu aqui

1. Por que a janela 2025-01 a 2026-10 só descreve e a de 2026-10-13 em diante é que promove? O que se perderia se a primeira também pudesse promover? Onde está registrado: `config/eval_protocol.toml:27-33` (`holdout.development`) e a seção "Política do período de desenvolvimento" em `docs/results/hypothesis_ledger.md:70` (`Política do período de desenvolvimento`).
2. Você defenderia blocos de 7 dias? O que mudaria com 3 ou com 14? Onde está registrado: `src/models/d1.py:531-540` (`block_days`), o default e o motivo (erros autocorrelacionados de um dia para o outro), e a tabela de simulação com blocos de 7, 3 e 1 dia em `docs/results/bootstrap_ci_coverage.md:37-45` (`bloco 3`), que o pré-registro H148 usa como ponto de partida.
3. A persistência é uma boa régua para uma previsão de D+1? Por que o projeto cita também a **referência forte** (uma regressão quantílica linear por hora, com as mesmas variáveis e o mesmo treino mensal), e o que muda na leitura da comparação com o ONS sabendo a hora em que cada previsão sai? Onde está registrado: `docs/results/hypothesis_ledger.md:96` (`Referência do que se compara`), `docs/results/strong_baseline.md`, seção "Por que existe", e `scripts/ons_compare.py:4-6` (`programacao_x_previsao`).
4. Você defenderia refazer o modelo uma vez por mês? O que mudaria com refit semanal ou diário? Onde está registrado: `scripts/operational_d1.py:79` (`monthly refit`) e `scripts/operational_d1.py:11-12` (`monthly-refit walk-forward`).
