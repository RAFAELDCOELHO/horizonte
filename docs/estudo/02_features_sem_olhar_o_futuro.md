# Sessão 2: Features sem olhar o futuro

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** o que são features, o que é vazamento (olhar o futuro sem querer) e como o código do projeto garante que a previsão de amanhã só usa o que já se sabia às 13h de hoje. **Antes:** sessão 1 (o que é D+1, o ONS e a hora da emissão). A lista de entradas do modelo, sem jargão, está em [`COMO_FUNCIONA.md`](../COMO_FUNCIONA.md), seção 3; esta sessão não a repete.

## 1. A ideia em uma frase

Uma feature só pode entrar no modelo se o seu valor já existia no instante em que a previsão foi emitida; qualquer valor que só apareceu depois é vazamento e faz o teste parecer melhor do que a vida real.

## 2. Onde isso mora no código

- `src/data/operational.py:91` (`obs_cutoff`): o relógio da regra. Para o dia de emissão D, a observação mais nova permitida é D-1 às 23h (`issue_time`, na linha 86, é D às 13h).
- `src/data/operational.py:198` (`_daily_features`): calcula `last_obs` (a última hora medida), `mean_24h`, `kt_d1` (a soma da geração de D-1 dividida pela soma da radiação que um céu limpo daria em D-1: quanto mais limpo foi o céu de ontem, maior) e `scale` (o maior valor dos últimos 365 dias, que acompanha o tamanho do parque) olhando só até o corte.
- `src/data/operational.py:346` (`build_d1_frame`): monta uma linha por (dia de emissão, hora-alvo de D+1), incluindo `same_hour_d1` e `same_hour_d7`; é o que o modelo lê em `src/models/d1.py:1` (`build_d1_frame`).
- `src/data/operational.py:474` (`assert_point_in_time`): o portão que dá erro (`LeakageError`) se alguma feature usou dado que não existia na emissão.
- `src/data/sources/open_meteo.py:157` (`select_version`): escolhe, para cada hora-alvo, a **rodada** de previsão do tempo mais nova que já estava disponível na emissão. Uma rodada é uma execução do modelo do tempo; começa a cada 6 h e prevê os dias seguintes (`src/data/sources/open_meteo.py:95` (`RUN_CYCLE_HOURS`)).
- `tests/data/test_operational.py:153` (`test_features_invariant_to_future_data`): o teste que troca o futuro por lixo e exige que as features não mudem.

## 3. A intuição

**Feature** é uma entrada do modelo: um número que ele lê para chutar o **alvo** (`y`, a geração da hora a prever). Exemplos do projeto: a previsão do tempo de amanhã, a geração da mesma hora de ontem, a hora do dia, o feriado.

**Vazamento** (em inglês *leakage* ou *look-ahead*) é uma feature que carrega informação do futuro em relação ao momento da decisão. Um exemplo claro: para prever a hora 15h de amanhã, usar a "média de geração de amanhã". Ela contém a resposta; o modelo "acerta" no teste e é inútil na vida real. Um exemplo sutil, que o projeto enfrenta de verdade: usar a "geração de 24 horas antes do alvo". Parece inocente, mas a previsão de 15h de amanhã é emitida às 13h de hoje, e 24 horas antes de amanhã 15h é hoje 15h, que ainda não aconteceu.

Para evitar isso, o projeto fixa duas horas:

- **Instante de emissão**: D às 13h (sessão 1; `src/data/operational.py:51` (`ISSUE_HOUR`)).
- **Corte de observação** (*cutoff*): D-1 às 23h. É a hora medida mais nova que o ONS já publicou quando a previsão sai (`src/data/operational.py:1-12` (`Measured latency`)). Atenção ao nome: nesta sessão, "corte" é esse limite no tempo, e não o corte de geração (*curtailment*) da sessão 1.

As horas de 00h a 12h de D já aconteceram às 13h, mas o ONS só as publica no dia seguinte, por volta das 12h07 (`src/data/sources/ons_curtailment.py:19-22` (`geracao_usina_2`)); por isso também ficam de fora. Tudo o que mede a usina tem de ter data até o corte. O que não é medida, como o calendário ou a posição do sol, é conhecido com anos de antecedência e não vaza.

**Defasagem** (*lag*) é pegar um valor do passado a uma distância fixa. O ponto que mais confunde: o "ontem" do projeto é ontem em relação ao dia de emissão D, ou seja, D-1. O alvo está em D+1. Então "a mesma hora de ontem" (`same_hour_d1`) está **48 horas** antes do alvo, e "a mesma hora de 7 dias atrás" (`same_hour_d7`) está 8 dias (192 horas) antes. Uma defasagem de 24 horas, que seria segura em outros problemas, é proibida aqui.

**Média móvel** (*rolling mean*) é a média de uma janela de horas que anda no tempo. `mean_24h` é a média das 24 horas de D-1 (00h a 23h), a janela que termina exatamente no corte. Se faltar uma hora dessas 24, o resultado é "sem valor" (NaN), em vez de uma média torta (`src/data/operational.py:203` (`min_periods`)).

Duas escolhas de estilo valem notar. O construtor D+1 não usa `.shift()`: ele busca o valor na hora exata, por índice (`src/data/operational.py:170` (`_at`)), e uma hora ausente vira NaN, nunca um vizinho. E toda feature guarda sua **proveniência**: a data do dado mais novo que ela leu. O portão confere essas datas contra o corte; a previsão do tempo é conferida contra a hora de emissão. Cada feature é rastreável, não só testada por amostra.

Em resumo, são três camadas de defesa: construir só com dado até o corte (`scripts/forecast_daily.py:356` (`obs_cutoff`) descarta tudo depois dele antes de montar as features); conferir a proveniência (`assert_point_in_time`); e testar de fora, trocando o futuro por lixo. A terceira camada existe porque o portão só confere as datas que o próprio construtor escreve; se o construtor errasse uma data, o portão não perceberia, mas o teste do lixo sim.

Um problema vizinho do vazamento é a **diferença entre treino e produção** (*train/serve skew*): a feature calculada ao vivo sai diferente da que o modelo viu no treino, mesmo sem olhar o futuro. No projeto, a previsão do tempo do treino vem de um arquivo histórico da Open-Meteo, e a da emissão, de outro serviço dela (`src/data/sources/open_meteo.py:73-75` (`SINGLE_RUNS_URL`)); se os dois discordassem, o modelo teria aprendido com uma régua e seria usado com outra. A seção 6 mostra o guarda contra isso.

Como o teste no passado respeita o tempo ao dividir treino e teste é assunto da sessão 7.

## 4. Exemplo resolvido à mão

**Números de brinquedo.** A geração de uma usina vale, a cada hora, o número de horas passadas desde 1º de janeiro de 2026 às 00h. Assim, 1º de janeiro 00h vale 0, 1º de janeiro 01h vale 1, e 9 de janeiro 07h vale 8 × 24 + 7 = 199. Todo valor se calcula de cabeça.

Emissão no dia **D = 10 de janeiro** às 13h, prevendo a **hora 07h de 11 de janeiro** (D+1).

1. O corte é D-1 às 23h: 9 de janeiro 23h.
2. `last_obs` é o valor no corte: 8 × 24 + 23 = **215**.
3. `same_hour_d1` é D-1 às 07h, 9 de janeiro 07h: 8 × 24 + 7 = **199**. Está 48 h antes do alvo (11 de janeiro 07h).
4. `same_hour_d7` é D-7 às 07h, 3 de janeiro 07h: 2 × 24 + 7 = **55**.
5. `mean_24h` é a média de 9 de janeiro 00h a 23h, os valores de 192 a 215. Como a série cresce de 1 em 1, a média é (192 + 215) / 2 = **203,5**.
6. O alvo (`y`) seria 11 de janeiro 07h: 10 × 24 + 7 = 247. Ele fica fora das features.
7. Teste das defasagens: para o alvo de 11 de janeiro 23h, 48 h antes é 9 de janeiro 23h, igual ao corte: **permitido**. 24 h antes é 10 de janeiro 23h, depois do corte: **proibido**.
8. Prova por veneno: troque todos os valores depois de 9 de janeiro 23h por 1.000.000.000. As quatro features acima continuam 215, 199, 55 e 203,5.

**Resposta: `last_obs` = 215, `same_hour_d1` = 199, `same_hour_d7` = 55, `mean_24h` = 203,5; defasagem de 48 h é legal e a de 24 h não é.**

## 5. Confira com o código do projeto

Primeiro bloco: os valores à mão e o portão do projeto.

```python
import numpy as np
import pandas as pd
from data.contracts import FORTALEZA_TZ
from data.operational import LeakageError, assert_point_in_time, build_d1_frame

idx = pd.date_range("2026-01-01 00:00", periods=12 * 24, freq="1h", tz=FORTALEZA_TZ)
gen = pd.Series(np.arange(len(idx), dtype=float), index=idx)  # valor = horas desde o início
cs = pd.Series(0.0, index=idx)
oni = pd.Series(0.0, index=pd.date_range("2025-01-31", "2026-01-31", freq="ME"))
day = pd.DatetimeIndex([pd.Timestamp("2026-01-10")])
frame, prov = build_d1_frame(gen, day, clearsky=cs, oni=oni)

row = frame[frame["hour"] == 7].iloc[0]
assert row["target_time"] == pd.Timestamp("2026-01-11 07:00", tz=FORTALEZA_TZ)
assert (row["same_hour_d1"], row["same_hour_d7"]) == (199, 55)
assert (row["last_obs"], row["mean_24h"]) == (215, 203.5)
assert_point_in_time(frame, prov)  # o portão do projeto passa

assert_point_in_time(frame.assign(y_lag_48h=0.0), prov)  # 48 h antes de D+1 cabe no corte
try:
    assert_point_in_time(frame.assign(y_lag_24h=0.0), prov)  # toda hora de D+1 leria o dia D
except LeakageError:
    print("ok")
else:
    raise AssertionError("y_lag_24h should be refused")
```

Segundo bloco: o futuro virou lixo e as features não mudaram. O segundo caso envenena a hora do próprio corte e mostra que o teste tem dentes: aí as features mudam.

```python
import numpy as np
import pandas as pd
from data.contracts import FORTALEZA_TZ
from data.operational import build_d1_frame, obs_cutoff

idx = pd.date_range("2026-01-01 00:00", periods=12 * 24, freq="1h", tz=FORTALEZA_TZ)
gen = pd.Series(np.arange(len(idx), dtype=float), index=idx)  # valor = horas desde o início
cs = pd.Series(0.0, index=idx)
oni = pd.Series(0.0, index=pd.date_range("2025-01-31", "2026-01-31", freq="ME"))
day = pd.DatetimeIndex([pd.Timestamp("2026-01-10")])

def features(series: pd.Series) -> pd.DataFrame:
    frame, _ = build_d1_frame(series, day, clearsky=cs, oni=oni)
    return frame.drop(columns="y")  # y é o rótulo: pode estar no futuro

cutoff = obs_cutoff(day[0])
assert cutoff == pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ)  # a resposta à mão
base = features(gen)
for first_bad, must_match in ((cutoff + pd.Timedelta(hours=1), True), (cutoff, False)):
    poisoned = gen.copy()
    poisoned[poisoned.index >= first_bad] = 1e9  # lixo a partir desta hora
    assert base.equals(features(poisoned)) == must_match
print("ok")
```

Isso prova, com as funções reais `build_d1_frame`, `assert_point_in_time` e `obs_cutoff`, que as quatro features da conta à mão saem iguais, que o corte é 9 de janeiro 23h, que o futuro não influencia nenhuma feature, e que o portão aceita 48 h de defasagem e recusa 24 h.

## 6. No projeto de verdade

- **O relógio é medido, não suposto.** Em outubro de 2026, às 12h40 de D, a hora mais nova do ONS era D-1 23h; daí o corte e a emissão às 13h (`src/data/operational.py:3-5` (`Measured latency`); `src/data/operational.py:51` (`ISSUE_HOUR`)).
- **A previsão do tempo também tem relógio.** A **versão** k de uma hora-alvo é a rodada que começou k dias antes dela, arredondada para o ciclo de 6 h (`src/data/sources/open_meteo.py:144-149` (`run_init_utc`)). Uma rodada só pode ser usada 8 horas depois de começar; o atraso medido em 14/10/2026 foi de 4,7 a 7,4 h, conforme o modelo (`src/data/sources/open_meteo.py:96-101` (`NWP_AVAILABILITY_DELAY`)). Com a emissão às 13h, as horas de 00h a 08h do dia-alvo usam a versão 1 e as de 09h a 23h a versão 2, uma rodada mais antiga (`src/data/sources/open_meteo.py:157-175` (`select_version`)). Se a rodada escolhida tiver um buraco numa hora, entra a anterior, que saiu antes e por isso não vaza; nada é preenchido (`src/data/operational.py:323-326` (`hole`)). O log `data/forecasts/D+1_2026-11-20.parquet` mostra isso: a coluna `nwp_version` diz 2 nas horas 00h a 02h e 3 nas horas 21h a 23h.
- **O índice do El Niño entra com defasagem de 3 a 6 meses.** O **ONI** (*Oceanic Niño Index*) mede quanto o Pacífico tropical está mais quente ou mais frio que o normal; é o índice do El Niño e da La Niña. O modelo lê o ONI de 3, 4, 5 e 6 meses antes do mês-alvo (`src/data/features.py:30` (`ENSO_LAG_MONTHS`)), e o índice só é dado como publicado no dia 15 do segundo mês depois do mês a que se refere, uma hipótese conservadora (`src/data/operational.py:111` (`oni_publication_date`)). O texto de `src/data/operational.py:13-14` (`ONI`) registra um caso real: o índice centrado em agosto saiu em 3 de outubro de 2026.
- **Os guardas ficam em testes.** `tests/data/test_operational.py:142` (`test_no_observation_or_enso_feature_after_cutoff`) confere a proveniência de cada feature; `:153` troca o futuro por `1e9`; `:165` (`test_gate_raises_on_tampered_provenance`) adultera a proveniência e exige o erro. Há ainda um teste de rede que compara a previsão do tempo "ao vivo" com a do treino (`tests/data/test_train_serve_skew.py:247` (`test_live_single_runs_match_backtest_previous_runs`)). O fluxo diário o roda antes de emitir e só bloqueia a emissão se o teste acusar diferença de verdade; uma falha de rede não bloqueia (`.github/workflows/forecast-daily.yml:156-165`).
- **Um limite que o projeto assume.** O ONS regrava os arquivos mensais de corte quando reprocessa meses antigos; um teste no passado vê a versão consolidada, e a emissão ao vivo vê a primeira publicação. É um pequeno vazamento, e também uma diferença entre treino e produção, que não dá para remover sem as versões antigas (`src/data/sources/ons_curtailment.py:26-31` (`consolidated`)). Ele pesa em quem lê esses arquivos, como o risco de corte (`src/models/curtailment_risk.py:35` (`assert_curtailment_point_in_time`)). A geração também tem horas recentes revisadas (`src/data/operational.py:464-467` (`merge_hourly`)). Por isso o projeto passou a guardar a primeira cópia publicada de cada dia, para medir essa diferença.

## 7. Perguntas de entrevista

**P1.** O que é vazamento e por que ele faz o modelo parecer bom no teste e ruim na vida real?
**Resposta curta:** Vazamento é uma feature que usa informação que não existiria na hora da decisão. No teste no passado o dado "futuro" está na tabela, então o modelo se apoia nele e o erro parece pequeno. Ao vivo esse dado não existe e o desempenho cai.

**P2.** Por que "a mesma hora de ontem" é uma defasagem de 48 horas, e não de 24, no produto D+1?
**Resposta curta:** A previsão é emitida no dia D para o dia D+1, e o "ontem" é contado a partir de D, ou seja, D-1. Entre D-1 e D+1 há 48 horas. Uma defasagem de 24 horas cairia em D, e às 13h o ONS ainda não publicou nenhuma hora de D (e parte delas nem aconteceu).

**P3.** Como o projeto mostra, em vez de apenas afirmar, que uma feature não olha o futuro?
**Resposta curta:** Cada feature registra a data do dado mais novo que usou, e um portão falha se alguma passar do corte; outro teste adultera uma dessas datas e exige o erro, para provar que o portão não aprova tudo. Além disso, um teste troca todo o dado depois do corte por um valor absurdo e exige features idênticas. Esse último não depende das datas que o código declara, então pegaria também um erro nelas.

## 8. O que você decidiu aqui

1. A previsão sai às 13h, e a previsão do ONS só chega às 19h, com informação a mais. Você defenderia esperar até as 19h para emitir? O que ganha e o que perde?
   Onde está registrado: `src/data/operational.py:1-12` (`Measured latency`) e [`COMO_FUNCIONA.md`](../COMO_FUNCIONA.md), seção 7 (a atualização da noite).
2. `last_obs` vira NaN se a última leitura tiver mais de 48 horas. Você defenderia 48 horas? O que mudaria com 24 horas, ou sem limite?
   Onde está registrado: `src/data/operational.py:55-57` (`LAST_OBS_MAX_AGE`).
3. Se faltar uma hora de D-1, `mean_24h` e `kt_d1` ficam sem valor em vez de usar as horas que existem. Qual é o risco de preencher? Qual é o custo de deixar sem valor?
   Onde está registrado: `src/data/operational.py:203` (`min_periods`) e `tests/data/test_operational.py:259` (`test_daily_aggregates_are_nan_when_d_minus_1_has_gaps`).
4. O El Niño entra com defasagem de 3 a 6 meses. Você defenderia esse intervalo? O que mudaria com defasagens de 1 a 2 meses?
   Onde está registrado: `src/data/features.py:30` (`ENSO_LAG_MONTHS`), a seção "Regras de Domínio" de `CLAUDE.md`, `src/data/operational.py:13-16` (`ONI`) e `tests/data/test_operational.py:173` (`test_enso_lag_2_would_be_unpublished_early_in_month`).
