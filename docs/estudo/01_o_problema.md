# Sessão 1: O problema

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** o que o Horizonte prevê, de onde vem o número "real" que ele tenta acertar, e por que a geração medida pelo ONS nem sempre é o que o vento ou o sol permitiriam. **Antes:** nada. Se quiser a versão sem jargão do sistema inteiro, leia antes [`COMO_FUNCIONA.md`](../COMO_FUNCIONA.md); esta sessão não repete aquele texto.

## 1. A ideia em uma frase

Todo dia o sistema diz, hora a hora, quanta energia eólica e solar o Nordeste e duas usinas (Cacimbas e Malhadinha) vão gerar amanhã, e o que ele chama de "gerar" é o que o ONS mede, que pode ser menos do que o vento ou o sol permitiriam.

## 2. Onde isso mora no código

- `config/plants.toml:73-83` (`capacity_mw`): o cadastro da Cacimbas (id, tipo, estado, coordenadas, capacidade); a Malhadinha vem logo abaixo, a partir da linha 92.
- `src/data/plants.py:120` (`load_plants`): lê esse arquivo e valida cada usina (capacidade positiva, coordenadas dentro do Brasil, nome que casa com o ONS).
- `src/data/sources/ons_curtailment.py:172` (`read_month`): lê o arquivo mensal de **corte** do ONS e devolve, a cada meia hora, `gen_mw` (medido) e `cut_mw` (cortado).
- `src/data/sources/ons_curtailment.py:203` (`hourly_curtailment`): junta as usinas, tira a média por hora e calcula o potencial e a fração de corte. É a função que a sessão usa como oráculo.
- `src/data/sources/ons.py:441` (`prog_prev_hourly`): lê a previsão que o próprio ONS publica para cada usina.
- `src/data/operational.py:51` (`ISSUE_HOUR`): a hora da emissão (13h); `scripts/forecast_daily.py:1084` (`main`) é o comando diário que emite a previsão do Nordeste; as duas usinas saem de `scripts/forecast_plants.py`, no mesmo fluxo diário.

## 3. A intuição

**Previsão D+1** é a previsão feita no dia D para o dia seguinte (D+1), de 00h a 23h. Cada hora do dia seguinte é um alvo. A previsão sai por volta das 13h de D, então as horas-alvo ficam de 11 a 34 horas à frente (00h de D+1 é 11 h depois das 13h; 23h de D+1 é 34 h depois). Contada a partir da última hora medida (D-1 às 23h, sessão 2), a distância vai de 25 a 48 h; é esse o número que o log grava na coluna `horizon_h` (`src/data/operational.py:3-5` (`target ages`)).

**MW (megawatt)** mede potência, ou seja, a energia por unidade de tempo. Uma hora de 48 MW gera 48 MWh. A **capacidade instalada** é a potência máxima que a usina consegue entregar: a Cacimbas tem 86,1 MW (`config/plants.toml:83` (`capacity_mw`)).

**ONS** é o Operador Nacional do Sistema Elétrico, quem coordena em tempo real as usinas e a rede de transmissão do país. Ele publica dados abertos que o projeto usa de três formas:

1. **Geração medida**: quantos MW as usinas entregaram, de fato, hora a hora. Para o Nordeste inteiro, `src/data/sources/ons.py:183` (`to_hourly_generation`) soma as usinas de cada tipo (eólica, solar). É o "gabarito" que a previsão tenta acertar.
2. **Corte** (em inglês *curtailment* ou *constrained-off*): a energia que a usina poderia ter entregue e o ONS mandou não entregar. O arquivo registra três motivos: energético (ENE: sobra geração para a carga e o intercâmbio do subsistema), confiabilidade elétrica (CNF) e indisponibilidade externa (REL) (`src/data/sources/ons_curtailment.py:13-15` (`cod_razaorestricao`); `docs/results/cacimbas_cut_drivers.md:10`). O arquivo traz, a cada meia hora, os MW "não gerados". O ONS calcula esse número como uma geração de referência (uma estimativa) menos a verificada (`src/data/sources/ons_curtailment.py:64-67` (`GNRa`)).
3. **A previsão do próprio ONS**, publicada por volta das 19h da véspera. Serve de comparação. Ela também alimentou a atualização da noite ([`COMO_FUNCIONA.md`](../COMO_FUNCIONA.md), seção 7), emitida a partir de 20/10/2026 e parada em 23/11/2026 (`config/night_blend.toml:44` (`stop`); linha H68 de `docs/results/hypothesis_ledger.md`).

Agora o ponto central. Imagine uma torneira. O vento (ou o sol) é a água disponível; a usina é a torneira; o ONS pode fechar um pouco a torneira quando a caixa d'água (a rede) está cheia. O que o medidor mostra é a água que passou. Então:

- **Geração potencial** = geração medida + corte. É uma estimativa do que o vento ou o sol teriam dado sem a ordem do ONS (estimativa porque o corte também é estimado).
- **Fração de corte** = corte dividido pelo potencial. Fração 0,2 quer dizer que 20 % do que era possível foi cortado.

Por que isso importa? Em dia de corte, o dado diz "vento forte, mas a usina gerou pouco", e um modelo que só olha a geração medida pode se confundir. O erro dessa hora não é culpa da meteorologia. O projeto trata o corte como assunto à parte: um modelo próprio de **risco de corte** por usina, em que "corte relevante" é mais de 5 % da energia potencial do dia (`src/models/curtailment_risk.py:38` (`THRESHOLD_FRAC`)).

Por fim, **por que uma faixa e não um número só?** O vento de amanhã é incerto. Um número único finge uma certeza que não existe e não diz o que fazer com o risco: quem planeja precisa saber o "pior razoável" e o "melhor razoável". Por isso o sistema devolve três valores por hora, chamados **quantis**:

- **q50** (a **mediana**): o valor do meio. Se a previsão for honesta, ao longo de muitas horas a geração real fica abaixo dele em metade delas e acima na outra metade. Não é "o valor mais provável": numa distribuição torta, como a do vento, o mais provável pode ser outro.
- **q10** e **q90**: as bordas. A geração deve ficar abaixo do q10 em 10 % das horas e abaixo do q90 em 90 %; logo, entre os dois em 80 % das horas (faixa de 80 %).

Como o modelo aprende esses quantis é assunto das sessões 3 e 4; como medir se a faixa é honesta, das sessões 5 e 6. Aqui basta saber que a escolha de 10 %, 50 % e 90 % está em `src/models/d1.py:48` (`QUANTILES`).

## 4. Exemplo resolvido à mão

**Números de brinquedo.** Duas usinas, A e B, no mesmo conjunto. O arquivo do ONS traz uma linha por usina e por meia hora (MW). Queremos a hora 00h.

| Meia hora | Usina | Gerou (MW) | Cortado (MW) |
|---|---|---|---|
| 00:00 | A | 30 | 10 |
| 00:00 | B | 20 | 0 |
| 00:30 | A | 26 | 14 |
| 00:30 | B | 20 | 0 |
| 01:00 | A | 40 | 0 |
| 01:00 | B | 10 | 0 |

1. Some as usinas em cada meia hora. Às 00:00: gerou 30 + 20 = 50, cortou 10 + 0 = 10. Às 00:30: gerou 26 + 20 = 46, cortou 14 + 0 = 14.
2. Tire a média das duas meias horas (MW é uma taxa; somar duas meias horas dobraria o valor, ver `docs/data-contracts.md:79`). Geração: (50 + 46) / 2 = 48. Corte: (10 + 14) / 2 = 12.
3. Potencial = 48 + 12 = 60 MW.
4. Fração de corte = 12 / 60 = 0,2.
5. A hora 01h só tem uma meia hora (01:00). O projeto descarta horas incompletas, então ela some do resultado.
6. Um segundo fato, agora real e não de brinquedo: a capacidade da Cacimbas é a soma de cinco parques, 23,1 + 14,7 + 10,5 + 21,0 + 16,8 = 86,1 MW (a conta está no comentário de `config/plants.toml:68-70`).

**Resposta: na hora 00h o potencial foi de 60 MW, a geração medida de 48 MW e o corte de 12 MW (fração 0,2). A hora 01h é descartada. A capacidade da Cacimbas é 86,1 MW.**

Repare no que seria o erro: tratar os 48 MW como "o que o vento deu". O vento deu 60; o ONS segurou 12.

## 5. Confira com o código do projeto

```python
import pandas as pd
from data.contracts import FORTALEZA_TZ
from data.plants import load_plants
from data.sources.ons_curtailment import hourly_curtailment

rows = [  # (meia hora, gerou MW, cortou MW): usina A, usina B, ...
    ("2026-01-01 00:00", 30, 10), ("2026-01-01 00:00", 20, 0),
    ("2026-01-01 00:30", 26, 14), ("2026-01-01 00:30", 20, 0),
    ("2026-01-01 01:00", 40, 0), ("2026-01-01 01:00", 10, 0),
]
half = pd.DataFrame(rows, columns=["timestamp", "gen_mw", "cut_mw"])
half["timestamp"] = pd.to_datetime(half["timestamp"]).dt.tz_localize(FORTALEZA_TZ)
out = hourly_curtailment(half)
assert len(out) == 1  # a hora 01h tinha uma só meia hora: descartada
h = out.iloc[0]
assert (h.gen_mw, h.cut_mw, h.potential_mw) == (48.0, 12.0, 60.0)
assert abs(h.cut_frac - 0.2) < 1e-12

cacimbas = load_plants(ids=["cacimbas"])[0]
assert abs(cacimbas.capacity_mw - (23.1 + 14.7 + 10.5 + 21.0 + 16.8)) < 1e-9
print("ok")
```

Isso prova que `hourly_curtailment` calcula média (e não soma) das meias horas, define potencial como gerado mais cortado, descarta hora incompleta, e que a capacidade lida do cadastro é a soma feita à mão.

## 6. No projeto de verdade

- **Duas usinas, e o Nordeste todo.** Cacimbas tem 86,1 MW e Malhadinha 23,1 MW (`config/plants.toml:83` (`capacity_mw`) e `config/plants.toml:102` (`capacity_mw`)). Ambas são eólicas no Ceará (`tech = "eol"`, `uf = "CE"`). Malhadinha aparece como usina independente no ONS, por isso é prevista à parte da Cacimbas (comentário em `config/plants.toml:88-90`).
- **O corte é comum.** Na Cacimbas, em 650 dias e nas horas de 06h a 17h, o corte horário passou de 1 % da capacidade em 62,3 % das horas (qualquer corte acima de 0 MW: 65,2 %). Por motivo: ENE 47,8 %, CNF 10,3 %, REL 5,2 % (os motivos não se excluem). Fonte: `docs/results/cacimbas_cut_drivers.md`, seção "Cacimbas" (período 2025-01-01 a 2026-10-12). Esse estudo é descritivo e avisa que não prova causa.
- **Quando cada dado fica pronto.** O arquivo de corte do ONS reescreve-se uma vez por dia e, às 12h07 de D, já tem D-1 até 23h30 (`src/data/sources/ons_curtailment.py:75` (`PUBLICATION_LAG_DAYS`)). Esse horário foi medido num dia só, 13/10/2026, e o código aceita também uma defasagem de 2 dias, mais conservadora (`src/data/sources/ons_curtailment.py:19-27` (`lag_days=2`)). A previsão do ONS sai à noite, por volta das 19h (`src/data/sources/ons.py:436-437` (`prog_prev_url`)), com cerca de 630 pontos eólicos e solares do país inteiro e 48 meias horas por dia.
- **O que cada previsão do projeto carrega.** O arquivo travado `data/forecasts/D+1_2026-11-20.parquet` tem 48 linhas: 24 horas de `sol` e 24 de `eol`, cada uma com `q10`, `q50` e `q90` (leitura com pandas, colunas `tech`, `hour`, `q10`, `q50`, `q90`). O nome do arquivo é o dia da emissão (D = 20/11); as horas-alvo são de 21/11 (coluna `target_time`).
- **Um dia de verdade, sem exagerar.** Esse mesmo arquivo, para as 15h de 21/11/2026 no NE eólico, dá q10 = 5449, q50 = 8009 e q90 = 8962 MW; o ONS mediu 5362 MW (coluna `ne_eol` de `data/operational/ons_hourly.parquet`), abaixo do q10. Essa é uma das 5 horas fora da faixa: no dia inteiro, 19 das 24 horas medidas ficaram entre q10 e q90 (0,79). Um dia só não prova nada sobre a faixa de 80 %; ela vale ao longo de centenas de dias (ver [`COMO_FUNCIONA.md`](../COMO_FUNCIONA.md), seção 4).

## 7. Perguntas de entrevista

**P1.** O medidor do ONS mostra 48 MW numa hora, mas o parque poderia entregar 60 MW. Qual desses números o modelo tenta prever, e por que a diferença importa?
**Resposta curta:** O modelo é avaliado contra os 48 MW, que é o que o ONS mediu. Os 12 MW de diferença são corte, uma ordem do operador, não efeito do vento. Como o alvo é o medido, a previsão também teria de acertar o corte, que ela não conhece com antecedência; sem separar os dois, um erro de operação da rede parece erro de meteorologia.

**P2.** Por que o sistema devolve q10, q50 e q90 em vez de um único número por hora?
**Resposta curta:** O vento de amanhã é incerto, e um número só esconde essa incerteza. A mediana (q50) é o valor central, com a geração real abaixo dele em metade das vezes; q10 e q90 marcam um intervalo que deve conter a geração em cerca de 80 % das horas. Quem decide com o número (por exemplo, quanto comprar ou vender) pode ver o risco.

**P3.** Num dia, 19 das 24 horas medidas ficaram dentro da faixa de 80 %. A faixa está errada?
**Resposta curta:** Não dá para saber. Com 80 %, o esperado seriam cerca de 19 de 24 (19,2), então 19 é normal. Além disso, horas do mesmo dia são parecidas entre si, e um dia é uma amostra pequena; a cobertura só se avalia em centenas de dias.

## 8. O que você decidiu aqui

1. Por que prever o Nordeste inteiro **e** duas usinas, e por que Cacimbas e Malhadinha separadas, se ficam no mesmo complexo? Explique com suas palavras para que serve cada previsão.
   Onde está registrado: `config/plants.toml:61-66` (por que estas usinas) e `config/plants.toml:88-90` (por que a Malhadinha à parte). O motivo de prever também o agregado do NE não está escrito num lugar só; o `README.md:8` e o [`COMO_FUNCIONA.md`](../COMO_FUNCIONA.md), seção "Em uma frase", só dizem o que é previsto.
2. Uma meia hora com o campo de corte em branco entra como 0 MW de corte. Você defenderia isso? O que mudaria se o branco significasse "dado faltando"?
   Onde está registrado: `src/data/sources/ons_curtailment.py:63-74` (`CUT_BLANK_NOTE`).
3. A faixa é de 80 % (q10 a q90). Você defenderia 80 %? O que mudaria com uma faixa de 95 %?
   Onde está registrado: `src/models/d1.py:48` (`QUANTILES`) e [`COMO_FUNCIONA.md`](../COMO_FUNCIONA.md), seção 4.
4. Por que emitir às 13h, e não às 8h ou às 18h? Pense no que o ONS já publicou e no que ainda não.
   Onde está registrado: `src/data/operational.py:1-12` (`Measured latency`), `src/data/operational.py:51` (`ISSUE_HOUR`).
