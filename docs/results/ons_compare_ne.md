# Nossa previsão D+1 do NE agregado contra a previsão oficial do ONS (H61)

## Pré-registro

Escrito e congelado em 2026-10-18 **antes** de qualquer número de acurácia da nossa previsão contra o ONS no NE (a hora e o sha256 do texto desta seção estão em "Processo", no fim). O que já tinha sido olhado antes do congelamento é só **cobertura** do mapeamento e achados de estrutura dos arquivos do ONS (colunas, horário de publicação, entidades), nunca erro de previsão. Tudo vale como evidência de **desenvolvimento**: o período 2025-01..2026-10-12 é um teste com dados passados, já visto por vários estudos (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). Não promove nada. Hipótese H61 do `docs/results/hypothesis_ledger.md` (linha entregue ao Tier 1; este estudo não edita o ledger).

### Pergunta

`docs/results/ons_compare.md` compara a nossa q50 D+1 com o ONS só em duas usinas (Cacimbas, Malhadinha 1). O avaliador independente apontou que falta o número no NE agregado: sem ele, o skill do NE é só contra referências fracas (persistência, climatologia). Aqui: a q50 D+1 de produção da eólica e da solar do NE erra menos que a previsão oficial do ONS para o NE?

### Existe uma previsão oficial do ONS para o NE? (achados de estrutura, sem erro)

Há dois produtos de dados abertos, que respondem à pergunta de jeitos diferentes:

1. **`programacao_x_previsao` (PDP, fonte primária).** Por ponto de despacho (`cod_usinapdp`, ~540 por dia, o SIN inteiro), `val_previsao` e `val_programado`, 48 patamares de meia hora, desde 2024-10-01. **Não tem coluna de subsistema.** O NE tem de ser montado somando os pontos do NE.
2. **`balanco_dessem_detalhe` (DESSEM, fonte secundária).** O balanço de energia do programa do dia seguinte do ONS, **já no nível do subsistema**: `val_ger_eolica` e `val_ger_fotovoltaica` com `cod_subsistema == "NE"`, 48 patamares, desde **2025-05-23** (508 arquivos, com buracos). Também traz `val_ger_mmgd` (solar distribuída), que fica de fora de tudo aqui. O escopo da eólica e da solar do DESSEM pode não ser o do realizado que usamos (usinas despachadas); por isso é só descritivo (ver abaixo).

Horário de publicação medido em 2026-10-09 para o dia 2026-10-10 (cabeçalho `Last-Modified`): DESSEM 19:18:22 GMT = **16:18 BRT**; PDP 22:47:04 GMT = **19:47 BRT**. A nossa emissão é às 13:00 BRT: o ONS sabe mais, 3 h (DESSEM) a ~7 h (PDP) depois.

Outros conjuntos olhados e descartados para esta pergunta: `programacao_diaria` (por usina, não por ponto PDP; serve só para o mapeamento), `fator-capacidade-2` (por conjunto, hora a hora, com `val_geracaoprogramada` e `val_capacidadeinstalada`; serve para a cobertura em MW e para uma checagem de energia), `carga-energia-programada` (carga, não geração), `capacidade-geracao` e `usina_conjunto` (cadastros sem `cod_usinapdp`). Nenhum dos conjuntos olhados traz `cod_usinapdp` com subsistema.

### Mapeamento `cod_usinapdp` -> (subsistema, tecnologia)

Regra fixada aqui, aplicada por `build_mapping` em `scripts/experiments/ons_compare_ne.py`:

1. **Impressão digital.** `programacao_diaria` tem `cod_exibicaousina` (código de despacho), `id_subsistema` e `tip_geracao` (`EÓLICA`/`SOLAR`; a solar distribuída `MMGD ... Totalizada na Barra` é tirada). Em cada dia de um conjunto fixo de 11 dias (abaixo), um ponto PDP com `val_programado` não nulo é casado com as entidades cujos 48 valores de `val_geracaoprogramada` são **idênticos** (2 casas). Cada ponto fica com a entidade de mais dias de coincidência. Empate: vale a que tem o mesmo final de código (`cod[2:]`; o prefixo de 2 letras é a UF no código do despacho e outro no PDP). Empate que sobra, mas com candidatos do mesmo subsistema e tecnologia: guarda subsistema e tecnologia, sem entidade (`fingerprint_ambiguous`).
2. **Final de código (`tail`).** Ponto sem coincidência (zero nos 11 dias): fica com a única entidade eólica/solar de mesmo final de código, se for única. Medido nos pares da regra 1: o final de código coincide em 84,6 % dos 370 pares, então esta regra é a mais fraca.
3. **Sem mapeamento (`unmapped`).** O resto.

Dias de impressão digital: 2024-12-10, 2025-03-12, 2025-04-15, 2025-06-10, 2025-09-17, 2025-12-03, 2026-01-21, 2026-03-11, 2026-05-20, 2026-07-15, 2026-09-30.

Resultado do mapeamento (637 códigos PDP vistos nesses dias): 370 por impressão digital, 98 por final de código, 169 sem mapeamento (166 deles com previsão e programado zero nos 11 dias; os 3 com energia são `I5UPRJ`, `I5FRC` e `I1FERR`, juntos ~0,7 GWh por dia, ficam de fora). NE: 210 pontos eólicos e 86 solares por impressão digital; 3 eólicos e 19 solares por final de código.

**Cobertura, medida antes de qualquer acurácia (critério do portão):**

- **MW.** Capacidade instalada das entidades do NE em `fator-capacidade-2` (máximo de `val_capacidadeinstalada` no mês); uma entidade conta como coberta se algum ponto PDP mapeado para o NE aponta para o `id_ons` dela (ou `CJU_` + o código). Junho de 2025 / setembro de 2026: **eólica 30 340 / 32 295 MW, cobertura 100 % / 100 %** (141 e 139 entidades); **solar 9 326 / 11 653 MW, cobertura 100 % / 98,2 %** (44 e 55 de 57 entidades; as 2 que faltam são 207 MW).
- **Energia programada, nos 11 dias.** Soma de `val_programado` dos pontos mapeados para o NE sobre a soma de `val_geracaoprogramada` das entidades do NE em `programacao_diaria`: eólica 0,997 a 1,005; solar 1,000 a 1,038 (solar sem entidades no arquivo em alguns dos dias).

**Portão.** A comparação de uma tecnologia só é feita se a cobertura em MW, o mínimo dos dois meses, for **>= 90 %**. Hoje: eólica 100 %, solar 98,2 %: as duas passam.

Verificações a reportar depois, que **não** são critério: (a) para junho de 2025 e setembro de 2026, soma do `val_programado` mapeado contra a soma horária de `val_geracaoprogramada` do NE em `fator-capacidade-2`; (b) parcela da energia `val_previsao` do SIN em pontos sem mapeamento e parcela do NE que repousa na regra do final de código; (c) a mesma comparação só com os pontos de impressão digital (sensibilidade).

### Quantidades

- **ONS** por tecnologia = soma, sobre os pontos mapeados para o NE dessa tecnologia, de `val_previsao` (`prev`) e de `val_programado` (`prog`); hora BRT = média dos dois patamares da hora (patamar 1 = 00:00 a 00:30, o mesmo alinhamento de `ons_compare.md`, conferido ali com a geração semi-horária realizada; para o DESSEM, conferido apenas pelo perfil da solar, nulo à noite). Hora sem um dos dois patamares sai.
- **Nossa** = q50 de produção (GFS + IFS + ICON) do NE, `data/processed/operational_d1_preds_{eol,sol}_b_mnwp.parquet`, coluna `q0.5`: backtest walk-forward, emissão em D às 13:00 BRT, alvo D+1 00 a 23 h, **pontuado de 2025-01-01 a 2026-10-12**. Referência de persistência: `same_hour_d1` do mesmo arquivo (contexto, sem teste).
- **Realizado** = `data/operational/ons_hourly.parquet` (`ne_eol`, `ne_sol`, MW; o ONS despachado). Só dias com 24 horas e todas as colunas presentes (os mesmos dias e horas para todos os métodos). O `y` do cache de previsões difere um pouco do `ons_hourly` em algumas horas (revisão do ONS); vale o `ons_hourly`, como pedido.
- **Corte.** O realizado do ONS inclui o corte e o `val_programado` já traz o corte previsto. A janela "sem corte" fica com as horas em que a parcela cortada do NE (`cut_frac` de `ons_curtailment.hourly_curtailment`) é <= 1 %; hora sem dado de corte sai.

### Métricas, janelas e leitura

Para cada tecnologia (eólica, solar) e cada referência (`prev` primária, `prog` secundária):

- RMSE e MAE horários em MW, viés (nossa menos realizado, referência menos realizado).
- **Skill de RMSE** = 1 - RMSE nossa / RMSE da referência, com IC 95 % por bootstrap de blocos móveis de **7 dias**, 1000 sorteios, semente 0 (`models.d1.block_bootstrap_skill`, o mesmo de `scripts/ons_compare.py`). **Skill de MAE** = 1 - MAE nossa / MAE da referência, mesmo bootstrap sobre as médias diárias (`evaluation.significance.block_bootstrap_skill`).
- **DM-HLN** bilateral (`evaluation.significance.dm_test_by_day`, lag 7 dias) sobre a diferença diária média dos erros quadráticos, na janela "todo". **Família DESCRITIVA** de 4 testes (eólica, solar) x (`prev`, `prog`), correção de Holm com m = 4; o valor ajustado é só para leitura, **nada é promovido**.
- IC só com >= 30 dias; abaixo disso, só os números.
- **Leitura fixada** (mesma regra de `ons_compare.md`): "ganhamos" se o limite inferior do IC do skill de RMSE é > 0; "perdemos" se o limite superior é < 0; "empate" caso contrário. A leitura de cabeçalho é a de **RMSE contra `prev`, janela "todo"**, por tecnologia. As demais (contra `prog`, MAE, 2025, 2026, últimos 90 dias, sem corte) são descritivas.
- Janelas: "todo" (2025-01-01 a 2026-10-12), 2025, 2026, últimos 90 dias e "sem corte".
- **Ao vivo:** as emissões travadas `data/forecasts/D+1_2026-10-13..18` contra o PDP, nos dias com realizado completo. Menos de 30 dias: sem IC, só números.
- **Secundário, descritivo (DESSEM NE):** a mesma tabela contra `val_ger_eolica` e `val_ger_fotovoltaica` do NE, nos dias desde 2025-05-23 com DESSEM, e, nos mesmos dias, o PDP `prev`. Sem família de testes. Vale a ressalva de escopo (o nível médio do DESSEM pode diferir do realizado despachado; o viés aparece na tabela).

### Limitações declaradas antes de ver o resultado

- **O ONS sabe mais.** O PDP sai ~19:47 BRT de D-1 (~7 h depois da nossa emissão); o DESSEM, ~16:18 BRT (3 h). Perder para o ONS aqui não é perder em igualdade de informação; empatar já é resultado.
- **Arquivo consolidado contra ao vivo.** Os arquivos do ONS podem ser reescritos depois da publicação; o cache baixado hoje tem a versão atual de cada dia, não necessariamente a de 19:47 de D-1. Só o arquivo de 2026-10-18 tem cópia ao vivo (`data/ons_forecast/`, `scripts/archive_ons_forecast.py`). O mesmo vale para o DESSEM e para o `ons_hourly`.
- **Corte.** O realizado inclui o corte (cerca de um terço das horas das duas usinas tinha corte acima de 1 %). O `val_previsao` parece ser a geração potencial; o `val_programado` já embute corte previsto. O corte favorece quem o antecipa.
- **Cobertura parcial e mapeamento inferido.** Não há cadastro oficial `cod_usinapdp` -> subsistema; o mapeamento é inferido por impressão digital e por final de código (a regra 2 acerta ~85 % dos pares conhecidos). Pontos que entraram depois dos 11 dias ou que ficaram zerados neles podem estar sem mapeamento.
- **Backtest, não prova.** O histórico não é travado e o modelo de produção foi escolhido olhando o mesmo período (seleção leve a favor da nossa linha). O placar que vale é o ao vivo, com n pequeno.
- **Escopo do realizado.** `ons_hourly` cobre as usinas despachadas; a solar distribuída e as usinas não despachadas ficam fora das duas pontas.
- **Sem hora de emissão do ONS na previsão.** A origem exata de `val_previsao` não é documentada.

### Como rodar

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_compare_ne.py --stage fetch      # cache em data/raw/ons_programacao/ (fora do git)
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_compare_ne.py --stage map        # mapeamento e cobertura
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_compare_ne.py --stage evaluate   # comparação
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_compare_ne.py                    # os três
.venv/bin/python -m pytest -q --no-cov tests/experiments/test_ons_compare_ne.py
```

O congelamento é a extração `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/ons_compare_ne.md | shasum -a 256` (da linha "## Pré-registro" até antes de "## Resultado").

## Resultado

Calculado depois do congelamento (ver "Processo"). Todos os números: `data/processed/ons_compare_ne/results.json` (fora do git), gerados por `scripts/experiments/ons_compare_ne.py --stage evaluate`. Backtest 2025-01-01 a 2026-10-12, **637 dias** completos por tecnologia, os mesmos dias e horas para nossa q50, `prev`, `prog` e o realizado. Skill = 1 - erro nossa / erro ONS (positivo = erramos menos), IC 95 % por blocos de 7 dias.

### Cobertura (o portão)

| Tecnologia | MW do NE (jun/2025; set/2026) | MW cobertos | Passa (>= 90 %) |
|---|---|---|---|
| Eólica | 30 340; 32 295 | 100 %; 100 % | sim |
| Solar | 9 326; 11 653 | 100 %; 98,2 % | sim |

Pontos: 370 por impressão digital, 98 por final de código, 169 sem mapeamento (637 códigos). Sobre todo o cache (749 dias): os pontos sem mapeamento têm **1,03 %** da energia `val_previsao` do SIN, e os pontos do NE mapeados só pelo final de código têm **0,0 %** da energia do NE (não carregam energia); a comparação só com os pontos de impressão digital dá o mesmo resultado (eólica: skill +0,191 [+0,119; +0,246] contra `prev`; solar: +0,511 [+0,477; +0,545]).

**Checagem de energia independente (não é critério).** Soma horária do `val_programado` mapeado contra o `val_geracaoprogramada` do NE em `fator-capacidade-2`: eólica 0,990 (jun/2025) e **1,075** (set/2026); solar **0,875** (jun/2025) e **1,071** (set/2026); RMSE horário entre as duas séries de 1 777 e 1 128 MW (eólica) e 792 e 256 MW (solar). Os totais batem em ordem de grandeza, mas **não são idênticos**: os dois produtos "programado" não são a mesma versão do programa (o do `fator-capacidade-2` é consolidado), ou o mapeamento erra alguns MW. A cobertura em MW (100 %) e a energia nos 11 dias de impressão digital (0,997 a 1,005 na eólica) são as evidências do portão; esta checagem é um alerta de que o NE montado pode diferir em alguns por cento do NE oficial.

### Tabela principal (janela "todo", 637 dias)

| | RMSE nossa | RMSE ONS | skill de RMSE (IC 95 %) | MAE nossa / ONS | skill de MAE (IC 95 %) | viés nossa / ONS (MW) | DM-HLN p (Holm, m = 4) | dias vencidos | leitura |
|---|---|---|---|---|---|---|---|---|---|
| Eólica vs `prev` | 2 110 | 2 607 | **+0,191** [+0,119; +0,246] | 1 623 / 1 830 | +0,113 [+0,041; +0,174] | +586 / +990 | 1,8e-5 (3,7e-5) | 55,7 % | **ganhamos** |
| Eólica vs `prog` | 2 110 | 1 521 | **-0,388** [-0,475; -0,304] | 1 623 / 1 153 | -0,408 [-0,497; -0,326] | +586 / +17 | 1,8e-19 (5,5e-19) | 22,1 % | perdemos |
| Solar vs `prev` | 670 | 1 372 | **+0,511** [+0,477; +0,545] | 355 / 674 | +0,473 [+0,429; +0,513] | +24 / +514 | 6,6e-24 (2,6e-23) | 76,1 % | **ganhamos** |
| Solar vs `prog` | 670 | 592 | **-0,132** [-0,183; -0,062] | 355 / 314 | -0,134 [-0,180; -0,071] | +24 / +69 | 2,0e-5 (3,7e-5) | 41,1 % | perdemos |

Referência de persistência (mesmo dia, mesma hora do dia anterior): RMSE 3 413 MW (eólica) e 1 174 MW (solar); nossa q50 tem skill de +0,38 e +0,43 contra ela. Média horária (MW), eólica: realizado 11 975, nossa 12 562, `prev` 12 965, `prog` 11 992; solar: realizado 2 119, nossa 2 142, `prev` 2 633, `prog` 2 188.

### O que o número diz de verdade: o corte

O ganho contra `val_previsao` **não é ganho de previsão do tempo**. Ele aparece porque `val_previsao` é a geração potencial (sem corte) e o realizado tem corte: **71,6 %** das horas da eólica e **38,2 %** das da solar têm corte do NE acima de 1 % do potencial. O `val_previsao` tem viés de +990 MW na eólica e +514 MW na solar; o nosso modelo, treinado no realizado, já aprendeu parte do corte (+586 e +24 MW). As provas:

| Janela | Eólica vs `prev` | Solar vs `prev` |
|---|---|---|
| todo (637 d) | +0,191 [+0,119; +0,246] | +0,511 [+0,477; +0,545] |
| 2025 (363 d) | +0,135 [+0,044; +0,218] | +0,492 [+0,448; +0,548] |
| 2026 (274 d) | +0,256 [+0,156; +0,336] | +0,530 [+0,471; +0,572] |
| últimos 90 dias | +0,443 [+0,351; +0,509] | +0,626 [+0,589; +0,653] |
| **sem corte** (horas com corte <= 1 %) | **-0,249 [-0,362; -0,163]** (RMSE 2 283 contra 1 828) | **-0,152 [-0,218; -0,076]** (420 contra 364) |

Nas horas sem corte, onde `prev` e realizado medem a mesma coisa, o ONS erra menos que nós nas duas tecnologias. E o `val_programado`, que já embute o corte previsto, nos vence nas duas, com folga: eólica -0,388 (a contrapartida: viés de só +17 MW) e solar -0,132; nos últimos 90 dias, -0,513 e -0,519. O resultado cabe em uma frase: **somos melhores que o `val_previsao` ONS bruto porque ele ignora o corte; o programado do ONS, que o inclui, é melhor que nós, especialmente na eólica.** Não há evidência aqui de que o skill do NE seja bom contra uma referência forte; há evidência de que ele é pior que a do ONS que enxerga o corte, sob a ressalva de que o ONS publica ~7 h depois.

### Secundário, descritivo: DESSEM NE (desde 2025-05-23, 457 dias)

| | RMSE nossa | RMSE DESSEM | skill de RMSE (IC 95 %) | skill de MAE (IC 95 %) | viés nossa / DESSEM | média DESSEM / realizado |
|---|---|---|---|---|---|---|
| Eólica | 2 057 | 1 704 | **-0,207** [-0,279; -0,140] | -0,191 [-0,265; -0,124] | +645 / +127 | 12 585 / 12 459 |
| Solar | 663 | 770 | **+0,139** [+0,077; +0,201] | +0,142 [+0,087; +0,201] | +17 / +84 | 2 232 / 2 148 |

O DESSEM (sai ~16:18 BRT, 3 h depois de nós) tem média próxima do realizado nas duas séries (+1,0 % e +3,9 %), então o escopo é o do realizado despachado. Na eólica ele nos vence (embute o corte); na solar nós o vencemos. Nos mesmos 457 dias, nossa q50 contra o PDP `prev`: eólica +0,240 [+0,167; +0,304], solar +0,548 [+0,508; +0,580]. Sem família de testes.

### Ao vivo (emissões travadas, 4 dias com realizado completo)

Menos de 30 dias: sem IC, só números. Eólica: RMSE nossa 1 858, `prev` 2 504, `prog` 2 194 (skill +0,258 e +0,153). Solar: nossa 1 240, `prev` 1 383, `prog` 619 (skill +0,104 e -1,004). Quatro dias não dizem nada; ficam registrados.

### Limitações que o resultado confirma ou acrescenta

- **Informação.** Perder para `prog` e DESSEM acontece com o ONS sabendo mais (3 h a ~7 h de vantagem). Ganhar de `prev` não é mérito de previsão do tempo (acima).
- **Corte.** Decisiva. Um modelo "potencial" (`potential_target.md`) mediria o `prev` em igualdade; o realizado de referência deveria ser o potencial (realizado + corte), que não é a série oficial usada aqui.
- **Mapeamento inferido.** A checagem de energia independente difere do NE oficial em -12,5 % a +7,5 % por mês (acima). O resultado não depende dos pontos fracos (sensibilidade idêntica).
- **Arquivo consolidado.** O cache tem a versão atual de cada dia (746 de 749 dias; faltam 2025-02-14 e 2025-03-26, 404 no ONS, e 2026-10-19, ainda não publicado). Nada garante que seja a versão das 19:47 de D-1.
- **Backtest.** Não é travado; a escolha do modelo viu o mesmo período; só o placar ao vivo prova (n = 4).
- **"sem corte".** Mede horas, não dias inteiros; as 438 (eólica) e 637 (solar) "dias" são dias com ao menos uma hora sem corte.

### Para o ledger (H61)

Linha pronta no relatório do sonnet-lead (o ledger não foi editado neste estudo).

## Processo

| Etapa | Hora | Fato |
|---|---|---|
| 1º congelamento | 2026-10-18 20:17:58 UTC | texto da seção "Pré-registro" com o rótulo H58; sha256 `2d0df124d4518e3684121629d69f878c50c9f743acec9b8b0b7d693d747e1319` |
| renumeração | 2026-10-18 20:27:09 UTC | o coordenador atribuiu o id **H61**; o único texto alterado na seção foi o rótulo H58 -> H61 (também no docstring do script). sha256 do texto congelado: `1ddff818ae663af1906bfcef926e7af26f9e8e025528a28128630e88bb55c3ae`. Antes de qualquer acurácia (o `evaluate` só rodou depois) |
| cálculo | depois das 20:27 UTC | `--stage fetch`, `map`, `evaluate`; nenhum texto da seção "Pré-registro" mudou (reconferir com o `awk` de "Como rodar") |

Desvio de processo, o mesmo da H53, H55 e H56: o ledger pede o commit do critério antes do resultado; esta tarefa não podia commitar. A evidência da ordem é o sha256 do texto e a hora acima. O Tier 1 deve commitar o ledger, este doc, o script e o teste juntos.

Arquivos: `scripts/experiments/ons_compare_ne.py`, `tests/experiments/test_ons_compare_ne.py`, `docs/results/ons_compare_ne.md`. Cache fora do git: `data/raw/ons_programacao/` (556 MB, dos quais 211 MB os dias do PDP em gzip; `xprev/` 746 dias, `dessem/` 509 dias, 11 arquivos `PROGRAMACAO_DIARIA_*`, `FC_2025_06.csv`, `FC_2026_09.csv`). Saídas: `data/processed/ons_compare_ne/{mapping.csv,coverage.json,results.json}`.
