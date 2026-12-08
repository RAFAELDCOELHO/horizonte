# Horizonte

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.webp">
  <img alt="Cena 3D de um parque eólico na paisagem de caatinga do Nordeste" src="docs/img/hero-light.webp" width="100%">
</picture>

**Horizonte** prevê, para o dia seguinte e hora a hora, quanto as usinas eólicas e solares do Nordeste do Brasil vão gerar, e diz o quanto confia: cada hora vem com um valor central (a mediana) e uma faixa de 80 %. A previsão sai para o subsistema Nordeste inteiro (eólica e solar) e para duas usinas eólicas do Ceará, Cacimbas (86,1 MW) e Malhadinha (23,1 MW). Só dados públicos: o ONS (geração e corte), a ANEEL, a CCEE, a NOAA e três modelos de tempo abertos lidos pela Open-Meteo (GFS, ECMWF IFS e ICON). Todo dia às 13:00 (Brasília) uma previsão nova é emitida e gravada **uma única vez, antes do fato**.

> **Autoria.** Rafael D. Coelho escolheu o problema, desenhou o método e a avaliação. Agentes de IA (Claude Code e Cursor) escreveram a maior parte do código.

<p align="center">
  <a href="#o-resultado-sem-maquiagem">Resultado</a> ·
  <a href="#como-a-previsão-é-travada-antes-do-fato">Como é travada</a> ·
  <a href="#como-rodar">Como rodar</a> ·
  <a href="#o-que-isto-não-prova">O que não prova</a> ·
  <a href="#estrutura">Estrutura</a> ·
  <a href="#documentação">Documentação</a> ·
  <a href="#sobre-esta-cópia-pública">Sobre esta cópia</a>
</p>

## O resultado, sem maquiagem

Em duas usinas, a previsão erra menos que a programação do ONS. No Nordeste agregado, **o ONS ainda ganha**.

Backtest sem vazamento de jan/2025 a out/2026 (emissões das 13:00 de D para D+1, só com o que existia na hora), erro médio absoluto em % da capacidade instalada (NMAE), nas mesmas horas em que o ONS tem previsão. O ONS publica a dele por volta das 19:00, cerca de 6 h depois da nossa emissão, então ele sabe mais. IC de 95 % por blocos de 7 dias. Fonte: [`docs/results/standard_metrics.md`](docs/results/standard_metrics.md) (descritivo).

| Série | NMAE nossa (IC 95 %) | ONS `val_previsao` | ONS `val_programado` | Quem erra menos que a programação |
|---|---|---|---|---|
| Cacimbas (eólica, 86,1 MW) | 15,98 (15,45–16,56) | 17,33 | 16,44 | nós |
| Malhadinha (eólica, 23,1 MW) | 16,35 (15,65–17,24) | 19,48 | 18,61 | nós |
| NE eólica agregada | 5,08 (4,85–5,35) | 5,71 | 3,61 | o ONS |
| NE solar agregada (horas de sol) | 6,71 (6,41–7,05) | 12,67 | 5,96 | o ONS |

Na RMSE normalizada, a nossa menos a da programação do ONS dá −1,33 pp [−1,83; −0,81] na Cacimbas e −3,19 pp [−3,93; −2,50] na Malhadinha (negativo = nós erramos menos), e +1,86 pp [+1,50; +2,22] na eólica do NE e +0,96 pp [+0,50; +1,33] na solar do NE. Contra a `val_previsao` ganhamos nas quatro séries, mas isso vem do corte: a `val_previsao` parece ser a geração potencial, sem o corte que o ONS impõe. Sem corte, no NE ela ganha de nós (eólica 4,43 contra 5,64; solar 3,95 contra 4,45). Uma receita nova para a eólica do NE (`ne_points`), servida desde a emissão de 04/11/2026 por decisão do autor, com prova só retroativa, dá 4,57 % de NMAE contra 3,61 % do `val_programado` ([`docs/results/ne_points_cut.md`](docs/results/ne_points_cut.md)): o ONS segue na frente.

<p align="center">
  <img alt="Redução do RMSE da nossa previsão D+1 contra a previsão e a programação do ONS, por série" src="docs/img/ons_vs_ours.png" width="600">
</p>

**Contra "repetir ontem".** Skill é quanto o RMSE da mediana fica abaixo de repetir a mesma hora de ontem (0 = igual, 0,40 = 40 % menos erro). Fontes: [`docs/results/operational_d1.md`](docs/results/operational_d1.md) (linha `model_b`) e `data/operational/plants/backtest.json`.

| Série | Skill (IC 95 %) | Cobertura da faixa de 80 % |
|---|---|---|
| NE solar agregado | 0,433 (0,402–0,461) | 0,800 (horas de dia) |
| NE eólica agregada | 0,384 (0,354–0,414) | 0,803 |
| Cacimbas | 0,322 (0,299–0,342) | 0,803 |
| Malhadinha | 0,306 (0,282–0,327) | 0,807 |

<p align="center">
  <img alt="Uma semana de previsão D+1 com faixa de 80 %, realizado e corte do ONS, em Cacimbas e na eólica do NE" src="docs/img/fan_week.png" width="100%">
</p>

Uma semana de previsão (27/08 a 02/09/2025, backtest): a linha azul é a mediana, a faixa é o intervalo de 80 %, a linha preta é o que o ONS mediu e a área hachurada é o corte do ONS. A semana não foi escolhida a dedo: a regra está fixada em `week_data`, em `scripts/paper_figures.py`.

**O placar ao vivo é mais modesto, e é o que vale.** Desde 13/10/2026 cada previsão é gravada e pontuada contra o realizado. Posição dos arquivos desta cópia (última emissão pontuada: 24/11/2026 no NE e 25/11/2026 nas usinas; [`data/forecasts/scoreboard.md`](data/forecasts/scoreboard.md), [`data/forecasts/plants/scoreboard.json`](data/forecasts/plants/scoreboard.json)):

| Série | Dias pontuados | Skill contra repetir ontem | Cobertura da faixa de 80 % |
|---|---|---|---|
| NE eólica | 41 | 0,5705 | 0,7602 |
| NE solar | 41 | 0,4459 | 0,7523 |
| Cacimbas (janela de 90 dias) | 40 | 0,3393 | 0,7542 |
| Malhadinha (janela de 90 dias) | 40 | 0,3890 | 0,7667 |

A faixa ao vivo cobre menos que os 80 % prometidos em todas as séries, e 40 dias é pouco: o próprio repositório só chama de estável uma janela com 90 dias ou mais. O diagnóstico H112, feito quando havia 9 a 10 dias de placar, não achou defeito no calibrador e aponta a oscilação do corte do ONS ([`docs/results/live_coverage_diag.md`](docs/results/live_coverage_diag.md)).

<p align="center">
  <img alt="Skill contra a persistência por série, em 2025, 2026 e no período todo, com IC de 95 %" src="docs/img/skill_by_series.png" width="760">
</p>

O maior erro que sobra é o corte do ONS, que o modelo ainda não prevê com antecedência ([`docs/results/cacimbas_cut_drivers.md`](docs/results/cacimbas_cut_drivers.md)).

## Como a previsão é travada antes do fato

```mermaid
flowchart LR
  subgraph D["Dados públicos"]
    ONS["ONS<br/>geração e corte"]
    NWP["Open-Meteo<br/>GFS · ECMWF IFS · ICON"]
    AUX["ANEEL · CCEE · NOAA<br/>feriados"]
  end
  ONS --> F
  NWP --> F
  AUX --> F
  F["Features como se fosse 13:00 de D<br/>medições só até D-1 23:00"] --> L["LightGBM quantílico<br/>q10 · q50 · q90"]
  L -->|"Cacimbas e Malhadinha"| E["Mistura com Analog Ensemble,<br/>N-HiTS e TFT + correção de viés"]
  L -->|"NE solar e eólica"| C
  E --> C["Calibrador conformal adaptativo<br/>mantém 80 % de cobertura"]
  C --> T["Parquet gravado uma vez<br/>sha256 no MANIFEST<br/>entradas guardadas"]
```

1. **Nada do futuro entra.** A emissão das 13:00 de D usa medições só até D−1 23:00 e a previsão do tempo disponível naquela hora. Há testes de vazamento (`tests/data/`) e um guarda de diferença entre as features de treino e as de serviço (`tests/data/test_train_serve_skew.py`).
2. **Gravou, não muda.** Cada previsão é um arquivo Parquet escrito uma única vez (`data/forecasts/D+1_<dia>.parquet`, e `plants/` por usina), com o `model_sha256` do modelo que a gerou (arquivado em `data/operational/models/archive/`).
3. **Dá para conferir.** O sha256 de cada arquivo gravado está em [`data/forecasts/MANIFEST.sha256`](data/forecasts/MANIFEST.sha256):

   ```bash
   cd data/forecasts && shasum -a 256 -c MANIFEST.sha256
   ```

4. **Dá para refazer.** As entradas exatas de cada emissão ficam em `data/forecasts/inputs/` (nesta cópia, só as do NE agregado), e `scripts/replay_inputs.py` recalcula a previsão e compara com a gravada.
5. **Pré-registro e sombras.** Cada ideia nova tem hipótese, critério e janela fixados antes de qualquer número, e roda como "sombra", gravada ao lado da oficial, até ter 90 dias ou mais de placar ao vivo e um teste com correção para comparações múltiplas (Holm). O registro de todas as hipóteses, as que falharam inclusive, está em [`docs/results/hypothesis_ledger.md`](docs/results/hypothesis_ledger.md).

<p align="center">
  <img alt="Ganho ou skill com IC de 95 % de cada hipótese testada, colorido por resultado" src="docs/img/hypotheses_forest.png" width="760">
</p>

Cada linha é uma hipótese, com o ganho medido e o IC de 95 %. As que falharam ficam no gráfico de propósito. Fonte: `paper/horizonte/hypotheses.csv`, compilado do ledger.

## Como rodar

Python 3.12. Da raiz do repositório:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -c constraints.txt -e ".[models,dev]"
pip install -r requirements-torch.txt        # opcional: só as redes N-HiTS e TFT das usinas
```

`constraints.txt` trava as versões com que o serviço foi validado (pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0, pyarrow 26.0.0, pydantic 2.14.1); instale sempre com `-c`. Sem torch a mistura das usinas segue só com o que sobrou e registra `ENSEMBLE-FALLBACK`.

```bash
# testes (a suíte inteira exige 80 % de cobertura; um subconjunto roda com --no-cov)
PYTHONPATH=src:scripts python -m pytest -q --no-cov tests/data tests/models tests/evaluation

# conferir que nenhum log gravado mudou
cd data/forecasts && shasum -a 256 -c MANIFEST.sha256
```

Os caminhos (`data/...`, `config/...`) são relativos ao diretório atual: rode sempre da raiz e com `PYTHONPATH=src:scripts`. Todos os scripts aceitam `--help`.

| Comando (prefixo `PYTHONPATH=src:scripts python`) | Para quê |
|---|---|
| `scripts/forecast_daily.py` | Emite a previsão D+1 do NE agregado (idempotente; precisa de rede: ONS e Open-Meteo) |
| `scripts/forecast_plants.py [--plant ID]` | Emite a previsão D+1 por usina |
| `scripts/score_realized.py` | Placar: previsão gravada contra o realizado |
| `scripts/operational_d1.py --stage {ons,nwp,evaluate,refit,all}` | Backtest e refit do NE agregado |
| `scripts/plants_d1.py --stage {ons,nwp,evaluate,refit,all} --plant ID` | Backtest e refit por usina |
| `scripts/eval_report.py` | Avaliação probabilística: CRPS, PIT, reliability, cobertura, Diebold-Mariano |
| `scripts/shadow.py {backfill,scoreboard}` | Sombras: variantes gravadas ao lado da oficial e placar contra ela |
| `scripts/replay_inputs.py` | Refaz uma emissão a partir das entradas guardadas |
| `scripts/paper_figures.py` | Figuras do artigo e deste README |

**Dados.** O estado operacional (modelos, caches, previsões gravadas) está versionado no git. O histórico bruto do ONS não está: `data/raw/` se reconstrói baixando os arquivos públicos (`scripts/operational_d1.py --stage ons`; `scripts/pipeline.py --stage backfill` para 2019 a 2024). A Open-Meteo gratuita é só para uso não comercial; uso comercial exige o plano pago (chave em `OPEN_METEO_API_KEY`).

## O que isto NÃO prova

- **O backtest não é um holdout puro.** O calibrador solar, a variável de feriado e várias outras escolhas foram feitas olhando o mesmo período (jan/2025 a out/2026). Os ganhos das hipóteses novas (H86 em diante) são desse período já visto e não valem como melhora do serviço: só o placar ao vivo promove.
- **O placar ao vivo é curto** (a partir de 13/10/2026) e a faixa de 80 % cobre menos que isso nele (tabela acima).
- **Contra o ONS a comparação não é de igual para igual.** O ONS publica seis horas depois e o `val_programado` já traz o corte previsto; nós não prevemos o corte.
- **Não há medição própria das usinas** (SCADA, anemômetro): só dados públicos. Para as duas usinas não existe referência externa verificada de parque individual.
- **Esta cópia é um retrato, não um histórico.** As provas de data (um commit por dia feito pelo bot do serviço e o carimbo OpenTimestamps do manifesto) vivem no repositório de origem e não vieram para cá. O que vale aqui é o hash de cada arquivo gravado: ele garante que o arquivo não mudou, não que foi escrito antes do fato.
- **Os pins de pré-registro do ledger (sha256 de cada texto congelado) foram calculados nos textos originais.** Nesta cópia algumas palavras foram trocadas (veja "Sobre esta cópia pública"), então os pins desses textos só se conferem contra o histórico de origem, e os 7 testes que os recomputam não vieram.
- **Previsão de pesquisa, sem garantia de desempenho.**

## Estrutura

```
config/                 plants.toml (usinas), shadow.toml (sombras), eval_protocol.toml (protocolo congelado), serving.toml, outages.toml, night_blend.toml
scripts/                emissão diária, refit, backtest, relatório, sombras, replay
scripts/experiments/    estudos que justificaram cada decisão (ver o README da pasta)
src/data/               ingestão (sources/), limpeza, features, dataset D+1
src/models/             modelos D+1 (d1.py, d1_ensemble.py), perspectiva sazonal, risco de corte
src/evaluation/         métricas, conformal, placar prospectivo, protocolo
tests/                  pytest; espelha src/ e scripts/
data/forecasts/         previsões gravadas, placar, relatório de corte, sazonal
data/operational/       estado operacional: ONS, PLD, ONI, modelos (com arquivo), caches
data/nwp_ensembles/     arquivo diário dos membros dos ensembles de tempo (só prospectivo)
data/nwp_single_runs/   arquivo diário de nuvens, camada limite, visibilidade e vapor d'água
data/ons_forecast/      previsão do ONS para D+1 como foi publicada, com Last-Modified e sha256
data/ons_detail/        detalhe por usina do ONS (geração medida e corte), por versão
docs/                   como funciona, estudo, resultados (um arquivo por hipótese), contratos de dados
paper/horizonte/        relatório técnico (LaTeX)
```

## Documentação

| Quero… | Leia |
|---|---|
| entender a previsão sem jargão | [`docs/COMO_FUNCIONA.md`](docs/COMO_FUNCIONA.md) |
| aprender a teoria por trás, em ordem | [`docs/estudo/`](docs/estudo/README.md) |
| cada hipótese testada, com o resultado | [`docs/results/hypothesis_ledger.md`](docs/results/hypothesis_ledger.md) |
| a avaliação probabilística completa | [`docs/results/probabilistic_eval.md`](docs/results/probabilistic_eval.md) |
| o erro na régua padrão e ao lado de operadores de fora | [`docs/results/standard_metrics.md`](docs/results/standard_metrics.md), [`docs/results/external_benchmark.md`](docs/results/external_benchmark.md) |
| o formato de cada arquivo | [`docs/data-contracts.md`](docs/data-contracts.md) |
| o conjunto de dados exportável | [`docs/dataset/`](docs/dataset/README.md) |
| o relatório técnico (inglês, 43 páginas no original) | fonte LaTeX em [`paper/horizonte/`](paper/horizonte/); o PDF não vem nesta cópia, e uma figura (`h81_breakdown`) depende de um cache fora do git |

## Sobre esta cópia pública

Esta árvore é gerada do repositório privado do projeto por `horizonte-export.sh` (um `git archive` do HEAD, só leitura), que aplica as remoções e as trocas descritas abaixo. Ela tem um único commit.

- **Fora da cópia:** a camada de entrega do serviço (site estático, alertas, workflows agendados, agentes de operação, manuais de operação), as usinas térmicas e os relatórios operacionais por usina, e tudo o que dependia do histórico privado (números do artigo gerados a partir de commits fixados, testes de hash de commits citados).
- **Trocas de palavras:** nomes de marca e rótulos internos foram retirados do texto. Os arquivos de `docs/results/` que citavam a usina prioritária por uma sigla agora a chamam "usina prioritária". Os campos cadastrais de texto livre de `config/plants.toml` foram neutralizados.
- **Entradas guardadas das usinas:** os arquivos `data/forecasts/inputs/*_plants.parquet` não vieram, porque traziam texto cadastral livre. Por isso os logs das usinas citam `inputs_sha256` de arquivos ausentes, e `scripts/replay_inputs.py` só refaz as emissões do NE. O log por usina de 2026-10-13 teve as linhas de outras usinas removidas (as de Cacimbas e Malhadinha ficaram intactas) e, por isso, o hash dele no manifesto é novo.
- **Referências que ficaram soltas:** alguns textos de `docs/` e comentários do código citam arquivos do serviço original que não vieram (o vigia diário, o site e o guia de operação). São descrições do serviço, não dependências deste código.
- **O que mudou de bytes em relação ao original** (arquivo, sha256 antes e depois) está em [`docs/PUBLIC_COPY.md`](docs/PUBLIC_COPY.md).
- **Licença:** ainda não definida pelo autor (todos os direitos reservados até lá).
