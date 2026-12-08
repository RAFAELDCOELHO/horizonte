# Semana da solar do NE (D+2..D+6) como sombra prospectiva: W contra R (H142, pré-registro do portão prospectivo)

## Pré-registro

Escrito em 2026-11-06 e commitado **antes de qualquer código, artefato ou emissão desta sombra**. Nenhum modelo desta hipótese foi treinado, e nenhuma previsão prospectiva existe. Este texto não muda `config/eval_protocol.toml`, `config/serving.toml` nem `config/shadow.toml`. A declaração da sombra em `config/shadow.toml` é do autor, à parte.

### Origem, e o que já foi visto

- **H125** (`ne_week.md`): na solar do NE, o LightGBM da semana (W, energia diária de D+k, k = 2..6, emitida em D às 13:00 BRT) ganhou de P1, P7 e C no desenvolvimento, com Holm m = 30.
- **H132** (`ne_week_strong.md`): contra uma referência forte com as mesmas features e linhas, a regressão quantílica linear por hora da H57 (R), W não sobrevive em nenhum k. O melhor R foi o de `alpha` 1e-2 em todo k. Contra ele, W fica atrás no ponto, de −0,62 % a −4,18 % de skill em RMSE da energia diária, sempre com IC que inclui 0. R sozinho ganha de P1, P7 e C com IC acima de 0 em todo k.
- **Prior declarado:** no desenvolvimento, W contra R (1e-2) é um empate, com o ponto levemente a favor de R. Esta sombra testa isso em dias que ninguém viu.
- **Decisões do autor (literais):**
  - "Preparar como sombra (Recommended)": a semana da solar sai como sombra, grava todo dia, não aparece no site e não muda nada servido.
  - "Sim, depois do commit da D+1 (Recommended)": a busca nova (IFS da Cacimbas em D+5 e D+6, só para gravar) e o arquivo write-once com o NWP completo da semana rodam depois do passo "Commit and push the D+1 right after the issues" do `forecast-daily`.

### Hipótese

**H142:** na solar do NE agregada, para cada k = 2..6, a energia diária de D+k prevista por **W** tem erro quadrático médio menor que a de **R** (`alpha` = 1e-2), nos dias de emissão prospectivos. H0: igual ou maior.

### Os dois braços (fixos; mudar qualquer item é outro registro)

- **Alvo:** a geração solar horária do NE do ONS no armazém operacional (`data/operational/ons_hourly.parquet`, coluna `ne_sol`, o mesmo de que a produção lê), até D−1 23:00. A energia diária de D+k é a soma das 24 horas de D+k. Um dia sem as 24 horas não é pontuado.
- **Features (as da H125 e da H132):** `BASE_FEATURES` mais o NWP de GFS e de ECMWF IFS 0,25° no ponto da Cacimbas: as 4 variáveis da produção (`shortwave_radiation`, `wind_speed_100m`, `cloud_cover`, `temperature_2m`) e o `shortwave_radiation_next`, com a versão (k, k+1) do previous-runs escolhida por `select_version` (regra de 8 h). O ICON fica fora, como na H125. São montadas por `build_d1_frame(..., nwp_sites=("cacimbas",), lead_days=k, extra_nwp={IFS})` e passam pelo `assert_point_in_time`.
- **W_k:** `D1QuantileModel` com os hiperparâmetros de produção (`operational_d1.fit_month_model`), um modelo por k.
- **R_k:** `strong_baseline.design` + `fit_predict_hour` com `alpha` = 1e-2: uma regressão quantílica linear por hora e por quantil (0,1, 0,5 e 0,9) sobre `y / scale`, com as mesmas regras de borda da H57.
- **Treino único, congelado:**
  - os dois braços treinam uma vez, nos mesmos dados: dias de emissão desde `NWP_TRAIN_START` (2024-03-01) e alvos observados até **2026-10-31 23:00**, o corte do mês de novembro (`obs_cutoff`);
  - os caches locais limitam o NWP da semana da Cacimbas até 2026-10-29 20:00, e as linhas sem NWP saem como buraco, pela regra da H125;
  - **não há refit durante a sombra.** O refit mensal pediria uma mudança no `refit-monthly`, que não foi autorizada. Os dois braços envelhecem juntos, e isso vale igual para os dois;
  - os artefatos vão para `data/operational/shadow_week/`, com o sha256 de cada um gravado em cada linha do log.
- **Saída:** por braço e por k, os quantis crus 0,1, 0,5 e 0,9 por hora em MW (sem calibrador) e a energia diária `day_q50_mwh` = a soma do q0.5 cru das 24 horas de D+k, como em `ne_week_strong.daily_q50`.

### Insumo ao vivo (autorizado pelo autor; nada novo vai para os modelos das usinas)

- **GFS da Cacimbas em D+2..D+6 e IFS da Cacimbas em D+2..D+4:** já são buscados todo dia pelo `plants_week.py --stage issue`. A única mudança é que o `plants_week` grava também essas tabelas completas, write-once, em `data/forecasts/plants/inputs/week_nwp_<D>.parquet`. Uma falha nessa gravação é um `::warning::` e nunca impede a semana das usinas.
- **IFS da Cacimbas em D+5 e D+6:** uma busca nova, só para gravar, num passo próprio depois da semana das usinas. Usa o mesmo `live_nwp_for_issue` do treino (o contrato de paridade treino/serviço). Vai para `data/forecasts/shadow/sol_week/inputs/ifs56_<D>.parquet`, write-once. Não entra em nenhum modelo das usinas.
- **O número de requisições a mais por dia** é medido no caminho real (com um cliente que conta e sem rede) e publicado na seção de implementação, antes de o passo entrar no workflow.
- **Regra de buraco:** se faltar uma rodada, ou houver NaN em qualquer coluna que W_k ou R_k leia, o k daquele dia **não é emitido** para os dois braços, com `::warning::`. Nada é preenchido, interpolado ou trocado por outra rodada além do que `select_version` faz no treino. Os outros k do dia saem normalmente.

### Emissão e travamento

- Passo próprio no `forecast-daily`, depois da semana das usinas e antes do commit tardio ("Commit and push the issued forecasts"), com `continue-on-error` e timeout. Uma falha nunca toca a D+1, as usinas ou a semana das usinas.
- O log é write-once em `data/forecasts/shadow/sol_week/week_<D>.parquet`, entra no `MANIFEST.sha256` como os outros e nunca é reescrito. Um dia sem log não é reemitido depois.
- A sombra não aparece no site, no digest nem no placar público.

### Portão prospectivo G142 (`config/eval_protocol.toml`, `[promotion]`: n ≥ 90, DM-HLN, Holm, α = 0,05)

- **Unidade:** o dia de emissão D, com k fixo. A perda é o erro quadrático da energia diária de D+k, `(y_D+k − day_q50_mwh)²`, com `y` do armazém do ONS no dia da leitura.
- **Dias pontuados de cada k:** os dias com os dois braços emitidos para aquele k, com o log gravado antes da primeira hora-alvo (D+k 00:00) e com as 24 horas de D+k observadas.
- **Teste:** Diebold-Mariano com variância HAC e correção HLN (`evaluation.significance.dm_test`), bilateral, horizonte h = k, sobre a diferença diária das perdas, W contra R. Skill = 1 − RMSE(W)/RMSE(R), com IC de bloco móvel de 7 dias (1000 sorteios, semente 0), publicado.
- **Família de Holm própria, m = 5** (os 5 k). Não é a família de promoção do placar D+1 (`shadow.py scoreboard`), porque esta sombra não é comparada com uma previsão servida: não existe semana solar servida. A família D+1 não muda.
- **Um k vale** se tiver **n ≥ 90** dias pontuados, skill > 0 (W melhor) e p ajustado por Holm < 0,05.
- **Produto:** os k válidos contíguos a partir de D+2 (a regra da H125). D+2 inválido = produto vazio.
- **Leitura:** uma só, no primeiro dia em que todo k tiver n ≥ 90. Olhar antes disso não permite parar, trocar o braço nem promover nada.
- **Rótulos:**
  - "W candidata" se o produto não for vazio;
  - "R melhor" (descritivo) se R tiver skill > 0 sobre W com p de Holm < 0,05 em algum k: a semana servida, se um dia existir, seria R, num registro novo;
  - "empate" no resto.
  - Nenhum rótulo serve nada: servir é decisão do autor.

### Descritivo (fora do portão e da família)

- R contra P7 e contra C, W contra P7 e contra C, por k: skill com IC de bloco de 7 dias e p bruto do DM-HLN (h = k). P7 = a média da energia de D−7..D−1 (`ne_week.p7_energy`). C = a climatologia por hora × mês (`ClimatologyD1`), ajustada nas mesmas linhas de treino e congelada com os artefatos.
- Viés e MAE da energia diária de W e de R, e a fração de dias não emitidos por k, com o motivo.

### Contagem

1 variante × 5 k = 5 contas de portão prospectivas, na família própria (m = 5). Nenhuma escolha de parâmetro com dados: o `alpha` 1e-2 vem da H132, e não há grade aqui. Até haver resultado, a linha do ledger fica com n = 0 dias.

### O que esta hipótese não faz

- Não muda os modelos das usinas, a D+1, o `serving.toml`, o `eval_protocol.toml` nem o `refit-monthly`.
- Não declara a sombra: a entrada no `config/shadow.toml` vai ao autor em texto.
- Não calibra a energia diária: a faixa da H125 não cobria 0,75 a 0,85 na solar, então só a mediana é pontuada.

### Limitações declaradas antes

- **Um ponto só** (Cacimbas, no norte do Ceará) para o tempo de toda a solar do NE, como na H125.
- **Modelos congelados** em 2026-10-31: em 90 a 100 dias, a frota e o regime de corte mudam. Isso vale igual para os dois braços.
- **Treino no previous-runs, emissão no Single Runs** (o contrato de `live_nwp_for_issue`), como em toda sombra com insumo ao vivo.
- **`y` do ONS no dia da leitura**, não o publicado às 13:00 de D.

## Como rodar

```
python scripts/shadow_week.py --stage train    # uma vez, local: os artefatos congelados
python scripts/shadow_week.py --stage record   # forecast-daily: IFS da Cacimbas D+5..D+6
python scripts/shadow_week.py --stage issue    # forecast-daily: W e R, k = 2..6
python scripts/shadow_week.py --stage score    # a leitura do portão (n >= 90 em todo k)
```

## Resultado

Pendente (prospectivo).

## Implementação e conferências antes da primeira emissão (2026-11-06)

Fora do pré-registro: esta seção vem depois de `## Resultado`, e o sha do pré-registro (`algo_gate.prereg_sha`) continua `2c008fa7e81862d9321fa3d67d018ec7725476c0663fc64f6cd8daa57571e1b2`.

- **Código:** `scripts/shadow_week.py` (estágios `train`, `record`, `issue` e `score`). O `plants_week.py` grava também `week_nwp_<D>.parquet` (GFS e os modelos extras como vieram, com a coluna `model`). O `update_manifest.py` passa a cobrir `shadow/*/week_*.parquet`, `shadow/*/inputs/*.parquet` e `plants/inputs/week_nwp_*.parquet`.
- **Workflow:** dois passos novos no `forecast-daily` (`week_ifs56` = `--stage record`, `shadow_week` = `--stage issue`), depois de `week` e antes do commit tardio. Os dois só rodam se `week` deu certo, têm `continue-on-error`, timeout de 5 e 10 min e um alerta próprio cada, e nenhum passo "Fail the run" os lê. `tests/scripts/test_workflow_hardening.py` fixa a ordem (`push_issue` < `week` < os dois < `push_late`) e o resto.
- **Requisições a mais por dia:** **10** (Single Runs do IFS da Cacimbas, `forecast_days` de 7 a 9), medidas no caminho real (`live_nwp_for_issue` com um `fetch_single_run` que só conta, sem rede) em 2026-11-06, 2026-12-15 e 2027-01-20. O peso pela regra do Open-Meteo também dá 10. A semana das usinas já fazia 10 para o IFS de D+2..D+4.
- **Treino** (2026-11-06 18:55 BRT, `nice -n 15`, um processo, load 2,82, 34 s): caches locais, alvo do `ons_hourly.parquet` até 2026-10-31 23:00, 25 features por k.

| k | linhas de treino | sha256 de W_k (`W_d{k}.json.gz`) | sha256 de R_k (`R_d{k}.json`) |
|---|---|---|---|
| 2 | 23219 | `03202a823c4db661220bde3910fbe42453b7bad33a643d5873b52943ff4125a5` | `f21edde254a1bebe27d78a59b218292a24fa5fe9af71368d5e1dc13653d556be` |
| 3 | 23195 | `309bbc5647a95ed5f8d8a82e7d1510e63a0f4d3246904043ab07359c416cbcfc` | `a3a94cdfcabc75ff98ff5da96cb0aaa1974706a3fc70e430f3cddb86dda1820c` |
| 4 | 23171 | `d2188356db8ca0c2f96218e31bcc85298bc97e4212991c77765ffb41484263a4` | `944809bb90dabf30f19ae84e6c108942471a107fabab29587e2e123b271daeaa` |
| 5 | 23147 | `2db76884f24bb684f5aef28bf83afb6495016ffa328dcf7af294ac6c5bd1bd75` | `a16e4565e33ef56e5721c06dbb9943ac611e34d0c0d27dc7af6133ee9023e295` |
| 6 | 23103 | `1df655d37fdb0b07001401bcc2d6f852cc6d97bd3b5dcef3a8f37e50b5f588b0` | `90648f1602fc6a25e61994a0fcc5985086a5b2443052829da37c1e2ef4cf2e3f` |

Os artefatos ocupam 3,4 MB em `data/operational/shadow_week/` (o `train_summary.json` repete os sha256).

- **Paridade num dia passado (D = 2026-10-20, NWP dos caches):** o caminho de `issue_rows` (ONS cortado em D−1 23:00, modelos lidos do disco) contra a linha de treino do mesmo dia, em todo k:
  - features: diferença máxima 0, e NaN nos mesmos lugares;
  - R do JSON = `strong_baseline.fit_predict_hour` reajustado nas mesmas linhas (o oráculo independente), na energia do dia, com tolerância de 1e-6;
  - W lido do disco dá o mesmo na moldura da emissão e na linha de treino.
- **Testes:** `tests/scripts/test_shadow_week.py` (10), o teste novo do workflow e o do snapshot do `plants_week`. Mutantes que deixam os testes vermelhos: sem o filtro de travamento antes do alvo, sem o pulo do k com NaN, e os passos movidos para antes do commit da D+1.
- **Não conferido aqui:** uma emissão real com o `week_nwp_<D>` do Single Runs. A primeira vai ser a do primeiro `forecast-daily` depois do push. O formato é o mesmo `live_nwp_for_issue` que as usinas já usam, mas a paridade acima usa o previous-runs dos caches.

## Desvio (2026-11-23): o G142 lê só k = 2..4, com Holm m = 3

Fora do pré-registro: esta seção vem depois de `## Resultado`, e o sha do pré-registro (`algo_gate.prereg_sha`) continua `2c008fa7e81862d9321fa3d67d018ec7725476c0663fc64f6cd8daa57571e1b2`.

- **Decisão do autor** (23/11/2026, passada pela sessão orquestradora com a escolha "G142 em k = 2..4, m = 3; o #29 entra"): "as decisões estou de acordo". É a opção (a) do rascunho `docs/daily_ml/2026-11-10_rascunho_sol_week_k56.md`.
- **O fato:** os 13 logs travados (emissões de 07/11 a 22/11) só têm k = 2, 3 e 4. k = 5 e 6 nunca foram emitidos. Censo do `score` em 22/11, nos 16 dias de 07/11 a 22/11:
  - k = 5 e k = 6: 0 dias emitidos, 13 pulados na emissão (feature NaN) e 3 sem log;
  - k = 2..4: 13 emitidos e 3 sem log.
- **Causa:** a regra de versão (`select_version`, versões (k, k+1)) leva parte das horas de D+5 e D+6 às rodadas 06z e 18z do IFS com prazo acima de 144 h.
  - O Single Runs ao vivo não tem esses prazos. Em 13 dias, 624 células de radiação e 585 de vento ficaram NaN, todas desse tipo; as rodadas 00z e 12z nunca falharam.
  - O previous-runs do treino tem valor em todas essas células (jun–out/2026, versões 5 a 7: nenhuma NaN).
  - Além de 144 h, o arquivo também não é a rodada 18z: em 12/11 às 16:00 BRT (prazo de 145 h), o arquivo tem 429 W/m² e o ao vivo, 478.
  - A regra de buraco do pré-registro (nenhuma feature NaN é preenchida) então pula k = 5 e 6 todo dia. Como a leitura pedia n ≥ 90 em todo k, ela nunca aconteceria.
- **Nenhum resultado foi visto:**
  - k = 5 e 6 têm n = 0;
  - k = 2, 3 e 4 têm n = 10, 9 e 8 em 22/11, e o `score` só calcula skill e p com n ≥ 14;
  - até hoje não existe nenhum skill nem p do G142.
- **O que muda:**
  - o G142 vale para k = 2, 3 e 4, numa família de Holm própria com m = 3;
  - a leitura é uma só, no primeiro dia em que k = 2, 3 e 4 tiverem n ≥ 90;
  - k = 5 e 6 continuam emitidos quando der, com censo e pontuação no `score`, marcados "fora do portão (desvio 2026-11-23)", sem p de Holm. Não entram na prontidão nem no produto.
- **O que não muda:** os braços, os artefatos congelados, a perda, o teste (DM-HLN, h = k), o IC de bloco, n ≥ 90, α = 0,05, a regra do produto (os k válidos contíguos a partir de D+2) e os rótulos.
  - O `record` do IFS D+5..D+6 continua gravando, só como dado (10 requisições por dia). Desligá-lo mexe no `forecast-daily` e fica para o autor.
  - O comentário da `sol_week` em `config/shadow.toml` ("m = 5") não foi tocado: o arquivo só muda com o OK do autor.
- **Fora daqui:** consertar o insumo ao vivo de k = 5 e 6 (usar a rodada que o arquivo de fato tem além de 144 h, medida nos runners) é outra hipótese, com pré-registro próprio.
- **Código:** `GATE_LEADS = (2, 3, 4)` e `M_HOLM = 3` em `scripts/shadow_week.py`.
  - Teste: `tests/scripts/test_shadow_week.py::test_g142_reads_k_2_to_4_with_holm_m_3_and_shows_5_6_out_of_the_gate`, com o Holm escrito à mão como oráculo.
  - Ficou vermelho antes e verde depois. Três mutantes ficam vermelhos: m = 5, prontidão sobre os 5 k, e o rótulo sem o desvio.
