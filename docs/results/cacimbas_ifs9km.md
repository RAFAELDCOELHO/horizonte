# IFS de 9 km no D+1 da Cacimbas (H58)

## Pré-registro

Escrito e congelado em 2026-10-18 **antes** de baixar qualquer valor do `ecmwf_ifs` (9 km) e antes de qualquer número de acurácia de A, B ou do placebo. Tudo abaixo vale como evidência de **desenvolvimento**: o período 2025-26 já foi visto por vários estudos do projeto (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). Pela política do ledger, este teste é descritivo: se passar, o destino é uma sombra prospectiva (≥ 90 dias), nunca produção. O congelamento é a extração `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/cacimbas_ifs9km.md | shasum -a 256` (da linha "## Pré-registro" até antes de "## Resultado"); o hash e a hora UTC estão em "Resultado".

### Hipótese

O ECMWF IFS de 9 km (Open-Meteo `ecmwf_ifs`), no lugar do IFS de 0,25° (`ecmwf_ifs025`) ou somado a ele, reduz o RMSE do q50 do D+1 da usina Cacimbas (CE, 86,1 MW, escarpa da Ibiapaba) em pelo menos 2 %, sem piorar o CRPS completo. H0: o IFS de 9 km não traz informação além de GFS + IFS 0,25° + ICON.

O que já se sabe: GFS + IFS 0,25° + ICON entrou em produção em `multi_nwp.md`; o AIFS como 4º NWP deu só +0,92 % na Cacimbas e não passou o critério (`aifs_d1.md`); a pesquisa do dia (do briefing, não medida neste estudo) disse que o `ecmwf_ifs` tem `previous_day1` desde 2025-10-01, com cerca de 7 % de buracos no `wind_speed_100m`, e atraso de publicação de 6,7 h, que cabe na regra de 8 h dos outros NWPs (`MODEL_AVAILABILITY_DELAY`). Não há nenhum resultado de acurácia do 9 km.

### Série e receita (sem retunar)

Só `cacimbas` (ONS, alvo D+1 00 a 23 h, emissão em D às 13:00 BRT, observações até D-1 23:00, UTC-3). A receita é a do **membro LightGBM** das usinas eólicas, como no AIFS: `plants_d1.recipe` (`WIND_PARAMS` + parada antecipada), depois a correção de viés de 14 dias (`apply_bias`, `WIND_BIAS`), depois o calibrador de produção `CALIBRATOR["eol"]` por `evaluation.probabilistic.dense_walk_forward` (que também entrega a grade alinhada de 99 níveis do CRPS completo). A receita só usa o sítio da própria usina (`nwp_sites=[plant.id]`): **não há vizinho**, e o 9 km é baixado só no ponto da Cacimbas.

**Limitação declarada: o conjunto de produção não é rodado.** A Cacimbas emite `0,2 x LightGBM + 0,8 x média(Analog Ensemble, N-HiTS, TFT)`. Os membros do conjunto leem uma lista fixa de NWPs (`models.d1_ensemble.MODELS`, `nn_cov_cols`: GFS, IFS 0,25°, ICON) que não pode ser trocada sem editar produção, e treiná-los em 3 a 9 meses de histórico não representaria a produção. O teste é sobre o membro LightGBM; o ganho no conjunto pode ser menor (o LightGBM pesa 0,2 na mistura servida). Isso fica como limitação, não como resultado, e a sombra, se houver, precisa decidir o que fazer com os membros.

### Braços (mesmas linhas, mesmo modelo, mesmos hiperparâmetros, mesma calibração)

- **P (produção):** `BASE_FEATURES` + 5 colunas por NWP (radiação, vento a 100 m, nuvens, temperatura e a radiação da hora seguinte) de GFS, IFS 0,25° e ICON.
- **A (troca):** P sem as colunas do IFS 0,25° (`nwp_ifs_*`) e com as do 9 km (`nwp_ifs9_*`): o 9 km no lugar do 0,25°. Mesmo número de colunas que P.
- **B (soma):** P mais as colunas do 9 km: 4 NWPs.
- **Placebo (controle, não é braço):** P mais as colunas do 9 km com dias inteiros embaralhados (`multi_nwp.shuffle_days`, semente 0): o piso de ruído de somar 5 colunas e de uma janela curta. Para A, que não muda a contagem de colunas, o placebo de B é o mesmo piso de ruído do modelo nesta janela.
- **Informativos (fora do critério):** `P_longo` (a produção como está, treino desde 2024-03-01), pontuada nas mesmas linhas, mede quanto a janela curta custa; B contra A; A e B contra `P_longo`.

### Janelas e a estratégia para o histórico curto

O 9 km só existe desde 2025-10-01 (cerca de 12,5 meses até hoje). **Estratégia escolhida, antes de ver qualquer número:** janela casada e curta, sem emendar produtos.

- Todos os braços (P, A, B, placebo) treinam só com `issue_date` >= **2025-10-01**. Nenhuma linha anterior entra, e **nenhum valor do 9 km é inventado ou emendado** com o 0,25° (trocar as colunas "só onde houver" misturaria dois produtos com resoluções e vieses diferentes numa mesma feature e esconderia o efeito que se quer medir).
- Walk-forward com refit mensal (`fit_plant_model`, alvos <= D-1 23:00 do primeiro dia do mês) **a partir de 2026-01-01** (92 dias de treino no primeiro refit). Janeiro a março de 2026 são aquecimento do calibrador (janela de até 60 dias por hora) e da correção de viés (14 dias), **não pontuados**.
- **Teste (pontuado): dias de emissão a partir de 2026-04-01** até o último com alvo observado (cerca de 6,5 meses, ~195 dias). Escolhido porque o calibrador de 60 dias fica cheio com 3 meses de aquecimento e porque 2026-04 foi a alternativa proposta no briefing; não há como pontuar antes sem aquecer menos que a janela do calibrador.
- Consequências assumidas: o teste cobre abril a outubro (a estação de ventos fortes da Ibiapaba, e não o primeiro trimestre); o modelo de cada mês treina com 3 a 9 meses, bem menos que a produção (31 meses), e é esperado que todos os braços fiquem piores que `P_longo`. O estudo compara os braços entre si na mesma janela; o ganho do 9 km pode ser diferente com mais histórico.
- Se o 9 km tiver o primeiro valor não nulo depois de 2025-10-01, as linhas sem dado caem pela regra de buraco abaixo, nos quatro braços.

### Buracos do 9 km

Regra de produção do `build_d1_frame`, sem preencher nada: um buraco na rodada agendada (`previous_day1`) usa a rodada mais velha da mesma hora (`previous_day2`), uma previsão real publicada antes, então o ponto-no-tempo se mantém; um buraco em todas as rodadas fica NaN. As linhas observadas com NaN em qualquer coluna de NWP saem **dos quatro braços** (as mesmas linhas).

Duas travas, antes de pontuar: (1) linhas descartadas > 3 % das observadas da janela (o limite de `MAX_DROPPED_SHARE`); (2) linhas em que o 9 km caiu na rodada mais velha, **por causa do 9 km** (marcadas no quadro de 4 NWPs e não no de 3), > 10 % das observadas. A produção hoje recusa treinar com mais de 3 % de rodada mais velha (`assert_fresh_run_share`); o limite de 10 % aqui é maior de propósito, porque o buraco de ~7 % do vento já é conhecido, e é declarado como uma das coisas que a sombra tem de resolver. Se qualquer trava disparar, o estudo não pontua e o veredito é **inconclusiva por dados**, com as duas parcelas relatadas.

### Métricas

- **Primárias:** (a) RMSE do q50 (MW), todas as horas dos dias pontuados; ganho = 1 - RMSE(braço)/RMSE(P); IC 95 % por `models.d1.block_bootstrap_skill` (bloco móvel de **7 dias**, 1000 sorteios, semente 0); valor-p unilateral (H1: o braço é melhor que P) = fração de 10 000 sorteios do mesmo bloco de 7 dias com ganho <= 0, com +1 no numerador e no denominador (`aifs_d1.gain_draws`, `one_sided_p`). (b) CRPS **completo** (grade alinhada de 99 níveis, `crps_dense_per_obs`) do braço contra P, ganho = 1 - CRPS(braço)/CRPS(P), IC 95 % de bloco de 7 dias de 1000 sorteios.
- **Condições:** cobertura do intervalo calibrado de 80 % do braço em [0,77; 0,83]; ganho de RMSE do braço contra P > 0 em **cada trimestre de calendário com pelo menos 60 dias pontuados** (abril a junho e julho a setembro; outubro, com ~16 dias, só é relatado); ganho de RMSE do placebo <= 1 %.
- **Descritivas:** CRPS de 3 pontos, largura, cobertura bruta, confiabilidade do PIT nos níveis 0,1 / 0,5 / 0,9, e os ganhos dos braços informativos.

### Critério (fixado aqui)

Família de Holm **m = 2** (A contra P e B contra P, valor-p do RMSE; o resto não entra). Um braço **passa** se cumpre **todas**: (1) ganho de RMSE >= 2 % e p ajustado por Holm <= 0,025; (2) ganho de CRPS completo > 0 com o limite inferior do IC 95 % > 0; (3) cobertura em [0,77; 0,83]; (4) ganho de RMSE > 0 em cada trimestre com >= 60 dias; (5) ganho de RMSE do placebo <= 1 %.

- **Passou (descritivo; candidato a sombra prospectiva):** pelo menos um braço passa. Se os dois passam, o candidato é o de maior ganho de RMSE, e A se a diferença for menor que 0,5 ponto (A custa o mesmo número de chamadas que a produção, B custa mais uma).
- **Rejeitada:** nenhum braço passa e o limite superior do IC 95 % do ganho de RMSE é < 2 % nos dois (os dados excluem 2 %).
- **Inconclusiva:** o resto (o IC ainda comporta 2 % em algum braço). Com ~195 dias de teste o IC de uma usina é largo; este é o desfecho mais provável de um efeito pequeno.
- **Inconclusiva por dados:** uma das travas de buraco dispara.

Nada vira produção por este estudo. O valor-p e o veredito são descritivos: o período já foi visto por muitos estudos (ver o ledger).

### O que a sombra precisaria (se passar; nada é implementado agora)

1. Registrar `ecmwf_ifs` em `NWP_MODELS` (tag `ifs9`) e em `MODEL_AVAILABILITY_DELAY` em `src/data/sources/open_meteo.py` (este estudo faz isso só no processo, em `cacimbas_ifs9km.register_model`), e conferir que a Single Runs API serve o `ecmwf_ifs` com a mesma rodada do `previous_day1/2` (não testado aqui).
2. Um artefato próprio da variante, treinado com o histórico que houver (hoje ~12,5 meses, contra 31 do IFS 0,25°), com fallback para o artefato sem o 9 km como nos outros NWPs; relaxar ou tratar a trava de rodada mais velha (3 % na produção, ~7 % de buraco no vento a 100 m).
3. Decidir os membros do conjunto (`d1_ensemble.MODELS` é fixo): sombra só do LightGBM (0,2 do peso) ou parametrizar a lista de NWPs.
4. Custo de cota: uma chamada a mais por emissão (o 9 km no ponto, 4 variáveis) e a atualização diária do cache `data/raw/open_meteo/ecmwf_ifs/`.
5. Contar a variante na família de Holm de promoção do placar (`config/shadow.toml`), gravar o pré-registro antes da primeira emissão, n >= 90 dias, DM-HLN, CRPS completo alinhado como métrica primária (`config/eval_protocol.toml`).

### Cota da Open-Meteo

Teto de **300 chamadas ponderadas** antes das 00:15 UTC (a cota diária está quase esgotada e reinicia por volta de 00:00 UTC). Plano: duas requisições de previsões históricas (`previous-runs-api`), só no ponto da Cacimbas, `models=ecmwf_ifs`, as 4 variáveis da receita (`shortwave_radiation`, `wind_speed_100m`, `cloud_cover`, `temperature_2m`) x `previous_day1/2` = 8 colunas: 2025-10-01 a 2025-12-31 (92 dias, peso 6,6) e 2026-01-01 a 2026-10-20 (294 dias, peso 21,0), total estimado **27,6**. Cache em `data/raw/open_meteo/ecmwf_ifs/cacimbas/{2025,2026}.parquet`, sem refetch se o arquivo existir. O custo real é reportado em "Resultado".

### Antes do congelamento (transparência)

Uma execução de teste de mecânica com o cache do IFS 0,25° fazendo o papel do 9 km (`--standin`; gravada em `data/processed/cacimbas_ifs9km/standin/`) foi feita antes do congelamento. Ela só prova que a máquina roda e que A == P quando as duas fontes são idênticas (ganho exato 0). Os únicos números de acurácia vistos foram os que não dependem do 9 km: RMSE do q50 do braço P (~16,6 MW em abril a 16 de outubro), o custo da janela curta (`P_longo` melhor que P em ~3,5 %) e o ruído do placebo (~+0,5 %). Nenhum desses números orientou um limiar: `GAIN_MIN`, `PLACEBO_MAX` e as janelas estavam no código antes.

### Como rodar

```
PYTHONPATH=src:scripts python scripts/experiments/cacimbas_ifs9km.py --stage fetch      # 2 requisições, ~28 de peso
PYTHONPATH=src:scripts python scripts/experiments/cacimbas_ifs9km.py --stage evaluate   # ~5 min a frio
```

## Resultado

Executado em 2026-10-18. Ordem dos fatos (UTC):

| passo | quando | o quê |
|---|---|---|
| teste de mecânica | antes das 20:30 | `--standin` (IFS 0,25° no papel do 9 km): A == P exato, ver "Antes do congelamento" |
| congelamento | 20:30:40 | sha256 do texto de "Pré-registro": `0b7a7e5efb083366f6bb73ca109c3d9997a1f4624dfd4b3afddcf32d0839486e` |
| download | 20:30:46 a 20:30:48 | `data/raw/open_meteo/ecmwf_ifs/cacimbas/{2025,2026}.parquet` (2 requisições) |
| execução | 20:31 a 20:37 | `--stage evaluate` (oficial) e `--stage evaluate --waive-guards` (pós-hoc); a pós-hoc foi refeita do zero com `--recompute` e o `results.json` saiu idêntico |

Hashes dos artefatos: `scripts/experiments/cacimbas_ifs9km.py` sha256 `7f8a62291506…76289`; `tests/experiments/test_cacimbas_ifs9km.py` sha256 `52506863ec77…d7f441`; caches do 9 km `2025.parquet` sha256 `994b92de7a99…952b`, `2026.parquet` sha256 `944aec487836…62e86`; `data/processed/cacimbas_ifs9km/posthoc/results.json` sha256 `568417090ae0…45016`.

**Cota da Open-Meteo gasta: 2 requisições, 27,5 de peso (6,6 + 20,9), contra o teto de 300; nenhuma outra chamada à Open-Meteo.** Tudo rodou antes das 00:15 UTC, sem esperar o reinício.

### Dados do 9 km

Cache: 2025-09-30 21:00 a 2026-10-20 20:00 (BRT). Os buracos **não são uniformes**: são blocos de dias inteiros. `wind_speed_100m_previous_day1` nulo em 19 % das horas de março, 47 % de abril e 19 % de maio de 2026 (e 0 % nos outros meses de 2025-10 a 2026-10); `previous_day2` nulo em 16 % de abril e 19 % de maio; a rodada mais velha resgata parte (234 linhas, 2,6 %), mas em abril e maio as duas rodadas faltam juntas em dias inteiros. A temperatura a 2 m tem o mesmo padrão. O 7 % do briefing é a média; a distribuição é de 3 meses ruins e o resto limpo.

### Veredito oficial (regra pré-registrada): **inconclusiva por dados**

A janela de treino e teste (issue_date >= 2025-10-01) tem 9.144 linhas observadas. Depois do fallback para a rodada mais velha, **785 (8,6 %)** ficam com buraco em alguma coluna de NWP e saem dos quatro braços (162 delas já saíam por buracos de outros NWPs; 623, 6,8 %, são do 9 km), acima do limite de 3 % da trava (1). A trava (2) não dispara: 234 linhas (2,6 %) usaram a rodada mais velha por causa do 9 km, abaixo de 10 %. Pela regra, o estudo não pontua e o veredito oficial é **inconclusiva por dados**. Saída: `data/processed/cacimbas_ifs9km/results.json`.

### Pós-hoc, com as travas dispensadas (`--waive-guards`): descritivo, **não conta para o veredito**

Mesma máquina, mesmas linhas nos quatro braços, mesmos critérios aplicados mecanicamente, rodados depois de ver que a trava (1) disparou. Teste: 2026-04-12 a 2026-10-16, **178 dias, 4.162 horas** (os dias com buraco saíram dos quatro braços: 70 dias pontuados no 2º trimestre, de 91, e o primeiro dia comum é 12 de abril; 92 no 3º, 16 em outubro). O ganho é 1 − RMSE(braço)/RMSE(P), IC 95 % de bloco móvel de 7 dias.

| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS completo (MW) | ganho de CRPS completo vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |
|---|---|---|---|---|---|---|
| P, GFS+IFS 0,25°+ICON | 16,561 | — | 9,215 | — | 0,806 (0,763) | 42,5 |
| A, 9 km no lugar do 0,25° | 16,518 | +0,26 % (−1,72; +1,93) | 9,177 | +0,41 % (−1,32; +2,09) | 0,810 (0,754) | 42,0 |
| B, P + 9 km | 16,465 | +0,58 % (−0,33; +1,38) | 9,156 | +0,65 % (−0,32; +1,51) | 0,807 (0,757) | 42,2 |
| placebo (B com dias embaralhados) | 16,629 | −0,41 % (−0,96; −0,03) | 9,269 | −0,59 % (−1,26; −0,14) | 0,808 (0,765) | 42,9 |
| P_longo (treino desde 2024-03) | 16,105 | +2,75 % (+0,87; +4,29) | 8,950 | +2,87 % (+1,12; +4,31) | 0,806 (0,813) | 40,9 |

- **p unilateral e Holm (m = 2):** A 0,4536 / 0,4536; B 0,1250 / 0,2500. Nenhum chega perto de 0,025.
- **Por trimestre (ganho de RMSE):** A: 2º tri +1,06 %, 3º tri −0,34 % (falha a condição 4), outubro (16 dias, só relatado) −0,20 %. B: +0,70 % e +0,61 %, outubro −0,35 %. Placebo: +0,09 %, −0,89 %, +0,01 %.
- **Condições do critério:** A falha RMSE (< 2 %), CRPS completo (IC inclui 0) e trimestres; B falha RMSE e CRPS completo (IC inclui 0). Cobertura (0,81 e 0,807) e placebo (−0,41 %) passam nos dois.
- **Leitura pela regra:** o limite superior do IC do ganho de RMSE é 1,93 % em A e 1,38 % em B, ambos < 2 %: pela regra pré-registrada seria **rejeitada** (os dados excluem 2 %, por pouco no A). Isso é descritivo e visto depois da trava.
- **Descritivos:** B contra A +0,32 % (−1,02; +1,73); A contra `P_longo` −2,56 % (−4,83; +0,10), B contra `P_longo` −2,23 % (−3,98; −0,25): a janela curta (3 a 9 meses de treino) custa cerca de 2,7 % de RMSE, mais que qualquer efeito do 9 km. PIT nos níveis 0,1 / 0,5 / 0,9: P 0,097 / 0,501 / 0,901; A 0,092 / 0,504 / 0,901; B 0,095 / 0,505 / 0,900 (bem calibrados).

### Leitura honesta

- O 9 km não mostrou ganho: B é +0,6 % (positivo nos dois trimestres cheios, mas IC de −0,3 a +1,4 %), A é ~0. O melhor caso é B, que fica cerca de 1 ponto acima do placebo (−0,4 %, somar 5 colunas de ruído custa um pouco nesta janela), muito abaixo do limiar de 2 %.
- O poder é baixo: 178 dias, uma usina, IC de ±1,5 a ±1,8 pontos. Um efeito de 1 % não seria detectado; o estudo só exclui ganhos acima de ~2 % (A) e ~1,4 % (B).
- Seis meses e meio de abril a outubro, a época de vento forte da Ibiapaba, e não o primeiro trimestre; o treino é de 3 a 9 meses por mês. Não há como testar o 9 km com mais histórico antes de o arquivo crescer.
- Não cobre o conjunto de produção (LightGBM pesa 0,2): o ganho no conjunto seria no máximo o do membro LightGBM aqui.
- Os buracos do 9 km em março a maio de 2026 (dias inteiros sem as duas rodadas) são um achado operacional por si: uma sombra com o 9 km cairia no artefato sem 9 km nesses dias.

### Desvios do protocolo

1. A trava (1) disparou; o estudo oficial parou como previsto ("inconclusiva por dados"). A execução pós-hoc com `--waive-guards` foi adicionada depois de ver isso, rotulada e separada do veredito (`posthoc/`). Nada do pré-registro foi mudado.
2. O script foi reformatado (`ruff format`, quebra de linhas longas) entre a primeira execução pós-hoc e a segunda; o `results.json` refeito do zero é idêntico byte a byte ao da primeira.
3. As travas, os braços e os limiares não mudaram. O 7 % de buracos do briefing não era uniforme (ver "Dados do 9 km").

### Recomendação

Sem sombra pelo 9 km. Se a pergunta voltar quando o arquivo tiver ≥ 24 meses e sem os blocos de buracos, repetir com o pré-registro novo (família m = 2 de novo); a sombra, se um dia houver, precisa do que está em "O que a sombra precisaria".

### Reprodução

```
PYTHONPATH=src:scripts python scripts/experiments/cacimbas_ifs9km.py --stage fetch                 # 2 requisições, peso 27,5
PYTHONPATH=src:scripts python scripts/experiments/cacimbas_ifs9km.py --stage evaluate              # oficial: inconclusiva por dados
PYTHONPATH=src:scripts python scripts/experiments/cacimbas_ifs9km.py --stage evaluate --waive-guards   # pós-hoc, ~1,5 min
```

Saídas brutas (fora do git): `data/processed/cacimbas_ifs9km/{results.json,report.md}`, `.../posthoc/`, `.../standin/`.
