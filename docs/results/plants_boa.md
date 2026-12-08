# Combinação online das eólicas das usinas pelo CRPS (H77, sombra `plants_boa`)

## Pré-registro

Escrito em 2026-10-21 **antes** de qualquer código e de qualquer número desta hipótese. Nenhum peso online, CRPS, cobertura, RMSE ou pinball de uma combinação aprendida foi calculado antes do congelamento do texto desta seção, e nenhuma combinação dos cinco especialistas abaixo com pesos diferentes de 0,2/0,8 (produção) ou de 0,5/0,5 (H29) foi pontuada. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão por usina. Este documento entra num commit **sozinho** (item 7), antes do código.

### Origem da hipótese, e o que ela já viu

A ideia nasceu de uma pesquisa de literatura de 2026-10-21, **sem nenhuma medição**: a Bernstein Online Aggregation (BOA; Wintenberger, 2017, *Machine Learning* 106) aplicada quantil a quantil com a perda pinball, que aproxima a minimização do CRPS ("CRPS learning"; Berrisch e Ziel, 2023, *Journal of Econometrics*, arXiv 2102.00968), combina especialistas probabilísticos com pesos que mudam no tempo e por quantil e tem garantia de arrependimento contra a melhor combinação convexa fixa. Hoje a mistura das eólicas das usinas é **fixa**: `0,2 × LightGBM + 0,8 × média(AE, N-HiTS, TFT)`, cada membro com a própria correção de viés de 14 dias (`models.d1_ensemble.BLEND_W`, `de.mix_rows`, `plants_d1.mix_with_members`), o mesmo peso nos três quantis, nas 24 horas e em todos os dias.

O que já foi testado perto disto, e que esta hipótese **não repete**:

- **H24 e H25** (`sota_tournament_a.md`): 54 misturas fixas (1−w)·produção + w·candidato na validação de 2024, e o finalista 0,2/0,8, promovido em 2026-10-14. O peso 0,8 foi escolhido numa grade, com dados; aqui nenhum peso é escolhido com dados, os pesos são aprendidos online por uma regra fixada abaixo.
- **H29** (`sota_tournament_b.md`): a mistura quantílica 50/50 do LightGBM de produção com o EMOS/NGR (normal censurada, forma d, curva de potência isotônica por NWP, `emos_cn_d_iso`) venceu a regra declarada (+1,1 % e +1,3 % de RMSE do q50 no teste de 2025-01-01..2026-10-12) e **nunca foi implementada**; a ressalva dela (Cacimbas −0,010 MW em 2026) vale aqui. O EMOS entra como quinto especialista, com o código de `scripts/experiments/sota_b.py` sem retunar. Os números da H29 já foram vistos e o recorte do portão abaixo está dentro do teste dela: o portão é **necessário, nunca suficiente**.
- **H31** (`sota_tournament_b.md`): calibradores online (ACI, AgACI, PID) contra o estático, empate prático. Aquilo era online na **calibração** da faixa; aqui é online na **combinação** dos quantis antes da calibração, e o calibrador de produção fica igual por cima.
- **H68** (`ons_night_blend.md`): pesos convexos por série e por bloco escolhidos numa grade com o treino de 2025; nas usinas o portão G68 não valeu. Aqui não há grade nem treino de pesos.

Consequências, declaradas antes: (i) a ideia não viu nenhum número de combinação online, mas o período e o recorte já foram usados por H25, H29 e outros estudos das mesmas usinas; (ii) o veredito vem **somente** do prospectivo.

### Hipótese

Nas usinas eólicas, trocar a mistura fixa 0,2/0,8 por uma combinação BOA por quantil dos cinco especialistas reduz o CRPS completo da faixa entregue (depois da calibração de produção), com a cobertura do intervalo de 80 % em 0,80 ± 0,03, na Cacimbas, sem piora na Malhadinha. O mecanismo esperado: a qualidade relativa dos especialistas muda com o regime e com o quantil (o EMOS ganha no decil superior de vento, H29; os membros neurais ganham no q50, H25), e pesos online acompanham isso, o que uma mistura fixa não faz.

### Séries

`cacimbas` (prioridade) e `malhadinha` (controle, nunca pode piorar), as usinas eólicas de `config/plants.toml`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3 (Fortaleza). **A eólica do NE fica fora**: lá a produção emite só o LightGBM (`scripts/operational_d1.py`), os membros AE, N-HiTS e TFT existem só no experimento da H56 (`ne_wind_ensemble.md`, inconclusivo, fora da produção), e não há mistura fixa incumbente com que comparar. Levar a combinação ao NE é outro nome e outro registro.

### Os especialistas (fixados aqui; mudar qualquer item é outro nome e outro registro)

Cinco especialistas por usina, cada um com q10, q50 e q90 **depois** da própria correção de viés recente (`models.d1.WIND_BIAS`, por hora, 14 dias, histórico dos próprios q50 sem correção, exatamente como `plants_d1.mix_with_members` faz com os membros hoje):

1. **L**: o LightGBM quantílico de produção (GFS + IFS + ICON, `WIND_PARAMS`), com o viés;
2. **AE**, 3. **NH** (N-HiTS) e 4. **TFT**: os membros de `models.d1_ensemble.CONFIGS` como estão, ajustados por `de.fit_predict_month` no refit mensal de produção (`plants_d1.ensemble_walk_forward`), cada um com o próprio viés;
5. **EM**: o EMOS/NGR `emos_cn_d_iso` da H29 (`scripts/experiments/sota_b.py`), refeito no mesmo refit mensal, sem nenhum ajuste de hiperparâmetro, com a mesma correção de viés de histórico próprio.

O EMOS nunca rodou na produção: o código do estudo o porta tal como está no experimento, e um teste fixa que os quantis do EMOS portado batem com os do experimento num mês (diferença máxima > 1e-6 MW é defeito).

### A combinação (fixada aqui)

- **Regra:** BOA com o truque do gradiente (perda pinball linearizada no ponto combinado, como em Berrisch e Ziel, 2023), **pontual por quantil** (sem suavização entre quantis), separada por usina e por quantil τ ∈ {0,1; 0,5; 0,9}, pesos comuns às 24 horas-alvo.
- **Taxa de aprendizado e atualização dos pesos (implementação de referência):** a BOA adaptativa do pacote R `profoc` **versão 1.3.4** (`online(method = "boa", loss_function = "quantile", loss_gradient = TRUE, forget_regret = 0, fixed_share = 0, gamma = 1)`, sem suavização; código em `src/conline.cpp`, ramo `boa`, conferido em 2026-10-21). Por especialista k, com o arrependimento r_k,t do item seguinte (positivo quando o especialista foi melhor que a combinação): V_k,t = V_k,t−1 + r_k,t²; E_k,t = max(E_k,t−1; |r_k,t|); η_k,t = min(1 / (2 E_k,t); √(ln K / V_k,t)), com K = 5 (ln K = −ln 1/5, o peso inicial); R_k,t = R_k,t−1 + ½ (r_k,t − η_k,t r_k,t² + 2 E_k,t · 1{η_k,t r_k,t > ½}); pesos w_k,t+1 ∝ (1/5) · η_k,t · exp(η_k,t R_k,t), normalizados para somar 1; com E_k,t = 0 (nenhum arrependimento ainda), os pesos ficam em 1/5. É a forma da Figura 2 de Wintenberger (2017; arXiv 1404.1356v5, "The fully adaptive BOA procedure", passos 1 a 4, eq. (3), análise no Teorema 3.3), com a perda linearizada da eq. (2); a diferença declarada é que o artigo arredonda E para cima até uma potência de 2 (E_k,t = 2^(k+1)) com teto 1/E, e o `profoc` usa o máximo exato com teto 1/(2E). **Vale o `profoc` 1.3.4**: a implementação do estudo tem de reproduzir um exemplo resolvido gerado pelo `profoc` 1.3.4 (teste 6 abaixo). **Nenhuma busca**, nenhuma grade, nenhum valor escolhido com dados.
- **Janela:** cumulativa, sem esquecimento (fator de esquecimento 0), sem *fixed share*, pesos iniciais uniformes 1/5. O aprendizado começa no primeiro dia de emissão de 2025-01-01 em que os cinco especialistas existem e nunca é reiniciado (nem no refit mensal, nem no portão, nem no `start` da sombra).
- **Atualização:** uma por dia-alvo. Na emissão de D, o último dia-alvo com rótulo é D−1 (emitido em D−2; o rótulo de D−1 23:00 é o último antes do corte `data.operational.obs_cutoff`). O arrependimento do especialista k no dia-alvo t é r_k,t = (1/H) Σ_h g_h · (x̂_h − x_k,h) / cap, com g_h = 1{y_h ≤ x̂_h} − τ, x̂ o quantil combinado que foi emitido, x_k o do especialista, H as horas válidas e cap a capacidade da usina (`config/plants.toml`). Horas válidas: com realizado e sem parada programada. O dia só atualiza com os cinco especialistas presentes e H ≥ 12; senão os pesos carregam (o número desses dias é reportado).
- **Especialista ausente na emissão:** os pesos são renormalizados sobre os presentes (a mesma regra de `de.mix_rows`); sem nenhum, a linha fica com o L.
- **Monotonia:** depois da combinação, os três quantis de cada linha são ordenados (rearranjo); a fração de linhas rearranjadas é reportada.
- **Depois da combinação**, a receita é a de produção, sem outra mudança: o mesmo calibrador (`mondrian_median_aci`, com o histórico de resíduos da própria variante), o mesmo desconto das paradas programadas e o mesmo recorte em [0, capacidade].

### Braços

**P** = produção (mistura fixa 0,2/0,8), recalculada pelo mesmo código do estudo, que tem de reproduzir os caches de produção (diferença de q50 > 1e-6 MW em qualquer linha é defeito, e o estudo não é lido). **V** = a combinação BOA acima (a variante da sombra). **Vp** = placebo: V com a trajetória diária de pesos permutada entre os dias de emissão do recorte, semente 0, a **mesma** permutação para os três quantis (mantém a distribuição dos pesos e destrói a ligação com o dia). **Vu** (descritivo) = os cinco especialistas com pesos fixos 1/5: separa o efeito de acrescentar o EMOS e igualar os pesos do efeito de aprender online. Mesmas linhas em todos os braços (realizado e q50 finitos em todos), mesma calibração por cima.

### Janela e métricas

Aprendizado desde 2025-01-01 (aquecimento, não pontuado no portão); **recorte do portão: dias de emissão 2026-01-01..2026-10-12**, fora de qualquer seleção desta hipótese (nenhum parâmetro dela é escolhido com dados), horas sem parada programada, walk-forward com o refit mensal de produção.

- **Primária:** CRPS **completo** da faixa entregue, depois da calibração de produção (99 níveis, a definição do protocolo v3), ganho relativo 1 − CRPS_V / CRPS_P, IC 95 % de bloco móvel de 7 dias (`models.d1.block_bootstrap_skill`, 1000 sorteios, semente 0).
- **Guarda:** cobertura do intervalo de 80 % de V em 0,80 ± 0,03.
- **Secundária, com papel de condição (item 6):** ganho de RMSE do q50 de V contra P, mesmo IC.
- **Descritivas (não decidem):** os ganhos de Vu e Vp contra P; os ganhos em 2025 (aquecimento) e em 2026 separados; a trajetória dos pesos por quantil (média mensal e o peso máximo); pinball por quantil; P(y ≤ q50); o skill de V contra a referência forte R (H57), se R estiver em cache (item 4).

### Portão de entrada na família de Holm (política do ledger, item 6)

Calculado por `scripts/experiments/plants_boa.py --stage describe`, a criar depois do commit deste registro. A incumbente equivalente é a **produção** (a mistura fixa; `plants_cqr` e `plants_cutband` mudam só o calibrador). Por usina, a célula vale se, ao mesmo tempo, no recorte 2026-01-01..2026-10-12:

1. ganho de CRPS completo de V contra P com IC 95 % de bloco de 7 dias com limite inferior > 0;
2. ganho de RMSE do q50 de V contra P com IC 95 % de bloco de 7 dias com limite inferior > 0;
3. cobertura de V em 0,80 ± 0,03;
4. ganho de CRPS completo de V sobre o placebo Vp com estimativa pontual > 0;
5. P reproduz os caches de produção (item de defeito acima).

A Malhadinha é controle: se ela tiver CRPS completo ou RMSE do q50 de V contra P com IC 95 % de limite superior < 0, **nenhuma** célula entra, mesmo que a Cacimbas passe. Se Vu passar nos itens 1 a 3 e V não, o portão não vale para V: os pesos fixos 1/5 são outro nome e outro registro. O resultado é gravado na seção "Resultado", por commit, **antes** da declaração da sombra. Com as duas células, a família de promoção ganha **2** células; só a Cacimbas, **1**; nenhuma, a sombra fica **descritiva** (`family = false`) e o m não muda. O m de partida é o do placar na data da declaração (11 hoje; H75 pode somar células antes).

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho e depois em verde, no padrão de `test_features_ignore_everything_after_the_publication_cutoff` (`tests/models/test_curtailment_risk.py`):

1. **Envenenamento do futuro, tolerância zero.** Os pesos usados na emissão de D usam só rótulos ≤ D−1 23:00: corromper todo realizado posterior a D−1 23:00 e todos os quantis dos especialistas emitidos depois de D−1 deve deixar os pesos e os quantis de V de todas as emissões até D **idênticos** (diferença zero, sem tolerância). Corromper o realizado de D−1 23:00 ou anterior deve mudá-los, para provar que o teste não é vazio.
2. **Controle vermelho permanente.** Uma versão que atualiza com o dia-alvo D (o rótulo que só chega em D+1) tem de ser apanhada pelo teste 1.
3. **Simplex.** Em toda usina, quantil e dia, os pesos são não negativos e somam 1 (|Σ − 1| ≤ 1e-12), inclusive depois da renormalização com especialista ausente.
4. **Replay exato.** Recalcular do zero e avançar dia a dia a partir do estado gravado dão os mesmos pesos e os mesmos quantis, bit a bit; o replay de um log da sombra é exato.
5. **Sanidade da regra.** Com cinco especialistas idênticos, os pesos ficam em 1/5; com um especialista igual ao realizado, o peso dele cresce de forma monótona nas séries sintéticas do teste.
6. **Exemplo resolvido do `profoc`.** Uma série sintética pequena e fixa (K = 5, τ ∈ {0,1; 0,5; 0,9}, pelo menos 50 passos), rodada no `profoc` 1.3.4 com os argumentos acima, fica gravada como fixture com os pesos de cada passo; a implementação do estudo reproduz esses pesos com diferença máxima ≤ 1e-10. Sem o fixture, nenhum número é calculado.
7. **Produção intacta.** A produção é bit a bit igual com e sem a sombra.

### Comparação PRIMÁRIA (prospectiva, a única com poder de veredito)

Sombra `plants_boa` (`config/shadow.toml`, `scope = "plants"`, `techs = ["eol"]`, `primary = "crps"`), receita = V, com o estado dos pesos herdado do replay até o último dia-alvo rotulado antes do `start`. **Start:** a primeira segunda-feira depois do commit do código, escrita em `config/shadow.toml` no commit da declaração; nunca antes de o portão estar gravado. Log write-once em `data/forecasts/shadow/plants_boa/`, com `issued_at`, os pesos usados por quantil e os especialistas presentes. Falha da sombra nunca afeta a produção.

Placar `scripts/shadow.py scoreboard`, dias de emissão a partir do `start`, gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas e emissão nos dois braços; dias sem emissão da sombra não entram e **nunca são preenchidos**. **H77-C** (Cacimbas) e **H77-M** (Malhadinha): V contra a produção, CRPS completo diário. Teste: Diebold-Mariano com variância HAC (lag de 6 dias) e correção HLN (h = 1), `evaluation.significance.dm_test_by_day`, **Holm** sobre a família de promoção inteira na data da leitura (só as células que passaram o portão).

**Critério de aceitação**, por usina, mecânico, n ≥ 90 dias de emissão, todos ao mesmo tempo:

1. diferença média de CRPS completo de V contra a produção < 0 e p de Holm < 0,05;
2. ganho de RMSE do q50 com IC 95 % de bloco de 7 dias que exclui 0;
3. cobertura do intervalo de 80 % em 0,80 ± 0,03 e P(y ≤ q50) em 0,50 ± 0,05;
4. na Malhadinha, nenhuma piora: diferença média de CRPS completo contra a produção ≤ 0.

Rótulos: 1 a 4 → **candidata a promoção** (nada vira produção por este estudo; mudar a receita servida é decisão do Tier 1 e exige o gate de produção). CRPS significativamente pior (diferença > 0, p de Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Sem célula, os itens são lidos como descrição. Com n < 90, nada promove.

**Data da leitura:** o 90º dia de emissão válida mais 2 dias (atraso do ONS), uma vez, por usina; desliza um dia a cada dia sem emissão válida. Ler antes não dá veredito.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito)

A sombra passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem emissão válida, ou com algum dos cinco especialistas ausente, com pelo menos 30 dias de janela;
2. **acurácia:** com pelo menos 60 dias, skill de CRPS completo de V sobre a produção ≤ −3 % com limite superior do IC 95 % de bloco de 7 dias < 0, em qualquer usina;
3. **Malhadinha:** com pelo menos 60 dias, skill de CRPS completo < 0 com limite superior do IC < 0 na Malhadinha; a célula dela para, mesmo que a Cacimbas continue;
4. **cobertura:** com pelo menos 60 dias, cobertura do intervalo de 80 % fora de 0,80 ± 0,06 em qualquer usina;
5. **suplantada ou quebrada:** a receita de produção das usinas muda (a incumbente deixa de ser a mistura fixa), um especialista muda, ou um artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- Qualquer métrica de 2025-01-01..2026-10-12, inclusive o portão e a checagem do item 6.
- Qualquer dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras semanais e qualquer p-valor delas.
- Os braços Vu e Vp, os recortes por ano e por quantil e a trajetória dos pesos: descrevem, não decidem.
- Qualquer variante derivada depois de ver resultado (outra taxa de aprendizado, esquecimento, *fixed share*, suavização entre quantis, pesos por hora ou por bloco, outro conjunto de especialistas, sem o EMOS, combinação antes do viés): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, a mistura fixa, o calibrador nem a faixa servida das usinas. Não aparece no site, no digest semanal (`scripts/weekly_digest.py`, salvo a aplicação mecânica destas regras de abandono), nos endpoints nem em produto nenhum antes do veredito. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

O NE agregado e a solar; a reemissão da noite (H68) e a atualização da manhã; o ensemble do IFS ENS (H76, id reservado para registro próprio); combinação online da calibração (H31); especialistas novos.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/plants_boa.py --stage describe
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

Gerado por `scripts/experiments/plants_boa.py --stage gate` em 2026-10-21. Período de **desenvolvimento**: o aprendizado corre desde 2025-01-01 e o portão lê os dias de emissão 2026-01-01..2026-10-12. Estes números decidem só se a variante vira sombra, **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.

Insumos: o quadro de produção das usinas (`plants_d1.plant_frame`, GFS + IFS + ICON, `complete_rows`, série no vintage `04d5e55` dos caches de produção), o LightGBM de produção refeito no refit mensal (`WIND_PARAMS`), os membros AE, N-HiTS e TFT do cache walk-forward de produção, o EMOS `emos_cn_d_iso` da H29 (código de `sota_b.py` importado, sem retunar) refeito no mesmo refit mensal, cada especialista com a própria correção de viés de 14 dias, e o calibrador `mondrian_median_aci` por cima de cada braço. Paradas programadas: `config/outages.toml` (nenhuma nas duas usinas). Os 7 testes do pré-registro (`tests/experiments/test_plants_boa.py`: envenenamento com tolerância zero, controle vermelho permanente, simplex, replay exato, sanidade, exemplo resolvido do `profoc` 1.3.4 gerado em R 4.4.1 com `method = "boa"` e gravado em `tests/experiments/fixtures/`, produção intacta e o EMOS portado) passaram, vermelhos antes do código e verdes depois, antes deste número; o item 5 na forma corrigida pela seção "Desvio do pré-registro" (commit dc00faf), escrita antes deste número.

Checagens de defeito (todas têm de valer):

- Cacimbas: P contra os caches de produção, maior |Δq50| LightGBM 0.00e+00 (17646 linhas; 0 faltantes), semente final 0.00e+00 (17646; 0); EMOS portado contra o cache da H29, maior |Δq| 0.00e+00 MW em 17646 linhas (0 faltantes); L corrigido igual ao de produção: sim; simplex, maior |Σ−1| 3.3e-16, negativos não → ok.
- Malhadinha: P contra os caches de produção, maior |Δq50| LightGBM 0.00e+00 (17646 linhas; 0 faltantes), semente final 0.00e+00 (17646; 0); EMOS portado contra o cache da H29, maior |Δq| 0.00e+00 MW em 17646 linhas (0 faltantes); L corrigido igual ao de produção: sim; simplex, maior |Σ−1| 2.2e-16, negativos não → ok.

### Portão de entrada (recorte 2026-01-01..2026-10-12)

Ganho = 1 − CRPS_braço / CRPS_P (CRPS completo de 99 níveis da faixa entregue, em fração da capacidade) ou 1 − RMSE/RMSE_P do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Mesmas horas nos quatro braços (realizado, q50 e grade densa finitos em todos, sem parada programada).

| usina | dias | horas | CRPS/cap P / V / Vp / Vu | ganho CRPS V vs P | V vs Vp | RMSE P / V (MW) | ganho RMSE V vs P | cobertura 80 % V | P(y ≤ q50) V |
|---|---|---|---|---|---|---|---|---|---|
| Cacimbas | 282 (de 282) | 6678 | 0.1045 / 0.1053 / 0.1055 / 0.1051 | -0.74 % [-1.38; -0.32] | +0.22 % [-0.21; +0.57] | 16.253 / 16.373 | -0.74 % [-1.27; -0.34] | 0.806 | 0.514 |
| Malhadinha | 282 (de 282) | 6678 | 0.1057 / 0.1060 / 0.1058 / 0.1066 | -0.28 % [-1.30; +0.76] | -0.17 % [-0.39; +0.04] | 4.427 / 4.448 | -0.48 % [-1.53; +0.64] | 0.826 | 0.513 |

- Cacimbas: 1 (CRPS, IC > 0) não; 2 (RMSE do q50, IC > 0) não; 3 (cobertura em 0,80 ± 0,03) sim; 4 (CRPS de V sobre Vp, pontual > 0) sim; 5 (P reproduz os caches; EMOS, simplex) sim → célula não vale.
- Malhadinha: 1 (CRPS, IC > 0) não; 2 (RMSE do q50, IC > 0) não; 3 (cobertura em 0,80 ± 0,03) sim; 4 (CRPS de V sobre Vp, pontual > 0) não; 5 (P reproduz os caches; EMOS, simplex) sim → célula não vale.
- Veto da Malhadinha (CRPS ou RMSE de V contra P com limite superior < 0): não.

**Resultado do portão:** **não vale**: a hipótese fica **descritiva** (`family = false`), nada é emitido, nenhuma sombra é declarada e o m da família não muda.

<!-- G77 {"cells": [], "veto": false, "items": {"cacimbas": {"1_crps": false, "2_rmse": false, "3_coverage": true, "4_placebo": true, "5_equality": true}, "malhadinha": {"1_crps": false, "2_rmse": false, "3_coverage": true, "4_placebo": false, "5_equality": true}}} -->

### Descritivas (não decidem)

Vp e Vu contra P no recorte do portão, e o aquecimento de 2025 (dias de emissão 2025-01-01..2025-12-31, mesmas regras de linha):

| usina | CRPS Vp vs P | CRPS Vu vs P | RMSE Vp vs P | RMSE Vu vs P | 2025: CRPS V vs P | 2025: RMSE V vs P | 2025: CRPS Vu vs P | 2025: cobertura V |
|---|---|---|---|---|---|---|---|---|
| Cacimbas | -0.96 % [-1.57; -0.51] | -0.56 % [-0.90; -0.21] | -0.94 % [-1.47; -0.52] | -0.51 % [-0.83; -0.17] | +0.43 % [-0.17; +1.06] | +0.52 % [-0.12; +1.18] | +0.23 % [-0.00; +0.49] | 0.793 |
| Malhadinha | -0.11 % [-1.07; +0.99] | -0.89 % [-1.37; -0.41] | -0.33 % [-1.36; +0.80] | -0.62 % [-1.13; -0.07] | +0.34 % [-0.41; +1.03] | +0.20 % [-0.47; +0.83] | -0.01 % [-0.53; +0.44] | 0.790 |

Cobertura do intervalo de 80 %, P(y ≤ q50) e pinball/cap do q10 / q50 / q90 combinados (antes da calibração), no recorte do portão:

| usina | braço | cobertura | P(y ≤ q50) | pinball q10 / q50 / q90 |
|---|---|---|---|---|
| Cacimbas | P | 0.808 | 0.510 | 0.0304 / 0.0737 / 0.0331 |
| Cacimbas | V | 0.806 | 0.514 | 0.0304 / 0.0741 / 0.0332 |
| Cacimbas | Vp | 0.805 | 0.516 | 0.0305 / 0.0744 / 0.0331 |
| Cacimbas | Vu | 0.807 | 0.513 | 0.0303 / 0.0743 / 0.0333 |
| Malhadinha | P | 0.828 | 0.506 | 0.0308 / 0.0745 / 0.0325 |
| Malhadinha | V | 0.826 | 0.513 | 0.0309 / 0.0746 / 0.0327 |
| Malhadinha | Vp | 0.826 | 0.511 | 0.0312 / 0.0744 / 0.0326 |
| Malhadinha | Vu | 0.825 | 0.510 | 0.0310 / 0.0751 / 0.0331 |

Pesos de V (L / AE / NH / TFT / EM): média no recorte do portão e maior peso de cada especialista desde 2025-01-01, por quantil:

- Cacimbas: τ = 0.1: média 0.07 / 0.40 / 0.05 / 0.10 / 0.37, máximo 0.46 / 0.51 / 0.30 / 0.70 / 0.57; τ = 0.5: média 0.03 / 0.47 / 0.15 / 0.20 / 0.14, máximo 0.84 / 0.61 / 0.34 / 0.51 / 0.49; τ = 0.9: média 0.31 / 0.11 / 0.21 / 0.23 / 0.14, máximo 0.41 / 0.26 / 0.63 / 0.74 / 0.29. Dias de emissão sem atualização desde 2025-01-03: 9 de 645; linhas rearranjadas (quantis cruzados depois da combinação): 0.00 %.
- Malhadinha: τ = 0.1: média 0.04 / 0.29 / 0.07 / 0.25 / 0.35, máximo 0.45 / 0.44 / 0.63 / 0.65 / 0.72; τ = 0.5: média 0.13 / 0.04 / 0.07 / 0.73 / 0.03, máximo 0.48 / 0.34 / 0.51 / 0.84 / 0.29; τ = 0.9: média 0.18 / 0.03 / 0.13 / 0.62 / 0.04, máximo 0.71 / 0.23 / 0.55 / 0.72 / 0.32. Dias de emissão sem atualização desde 2025-01-03: 9 de 645; linhas rearranjadas (quantis cruzados depois da combinação): 0.00 %.

Média mensal dos pesos de V (L / AE / NH / TFT / EM), por quantil:


Cacimbas:

| mês | τ = 0,1 | τ = 0,5 | τ = 0,9 |
|---|---|---|---|
| 2025-01 | 0.18 / 0.15 / 0.13 / 0.43 / 0.10 | 0.33 / 0.14 / 0.15 / 0.20 / 0.18 | 0.15 / 0.15 / 0.38 / 0.23 / 0.09 |
| 2025-02 | 0.17 / 0.34 / 0.05 / 0.04 / 0.40 | 0.40 / 0.19 / 0.06 / 0.03 / 0.31 | 0.12 / 0.18 / 0.46 / 0.12 / 0.12 |
| 2025-03 | 0.22 / 0.25 / 0.04 / 0.02 / 0.47 | 0.31 / 0.20 / 0.08 / 0.03 / 0.38 | 0.15 / 0.19 / 0.36 / 0.12 / 0.17 |
| 2025-04 | 0.22 / 0.25 / 0.03 / 0.02 / 0.48 | 0.26 / 0.19 / 0.10 / 0.03 / 0.41 | 0.18 / 0.24 / 0.27 / 0.09 / 0.22 |
| 2025-05 | 0.17 / 0.27 / 0.03 / 0.02 / 0.51 | 0.15 / 0.26 / 0.10 / 0.05 / 0.45 | 0.14 / 0.19 / 0.34 / 0.13 / 0.20 |
| 2025-06 | 0.16 / 0.28 / 0.02 / 0.03 / 0.51 | 0.11 / 0.33 / 0.10 / 0.05 / 0.42 | 0.14 / 0.17 / 0.35 / 0.15 / 0.19 |
| 2025-07 | 0.13 / 0.28 / 0.03 / 0.03 / 0.53 | 0.07 / 0.44 / 0.08 / 0.04 / 0.36 | 0.13 / 0.19 / 0.33 / 0.16 / 0.19 |
| 2025-08 | 0.09 / 0.31 / 0.03 / 0.03 / 0.54 | 0.05 / 0.48 / 0.08 / 0.06 / 0.33 | 0.14 / 0.21 / 0.20 / 0.21 / 0.26 |
| 2025-09 | 0.09 / 0.40 / 0.04 / 0.04 / 0.44 | 0.06 / 0.52 / 0.08 / 0.09 / 0.25 | 0.15 / 0.17 / 0.21 / 0.21 / 0.25 |
| 2025-10 | 0.07 / 0.42 / 0.03 / 0.05 / 0.43 | 0.03 / 0.48 / 0.08 / 0.10 / 0.30 | 0.17 / 0.15 / 0.22 / 0.22 / 0.24 |
| 2025-11 | 0.07 / 0.45 / 0.03 / 0.06 / 0.39 | 0.03 / 0.46 / 0.09 / 0.13 / 0.29 | 0.21 / 0.14 / 0.20 / 0.23 / 0.23 |
| 2025-12 | 0.07 / 0.46 / 0.03 / 0.07 / 0.37 | 0.04 / 0.48 / 0.07 / 0.12 / 0.29 | 0.22 / 0.16 / 0.18 / 0.18 / 0.26 |
| 2026-01 | 0.06 / 0.49 / 0.03 / 0.07 / 0.34 | 0.03 / 0.57 / 0.09 / 0.09 / 0.22 | 0.21 / 0.19 / 0.17 / 0.14 / 0.28 |
| 2026-02 | 0.06 / 0.48 / 0.03 / 0.09 / 0.33 | 0.03 / 0.56 / 0.11 / 0.12 / 0.18 | 0.32 / 0.14 / 0.17 / 0.18 / 0.19 |
| 2026-03 | 0.07 / 0.49 / 0.04 / 0.09 / 0.31 | 0.02 / 0.57 / 0.11 / 0.14 / 0.15 | 0.36 / 0.12 / 0.17 / 0.19 / 0.16 |
| 2026-04 | 0.07 / 0.49 / 0.05 / 0.08 / 0.31 | 0.03 / 0.56 / 0.12 / 0.13 / 0.17 | 0.35 / 0.13 / 0.18 / 0.19 / 0.15 |
| 2026-05 | 0.07 / 0.45 / 0.05 / 0.08 / 0.35 | 0.03 / 0.54 / 0.12 / 0.11 / 0.19 | 0.39 / 0.12 / 0.18 / 0.18 / 0.14 |
| 2026-06 | 0.07 / 0.43 / 0.06 / 0.08 / 0.36 | 0.03 / 0.50 / 0.16 / 0.12 / 0.19 | 0.39 / 0.10 / 0.21 / 0.19 / 0.11 |
| 2026-07 | 0.08 / 0.37 / 0.07 / 0.10 / 0.38 | 0.04 / 0.40 / 0.22 / 0.20 / 0.14 | 0.29 / 0.08 / 0.26 / 0.26 / 0.10 |
| 2026-08 | 0.07 / 0.30 / 0.08 / 0.13 / 0.42 | 0.04 / 0.35 / 0.20 / 0.35 / 0.06 | 0.25 / 0.07 / 0.26 / 0.34 / 0.08 |
| 2026-09 | 0.08 / 0.22 / 0.08 / 0.16 / 0.47 | 0.05 / 0.27 / 0.20 / 0.45 / 0.04 | 0.28 / 0.08 / 0.23 / 0.34 / 0.07 |
| 2026-10 | 0.09 / 0.18 / 0.08 / 0.18 / 0.47 | 0.05 / 0.24 / 0.20 / 0.48 / 0.03 | 0.30 / 0.08 / 0.23 / 0.32 / 0.07 |

Malhadinha:

| mês | τ = 0,1 | τ = 0,5 | τ = 0,9 |
|---|---|---|---|
| 2025-01 | 0.17 / 0.19 / 0.25 / 0.18 / 0.20 | 0.25 / 0.13 / 0.24 / 0.29 / 0.10 | 0.29 / 0.12 / 0.29 / 0.21 / 0.09 |
| 2025-02 | 0.04 / 0.31 / 0.09 / 0.08 / 0.48 | 0.28 / 0.17 / 0.22 / 0.12 / 0.21 | 0.35 / 0.07 / 0.29 / 0.22 / 0.06 |
| 2025-03 | 0.06 / 0.31 / 0.07 / 0.04 / 0.53 | 0.23 / 0.23 / 0.22 / 0.06 / 0.27 | 0.28 / 0.07 / 0.42 / 0.16 / 0.07 |
| 2025-04 | 0.05 / 0.27 / 0.05 / 0.03 / 0.59 | 0.19 / 0.29 / 0.18 / 0.06 / 0.28 | 0.28 / 0.09 / 0.43 / 0.12 / 0.07 |
| 2025-05 | 0.04 / 0.25 / 0.05 / 0.03 / 0.62 | 0.17 / 0.29 / 0.20 / 0.09 / 0.25 | 0.29 / 0.06 / 0.46 / 0.14 / 0.05 |
| 2025-06 | 0.04 / 0.19 / 0.04 / 0.03 / 0.70 | 0.14 / 0.31 / 0.21 / 0.09 / 0.25 | 0.33 / 0.07 / 0.40 / 0.16 / 0.05 |
| 2025-07 | 0.03 / 0.23 / 0.05 / 0.05 / 0.64 | 0.11 / 0.26 / 0.30 / 0.16 / 0.17 | 0.37 / 0.06 / 0.33 / 0.20 / 0.04 |
| 2025-08 | 0.03 / 0.28 / 0.06 / 0.05 / 0.58 | 0.10 / 0.27 / 0.20 / 0.22 / 0.21 | 0.60 / 0.08 / 0.11 / 0.13 / 0.08 |
| 2025-09 | 0.03 / 0.29 / 0.07 / 0.10 / 0.51 | 0.13 / 0.11 / 0.26 / 0.38 / 0.11 | 0.63 / 0.05 / 0.12 / 0.14 / 0.06 |
| 2025-10 | 0.02 / 0.37 / 0.07 / 0.12 / 0.42 | 0.11 / 0.04 / 0.20 / 0.59 / 0.05 | 0.49 / 0.03 / 0.13 / 0.31 / 0.04 |
| 2025-11 | 0.02 / 0.41 / 0.08 / 0.20 / 0.29 | 0.08 / 0.03 / 0.13 / 0.73 / 0.03 | 0.36 / 0.02 / 0.14 / 0.45 / 0.04 |
| 2025-12 | 0.04 / 0.42 / 0.05 / 0.09 / 0.41 | 0.09 / 0.03 / 0.06 / 0.80 / 0.02 | 0.36 / 0.02 / 0.08 / 0.49 / 0.05 |
| 2026-01 | 0.04 / 0.40 / 0.03 / 0.10 / 0.43 | 0.09 / 0.03 / 0.04 / 0.82 / 0.02 | 0.32 / 0.03 / 0.07 / 0.52 / 0.07 |
| 2026-02 | 0.04 / 0.40 / 0.04 / 0.12 / 0.41 | 0.12 / 0.04 / 0.06 / 0.74 / 0.03 | 0.30 / 0.03 / 0.08 / 0.53 / 0.06 |
| 2026-03 | 0.04 / 0.36 / 0.05 / 0.14 / 0.41 | 0.12 / 0.05 / 0.05 / 0.75 / 0.02 | 0.18 / 0.03 / 0.09 / 0.66 / 0.04 |
| 2026-04 | 0.04 / 0.34 / 0.05 / 0.14 / 0.43 | 0.14 / 0.05 / 0.07 / 0.71 / 0.02 | 0.10 / 0.04 / 0.12 / 0.70 / 0.05 |
| 2026-05 | 0.04 / 0.30 / 0.06 / 0.16 / 0.44 | 0.19 / 0.05 / 0.06 / 0.67 / 0.03 | 0.12 / 0.03 / 0.12 / 0.69 / 0.04 |
| 2026-06 | 0.04 / 0.30 / 0.07 / 0.20 / 0.38 | 0.19 / 0.05 / 0.08 / 0.65 / 0.03 | 0.11 / 0.03 / 0.15 / 0.68 / 0.03 |
| 2026-07 | 0.05 / 0.26 / 0.10 / 0.29 / 0.30 | 0.13 / 0.04 / 0.10 / 0.70 / 0.03 | 0.14 / 0.03 / 0.18 / 0.63 / 0.03 |
| 2026-08 | 0.05 / 0.20 / 0.10 / 0.39 / 0.26 | 0.09 / 0.04 / 0.10 / 0.75 / 0.02 | 0.14 / 0.03 / 0.19 / 0.61 / 0.03 |
| 2026-09 | 0.06 / 0.13 / 0.09 / 0.55 / 0.18 | 0.09 / 0.04 / 0.08 / 0.77 / 0.02 | 0.19 / 0.03 / 0.19 / 0.57 / 0.03 |
| 2026-10 | 0.06 / 0.11 / 0.08 / 0.62 / 0.13 | 0.09 / 0.04 / 0.10 / 0.75 / 0.02 | 0.21 / 0.03 / 0.19 / 0.55 / 0.03 |

Contra a referência forte R da H57 (QR linear, cache `data/processed/strong_baseline/`, mesmo calibrador), no recorte:

- Cacimbas: P vs R RMSE +4.31 % [+2.77; +6.28], CRPS +2.87 % [+1.23; +4.77]; V vs R RMSE +3.61 % [+2.04; +5.53], CRPS +2.15 % [+0.55; +3.93].
- Malhadinha: P vs R RMSE +5.02 % [+3.32; +6.92], CRPS +3.60 % [+2.08; +5.29]; V vs R RMSE +4.57 % [+2.74; +6.70], CRPS +3.33 % [+1.42; +5.36].

## Desvio do pré-registro

Escrito em 2026-10-21, **antes** de qualquer número do portão (nenhum CRPS, RMSE, cobertura ou peso real foi calculado), num commit sozinho. A seção "## Pré-registro" não muda.

**O que está errado.** O item 5 ("com um especialista igual ao realizado, o peso dele cresce de forma monótona") contradiz a regra que o próprio registro torna vinculante (a BOA do `profoc` 1.3.4). No primeiro passo:

1. E₁ = |r₁| e V₁ = r₁², logo η₁ = min(1/(2|r₁|); √(ln 5)/|r₁|) = 1/(2|r₁|), e η₁r₁ = ±½ para todo especialista;
2. R₁ = ½(r₁ − η₁r₁²) vale r₁/4 (r₁ > 0) ou −¾|r₁| (r₁ < 0), então η₁R₁ = +1/8 ou −3/8, sem depender da escala;
3. w₁ ∝ η₁ exp(η₁R₁) = exp(±) / (2|r₁|): o peso é inversamente proporcional a |r₁|, e o especialista perfeito, cujo r₁ = pinball do quantil combinado é em geral o maior arrependimento positivo, **perde** peso no primeiro passo.

Evidência (sintética, sem dados reais): em 15 de 15 séries ruidosas (3 desenhos × 5 sementes: os especialistas do teste, e 4 especialistas y + N(0; 15) e y + N(0; 5), o quinto igual ao realizado), nos três τ, o peso do especialista perfeito cai no 1º update (às vezes também no 3º) e depois sobe a ≈ 0,99. No exemplo resolvido gerado pelo próprio `profoc` 1.3.4 (fixture do teste 6), o especialista de quantis invertidos, o pior por construção, recebe peso 0,66 em τ = 0,5 depois do passo 1.

**A checagem que substitui a do item 5 (fixada agora, antes de qualquer número do portão).** Nas mesmas 15 séries (3 desenhos × 5 sementes, todos os τ), com pelo menos 60 updates: o peso do especialista perfeito, **médio entre as 5 sementes** de cada desenho e τ, é não decrescente do update 2 em diante (tolerância de arredondamento 1e-12) e passa de 0,9 até o update 60. Nenhuma série é escolhida para passar: os desenhos e as sementes são os já usados no diagnóstico acima. A outra metade do item 5 (cinco especialistas idênticos → 1/5) fica como está.

**Alcance.** É a correção de uma afirmação de sanidade errada, não do método, da métrica nem do portão: a regra, os especialistas, os braços, o recorte, as métricas e os critérios do portão e da sombra ficam exatamente como registrados. A garantia vinculante da regra continua sendo o teste 6: a implementação reproduz o exemplo do `profoc` 1.3.4 com diferença máxima de 3,9e-15 (limite 1e-10).
