# Eólica do NE com a curva de potência membro a membro do IFS ENS (H90)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `scripts/experiments/ne_ifs_ens.py` (H76: a leitura dos membros, `member_speeds`, `interpolate`, `ens_features`, e os braços), `scripts/operational_d1.py` (`walk_forward`, `fit_month_model`, `obs_cutoff`), `src/models/d1.py` (`_PARAMS`, `SCALED_FEATURES`, o alvo `y / scale`), `docs/results/ne_ifs_ens.md` e `docs/results/ons_compare_ne.md`. **Nenhum dado** de `data/raw/ifs_ens/` foi aberto nesta sessão, nenhuma curva de potência foi ajustada e nenhum vento foi comparado com a geração. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (a primeira que vier, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H90a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Uma sombra prospectiva pediria a sua própria declaração e o seu próprio registro, por quem a declara (Tier 1); este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

Ideia I20 do levantamento de 2026-10-23: pós-processamento membro a membro do ensemble (MOS por membro). A H76 (`ne_ifs_ens.md`) levou o IFS ENS ao modelo da eólica do NE só por **momentos marginais por sítio** (média, p10, p90 e desvio-padrão dos 51 ventos em cada um dos três sítios, 12 colunas) e ganhou +2,04 % [+0,52; +3,71] de CRPS completo contra a produção (sombra `ne_ens`, descritiva, desde 2026-10-23); a H82 somou essas colunas ao plano de corte do ONS (+4,96 %). Os momentos por sítio jogam fora duas coisas que o ensemble tem: (i) a **coerência espacial de cada membro** (o membro 7 pode ter vento forte em Fortaleza **e** em Mossoró ao mesmo tempo, ou não; os momentos marginais não distinguem os dois casos), e (ii) a **não linearidade da curva de potência** (a média da geração dos membros não é a geração do vento médio, e a dispersão da geração depende de em que trecho da curva o vento cai). Uma curva de potência aprendida, aplicada a cada membro com os três sítios juntos, entrega a distribuição prevista da **geração** em vez da do vento.

O que motiva, medido antes: nas horas sem corte (corte do NE ≤ 1 % do potencial) o `val_previsao` do ONS erra menos que a produção, skill de RMSE −0,249 [−0,362; −0,163] (`ons_compare_ne.md`, tabela "O que o número diz de verdade"), sob a ressalva de que o ONS publica ~7 h depois. Ali a diferença não é o corte, é meteorologia e conversão em potência.

O que já foi testado perto disto, e que esta hipótese **não repete**:

- **H76** (`ne_ifs_ens.md`): os mesmos dados, como momentos do vento. Aqui as colunas são momentos da **geração prevista por membro**, e a H76 entra como braço de comparação (E), não como referência a vencer só por número de colunas.
- **H51** (`ramp_power_curve.md`): a sensibilidade da curva de potência e a dispersão entre modelos no **conformal**; rejeitada. Aqui a curva entra como feature do modelo, e o calibrador é o de produção.
- **H79** (`day_scenarios.md`): cenários do dia por cópula empírica; outra pergunta (faixa da energia do dia).
- **H88** (`leaf_cdf.md`): a forma da CDF; não usa o ensemble.

Consequências, declaradas antes: o período já foi usado por muitos estudos da eólica do NE, inclusive a H76 com estes mesmos dados, e o recorte de 2026 foi visto pela H76 e pela H82; o portão G90 é **necessário, nunca suficiente**, e por isso exige vencer o braço E da H76, não só a produção.

### Hipótese

Na eólica do NE, acrescentar às 12 colunas da H76 (e à receita de produção) a distribuição da geração prevista por membro, obtida passando o vento a 100 m de cada um dos 51 membros, nos três sítios juntos, por uma curva de potência aprendida no treino do mês, reduz o CRPS completo da D+1 contra a produção **e** contra o braço E da H76, sem ser um efeito de colunas quaisquer (placebo).

### Série

`ne_eol` (eólica agregada do NE, `ons_hourly`), alvo D+1 00 a 23 h, emissão em D 13:00 BRT. Tudo em UTC−3 (Fortaleza). A solar e as usinas ficam **fora**. Célula única: **m = 1**, IC de 95 %.

### Dados

- **Ensemble:** os arquivos já gravados em `data/raw/ifs_ens/runs/` pela H76 (dynamical.org, `ecmwf-ifs-ens-forecast-15-day-0-25-degree`, u e v a 100 m de cada membro, prazos 24..54 h, nos pontos de grade de Fortaleza, Mossoró e Caetité). Nada é baixado: o estudo só lê esses arquivos e recusa a rede (abaixo).
- **Vento de cada membro e hora-alvo:** exatamente o da H76 (`ne_ifs_ens.member_speeds` e `ne_ifs_ens.interpolate`, reusados sem cópia): `sqrt(u² + v²)` membro a membro nos prazos 27, 30, …, 51 h da corrida das **00 UTC de D**, interpolação linear no tempo membro a membro para a hora-alvo (prazos 27..50 h). Nenhuma corrida posterior às 00 UTC de D entra; corrida ausente ou incompleta deixa as colunas NaN naquela hora (nenhuma estatística parcial), como na H76.
- **Quadro e alvo:** o quadro de produção da eólica do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP descartadas) com `y` e `scale` (máximo móvel de 365 dias no corte, o mesmo divisor do alvo da produção).
- **Sem rede:** os caches de NWP são lidos como estão (`NEML_NWP_OFFLINE=1` e a guarda `offline` do padrão de `leaf_cdf`/`ne_solar_ens`, que recusa qualquer conexão). Uma tentativa de rede para o estudo.

### A curva de potência (fixada aqui; mudar qualquer item é outro nome e outro registro)

Uma função `f(w_fortaleza, w_mossoro, w_caetite, hora) → y / scale`, um LightGBM de regressão com estes parâmetros, todos fixados sem olhar dado: `objective = "l2"`, `n_estimators = 200`, `num_leaves = 15`, `learning_rate = 0.05`, `min_child_samples = 500`, `monotone_constraints = [+1, +1, +1, 0]` (não decrescente nos três ventos, livre na hora-alvo 0..23), `random_state = 0`, `deterministic = True`, `force_row_wise = True`, `n_jobs = 3`, `verbose = -1`. Sem recorte da saída.

- **Linhas de ajuste da curva do mês M:** as linhas de treino do modelo de produção do mês M (as de `fit_month_model`: `issue_date` ≥ `NWP_TRAIN_START` e `target_time` ≤ `obs_cutoff(M)`) com `y` finito, `scale` > 0 e os 3 × 51 ventos finitos. Cada linha vira **51 linhas de ajuste**, uma por membro m, com entrada (vento do membro m nos três sítios, hora) e o mesmo rótulo `y / scale`. O mesmo índice de membro nos três sítios: a coerência espacial do membro é preservada.
- **Geração prevista por membro:** `g_m = f(w_m, hora)`, m = 1..51, para cada linha.
- **Ajuste cruzado (as linhas de treino nunca recebem uma curva que viu o próprio rótulo):** para o mês M, os dias de emissão das linhas de ajuste, em ordem, são divididos em **K = 5 blocos contíguos** (`numpy.array_split`); as colunas das linhas de treino do bloco k vêm da curva ajustada nos outros 4 blocos; as colunas das linhas do mês M (as pontuadas) vêm da curva ajustada em todas as linhas de ajuste do mês M. Para cada mês M a curva e as colunas são refeitas (6 ajustes por mês), e o modelo quantílico do mês M é ajustado e prevê com essas colunas. Linhas sem os ventos (antes de 2024-04-01, ou corrida ausente) ficam NaN, tratadas nativamente pelo LightGBM.

### As features (fixadas aqui)

Sobre os 51 valores `g_m` de cada linha (em unidades de `y / scale`, **sem** passar por `SCALED_FEATURES`):

1. `mos_mean`: média;
2. `mos_p10`, 3. `mos_p50` e 4. `mos_p90`: quantis 0,1, 0,5 e 0,9 (`numpy.quantile`, método linear);
5. `mos_sd`: desvio-padrão (ddof = 0).

São **5 colunas**. A receita fora delas é a de produção da eólica do NE (modelo b multi-NWP), sem nenhuma outra mudança: o mesmo quadro, `models.d1._PARAMS` sem ajuste, a mesma grade de quantis, o mesmo refit mensal walk-forward com `NWP_TRAIN_START` = 2024-03-01, o mesmo calibrador (`CALIBRATOR["eol"]` = `mondrian_median_aci`) com o mesmo aquecimento (a partir de 2024-10-01) e o mesmo recorte em [0, capacidade SIGA da eólica do NE no dia de emissão]. Parâmetros livres escolhidos com dados: **0**.

### Braços

Todos sobre as mesmas linhas.

- **P** = produção, recalculada pelo estudo, que tem de reproduzir o cache `operational_d1_preds_eol_b_mnwp.parquet` **bit a bit** (|Δ| máximo de q0.1, q0.5 e q0.9 = 0, nenhuma linha faltante); senão o estudo para antes de calcular os outros braços.
- **E** = P + as 12 colunas da H76 (`ne_ifs_ens.ENS_COLS`), recalculado; tem de reproduzir o braço E gravado pela H76a (`data/processed/ne_ifs_ens/arm_E.parquet`, |Δq50| máximo = 0 nas linhas em comum); senão o estudo para.
- **G** (descritivo) = P + as 5 colunas `mos_*` ("no lugar" dos momentos).
- **EG** = P + as 12 colunas da H76 + as 5 colunas `mos_*` (o braço **primário**, "junto" com os momentos).
- **EGp** (placebo) = EG com as 5 colunas `mos_*` permutadas entre dias de emissão dentro de cada mês-calendário (`sol_twostage.placebo_days`: semente 0, as 24 horas e as 5 colunas de um dia vão juntas do dia doador), no treino e na previsão de cada mês; as 12 colunas da H76 **não** são permutadas.

### H90a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal (nenhum ajuste, nem o da curva, vê o mês que pontua). Linhas pontuadas: as horas com realizado, q50, intervalo entregue e grade densa (99 níveis) finitos em todos os braços (a eólica não tem filtro de horas de dia).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada e recortada) de EG contra P, `1 − CRPS_EG / CRPS_P`, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0; `night_blend.crps_block_skill`, como na H76).
- **Secundárias:** EG contra E e EG contra EGp (CRPS, IC 95 %); ganho do RMSE do q50 de EG contra P e contra E (IC 95 %, `models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026 separados; cobertura do intervalo entregue de 80 %; largura; P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10).
- **Descritivas (não decidem):** G contra P e contra E; EGp contra P; E contra P (deve repetir a H76a); o ganho de EG contra E por tercil de `mos_sd` do dia (média nas 24 horas; tercis sobre os dias pontuados); a importância (ganho, somada nos três quantis) das 17 colunas no último ajuste de EG; o RMSE de `mos_mean × scale` contra `y` nas linhas pontuadas, e o mesmo RMSE da curva sobre as suas próprias linhas de ajuste e fora da dobra no último mês (diagnóstico do ajuste cruzado); o número de dias e linhas sem corrida; o skill contra a referência forte R da H57, se R da eólica do NE estiver em cache (item 4 da política).

#### Portão G90 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_ens_members.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra a produção:** ganho de EG contra P ≥ **2,0 %** (estimativa pontual) **e** limite inferior do IC 95 % > 0;
2. **Acima dos momentos:** ganho de CRPS completo de EG contra E com limite inferior do IC 95 % > 0;
3. **Placebo:** ganho de CRPS completo de EG contra EGp com limite inferior do IC 95 % > 0;
4. **Estabilidade:** estimativa pontual do ganho de CRPS de EG contra P > 0 em 2025 **e** ≥ 0 em 2026, e de EG contra E ≥ 0 em 2025 **e** em 2026;
5. **RMSE do q50:** ganho pontual de EG contra P ≥ 0 **e** contra E ≥ 0;
6. **Calibração sem piora:** cobertura do intervalo entregue de 80 % de EG em **0,80 ± 0,03** e desvio máximo do PIT de 10 classes de EG **menor ou igual** ao de P mais 0,01;
7. **Igualdade:** P reproduz o cache de produção bit a bit e E reproduz o braço E da H76a (acima).

Se G passar nos itens 1, 2, 4, 5 e 6 (com G no lugar de EG) e EG não passar no portão, o portão **não vale**: "só a curva, sem os momentos" é outro nome e outro registro. Se G90 vale, a variante é **candidata a sombra** `ne_ens_mos` (rótulo máximo; declarar é decisão do Tier 1, por commit à parte, com a sua fonte ao vivo, que seria a mesma da `ne_ens`, e o seu próprio registro prospectivo). Se não vale, fica **descritiva**, nada é emitido. O resultado de G90 é gravado na seção "Resultado", por commit, antes de qualquer declaração.

#### Ressalva de fonte

A mesma da H76: o dataset é uma reconstrução da dynamical.org, lida depois; a pontualidade da corrida das 00 UTC foi medida (`dynamical_punctuality.md`) e é a fonte ao vivo da `ne_ens`.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_ens_members.py`:

1. **Corrida certa.** Para cada dia de emissão D, as 5 colunas vêm só da corrida das 00 UTC de D e dos prazos 27..51 h; mudar qualquer outra corrida (inclusive a das 00 UTC de D+1) não muda nada.
2. **Envenenamento do futuro, tolerância zero.** Corromper o realizado e todo NWP (determinístico e ensemble) de corridas e horas posteriores ao corte de produção do primeiro dia D de um mês do recorte deve deixar as colunas e os quantis de EG (brutos, intervalo e grade densa) de todos os dias de emissão até D **idênticos** (diferença zero). Envenenar a partir de D−2 deve mudá-los, para provar que o teste não é vazio.
3. **Controle vermelho permanente.** Uma versão que lê a corrida das 00 UTC de D+1 tem de ser apanhada pelo teste 2.
4. **Membro a membro e sítios juntos.** Com membros sintéticos e uma curva não linear conhecida: as colunas são estatísticas de `f` aplicada a cada membro com os três sítios do **mesmo** membro; uma versão que aplica `f` ao vento médio dos membros, ou que embaralha o índice de membro entre sítios, falha.
5. **Ajuste cruzado.** Corromper o rótulo das linhas de ajuste do bloco k não muda as colunas das linhas de treino do bloco k (mudam as dos outros blocos e as do mês pontuado); uma versão que dá às linhas de treino a curva de todas as linhas falha.
6. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** a curva e o modelo do mês M só leem rótulos com `target_time` ≤ `obs_cutoff(M)`; o P do estudo é `operational_d1.walk_forward` bit a bit, e rodar o estudo não altera o quadro, o ensemble nem a lista de features.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_ens`** (o braço E, ativa e descritiva desde 2026-10-23). A variante só entraria na família de promoção se G90 valesse **e** EG vencesse E no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50 (o recorte foi visto pela H76, pela H82 e por este portão, o que é declarado). Entrando, m passaria de 11 a 12; sem isso, fica descritiva e m continua 11. A checagem é reportada; nada é declarado por este estudo.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G90; os braços G, E e EGp contra P, os recortes por ano e por tercil de `mos_sd`, o diagnóstico da curva e a importância (descrevem, não decidem); qualquer variante derivada depois de ver o resultado (outros parâmetros da curva, outra forma funcional, curva por sítio, outras entradas da curva como a direção do vento, o mês ou o NWP determinístico, outros quantis, outro K, só a média da curva, o plano de corte do ONS junto, a solar, as usinas, o AIFS ENS, o GEFS): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, o calibrador nem a faixa servida da eólica do NE, nem `src/`, `config/`, workflows ou o site. Não declara sombra. Não baixa dado nem acessa a rede. Não aparece no site, no digest, nos endpoints nem em produto nenhum. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

A solar do NE e as usinas (Cacimbas seria um registro seguinte, só depois deste resultado), a combinação com o plano de corte do ONS (H82), a curva no conformal (H51), o AIFS ENS e o GEFS, e a fonte ao vivo de uma eventual sombra.

### Leituras que o registro deixa ao código

- O formato do `gate.json` e dos arquivos de `data/processed/ne_ens_members/`.
- A ordem das linhas de ajuste da curva antes do LightGBM (fixa e determinística).

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts nice -n 15 python scripts/experiments/ne_ens_members.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_ens_members.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G90), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.

Insumos: o quadro de produção da eólica do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP descartadas, caches de NWP lidos offline), o realizado de `data/raw/ons/ne_eol` (até 2026-10-12 23:00:00-03:00), o IFS ENS já gravado pela H76 em `data/raw/ifs_ens/runs/` (snapshot(s) QT8GVBQPVMGSZQ9G56B0, YQMXKJC7QXTT2W0VZY50, lido em 2026-10-21, 2026-10-22; 935 corridas 00 UTC de 2024-04-01 a 2026-10-22, 51 membros), a capacidade SIGA do dia de emissão para o recorte e o calibrador `mondrian_median_aci`. Os testes de vazamento do pré-registro (`tests/experiments/test_ne_ens_members.py`) passaram, vistos vermelhos antes e verdes depois, antes deste número.

### Verificações

- **Igualdade (item 7):** P contra `operational_d1_preds_eol_b_mnwp.parquet` (2024-10-01..2026-10-11): 17622 linhas, 0 faltantes, maior |Δ| de q0.1/q0.5/q0.9 = 0.00e+00 MW; E contra o braço E da H76a: 17622 linhas em comum (de 17622), maior |Δq50| = 0.00e+00 MW → reproduzem.
- **Dias sem corrida** na janela (as 5 colunas NaN): 0 (nenhum); horas pontuadas sem as colunas: 0.
- Horas pontuadas: 15414 em 646 dias de emissão (2025-01-01..2026-10-11), as mesmas nos cinco braços (realizado, q50, intervalo e grade densa finitos em todos).

### Portão G90

Ganho = 1 − CRPS_braço / CRPS_ref (CRPS completo, 99 níveis, distribuição alinhada e recortada) ou 1 − RMSE_braço / RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura, largura e P(y ≤ q50) do intervalo de 80 % entregue; PIT = desvio máximo do histograma de 10 classes para 0,10.

| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | CRPS 2025 vs P | CRPS 2026 vs P | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | — | — | — | — | 0.803 | 5032 | 0.614 | 0.0380 |
| E | 1098.8 | 2042.7 | +2.04 % [+0.52; +3.71] | +3.04 % [+1.41; +4.79] | +2.47 % [+0.54; +4.87] | +1.44 % [-0.68; +3.85] | 0.805 | 4967 | 0.594 | 0.0290 |
| G | 1076.0 | 2003.3 | +4.08 % [+2.16; +6.12] | +4.92 % [+2.85; +7.26] | +4.54 % [+1.84; +7.41] | +3.43 % [+0.65; +5.98] | 0.802 | 4866 | 0.600 | 0.0336 |
| EG | 1063.6 | 1979.8 | +5.18 % [+2.91; +7.51] | +6.03 % [+3.53; +8.88] | +6.03 % [+2.79; +9.29] | +3.97 % [+0.98; +7.07] | 0.803 | 4817 | 0.593 | 0.0308 |
| EGp | 1090.7 | 2028.8 | +2.77 % [+1.11; +4.57] | +3.70 % [+2.00; +5.55] | +3.37 % [+1.35; +5.82] | +1.92 % [-0.58; +4.53] | 0.804 | 4875 | 0.591 | 0.0312 |

EG contra E: CRPS +3.20 % [+1.48; +4.78], RMSE +3.08 % [+0.98; +5.10]; 2025 CRPS +3.65 % [+1.11; +5.78], 2026 +2.56 % [+0.67; +4.52].
EG contra o placebo EGp: CRPS +2.48 % [+0.82; +4.18], RMSE +2.42 % [+0.42; +4.46].
G contra E (descritivo): CRPS +2.08 % [+0.46; +3.47], RMSE +1.93 % [+0.05; +3.68].

Itens de EG: 1 (CRPS contra P ≥ 2 % e IC > 0) vale; 2 (contra E com IC > 0) vale; 3 (contra EGp com IC > 0) vale; 4 (contra P > 0 em 2025 e ≥ 0 em 2026; contra E ≥ 0 nos dois) vale; 5 (RMSE do q50 contra P e contra E ≥ 0) vale; 6 (cobertura 0,80 ± 0,03 e PIT ≤ P + 0,01) vale; 7 (igualdade) vale.

Itens de G (regra "só a curva"): 1 (CRPS contra P ≥ 2 % e IC > 0) vale; 2 (contra E com IC > 0) vale; 4 (contra P > 0 em 2025 e ≥ 0 em 2026; contra E ≥ 0 nos dois) vale; 5 (RMSE do q50 contra P e contra E ≥ 0) vale; 6 (cobertura 0,80 ± 0,03 e PIT ≤ P + 0,01) vale.

**Resultado de G90:** **vale**: a variante EG é **candidata a sombra** `ne_ens_mos` (declarar é decisão do Tier 1, por commit à parte, com o seu próprio registro prospectivo).

<!-- G90 {"holds": true, "items": {"1_crps": true, "2_over_E": true, "3_placebo": true, "4_years": true, "5_rmse": true, "6_calib": true, "7_equality": true}, "g_alone": false, "family": true} -->

### Checagem do item 6 da política (família de Holm)

Recorte 2026-01-01..2026-10-12 (281 dias, 6654 horas), EG contra E (a `ne_ens`, incumbente equivalente): CRPS +2.56 % [+0.67; +4.52], RMSE do q50 +2.38 % [+0.43; +4.50]; EG contra P (descritivo): CRPS +3.97 % [+0.98; +7.07], RMSE +6.00 % [+3.16; +9.11]. G90 vale e os dois IC contra E ficam acima de 0: entraria na família (m = 11 → 12).

### Descritivas (não decidem)

Cobertura do intervalo de 80 %, largura média (MW) e P(y ≤ q50), total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):

| braço | cobertura (total; blocos) | largura (total; blocos) | P(y ≤ q50) (total; blocos) |
|---|---|---|---|
| P | 0.803; 0.805 / 0.801 / 0.800 / 0.805 | 5032; 5125 / 5015 / 4732 / 5256 | 0.614; 0.511 / 0.717 / 0.682 / 0.545 |
| E | 0.805; 0.809 / 0.799 / 0.803 / 0.809 | 4967; 5103 / 5087 / 4610 / 5066 | 0.594; 0.493 / 0.687 / 0.664 / 0.533 |
| G | 0.802; 0.802 / 0.804 / 0.798 / 0.803 | 4866; 4742 / 5072 / 4646 / 5002 | 0.600; 0.525 / 0.680 / 0.648 / 0.546 |
| EG | 0.803; 0.804 / 0.803 / 0.802 / 0.803 | 4817; 4592 / 5048 / 4712 / 4915 | 0.593; 0.510 / 0.666 / 0.646 / 0.552 |
| EGp | 0.804; 0.807 / 0.800 / 0.803 / 0.805 | 4875; 4895 / 4993 / 4617 / 4995 | 0.591; 0.482 / 0.683 / 0.671 / 0.528 |

Ganho de EG contra E por tercil de `mos_sd` do dia (cortes 0.0522 e 0.0682, em y/scale):

- baixa (216 dias): CRPS +1.53 % [-0.87; +3.98], RMSE +0.64 % [-1.86; +3.42].
- média (215 dias): CRPS +2.31 % [-0.27; +4.67], RMSE +2.25 % [-0.81; +5.07].
- alta (215 dias): CRPS +5.36 % [+2.73; +8.17], RMSE +5.73 % [+1.80; +9.26].

A curva sozinha: RMSE de `mos_mean × scale` contra o realizado nas horas pontuadas 2454 MW (RMSE do q50 de P 2107 MW). No último mês (2026-10-01, 21726 linhas de ajuste), RMSE de `mos_mean` contra `y / scale` dentro da amostra 0.1039 e fora da dobra 0.1153.

Importância (ganho, somado nos três quantis) no último ajuste de EG (mês 2026-10-01, 77 colunas): as 12 colunas da H76 somam 8.6 %, as 5 `mos_*` 45.4 % (`mos_mean` 25.7 %, `mos_p10` 12.6 %, `mos_p50` 4.6 %, `mos_p90` 1.2 %, `mos_sd` 1.3 %); as oito maiores: `mos_mean` 25.7 %, `mos_p10` 12.6 %, `mos_p50` 4.6 %, `same_hour_d1` 4.1 %, `doy_sin` 3.8 %, `doy_cos` 3.3 %, `dow` 3.0 %, `last_obs` 2.4 %.

Contra a referência forte R da H57: não há R da eólica do NE em cache (`data/processed/strong_baseline/` só tem as usinas), então esta descritiva fica sem número (o pré-registro a pede só se R estiver em cache).

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão (nenhuma curva ajustada em dado real, nenhum modelo com as colunas `mos_*` em dado real, nenhum CRPS, RMSE, cobertura ou importância calculado; o código e os testes só rodaram no mundo sintético dos testes), no mesmo commit do código. A seção "## Pré-registro" não muda (sha256 `c6a1309d924f…135a01`). São leituras que o texto deixou ao código; nenhuma muda o método, as métricas, os braços ou o portão.

1. **Bloco de uma linha de treino sem rótulo.** Os 5 blocos são cortes dos dias de emissão das linhas de ajuste (com `y` finito); uma linha de treino com os ventos mas sem `y` recebe o bloco do último início de bloco anterior ao seu dia de emissão (`numpy.searchsorted`) e a curva dos outros blocos; uma linha anterior ao primeiro bloco fica NaN.
2. **Placebo mês a mês.** As colunas `mos_*` dependem do mês M (ajuste cruzado), então o EGp aplica `placebo_days` ao quadro de cada mês; os doadores dependem só dos dias de emissão do quadro (os mesmos em todos os meses), então a permutação é a mesma em todos os meses. Um doador sem as colunas naquele mês (fora do treino e do mês pontuado) deixa NaN.
3. **Igualdade do E.** A comparação com a H76a é a do q0.5 **entregue** (recortado), que é o que `arm_E.parquet` guarda, nas linhas (dia de emissão, hora) em comum; o quadro de hoje pode ter dias de emissão depois dos da H76a, e essas linhas não entram na conta.
4. **PIT.** `evaluation.probabilistic.pit_values` (semente 0) sobre a grade densa entregue de 99 níveis, e `algo_gate.pit_max_dev` (desvio máximo do histograma de 10 classes para 0,10), como na H83 e na H87.
5. **Tercis de `mos_sd`.** Média de `mos_sd` nas 24 horas do dia de emissão (as colunas do mês pontuado), tercis sobre os dias pontuados que têm a média; dias sem ela ficam num grupo à parte.
6. **Diagnóstico da curva.** "Dentro da amostra" = a curva do mês aplicada às suas próprias linhas de ajuste; "fora da dobra" = as colunas do ajuste cruzado nas mesmas linhas; os dois em RMSE de `mos_mean` contra `y / scale`, reportados para o último mês.
7. **Importância.** O ajuste de EG do último mês é refeito com as colunas daquele mês (`month_columns` e `fit_month_model`, o mesmo ajuste do walk-forward).
8. **Sem rede.** `ne_solar_ens.offline` (caches de NWP só locais, toda conexão recusada) é chamado antes de ler o quadro.

## Conferências do resultado (2026-10-24, depois do número)

Feitas depois de G90, porque o resultado é forte e o resultado surpreendente é o mais suspeito; não mudam o método nem o portão.

1. **Envenenamento no dado real.** Com o quadro real, `month_columns` dos meses 2025-06 e 2026-03, com os rótulos depois de `obs_cutoff(M)` corrompidos (`y × 3 + 5000`), devolve as colunas das linhas de treino e do mês pontuado **idênticas** (diferença zero); corrompendo a partir de 10 dias antes do corte, elas mudam (o teste não é vazio). Linhas de ajuste: 10 200 e 16 752.
2. **Determinismo contra uma execução anterior.** Uma segunda execução de `--stage describe` (13:40–13:47 BRT, load médio de 5 min entre 5,1 e 13,2, outra sessão rodando junto) gravou os 12 arquivos de `data/processed/ne_ens_members/` (os cinco braços, as cinco grades densas, `mos.parquet`, `gate.json`) **byte a byte iguais** aos da primeira (13:30–13:37).
3. **Leitura do placebo.** EGp ainda ganha +2,77 % de P e fica acima de E (+2,04 %): as colunas `mos_*` permutadas dentro do mês ainda carregam o nível do mês (a curva sobre o vento de outro dia do mesmo mês), como o placebo da H81. O ganho específico do dia é o de EG contra EGp, +2,48 % [+0,82; +4,18].
4. **Nota de processo.** A primeira gravação do resultado caiu no meio do texto do pré-registro (a função própria de escrita achava `## Desvio do pré-registro` citado na prosa); nada foi commitado assim. A escrita passou a ser `algo_gate.write_result` (fronteiras em início de linha), com teste visto vermelho e depois verde, e o resultado foi regravado pela segunda execução; o sha256 do pré-registro confere (`c6a1309d924f`).
5. **Revisão independente (fable-advisor, 2026-10-24).** Sem vazamento achado: as fronteiras do corte (curva, `scale` e modelo quantílico), o ajuste cruzado, a corrida das 00 UTC de D e os testes passaram na revisão. O placebo é **conservador**: os doadores do mesmo mês incluem dias posteriores a D, então EGp carrega o regime do mês, inclusive o futuro dentro dele, e isso puxa EG contra EGp para 0, nunca para longe dele. O risco que decide não é vazamento, é a transposição: cerca de metade do +5,18 % contra P é efeito de nível do mês, então o número com peso é EG contra E (+3,20 %), e só a sombra prospectiva decide. Ajuste pedido pela revisão: as checagens "o envenenamento muda os outros blocos e o mês pontuado" do teste de ajuste cruzado passaram a comparar com `equal_nan=True` (antes passariam sem testar nada se houvesse NaN); continuam verdes. Uma sombra ao vivo teria de refazer o mesmo ajuste cruzado a cada refit mensal.

## Declaração da sombra (2026-10-24)

**Autorização.** O usuário aprovou declarar esta sombra em 2026-10-24, na conversa com o orquestrador, depois da recomendação "sombra sim, troca da produção não", com as palavras: "show, então faz isso". A autorização cobre só a sombra `ne_ens_mos`: nada muda no que é servido (site, digest, placar público, endpoints), nem na emissão, na receita ou no calibrador de produção.

**O que o pré-registro decidiu, e é seguido.** A variante é o braço EG (receita de produção da eólica do NE + as 12 colunas da H76 + as 5 colunas `mos_*`), na série `ne_eol`; a fonte ao vivo é a da `ne_ens` (a corrida das 00 UTC de D da dynamical.org, lida na hora da emissão); a incumbente equivalente é a `ne_ens`; G90 valeu (7 de 7) e a checagem do item 6 contra a `ne_ens` também (2026-01-01..2026-10-12: CRPS +2,56 % [+0,67; +4,52], RMSE do q50 +2,38 % [+0,43; +4,50]), então `family = true` e a família de promoção vai de **m = 11 para m = 12** (a 12ª célula). Nada do período 2025-01-01..2026-10-12 tem poder de veredito.

**Registro prospectivo (H90b), escrito antes de qualquer emissão.** O pré-registro não fixou as leituras abaixo; ficam fixadas aqui, antes de qualquer número prospectivo, e cada uma vai também no relatório ao autor:

- `config/shadow.toml`: `name = "ne_ens_mos"`, `scope = "ne"`, `techs = ["eol"]`, **`start = "2026-10-25"`** (o dia seguinte a esta declaração), `status = "active"`, `family = true`.
- **Primária:** `primary = "crps"`, o CRPS completo alinhado de 99 níveis, que é a métrica primária do protocolo (`config/eval_protocol.toml`) e a do portão G90; DM-HLN sobre a perda diária contra a **produção**, Holm da família de promoção com m = 12, n ≥ 90 dias de emissão prospectivos (primeira leitura possível por volta de 2027-01-24).
- **Sem `versus`.** O pré-registro nomeia a `ne_ens` só como a incumbente da checagem do item 6, não pede uma célula prospectiva contra ela; uma célula `ne_ens_mos vs ne_ens` na família seria a 13ª e não é declarada aqui. A comparação com a `ne_ens` no prospectivo fica para o autor decidir.
- **Receita ao vivo, a do braço EG:** os 51 membros da corrida das 00 UTC de D que a `ne_ens` já lê (a mesma leitura e o mesmo snapshot do servidor, nenhuma segunda ida à rede: `shadow_ens.ens_input` guarda os ventos dos membros ao lado das 12 colunas); exceção, apontada na revisão independente de 2026-10-24: se num disparo a `ne_ens` for gravada e a `ne_ens_mos` falhar, o disparo seguinte relê a loja só para a `ne_ens_mos`, ainda a corrida das 00 UTC de D e antes da primeira hora-alvo, e o `ens_snapshot` e o `issued_at` dos dois logs desse dia podem diferir (cada log carrega o próprio insumo, e a reemissão continua bit a bit), interpolados membro a membro na hora-alvo como na H76/H90 (`ne_ens_members.member_winds`); a curva de potência do mês do artefato, ajustada no refit mensal sobre **todas** as linhas de ajuste do mês, que é a curva que o walk-forward da H90 dá às linhas do mês pontuado (`shadow_ens.fit_month_curve`, igual a `month_columns` com diferença 0 nos testes); as linhas de treino do modelo quantílico com as colunas do ajuste cruzado em 5 blocos contíguos (`month_columns`); o modelo `fit_month_model` com as 72 features de produção + 12 + 5; o calibrador de produção (`mondrian_median_aci`) sobre a semente walk-forward do braço EG (`eol_ens_mos_seed.parquet`, H90, 2024-10-01..2026-10-11) mais os logs próprios; recorte em [0, capacidade].
- **Sem a corrida completa, não emite:** corrida ausente, incompleta, com NaN ou sem os ventos dos membros = nenhuma emissão naquele dia, nunca preenchida depois, nunca outra corrida. O log (`data/forecasts/shadow/ne_ens_mos/D+1_<D>.parquet`, gravado uma vez, antes da primeira hora-alvo) leva a fonte, a corrida, o snapshot do servidor, os pontos de grade, as 12 + 5 colunas e os 153 ventos dos membros `w_<sítio>_<membro>`.
- **Refit mensal** (`scripts/train_shadow.py --variant ne_ens_mos`, passo próprio do `refit-monthly.yml`, que nunca bloqueia a produção): o mesmo ajuste cruzado da H90 refeito a cada mês sobre o histórico dos ventos (`data/operational/ifs_ens/members.parquet`, as linhas da H76a nos prazos 27..51 h, mais os ventos dos logs próprios), sem a dynamical.org e sem `data/raw`. **Sem portão de promoção do refit**, como a `ne_scale_hl`: o portão compara candidato e artefato ativo sobre um mesmo quadro, e a coluna `mos_*` de uma linha depende da curva do mês (fora da dobra numa linha de treino, a curva inteira numa linha emitida), então nenhum quadro único carrega o que cada versão serviu.

**Conferências antes da declaração.**

1. **O ao vivo reproduz o EG da H90.** Com o artefato de 2026-10 (`eol_ens_mos`, sha256 `1dc2727523eb…`, 77 features, treinado por `train_shadow.publish` no commit do código 787b1ce, offline, conexões recusadas), a corrida gravada de cada dia lida como corrida ao vivo (`shadow_ens.archived_run` → `ens_input`), a curva do artefato e as features de produção daquele dia do quadro da própria H90: os quantis brutos q0.1/q0.5/q0.9 batem com o braço EG gravado pela H90 com **diferença 0,0** em todos os dias de emissão 2026-10-01..2026-10-11 (264 horas), e as 5 colunas batem com `mos.parquet` da H90 com diferença 0,0. O teste `test_the_live_path_on_a_stored_run_reproduces_h90_arm_eg_of_that_day` repete isso em 2026-10-07 a partir de `tests/fixtures/ne_ens_mos/` (visto vermelho com o índice de membro invertido num sítio).
2. **Linhas de treino iguais às da H90.** O quadro do refit (loja ONS versionada) e o da H90 (`data/raw/ons`) têm as mesmas linhas de treino do mês; diferem só nas features defasadas do realizado das linhas de outubro (`last_obs`, `same_hour_d1`, `mean_24h`, `kt_d1`, `same_hour_d7`, dias 2026-10-02..10-11, até 174,7 MW: uma série do ONS revista), e por isso o artefato aplicado ao quadro do refit difere do EG gravado em até 261 MW no q0.5 nesses dias, como já se viu com a `ne_ens` (70b9c2e). Os ventos de `members.parquet` dão os mesmos `member_winds` que `data/raw/ifs_ens` nas 22 871 linhas do quadro (NaN incluídos).
3. **Determinismo contra uma execução anterior.** Um segundo treino do artefato num diretório temporário deu as mesmas árvores, a mesma curva e o mesmo `train_data_sha256`; a curva do mês tem 21 726 linhas de ajuste e RMSE de `mos_mean` 0,1039 dentro da amostra e 0,1153 fora da dobra, os números da H90.
4. **Ensaio de emissão.** `shadow.py emit-ens --date 2026-10-20 --rehearse <dir> --run-file data/raw/ifs_ens/runs/2026-10-20.parquet` (fora dos logs travados) gravou `shadow/ne_ens_mos/D+1_2026-10-20.parquet` com 24 linhas e 196 colunas; as 12 colunas, as 5 e os 153 ventos batem com o recálculo à mão, as 12 colunas batem com as da `ne_ens` do mesmo ensaio, e o intervalo é finito e ordenado. Nesta máquina a reemissão da produção daquele dia não é bit a bit (`clearsky_ghi` difere em 1 ulp em 2 de 48 linhas, a libm da plataforma), por isso o ensaio só avisa disso (206bf0d); a emissão real continua exigindo a reemissão exata.
5. **Testes** (`tests/scripts/test_shadow_ens_mos.py`): uma só leitura da corrida para as duas sombras, gravação única, sem corrida não emite, sem ventos dos membros não emite, reemissão bit a bit a partir do log e log adulterado reprovado, sem preenchimento retroativo, histórico dos ventos = arquivo + logs, curva do mês = a de `month_columns`, artefato = o ajuste da H90 do mês, passos dos workflows.

**Ressalvas declaradas.** O histórico dos ventos vai até a corrida de 2026-10-22 (o download da H76a); as corridas de 2026-10-23 e 2026-10-24 não estão nele, então essas linhas de treino ficam sem as colunas `mos_*` (NaN, tratadas nativamente pelo LightGBM, nunca preenchidas). O ganho de desenvolvimento contra P (+5,18 %) tem cerca de metade de efeito de nível do mês (revisão independente, item 5 acima); o número com peso é EG contra E (+3,20 %), e só o placar prospectivo decide.

### Desvio da declaração (2026-10-24, decisão do usuário)

Escrito em 2026-10-24, depois da declaração acima e **antes de qualquer dia prospectivo** (o `start` é 2026-10-25; nenhuma emissão da `ne_ens_mos` existe). O texto da declaração fica como está; esta subseção o corrige num ponto só.

**Por quê.** Depois da declaração chegou a H97 (`docs/results/ne_wind_union.md`, desenvolvimento, sem poder de veredito): somar o ensemble (as 12 colunas da H76 e as 5 `mos_*` desta hipótese) aos 9 índices regionais da H50, que já estão na sombra `ne_points`, não acrescenta nada com IC > 0. EGA contra A (a `ne_points`) teve CRPS completo +0,80 % [−1,45; +3,02], com 2026 em −1,37 % [−4,12; +1,51] e RMSE do q50 em 2026 −2,00 % [−5,80; +1,71]; EGA contra o seu placebo teve +0,66 % [−1,39; +2,78]. A própria `ne_points` (A) ganha da produção +11,35 % [+6,12; +15,47] e do EG desta hipótese +6,51 % [+1,39; +10,61]. G97 não valeu. Pôr a `ne_ens_mos` na família de promoção como a 12ª célula diluiria o teste de Holm da `ne_points` com uma informação que, ao lado dela, não mostrou ganho.

**A escolha do usuário.** Perguntado pelo orquestrador nesta conversa, o usuário escolheu a opção "Descritiva": a `ne_ens_mos` continua emitida a partir de 2026-10-25, com a mesma receita, a mesma fonte, o mesmo log e o mesmo refit, mas **descritiva**: `family = false` em `config/shadow.toml`, fora da família de promoção, e **m continua 11**. O placar a mostra como "descritiva, fora do Holm", com uma célula contra a produção sem p-valor de promoção.

**O que fica de lado.** A regra deste registro (G90 valeu e a checagem do item 6 contra a `ne_ens` também, então `family = true` e m = 11 → 12) foi deixada de lado **pelo autor**, por decisão explícita e com o motivo acima, antes de qualquer número prospectivo; não é um resultado da sombra nem uma releitura dos números de desenvolvimento. A primária (CRPS completo), a ausência de `versus` e o resto do registro prospectivo da declaração não mudam. Pôr a variante de volta na família pede uma decisão nova, registrada por commit, antes do dia em que ela passaria a valer.
