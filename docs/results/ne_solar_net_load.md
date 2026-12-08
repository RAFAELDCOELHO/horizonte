# Solar do NE: a carga programada do ONS e a carga líquida (carga menos as nossas renováveis previstas) como features (H119)

## Pré-registro

Escrito em 2026-10-27 (BRT) **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se leu código e documentos: `docs/results/ne_net_load.md` e `scripts/experiments/ne_net_load.py` (H102, **com o resultado**, na eólica); `docs/results/ne_solar_ineichen.md` (H113, com o resultado); `ne_solar_cut.md` (H109), `sol_twostage.md` (H78) e `curtailment_signals_research.md`, todos com o resultado; e as linhas do ledger da solar do NE. Nenhum modelo da solar com estas colunas foi ajustado, e nenhum número de nenhum braço abaixo existe.

O estudo tem uma só parte, **H119a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development.usable_for_promotion = false`; política do ledger, itens 1, 6 e 7). Este estudo não declara nada.

### Origem da hipótese, e o que já se sabe

- **O gargalo da solar do NE é o corte, não o potencial.** H78 (`sol_twostage.md`): com a retenção oráculo, o CRPS melhoraria +40,4 %. P tem NMAE de 7,62 % com corte e 4,45 % sem corte, contra 6,73 % e 3,95 % a 4,02 % do ONS (`ne_solar_ineichen.md`, H113). A distância maior para o ONS está nas horas com corte.
- **Os sinais de corte já testados na solar são todos do mesmo tipo:** o regime do corte realizado até D−1 (H109, falhou), o plano de corte do ONS para D (H81, falhou na solar) e a separação potencial × retenção (H78, falhou). Nenhum dá ao modelo solar o **estado do sistema em D+1**.
- **O mecanismo** (`curtailment_signals_research.md`, NT-ONS DOP 0022/2025): o corte ENE (razão energética) é controle de frequência em carga leve com excesso de renováveis, rateado no SIN inteiro. A carga programada de D+1 sai antes das 10:00 de D (09:54 em 2026-10-22), antes da emissão das 13:00. A carga líquida, a carga menos a eólica e a solar do NE previstas, mede o excesso que o ONS terá de cortar. A receita de produção da solar não tem a carga nem a eólica do NE prevista: suas features são o NWP dos três sítios solares (`TECH_SITES["sol"]`), o calendário e o realizado defasado.
- **A H102 testou exatamente estas cinco colunas na eólica do NE** (sobre a `ne_points`): AL contra A +2,12 % [+1,06; +3,04], mas o placebo da carga (ALp, carga de outro dia com as nossas q50 do próprio dia) levou a maior parte (+1,53 % sobre A) e AL contra ALp ficou em +0,60 % [−0,42; +1,46]; o portão não valeu. Diferença declarada: aqui a série é a **solar**, cuja geração horária depende de vento e carga **só pelo corte**. O resultado da H102 é a razão de ter dois placebos (abaixo) e de a expectativa a priori ser modesta.
- **O custo de colunas sem informação:** na H113, 12 colunas permutadas custaram −1,05 % [−1,94; −0,17] de CRPS à solar (Kp contra P). Cinco colunas a mais podem perder sem informação real.

### Hipótese

**H119:** somar à receita de produção da solar do NE as cinco colunas fixas da H102 (carga programada do ONS para D+1 no NE e no SIN, e as cargas líquidas derivadas delas com as nossas q50 da eólica e da solar do NE da mesma emissão) reduz o CRPS completo da D+1 da solar do NE, e o ganho vem da informação do próprio dia-alvo (placebo Np).

### Série

`ne_sol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3 (Fortaleza). Célula única: **m = 1**, IC de 95 % (o portão exige os ICs ao mesmo tempo, um teste de interseção-união, sem correção). As usinas (Cacimbas, Malhadinha) não têm solar e não entram.

### Dados

- **Quadro e treino:** os de produção da solar do NE (`recency_weights.ne_world("sol")`: `operational_d1._multi_frames` com GFS + IFS + ICON, as mesmas linhas e as mesmas 60 features), treino de produção (`ne_solar_kt.walk_forward_arm` sem fator = `operational_d1.walk_forward` bit a bit: refit mensal desde `WARMUP_START`, treino desde `NWP_TRAIN_START` com o corte de observação do mês, `models.d1.D1QuantileModel` com `_PARAMS` sem ajuste) e entrega de produção (`recency_weights.deliver_ne`: calibrador da solar sobre os resíduos do próprio braço, grade densa de 99 níveis, recorte em [0, capacidade SIGA do dia de emissão]).
- **Carga programada:** as respostas cruas da API `cargaprogramada` já baixadas pela H102 em `data/raw/ons_load/api/` (áreas NE, SECO, S, N; 2024-03-01..2026-10-25), lidas como estão e conferidas contra o sha256 do manifesto `data/raw/ons_load/manifest.json`; **nenhum pedido novo**. O SIN é a soma das quatro áreas. Conversão para a hora do projeto, regra de disponibilidade e junção: as da H102 sem mudança (`ne_net_load.read_half`, `hourly_load`, `available_at`; a carga do dia-alvo T conta como disponível a partir de T−1 às 10:00 BRT; na emissão de D só entra a carga do dia-alvo D+1 com disponibilidade ≤ D 13:00).
- **As nossas q50:** o `q0.5` cru do walk-forward de produção, caches `operational_d1_preds_eol_b_mnwp.parquet` e `operational_d1_preds_sol_b_mnwp.parquet`, na linha (dia de emissão D, hora h), isto é, a previsão da produção feita na emissão de D para a hora h de D+1 (`ne_net_load.read_q50`). Nunca o realizado. Os caches começam nas emissões de 2024-10-01: antes, as três colunas líquidas ficam NaN (o LightGBM trata NaN como ausente); falta de linha no cache também deixa NaN.
- **Sem rede:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network` (a guarda `ne_solar_cut.guard`), chamados antes de ler qualquer dado.

### As cinco colunas (fixas, nesta ordem, depois das 60 de P; as da H102 sem mudança)

1. `load_ne`: carga programada do NE na hora h de D+1 (MWmed).
2. `load_sin`: `NE + SECO + S + N` na hora h de D+1 (NaN se faltar uma área).
3. `net_ne`: `load_ne − q50_eol − q50_sol`, as nossas q50 do NE da emissão de D para a hora h.
4. `net_ne_min`: o mínimo de `net_ne` nas horas de D+1 com valor (o mesmo nas 24 linhas do dia; NaN se nenhuma hora tiver).
5. `net_sin`: `load_sin − q50_eol − q50_sol`.

Parâmetros livres escolhidos com dados neste estudo: **0**. `describe` para se alguma das 5 já estiver em P.

### Braços

- **P** = produção; reproduz o cache `operational_d1_preds_sol_b_mnwp.parquet` **bit a bit** (q0.1, q0.5, q0.9 crus; |Δ| máx. 0, nenhuma linha faltante; `recency_weights.equality_ne`), senão o estudo para (P roda sozinho primeiro).
- **N** (primário) = P + as 5 colunas.
- **Np** (placebo primário, a regra da H90) = N com as **5 colunas juntas** de um dia de emissão doador do mesmo mês-calendário (`sol_twostage.placebo_days` sobre as 5 colunas, semente 0, as 24 horas e as 5 colunas de um dia vindo juntas do doador), no treino e na previsão. As colunas de produção não são permutadas. N contra Np mede a informação do próprio dia (carga **e** renováveis previstas), não a de colunas quaisquer com a distribuição do mês. **Declarado:** o doador pode ser um dia posterior a D no mesmo mês, o que só pode ajudar Np (placebo conservador).
- **Nl** (descritivo, o placebo da H102) = N com só a **carga** de um dia doador (`ne_net_load.placebo`: `load_ne` e `load_sin` do doador, as três líquidas recalculadas com as nossas q50 do próprio dia). N contra Nl mede o que a carga do ONS acrescenta além das nossas q50; Nl contra P, o que vem só de dar à solar a eólica prevista. Nl não decide nada.

### H119a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, intervalo e grade densa finitos, e `clearsky_ghi` > 0 (as horas de sol, `pit_recal.scored_rows`). Métricas de cada braço por `pit_recal.describe_arm` (CRPS completo da grade densa; q50 = mediana da grade), comparações por `ne_solar_kt.compare`.

- **Primária:** ganho relativo do **CRPS completo** de N contra P, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** N contra Np; RMSE do q50 de N contra P (`models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** Np contra P; N contra Nl e Nl contra P; N contra P por tercil de `net_ne_min` (cortes nos tercis dos dias pontuados); a importância (ganho) das 5 colunas no último ajuste de N; a fração de NaN de cada coluna no treino do último mês e na janela.
- **Métricas padrão contra o ONS (descritivas):** NMAE e NRMSE do q50 de P, N, Np e Nl e do `val_programado` do ONS em % da capacidade SIGA da data-alvo, só nas horas de sol pontuadas, em todas, com corte e sem corte (corte do NE > 1 % da capacidade; o realizado do dia-alvo, estratificação depois do fato), com IC 95 % das diferenças N − P, N − ONS `prog` e P − ONS `prog`, pelas funções de `standard_metrics.py` (`ne_ons`, `siga_capacity`, `cut_state`, `score`). Leitura declarada: se a hipótese estiver certa, o ganho de N sobre P aparece **nas horas com corte** e é ~0 nas horas sem corte. O `val_programado` sai ~7 h depois da emissão, com informação que a emissão não tem.

#### Portão G119 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_solar_net_load.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra P:** ganho de N contra P com limite inferior do IC 95 % > 0;
2. **Placebo:** ganho de CRPS completo de N contra Np com limite inferior do IC 95 % > 0;
3. **2026 (item 6):** estimativa pontual do ganho de CRPS de N contra P em 2026-01-01..2026-10-12 ≥ 0 (o IC é reportado);
4. **RMSE do q50:** ganho pontual de N contra P ≥ 0;
5. **Calibração:** cobertura do intervalo entregue de 80 % de N em **0,80 ± 0,02** e desvio máximo do PIT de N ≤ o de P + 0,01;
6. **Igualdade:** P reproduz o cache de produção bit a bit.

Se G119 vale, a variante é **candidata a sombra** `sol_net_load` (rótulo máximo; declarar é decisão do usuário). Se não vale, fica **descritiva**. Mesmo com G119 valendo, nenhuma sombra antes de (a) existir o arquivo diário write-once da carga programada como estava às 13:00 de D (hoje a API só devolve o valor atual, sem versão) com ≥ 30 dias de paridade contra a API, e (b) a emissão da solar poder ler a q50 da eólica do NE da mesma emissão (ordem dos passos no workflow).

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_solar_net_load.py`:

1. **Disponibilidade da carga:** na emissão de D, só a carga do dia-alvo D+1 entra; uma carga de D+1 marcada como publicada depois de D 13:00 deixa as 5 colunas NaN; a carga de D+2 nunca entra; o rótulo de fim de meia hora da API vira a hora h como a média de h:30 e h+1:00 (valor à mão num caso pequeno).
2. **As q50 são da mesma emissão:** a linha (D, h) lê `q50_eol` e `q50_sol` do cache na chave (D, h); corromper o cache de qualquer outra emissão não muda as colunas de D; trocar o cache pelo realizado faz um teste falhar (o estudo nunca lê `y` nas colunas).
3. **Aritmética das líquidas, à mão:** com `load_ne` = 10 000, `load_sin` = 70 000, `q50_eol` = 6 000 e `q50_sol` = 3 000 numa hora e 2 000 a menos de carga na outra hora do dia, `net_ne` = 1 000 e −1 000, `net_ne_min` = −1 000 nas duas linhas, `net_sin` = 61 000.
4. **Envenenamento do futuro no walk-forward, tolerância zero.** Num mundo solar sintético, corromper o realizado depois do corte de observação do mês e as features (inclusive as 5 colunas) das emissões posteriores ao mês deixa os quantis crus de N e de Np desse mês idênticos; corromper a carga de um dia de emissão dentro do mês muda N (controle positivo).
5. **A produção fica intacta:** P é `operational_d1.walk_forward` bit a bit; rodar o estudo não altera o quadro; N é o quadro de produção com as 5 colunas; Np é `placebo_days` de N sobre as 5 colunas juntas; Nl é `ne_net_load.placebo` de N.
6. **Sem colisão:** uma lista de features de P que já contenha uma das colunas novas faz `describe` parar.
7. **Rede:** `describe` passa pela guarda sem rede (que recusa toda conexão) antes de ler qualquer dado, e o sha256 de cada resposta crua da carga confere com o manifesto, senão para.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a produção da solar do NE (P). N só entraria na família de promoção se G119 valesse **e** vencesse P em 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G119; os descritivos (Np e Nl contra P, os tercis, a importância, as métricas contra o ONS); qualquer variante derivada depois de ver o resultado (só a carga, só a eólica prevista, outra área, outro corte de disponibilidade, as q50 entregues em vez das cruas, a carga como alvo de um modelo de corte, um subconjunto das colunas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, `scripts/shadow*.py`, `train_shadow.py`, workflows, a emissão ou o site. Não declara sombra. Não acessa a rede nem baixa carga nova. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_solar_net_load.py --stage describe
```
