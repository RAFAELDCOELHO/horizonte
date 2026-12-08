# Modelo de fundação de séries temporais (Chronos-2) na eólica do NE, zero-shot e com as covariáveis de NWP da H50 (H123, descritivo)

## Desenho

**Descritivo, sem hipótese a aprovar e sem veredito**, fora da família de promoção (como H64, H70, H112, H117, H118 e H122). Nada é promovido, nenhuma variante da sombra é criada e nenhum número daqui entra no placar. Este desenho foi escrito e commitado antes de rodar qualquer braço do modelo de fundação; o que rodou antes foram só testes de fumaça (tempo de uma chamada, NaN nas covariáveis, determinismo), em dois dias de emissão, sem pontuar contra os outros braços. Os números de P, A e LA já eram conhecidos (H50, `ne_nwp_points.md`; H122, `ne_points_linear_qr.md`). Período de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`).

### Pergunta

Um revisor de fronteira vai perguntar se um modelo de fundação pré-treinado, sem nenhum ajuste a este problema, já faz o que o LightGBM da `ne_points` faz. A pergunta tem duas partes: (1) zero-shot puro, só com o histórico da geração eólica do NE; (2) zero-shot com as mesmas informações de NWP que a H50 usa, como covariáveis conhecidas no futuro. Ninguém mediu isso no repositório: a H22 e a H23 eram N-HiTS e TFT treinados do zero, só nas usinas.

### Modelo

**Chronos-2** (`amazon/chronos-2`, revisão `29ec3766d36d6f73f0696f85560a422f50e8498c`, 120 M parâmetros, Apache-2.0, pesos abertos e grátis), pacote `chronos-forecasting==2.3.2`, CPU. Foi escolhido porque, entre os modelos de pesos abertos (Chronos-Bolt, TimesFM, Moirai), é o único da família Chronos com covariáveis conhecidas no futuro nativas, sem regressão externa acoplada. Sem fine-tuning: nenhum peso é ajustado com dados do NE. `torch.set_num_threads(2)`, uma série por chamada (`predict_quantiles` com uma entrada, sem `cross_learning`), o que torna a saída determinística (no teste de fumaça, a repetição deu diferença 0).

### Entrada de cada dia de emissão D (13:00 BRT)

- **Alvo:** geração eólica horária do NE do ONS (`operational_d1.load_generation(settings, "eol")`, sem lacunas desde 2019-01-01), as últimas **8192 horas** (o contexto máximo do modelo) até D-1 23:00 BRT, o mesmo corte de medição da produção. Nada do dia D entra.
- **Horizonte:** 48 passos, de D 00:00 a D+1 23:00; a previsão da D+1 são os passos 25 a 48.
- **Covariáveis:** a série c(t) de cada coluna é o valor da linha do quadro da H50 (`ne_wind_union.points_frame`) cuja `target_time` é t, isto é, a feature da emissão do dia anterior a t, que estava disponível às 13:00 dessa emissão. No contexto entram como `past_covariates`; nas 48 horas do horizonte, como `future_covariates` (as horas de D vêm da emissão de D-1, as de D+1 vêm da emissão de D). Todas as horas têm, assim, a mesma antecedência de NWP, e nenhuma informação depois de D 13:00 entra. Onde o quadro não tem linha (antes de 2024-03-06 e nas 289 linhas tiradas por lacuna do arquivo), o valor é NaN, que o Chronos-2 mascara (testado).
- **Saída:** os quantis 0,1, 0,5 e 0,9 em MW, ordenados, para as linhas do quadro da H50 desde o aquecimento (2024-10-01), no mesmo formato dos braços crus da H122.

### Braços (as mesmas linhas, o mesmo calibrador)

| braço | modelo | entrada |
|---|---|---|
| P | LightGBM de produção (cache, H50) | features de produção (60) |
| A | LightGBM `ne_points` (cache, H50) | produção + 9 índices (69) |
| LA0.001, LA0.03 | regressão quantílica linear da H122 (cache) | as 69 da H50 |
| **C0** | Chronos-2, zero-shot | só o histórico da geração |
| **C9** | Chronos-2, zero-shot | histórico + os 9 índices regionais de vento a 100 m da H50 (GFS, IFS e ICON × norte, centro e sul) |
| **C18** | Chronos-2, zero-shot (sensibilidade) | histórico + os 9 índices + os 9 pontos de vento a 100 m do quadro (GFS, IFS e ICON × Fortaleza, Mossoró e Caetité) |

P e A são lidos e conferidos contra o quadro como na H122 (chaves, `y` e features com diferença zero). LA é lido do cache da H122 (`ne_points_linear_qr.qr_arms`, sem recalcular). Os sete braços passam pela mesma entrega de produção (`ne_ifs_ens.deliver`: `mondrian_median_aci` sobre os resíduos do próprio braço, grade densa de 99 níveis, corte em [0, capacidade SIGA]), então a comparação isola o modelo de quantis, não o calibrador.

### Linhas pontuadas e métricas

As da H122: dias de emissão de 2025-01-01 a 2026-10-12, só as horas em que todos os braços têm valor finito (`ne_wind_union.align`). Por braço: CRPS completo, RMSE do q50, cobertura do intervalo entregue de 80 % e P(y ≤ q50) com IC de bloco de 7 dias, largura e desvio máximo do PIT. Para os braços do Chronos, também a **cobertura crua** do q0,1–q0,9 antes do calibrador, que mede se o modelo sai calibrado em zero-shot. Comparações (positivo = o primeiro erra menos), com ganho de CRPS e de RMSE e IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0), no total e por ano:

- **C9 contra A** (a principal), C9 contra P, C9 contra LA0.03 e contra LA0.001;
- C0 contra P (zero-shot puro contra produção);
- C9 contra C0 (o que as covariáveis rendem no modelo de fundação), C18 contra C9.

Métricas padrão contra o ONS (`ne_wind_points_plan.standard`): NMAE e NRMSE do q50 em % da capacidade, todas as horas, com e sem corte, para P, A, C0, C9 e o `val_programado`.

### Leitura (fixada aqui, antes de qualquer número dos braços C)

Sobre o CRPS completo, C9 contra A:

- IC 95 % > 0: **o modelo de fundação com NWP ganha da `ne_points`**;
- IC com 0: **empata com a `ne_points`**;
- IC < 0: **perde da `ne_points`**.

C9 contra C0: IC > 0, as covariáveis de NWP rendem no modelo de fundação; caso contrário, ele não as usa. C0 contra P descreve quanto o zero-shot puro, sem NWP, fica longe da produção (na D+1, a 25 a 48 h da última medição, espera-se que fique longe). Nenhuma dessas leituras muda produção, sombra ou o protocolo. Se C9 empatar ou ganhar de A, um teste prospectivo exigiria pré-registro próprio e entraria na família de Holm do placar.

### Dados, cota e custo

**Nenhuma chamada de rede para dados** (`NEML_NWP_OFFLINE=1`, `standard_metrics._forbid_network`, `ne_solar_ens.offline`): só caches locais. Os pesos do Chronos-2 já estão no cache local do Hugging Face, e o script os carrega com `HF_HUB_OFFLINE=1`. Faltando dado ou peso, o script falha. Custo medido no teste de fumaça: cerca de 1,7 a 3,5 s por dia de emissão e por braço, em 2 threads; cerca de 750 dias × 3 braços, de 1 a 2 h num processo só, com `nice`.

### Como rodar

```
NEML_NWP_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_tsfm_chronos2.py [--recompute]
```

Dependências só do experimento: `requirements-experiments.txt`, nunca o `pyproject.toml` ou o `constraints.txt` do serviço. Os quantis crus dos braços C ficam em cache em `data/processed/ne_tsfm_chronos2/` (fora do git), com a chave das covariáveis, da revisão do modelo e do conteúdo do quadro. O script reescreve só a seção "## Resultado".
## Resultado

Gerado por `scripts/experiments/ne_tsfm_chronos2.py`. Desenvolvimento (dias de emissão 2025-01-01..2026-10-11), já visto: descritivo, nada é promovido.

### Verificações

- **Caches de P e A contra o quadro da H50:** P 17622 linhas, |Δ| máx. 0.0e+00; A 17622 linhas, |Δ| máx. 0.0e+00 (chaves iguais nos dois).
- Modelo `amazon/chronos-2` revisão `29ec3766d36d6f73f0696f85560a422f50e8498c`, contexto 8192 h, horizonte 48 h, 2 threads.
- Cache C0 `C0_39004ae83ff7.parquet`: gerado no commit `0b6f24b0e188`, chronos-forecasting 2.3.2, torch 2.14.1; carga ao gravar [9.3, 8.9, 9.6]. (Registro reconstituído do results.json da execução que gravou o cache; a carga é a do início dessa execução.)
- Cache C9 `C9_8920ba36bed4.parquet`: gerado no commit `0b6f24b0e188`, chronos-forecasting 2.3.2, torch 2.14.1; carga ao gravar [9.3, 8.9, 9.6]. (Registro reconstituído do results.json da execução que gravou o cache; a carga é a do início dessa execução.)
- Cache C18 `C18_55e6b7f579f8.parquet`: gerado no commit `0b6f24b0e188`, chronos-forecasting 2.3.2, torch 2.14.1; carga ao gravar [9.3, 8.9, 9.6]. (Registro reconstituído do results.json da execução que gravou o cache; a carga é a do início dessa execução.)
- **Sonda de vazamento (depois do resultado, fora do desenho), C9 em 5 dias:** ruído em tudo que só existe depois de D 13:00 (y desde D 00:00 e as linhas das emissões > D) muda a previsão de D em no máximo 0.0e+00 MW; ruído nas linhas da própria emissão D (controle positivo) muda em no mínimo 15303 MW.
- Relatório gerado no commit `59aaf790a76e`. Horas pontuadas: 15414 em 646 dias, as mesmas nos 7 braços. Carga da máquina (1, 5, 15 min) no início [7.15, 7.73, 7.09] e no fim [8.23, 7.88, 7.18].

### Braços

| braço | CRPS completo (MW) | RMSE q50 (MW) | cobertura 80 % entregue [IC 95 %] | cobertura crua q0,1–q0,9 [IC 95 %] | largura (MW) | P(y ≤ q50) [IC 95 %] | PIT (desvio máx.) |
|---|---|---|---|---|---|---|---|
| P, LightGBM, features de produção | 1121.7 | 2106.9 | 0.803 [0.783; 0.821] | 0.613 [0.589; 0.638] | 5032 | 0.614 [0.584; 0.646] | 0.0380 |
| A, LightGBM, features da H50 (`ne_points`) | 994.4 | 1918.0 | 0.799 [0.776; 0.819] | 0.606 [0.578; 0.631] | 4376 | 0.623 [0.589; 0.662] | 0.0408 |
| LA0.001, linear da H122, features da H50, alpha 1e-3 | 1073.2 | 1956.9 | 0.800 [0.782; 0.817] | 0.698 [0.675; 0.718] | 5035 | 0.547 [0.514; 0.585] | 0.0215 |
| LA0.03, linear da H122, features da H50, alpha 3e-2 | 1012.5 | 1895.7 | 0.798 [0.776; 0.816] | 0.784 [0.756; 0.804] | 4668 | 0.590 [0.557; 0.626] | 0.0296 |
| C0, Chronos-2 zero-shot, só o histórico | 1416.7 | 2594.1 | 0.797 [0.770; 0.823] | 0.749 [0.724; 0.772] | 6326 | 0.453 [0.420; 0.485] | 0.0184 |
| C9, Chronos-2 zero-shot + 9 índices de NWP | 937.7 | 1689.4 | 0.799 [0.781; 0.815] | 0.838 [0.822; 0.852] | 4277 | 0.459 [0.430; 0.489] | 0.0166 |
| C18, Chronos-2 zero-shot + 9 índices + 9 pontos de NWP | 935.8 | 1681.2 | 0.798 [0.781; 0.816] | 0.840 [0.825; 0.856] | 4285 | 0.463 [0.434; 0.496] | 0.0150 |

### Comparações (positivo = o primeiro erra menos; IC 95 % de bloco móvel de 7 dias)

| comparação | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| fundação com NWP contra a `ne_points`: C9 vs A | +5.70 % [+0.07; +11.96] | +11.92 % [+5.37; +18.92] | +7.72 % [-0.13; +15.95] | +2.79 % [-3.20; +8.11] |
| fundação com NWP contra a produção antiga: C9 vs P | +16.41 % [+12.62; +20.06] | +19.82 % [+15.77; +23.76] | +17.47 % [+12.30; +22.59] | +14.91 % [+8.65; +19.75] |
| fundação com NWP contra o linear da H122 (3e-2): C9 vs LA0.03 | +7.40 % [+2.47; +12.62] | +10.89 % [+4.84; +17.45] | +11.11 % [+4.73; +17.95] | +1.78 % [-2.87; +5.46] |
| fundação com NWP contra o linear da H122 (1e-3): C9 vs LA0.001 | +12.63 % [+8.45; +17.21] | +13.67 % [+8.28; +19.25] | +18.66 % [+12.85; +24.81] | +2.79 % [-1.95; +7.31] |
| fundação zero-shot puro contra a produção antiga: C0 vs P | -26.30 % [-34.85; -17.64] | -23.13 % [-32.67; -14.04] | -23.54 % [-35.79; -12.33] | -30.20 % [-41.05; -20.54] |
| o que as covariáveis rendem na fundação: C9 vs C0 | +33.82 % [+29.65; +37.62] | +34.88 % [+30.61; +38.85] | +33.19 % [+27.54; +38.55] | +34.65 % [+28.43; +39.82] |
| os 9 pontos sobre os 9 índices: C18 vs C9 | +0.20 % [-0.73; +1.42] | +0.48 % [-0.59; +1.79] | +0.36 % [-1.03; +1.97] | -0.02 % [-1.36; +1.37] |
| referência fora do desenho: A contra P (H50): A vs P | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |

**Leitura fixada no desenho (CRPS completo):** C9 contra A, o modelo de fundação com NWP ganha da `ne_points`; C9 contra C0, as covariáveis de NWP rendem.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE C0 | NMAE C9 | NMAE ONS prog | C9-A | C9-prog | A-prog | C0-prog | NRMSE P | NRMSE A | NRMSE C0 | NRMSE C9 | NRMSE ONS prog |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 6.03 % | 4.06 % | 3.61 % | -0.52 pp [-0.82; -0.26] | +0.45 pp [+0.26; +0.66] | +0.96 pp [+0.67; +1.31] | +2.42 pp [+2.05; +2.86] | 6.61 % | 6.02 % | 8.13 % | 5.29 % | 4.75 % |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 5.12 % | 3.93 % | 3.24 % | -0.77 pp [-1.18; -0.43] | +0.70 pp [+0.46; +0.93] | +1.47 pp [+1.11; +1.90] | +1.88 pp [+1.57; +2.20] | 6.39 % | 6.29 % | 6.72 % | 5.16 % | 4.26 % |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 7.96 % | 4.33 % | 4.40 % | +0.03 pp [-0.28; +0.34] | -0.07 pp [-0.33; +0.20] | -0.11 pp [-0.37; +0.19] | +3.56 pp [+2.79; +4.35] | 7.06 % | 5.42 % | 10.50 % | 5.55 % | 5.67 % |

## Leitura

Escrita à mão depois do resultado; os números são os das tabelas acima. Nada muda em produção, na sombra ou no protocolo.

**A leitura fixada sai "ganha da `ne_points`", por pouco.** Em CRPS completo, C9 contra A dá +5,70 % [+0,07; +11,96]: o IC exclui 0 por 0,07 pp. O RMSE do q50 conta a mesma história com mais folga, +11,92 % [+5,37; +18,92]. Nenhum dos dois anos, sozinho, exclui 0: 2025 dá +7,72 % [−0,13; +15,95] e 2026 dá +2,79 % [−3,20; +8,11]. Há 8 comparações sem correção para múltiplas comparações, e a do C9 contra A é a única que a leitura usa. Mesmo assim, com um limite inferior tão perto de 0, a frase honesta é que o modelo de fundação **empata ou ganha por pouco** da `ne_points` em CRPS e **ganha** no ponto central. Contra o linear da H122 com o melhor `alpha` (LA0.03), dá +7,40 % [+2,47; +12,62]; contra a produção antiga (P), +16,41 % [+12,62; +20,06].

**Todo o ganho vem do NWP usado em contexto.** Sem covariáveis, o C0 erra muito mais que a produção: −26,30 % [−34,85; −17,64] contra P. Com os 9 índices, o C9 ganha +33,82 % [+29,65; +37,62] sobre o C0. Na D+1, que fica de 25 a 48 h depois da última medição, o histórico sozinho não basta, e um modelo pré-treinado sem nenhum ajuste aprende em contexto, nas 8192 h (341 dias) anteriores, a relação entre os índices e a geração. Os 9 pontos não acrescentam nada sobre os 9 índices: C18 contra C9 dá +0,20 % [−0,73; +1,42], como na H50, em que os índices é que carregavam a informação. Como o C0 fica tão longe, memorizar a própria série no pré-treino não explica o resultado.

**Calibração e mediana.** O q0,1–q0,9 cru do C9 cobre 0,838 [0,822; 0,852], um pouco largo para 80 % em zero-shot; o do LightGBM cobre 0,606, estreito demais. Depois do calibrador compartilhado, todos os braços ficam entre 0,797 e 0,803. O intervalo entregue do C9 é o mais estreito (4277 MW, contra 4376 MW em A), e ainda assim o CRPS é o menor. A mediana erra para o outro lado: P(y ≤ q50) dá 0,459 [0,430; 0,489] no C9, contra 0,623 [0,589; 0,662] em A. O viés de nível da H121 (a mediana alta da `ne_points`) não aparece no C9, que tem um viés menor e para baixo. O desvio máximo do PIT do C9 é o menor entre os braços: 0,0166, contra 0,0408 em A.

**Contra o ONS.** Em todas as horas, o NMAE do q50 é 4,06 % no C9 e 4,57 % em A (−0,52 pp [−0,82; −0,26]). O C9 fica +0,45 pp [+0,26; +0,66] acima do `val_programado`, metade da distância de A (+0,96 pp). O ganho está nas horas com corte: −0,77 pp [−1,18; −0,43] contra A, embora ainda a +0,70 pp do ONS. Sem corte, C9, A e o ONS empatam. A H122 mostrou que trocar o LightGBM por um linear com as mesmas features não fechava a distância do corte. Aqui, o que muda é o contexto de 341 dias que o modelo de fundação vê a cada emissão, e uma explicação plausível é que ele acompanha o nível recente (capacidade e regime de corte) melhor que um LightGBM refeito por mês com treino desde 2024-03. **Essa explicação não foi testada.**

**Conferências do resultado, porque é surpreendente.** Todas rodaram depois do resultado e ficam fora do desenho:

- **Sonda de vazamento** no caminho real, em 5 dias: ruído em tudo o que só existe depois de D 13:00 move a previsão de D em 0,0 MW, e o controle positivo (ruído nas linhas da própria emissão D) move entre 15.303 e 26.343 MW.
- **Determinismo contra a execução anterior:** uma chamada nova do modelo, em 2024-12-01 e em 2026-06-15, reproduz o cache do C9 com diferença máxima de 0,0 MW.
- **Relatório regerado do cache** no commit da sonda: `results.json` idêntico ao da execução que gravou os caches.
- **Teste das entradas** (`tests/experiments/test_ne_tsfm_chronos2.py`): o contexto termina em D-1 23:00, as covariáveis vêm da emissão certa e a D+1 cai nas linhas certas. Dois mutantes, o contexto incluir o dia D e pegar os primeiros 24 passos, fazem o teste falhar.
- **Revisão independente** do código contra o desenho, por um agente Opus: nenhum achado bloqueante. Os três menores foram corrigidos antes deste resultado: guarda da cobertura crua, proveniência por cache e NRMSE de todos os braços.

**Custo.** O C0 levou 3,5 min, o C9 20 min e o C18 31 min, em 2 threads de CPU (Apple Silicon), com a máquina em load average de ~7 a 10 por outras sessões. São 0,3 s, 1,6 s e 2,5 s por dia de emissão. Os pesos ocupam ~480 MB e são baixados uma vez.

### Limitações

- **Período e janela.** É o período de desenvolvimento, já visto por muitos estudos. O Chronos-2 não foi ajustado nele, mas a escolha do modelo, do contexto e das covariáveis foi feita sabendo que a H50 funciona nesta janela.
- **Múltiplas comparações.** Não há correção para as 8 comparações nem por ano. O limite inferior do C9 contra A (+0,07 %) não sobreviveria a uma correção para várias comparações.
- **Um modelo e uma configuração.** Um só modelo de fundação, um só contexto (8192 h), sem `cross_learning`, sem fine-tuning, sem TimesFM nem Moirai. O A é o LightGBM de produção sem ajuste para este quadro.
- **Pré-treino.** Não verifiquei se o corpus de pré-treino do Chronos-2 inclui séries do ONS. O C0 ruim torna improvável que o ganho venha de memorização, mas não exclui.
- **Ponto no tempo do `y`.** O `y` é a série atual do ONS, não a que estava publicada às 13:00 de D; vale igualmente para todos os braços. O A é o walk-forward gravado da H50, não o artefato servido ao vivo.
- **Proveniência dos caches.** O registro de proveniência dos três caches C foi reconstituído do `results.json` da execução que os gravou (commit `0b6f24b`, árvore limpa), porque o arquivo ao lado do cache só passou a existir na revisão. A carga registrada é a do início daquela execução.

### Decisões em aberto para o autor

- **Teste prospectivo.** Pré-registrar o C9 como candidato prospectivo (sombra) contra a `ne_points`, na família de Holm do placar, com 90 dias. O serviço precisaria de `chronos-forecasting` e dos pesos no runner; o torch já está lá por causa do conjunto das eólicas. Custo de ~2 s de CPU por emissão.
- **Combinação.** Testar a média de C9 e A, ou o C9 com a correção de mediana da H124, num pré-registro próprio. A mediana dos dois erra em sentidos opostos.
- **Referência no artigo.** Usar o C9 como a referência "modelo de fundação" no artigo e no site, ao lado do linear da H122.

### Linha sugerida para o ledger (H123)

Não foi acrescentada ao `hypothesis_ledger.md`, que outra sessão integra:

```
| H123 | 2026-11-03 | `ne_tsfm_chronos2.md` | Descritivo, sem veredito, fora da família de promoção (como H64/H70/H112/H117/H118/H122): Chronos-2 (`amazon/chronos-2` rev. `29ec3766d36d6f73f0696f85560a422f50e8498c`, pesos abertos, zero-shot, CPU) na eólica do NE D+1, só o histórico (C0), com os 9 índices de vento a 100 m da H50 como covariáveis conhecidas no futuro (C9) e índices + 9 pontos (C18), contexto 8192 h até D-1 23:00, no quadro e nas linhas da H50/H122, mesmo calibrador, contra A, P e LA (`scripts/experiments/ne_tsfm_chronos2.py`) | eol | 0 | 0 | s (`b963915`; código `ed428b1`, `0b6f24b`) | C9 contra A: CRPS +5,70 % [+0,07; +11,96] (leitura fixada "ganha", por pouco; nenhum ano isolado exclui 0), RMSE +11,92 % [+5,37; +18,92]; C9 contra LA0.03 +7,40 %, contra P +16,41 %; C0 contra P −26,30 % (sem NWP, longe); C9 contra C0 +33,82 %; C18 = C9; P(y ≤ q50) 0,459 no C9 contra 0,623 em A; NMAE −0,52 pp contra A, metade da distância ao ONS prog, ganho nas horas com corte; sonda de vazamento 0,0 MW, controle positivo ≥ 15.303 MW | nada; candidato a pré-registro prospectivo (decisão do autor) |
```
