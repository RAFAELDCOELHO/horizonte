# Atualização da noite sobre a receita servida: pesos da H68 reajustados sobre a `ne_points` (H128)

## Pré-registro

Escrito em 2026-11-03, **antes** de qualquer código desta hipótese: nenhuma combinação da `ne_points` (A) com `val_previsao` (O) ou `val_programado` (G) do ONS foi calculada antes do commit deste texto, nenhum peso foi escolhido e nenhum erro, RMSE, CRPS, viés ou cobertura dos braços novos (N1, NA, NZ, abaixo) existe. Este documento entra num commit **sozinho** (item 7 da política do ledger), antes do código.

Tudo o que for medido aqui usa emissões de 2025-01-01 a 2026-10-11, o período de **desenvolvimento** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger, itens 1, 6 e 7). O portão G128 abaixo é **necessário, nunca suficiente**: no máximo leva a uma **proposta** de emitir a noite sobre A como sombra, que só o autor decide. Nada aqui muda `scripts/forecast_night.py`, `config/night_blend.toml`, `config/serving.toml`, os logs travados ou o `MANIFEST.sha256`.

### Origem da hipótese, e o que ela já viu

* A atualização da noite (H68, `ons_night_blend.md`) combina, às 20:30 BRT de D, a nossa D+1 das 13h (P) com O e G do ONS: C = w_P·P + w_O·O + w_G·G, pesos por bloco de 6 h-alvo escolhidos no treino de 2025 sobre **P** e congelados em `config/night_blend.toml`. Na eólica do NE os pesos são (0,25; 0; 0,75), (0,25; 0; 0,75), (0; 0; 1) e (0,25; 0; 0,75): o treino de 2025 deu a P pouco peso.
* Desde a emissão de 2026-11-04 a eólica do NE é **servida** pela `ne_points` (A, H50, `ne_nwp_points.md`; `config/serving.toml`). A noite continua lendo **P** (`scripts/forecast_night.py:299`, `serving.p_rows`, de `shadow/prod_legacy`): os pesos foram escolhidos para P, e trocar a entrada para A sem reajustar os pesos aplica a A uma regra feita para um insumo pior.
* O que já foi visto, todo no mesmo período: A contra P (H50: RMSE do q50 +8,97 % [+3,04; +13,93], CRPS +11,35 % [+6,12; +15,47] em 2025–2026; placebo +0,03 %); C (a noite sobre P) contra P, O e G em 2026 (G68 da H68: C contra G na eólica NE +3,39 % [+1,77; +5,40] de RMSE); o viés da mediana de A (H124: P(y ≤ q50) 0,641). **Nenhuma** combinação de A com O ou G foi calculada. A ideia nasceu de olhar esses números; o recorte de 2026 abaixo é fora da **seleção dos pesos**, não fora da **visão da ideia**.

### Hipótese

Na eólica do NE, a noite com os pesos **reajustados sobre A** (NA: o desenho da H68, a mesma regra de ajuste no mesmo treino de 2025, só que com A no lugar de P) tem RMSE do q50 e CRPS completo menores que a **noite atual** (N0: os pesos congelados da H68 sobre P), e o ganho não vem do reajuste em si (o placebo NZ não ganha de N0, e NA ganha de NZ).

### Série

Só `ne_eol` (a `ne_points` só existe para a eólica do NE). Alvo = a geração realizada com corte (`data/operational/ons_hourly.parquet`, MW), D+1 de 00 a 23 h BRT. A solar do NE, a Cacimbas e a Malhadinha não mudam de receita e ficam fora.

### Braços (fixados aqui; mudar qualquer item é outro registro)

As entradas das 13h são os walk-forwards guardados da H50, lidos sem reajuste, pela mesma maquinaria do `eval_report` (`build_series_frame`: conformal de produção reproduzido e grade densa alinhada):

* **P** = `operational_d1_preds_mnx_ne_eol_multi.parquet` (a produção; `points_P` é idêntico), a série `ne_eol` do `eval_report`;
* **A** = `operational_d1_preds_points_A.parquet` (`eval_report.ne_points_spec()`);
* **Z** = `operational_d1_preds_points_placebo.parquet`: o placebo da H50, P mais as 9 colunas de índices com **dias de emissão embaralhados** (`multi_nwp.shuffle_days`, semente 0). Mesma classe de modelo e mesmo número de colunas que A, sem a informação dos índices (na H50, +0,03 % contra P). Antes de usar, conferem-se as chaves (`issue_date`, `hour`, `target_time`) e o `y` de A e de Z contra P.

O e G vêm do mesmo histórico consolidado da H68 (`ons_night_blend.ons_history`, mapeamento `config/ons_ne_mapping.csv`, sha256 `0bfa84f8…22c6f3`), lido do cache local.

| braço | o quê |
|---|---|
| **N0** (noite atual) | os pesos congelados de `config/night_blend.toml` `[weights.ne_eol]` sobre P: exatamente o C da H68 |
| **NA** (primário) | os pesos reajustados sobre A pela regra da H68, aplicados a A |
| **NZ** (placebo) | os pesos reajustados sobre Z pela mesma regra, aplicados a Z |
| **N1** (descritivo) | os pesos congelados de N0 aplicados a A, sem reajuste: a troca ingênua da entrada |

Todos passam por `night_blend.apply_weights` (o deslocamento q0.5(C) − q0.5(entrada) somado aos q0.1/q0.5/q0.9 crus da entrada, recortado em [0, capacidade] e reordenado) e pelo calibrador de produção sobre os resíduos do **próprio** braço, a partir das emissões de 2025-01-01 (`ons_night_blend.c_arm`, como a H68). Também descritivos: P, A, Z, O e G sozinhos e a média cega MA = (A + G) / 2.

### Escolha dos pesos (o único ajuste; a regra da H68, sem mudança)

`ons_night_blend.train_weights` com a entrada no lugar de P: grade de 15 pontos `(w_entrada, w_O, w_G)` com passos de 0,25 e soma 1; por bloco de 6 h-alvo (`hora // 6`); linhas das emissões de **2025-01-01 a 2025-12-31** com `y`, entrada, O e G finitos (buraco nunca preenchido); critério = menor RMSE do q50; o ponto "só a entrada" `(1, 0, 0)` vence a menos que outro tenha RMSE de treino pelo menos **1,0 %** menor; desempate pelo maior peso da entrada, depois pelo maior `w_G`.

* São **120 pontuações de seleção** para o ledger (15 pontos × 4 blocos × 2 reajustes, A e Z), sem teste.
* **Conferência de reprodução (não é portão; se falhar, nada é avaliado):** a mesma função, rodada sobre P, devolve **exatamente** os pesos congelados de `[weights.ne_eol]`. Isso prova que NA e NZ usam a regra e as linhas da H68.
* Os pesos de NA e NZ vão para a seção "Resultado" e para uma constante `FROZEN` no script, por commit, **antes** de qualquer métrica fora de 2025. Grade, blocos, 1,0 % e treino **não** são ajustados.

### Recorte, métricas e IC

* **Recorte do portão:** emissões de **2026-01-01 a 2026-10-11** (fora da seleção dos pesos; o último dia comum de P, A e Z). Os mesmos pares (dia, hora) em todos os braços: `y`, O, G e as três entradas finitos, intervalo e grade densa finitos em N0, NA, NZ e N1.
* **Métricas:** RMSE do q50 (MW), CRPS completo (grade de 99 níveis alinhada; O e G, pontuais, `|y − x|`), viés Σ(q50 − y)/Σy, P(y ≤ q50), cobertura do intervalo de 80 %.
* **IC:** 95 % de bloco móvel de **7 dias** sobre dias de emissão, 1 000 réplicas, semente 0: `models.d1.block_bootstrap_skill` para o RMSE e `night_blend.crps_block_skill` para o CRPS (as funções da H68). Ganho positivo = o primeiro braço melhor.

### Portão G128 (desenvolvimento, necessário e nunca suficiente)

Vale só se os cinco itens valem ao mesmo tempo:

1. **NA contra N0** (a noite atual): limite inferior do IC > 0 no ganho de RMSE do q50 **e** no de CRPS completo;
2. **NA contra NZ** (o placebo): limite inferior do IC > 0 no RMSE **e** no CRPS;
3. **o placebo não ganha de N0:** no ganho de NZ contra N0, limite inferior do IC ≤ 0 no RMSE **e** no CRPS (se o reajuste sobre uma entrada sem a informação dos índices já ganha da noite atual, o ganho de NA não pode ser atribuído a A);
4. **NA contra G:** limite inferior do IC > 0 no ganho de RMSE do q50 (a noite tem de continuar acrescentando ao programado do ONS);
5. **cobertura do intervalo de 80 % de NA** em 0,80 ± 0,03.

São **8 contas de portão** para o ledger (2 + 2 + 2 + 1 + 1), sem célula e sem p de veredito.

**Descrição adicional (sem veredito):** a mesma tabela em 2025 (in-sample dos pesos) e por bloco de 6 h; N1 contra N0 (o risco da troca ingênua); os pesos de NA e NZ ao lado dos de N0; NA contra MA; NA contra O.

### Se o portão valer: a proposta (decisão do autor) e a leitura prospectiva

O portão não promove nada. Se valer, a proposta à coordenação é **emitir NA como sombra da noite** (um log write-once ao lado do log da noite atual, com os pesos de NA e uma semente de calibração própria, NA com os pesos congelados nas emissões de 2025-01-01 a 2026-10-11, como a semente da H68), **sem** trocar a entrada da noite servida. Trocar a entrada antes do veredito fecharia a célula da eólica NE da família de produto da H68 (regra de abandono 7 da H68: "quando a receita de P muda, a célula daquela série fecha") e não é proposto.

**Comparação primária prospectiva (a única com poder de veredito).** Dias de emissão a partir da primeira emissão da sombra, em que os dois logs da noite (N0 e NA) foram gravados antes da primeira hora-alvo, com a cópia ao vivo do ONS válida (as regras da H68); nunca o histórico consolidado; dias sem os dois logs não contam e não são preenchidos.

* Célula única (família própria H128, m = 1, fora das famílias do protocolo v3, que não é editado): DM-HLN (variância HAC, lag de 6 dias, correção HLN, diferença média diária) de NA contra N0 com perda = CRPS completo.
* **Critério de aceitação**, com n ≥ 90 dias de emissão, todos ao mesmo tempo: (1) diferença média de perda < 0 e p < 0,05; (2) ganho de RMSE do q50 de NA contra N0 com IC 95 % de bloco de 7 dias com limite inferior > 0; (3) ganho de RMSE do q50 de NA contra G com limite inferior > 0; (4) cobertura de 80 % de NA em 0,80 ± 0,03; (5) |P(y ≤ q50) − 0,50| de NA não maior que o de N0.
* Rótulos: 1 a 5 → **candidata a entrada da noite** (a troca é decisão do autor, com novo registro da célula da H68); NA significativamente pior que N0 (diferença > 0, p < 0,05) → **rejeitada**; o resto → **inconclusiva**. Com n < 90 nada rotula.
* **Abandono** (só para parar a sombra): as regras 1, 2, 3 e 5 da H68 aplicadas a NA, com N0 no lugar de P na regra 3.

### O que NÃO conta como evidência

* Qualquer métrica de 2025-01-01..2026-10-11, inclusive o portão G128.
* Ganho de NA sobre N0 sem o item 2 (NA contra o placebo): A tem mais informação que P por construção (H50), e o reajuste também é um ajuste.
* N1 (a troca ingênua) como argumento contra ou a favor de NA: só descreve o risco.
* Blocos, meses e qualquer outro recorte.
* Qualquer variante derivada depois de ver resultado (outra grade, pesos por hora, A corrigida de viés como entrada, outro 1,0 %, outro treino): outro nome e outro registro.

### Fora do escopo

Mudar `scripts/forecast_night.py`, `config/night_blend.toml`, `config/serving.toml`, workflows, sombras, o site ou o digest; a solar do NE e as usinas; qualquer chamada à rede (só caches locais; nenhum Open-Meteo, nenhum GET do ONS).

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python scripts/experiments/ne_points_night.py --stage train      # pesos de NA e NZ (2025)
PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python scripts/experiments/ne_points_night.py --stage describe   # portão G128
.venv/bin/python -m pytest -q --no-cov tests/experiments/test_ne_points_night.py
```

O congelamento é a extração `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/ne_points_night.md | perl -0pe 's/\s+\z//' | shasum -a 256`.

## Resultado

Pré-registro commitado sozinho em `f3d7f1d` (sha256 do texto `fd98b9279c26b8e76fd610f35c58ff24bb838e4b975a183fdb20cf9ba86aca62`, conferido por `tests/experiments/test_ne_points_night.py`); nada da seção "Pré-registro" foi alterado. Código e 14 testes em `4c5068a`, escritos antes do script; quatro mutantes (portão sem o item do placebo, cobertura ignorada, limite do placebo frouxo, conferência do `y` desligada) deixam os testes vermelhos.

### Pesos (treino, emissões de 2025-01-01 a 2025-12-31), congelados antes de qualquer métrica de 2026

Uma passada de `--stage train`, rede bloqueada (só caches locais). 8 712 linhas de treino (363 dias), as mesmas nos três reajustes. **Reprodução:** a regra rodada sobre P devolve exatamente `[weights.ne_eol]` de `config/night_blend.toml`. Pesos (entrada, O, G) por bloco de 6 h-alvo, gravados em `FROZEN` no script:

| braço | 00-05 h | 06-11 h | 12-17 h | 18-23 h |
|---|---|---|---|---|
| N0 (H68 sobre P) | (0,25; 0; 0,75) | (0,25; 0; 0,75) | (0; 0; 1) | (0,25; 0; 0,75) |
| **NA** (sobre A) | **(0,5; 0; 0,5)** | (0,25; 0; 0,75) | (0; 0; 1) | **(0,5; 0; 0,5)** |
| NZ (sobre o placebo Z) | (0,25; 0; 0,75) | (0,25; 0; 0,75) | (0; 0; 1) | (0,25; 0; 0,75) |

RMSE de treino do q50 (MW; entrada, O, G, C), dentro da amostra: NA 1 776 / 1 858 / 1 576 / 1 456 (bloco 0), 2 269 / 3 488 / 1 342 / 1 264 (1), 2 066 / 2 207 / 1 299 / 1 299 (2), 1 790 / 2 060 / 1 595 / 1 480 (3); NZ 2 061 / … / 1 522 (0), 2 316 / … / 1 274 (1), 2 116 / … / 1 299 (2), 2 107 / … / 1 548 (3). O reajuste sobre A dá mais peso à entrada só nas horas noturnas (00-05 e 18-23 h); o placebo cai nos pesos de N0, então NZ difere de N0 só pela entrada (Z no lugar de P).

### Avaliação: N0, NA, NZ e N1 em 2026-01-01..2026-10-11, fora da seleção dos pesos

`--stage describe` do código de `32b9931`, rede bloqueada. Duas execuções anteriores, idênticas byte a byte, deram os mesmos números; a de `32b9931` só acrescenta a linha post hoc NA contra N1. Os mesmos 6 654 pares (dia, hora), em 281 dias de emissão, para todos os braços. **N0 reproduz o C da eólica NE da H68** (`ons_night_blend.md`: n = 6 654, RMSE 1 545,5, CRPS 830,5, cobertura 0,816; P 2 051,4, G 1 599,6). Isso confere este caminho contra uma execução anterior e independente. Cobertura só para quem tem intervalo. O CRPS de O e de G é `|y − x|` e favorece a noite.

| braço | RMSE do q50 (MW) | CRPS completo (MW) | cobertura de 80 % | viés % | P(y ≤ q50) |
|---|---|---|---|---|---|
| N0 (noite atual, P) | 1 545,5 | 830,5 | 0,816 | 1,97 | 0,589 |
| **NA** (reajustada, A) | **1 473,1** | **794,1** | 0,816 | 1,69 | 0,594 |
| NZ (placebo) | 1 545,0 | 830,6 | 0,815 | 1,91 | 0,589 |
| N1 (pesos de N0 sobre A) | 1 508,2 | 808,7 | 0,818 | 1,73 | 0,593 |
| P | 2 051,4 | 1 078,0 | n/a | 5,87 | 0,649 |
| A | 1 827,8 | 943,6 | n/a | 4,58 | 0,641 |
| Z | 2 048,0 | 1 078,9 | n/a | 5,56 | 0,642 |
| O | 2 741,8 | 1 918,5 | n/a | 9,20 | 0,679 |
| G | 1 599,6 | 1 222,1 | n/a | 1,42 | 0,570 |
| MA = (A + G)/2 | 1 502,7 | n/a | n/a | 3,00 | 0,631 |

Ganho do primeiro braço, IC 95 % de bloco móvel de 7 dias (positivo = o primeiro melhor):

| comparação | RMSE do q50 | CRPS completo | item do portão |
|---|---|---|---|
| NA contra N0 | +4,68 % [+1,79; +7,62] | +4,39 % [+2,22; +6,78] | 1: vale |
| NA contra NZ | +4,66 % [+1,75; +7,61] | +4,39 % [+2,27; +6,78] | 2: vale |
| NZ contra N0 | +0,03 % [−0,26; +0,23] | −0,00 % [−0,31; +0,26] | 3: vale (o placebo não ganha) |
| NA contra G | +7,91 % [+5,00; +10,77] | +35,02 % [+33,43; +36,86] (contra um ponto) | 4: vale |
| NA contra O | +46,27 % [+37,16; +52,71] | +58,61 % [+52,51; +63,08] (contra um ponto) | descritivo |
| NA contra MA | +1,97 % [−0,34; +4,30] | n/a | descritivo |
| N1 contra N0 | +2,41 % [+0,32; +4,60] | +2,63 % [+0,93; +4,31] | descritivo |
| NA contra N1 (post hoc, revisão) | +2,33 % [+1,02; +3,57] | +1,81 % [+0,77; +2,84] | descritivo, fora do pré-registro |
| A contra P (13h) | +10,90 % [+4,90; +16,94] | +12,47 % [+7,18; +17,42] | descritivo |

Cobertura de 80 % de NA em 2026: **0,816** (item 5: vale).

**G128: VALE** (os cinco itens). São 8 contas de portão, sem célula e sem p de veredito.

Por bloco de 6 h-alvo, em 2026 (RMSE do q50 em MW, N0 → NA): 00-05 h 1 670 → 1 534; 06-11 h 1 488 → 1 437; 12-17 h 1 416 → 1 416 (os dois são G puro, peso 1); 18-23 h 1 594 → 1 502. Em 2025, dentro da amostra dos pesos: N0 1 412 e NA 1 380 (RMSE); 778 e 763 (CRPS).

### Leitura (descritiva, não é veredito)

1. **A troca de entrada melhora a noite, e o reajuste acrescenta.** Com os pesos reajustados, a noite sobre A erra 4,7 % menos que a noite atual (RMSE) e tem CRPS 4,4 % menor; os dois limites inferiores ficam acima de 0. O placebo, que tem a mesma forma de A mas não tem a informação dos índices, cai nos pesos de N0 e empata com N0 (+0,03 %). Logo, o ganho vem da informação de A, não do reajuste em si.
2. **A premissa de risco não se confirmou no desenvolvimento.** A troca ingênua (N1: os pesos de N0 aplicados a A) **não piora** a noite. Ela melhora: +2,41 % [+0,32; +4,60] no RMSE e +2,63 % [+0,93; +4,31] no CRPS. O reajuste dobra esse ganho, porque dá a A peso 0,5 em vez de 0,25 nas horas noturnas (00-05 e 18-23 h), onde A erra menos que G. Nos blocos 1 e 2, NA e N1 são iguais. A comparação NA contra N1, post hoc e só descritiva, isola o reajuste: +2,33 % [+1,02; +3,57] no RMSE. Cerca de metade do ganho vem da troca da entrada e metade do reajuste. Como o placebo caiu nos pesos de N0, os itens 1 e 2 do portão são quase o mesmo teste: o placebo controla "A tem mais colunas", mas não a sorte da seleção do reajuste sobre A.
3. **Onde está o ganho.** Ele fica nas horas noturnas, em que o corte esperado (G) pesa menos. Das 12 às 17 h a noite continua sendo G puro nos três reajustes. Contra a média cega MA = (A + G)/2, o ganho de NA (+1,97 % [−0,34; +4,30]) não é distinguível de zero: com A no lugar de P, a escolha dos pesos pouco acrescenta à média cega.
4. **O que não muda.** A cobertura fica igual (0,816), e o viés da mediana da noite continua alto: P(y ≤ q50) = 0,594, contra 0,589 de N0, fora de 0,50 ± 0,05 nos dois. O viés vem da entrada (A 0,641, P 0,649; H124). A noite o reduz, mas não o elimina.
5. **Não é veredito.** 2026 é recorte já visto para A contra P (H50) e para a noite contra G (H68). Os pesos vêm de 2025. O vazamento do histórico consolidado de G (H68, "insuficiente") continua sem medida e afeta N0 e NA do mesmo jeito. O veredito só pode vir do prospectivo, com NA emitida como sombra da noite e n ≥ 90 dias.
6. **Risco para o critério prospectivo 5.** Em 2026, |P(y ≤ q50) − 0,50| é 0,094 em NA e 0,089 em N0. Se esse padrão se repetir, NA reprova o item 5 da aceitação ("não maior que o de N0") mesmo ganhando em CRPS e RMSE. O critério não muda: fica dito antes de qualquer dia prospectivo.

### Desvio de execução (sem efeito sobre o pré-registro)

A primeira chamada de `--stage describe` parou com `AttributeError` na máscara do recorte (`DatetimeIndex >= data` já devolve um `ndarray`), antes de imprimir qualquer métrica. Esse erro está no commit `ebf7f75`. A correção (`np.asarray` no lugar de `.to_numpy()`) está em `32b9931`, com um teste que fica vermelho com a máscara antiga, e não muda nenhum peso, regra ou linha. No mesmo commit, `check_keys` passou a conferir também o `target_time`, como o pré-registro diz; antes conferia só `issue_date` e `hour` (O e G, casados por `target_time`, já eram idênticos entre A e P). A revisão independente (Opus, só leitura) reproduziu o ganho de NA contra N0 por um oráculo próprio do q50, com merge por chave: diferença máxima de 4,5e−13. Ela também confirmou que o calibrador é causal (truncamento em 2026-06-30 e perturbação de um `y`) e que o conjunto de linhas elegíveis é o mesmo nos quatro braços.

### Proposta (decisão do autor; nada foi mudado)

O que o pré-registro prevê: emitir NA como **sombra da noite**, um log write-once ao lado do log da noite atual, com os pesos `FROZEN["NA"]` e uma semente de calibração própria (NA nas emissões de 2025-01-01 a 2026-10-11), **sem** trocar a entrada da noite servida antes do veredito prospectivo. Trocar antes fecharia a célula da eólica NE da família de produto da H68 (regra 7 dela). O código de emissão (`scripts/forecast_night.py`, um workflow e a semente) fica fora deste estudo e depende da coordenação e do autor.

### Emissão da sombra (2026-11-03, decisão do autor: "Sim, sombra da noite")

Acrescentado depois do resultado; não muda o pré-registro nem o portão.

* **Código:** `scripts/forecast_night_shadow.py`, com as peças e regras de `scripts/forecast_night.py`, que **não foi modificado** (sha256 `7d54cde9aa88…`). A entrada é o log travado da ne_points (`data/forecasts/shadow/ne_points/D+1_<D>.parquet`, linhas eol). A cópia do ONS de D+1 é a mesma da noite servida. Os pesos `FROZEN["NA"]` ficam em `config/night_shadow.toml`, num arquivo à parte: o log servido carrega o sha256 de `config/night_blend.toml`, e esse arquivo ficou como estava. O log, write-once, vai para `data/forecasts/night/shadow/h128_na/D+1_<D>.parquet`, travado no `MANIFEST.sha256`. Os snapshots de observações e de semente vão para o mesmo `inputs/night` da noite servida, endereçado por conteúdo. O replay é exato e sai deles.
* **Semente:** `data/operational/night/seed_ne_eol_h128_na.parquet`, gerada por `ne_points_night.py --stage seed`. É NA com `FROZEN["NA"]` nas emissões de 2025-01-01 a 2026-10-11: 15 366 linhas, 644 dias. Antes de gravar, o estágio confere que a mesma receita sobre P devolve exatamente a semente da H68 (`seed_ne_eol.parquet`).
* **Início:** 2026-11-05. Nada é inventado: sem log da ne_points (dia de `production_fallback`), sem ONS válido, com uma hora faltando, depois das 23:00 BRT ou com a entrada emitida depois do relógio da noite, a NA não sai. Esses dias não contam e não são preenchidos.
* **Garantias testadas** (`tests/scripts/test_forecast_night_shadow.py`):
  * a noite servida sai bit a bit igual com e sem a sombra, nas duas ordens;
  * uma falha da sombra deixa intactos o log servido e os snapshots dele;
  * a sombra nunca se calibra nos logs servidos;
  * o log da sombra não é ignorado pelo git.
* **Fora daqui, à espera da coordenação:**
  * o passo do workflow (patch não commitado);
  * o aviso do watchdog para um dia sem a sombra (as sombras de `config/shadow.toml` têm um, a noite não tem esse caminho);
  * a célula da H128 no placar, só necessária quando n chegar perto de 90.
* **Banda nos primeiros dias:** o calibrador usa 60 resíduos por hora. Em 11-05, a janela da NA ainda é o fim da semente (até 10-11), e os logs próprios a substituem dia a dia.

### Parada (2026-11-23), junto com a noite servida

Decisão do autor de 2026-11-23: a sombra NA para no mesmo dia em que a noite servida (H68, `ons_night_blend.md`, "Parada") parou pela regra 1 de abandono. Rótulo: **parada, sem veredito**. Foram 12 emissões de 18 dias (05 a 22/11), e nenhuma leitura com n ≥ 90.

- **Por quê:**
  - N0, o comparador da única comparação com poder de veredito (NA contra N0, só nos dias com os dois logs), deixa de ser emitido.
  - A regra 1 da própria NA (a da H68, item "Abandono" acima) dispararia na primeira leitura possível, em 2026-12-05. Já são 6 faltas na janela (08, 11, 17, 18, 19 e 20/11), do mesmo defeito das reservas que a H68 registrou (PR #30).
- **Mecanismo:**
  - `[emission] stop = "2026-11-23"` em `config/night_shadow.toml` marca o primeiro dia sem emissão; os pesos não mudaram.
  - `scripts/forecast_night_shadow.py` sai com `stopped` (código 0) a partir desse dia.
  - O passo `pre` de `archive-ensembles.yml` conta a sombra como feita.
  - O vigia já não a julgava sem a noite servida.
  - Os logs ficam. Os emitidos antes da chave `stop` gravam o sha256 do arquivo sem ela.
- **Daqui em diante:** N0 e NA entram juntos no novo registro (H68b), só depois do PR #30. Os dias de 2026-11-05 a 2026-11-22 não entram nele.
