# Cobertura condicional das usinas: conformal normalizado e Mondrian por nível previsto, H133

## Pré-registro

Escrito em 2026-11-04, **antes** de qualquer código do estudo e de qualquer número dos braços candidatos definidos abaixo. Nenhum intervalo candidato foi calculado. Os únicos números vistos são os já publicados e citados em "O que já foi visto". O período 2025-01-01..2026-10-12 já foi visto por dezenas de estudos (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`), então o resultado vale como evidência de **desenvolvimento**, sem poder de veredito. Nada vai para serving nem para sombra sem o usuário. Se o portão passar, o resultado vira uma proposta de sombra para ele. Regra do sha256: o texto desde a linha `## Pré-registro` até a linha anterior a `## Resultado`.

### O que já foi visto (motivação)

- `probabilistic_eval.md`, desenvolvimento, grade alinhada ao intervalo entregue:
  - Malhadinha: KS do PIT 0,0809 (p bloco < 0,001); P(y ≤ q0,2) = 0,279; PIT 0,119 na faixa 0,0–0,1 e 0,160 na faixa 0,1–0,2; cobertura marginal do intervalo de 80 % 0,807.
  - Cobertura por quintil do nível previsto (Q1 menor), Malhadinha: 0,879 / 0,816 / 0,745 / 0,752 / 0,843. Cacimbas: 0,877 / 0,800 / 0,753 / 0,755 / 0,831.
  - Cobertura por hora: entre 0,777 e 0,821 nas duas usinas.
- `cacimbas_cut_calibration.md`: na Malhadinha, o excesso do PIT na faixa 0,1–0,2 está nas horas **com corte** (0,357 no bloco de 6–11 h). Sem corte, o desvio máximo do PIT é 0,022. O corte é o realizado, que a emissão não conhece.
- `pit_by_series.md`: o excesso da Malhadinha na faixa 0,1–0,2 vem de 2025-T3 e 2025-T4 (0,253 e 0,209). Em 2026, o desvio máximo trimestral fica entre 0,024 e 0,033 (até 2026-T3).
- `pit_recal.md` (H83): recalibrar a CDF inteira pelos PITs de 90 dias deu −0,24 % de CRPS na Malhadinha, IC 95 % [−1,35; +0,96]. Esse caminho não se repete aqui.

A falha mais clara e acionável é condicional ao **nível previsto**. A banda é larga demais quando a previsão é baixa (Q1 ≈ 0,88) e estreita demais nos níveis médios e altos (Q3 e Q4 ≈ 0,75). Isso acontece porque o calibrador servido, `mondrian_median_aci`, usa uma só janela de resíduos por hora-alvo, misturando todos os níveis. O excesso do PIT na faixa 0,1–0,2 está nas horas com corte. Como nenhum candidato daqui sabe do corte, **não se espera que ele seja corrigido**. Isso é medido e reportado como descritivo, fora do portão.

### Hipótese

H133: um calibrador que condiciona a banda ao que a emissão já conhece do nível ou da incerteza da previsão reduz o erro de cobertura condicional por nível previsto do intervalo de 80 % das usinas, contra o calibrador servido. Isso deve acontecer sem piorar o CRPS completo, a cobertura marginal, a cobertura por hora, o PIT e a estabilidade da faixa de um dia para o outro. H0: não reduz.

### Séries

Cacimbas (86,1 MW) e Malhadinha (23,1 MW), `eol`, emissão D 13:00 BRT, alvo D+1 00–23 h, UTC−3. As duas são células decisivas. A Malhadinha também funciona como controle de não piora para a Cacimbas (item 9).

### Dados

Só `scripts/eval_report.build_series_frame` com `specs()` da usina, isto é, o quadro do placar: o seed commitado `data/operational/plants/calib_seed_<id>.parquet` (q0.1, q0.5 e q0.9 crus do backtest), o realizado em cache e os dias de emissão de 2024-10-01 (aquecimento) a 2026-10-12. As linhas prospectivas não são pontuadas. Não há rede, Open-Meteo, treino de modelo nem dado novo. Rodar com `NEML_NWP_OFFLINE=1`.

### Braços (mesmo q50 em todos; só a banda e a grade alinhada mudam)

Todos passam pelo mesmo `evaluation.probabilistic.dense_walk_forward`: emissão dia a dia, só resíduos de alvos já observados (`obs_cutoff`), grade de 99 níveis alinhada à banda entregue.

- **P (servido):** `make_calibrator("mondrian_median_aci")` = `MondrianMedian(60, miscoverage=0,2, gamma=0,005)`, uma janela de 60 resíduos por hora-alvo, com ACI.
- **N (conformal normalizado):** `MondrianMedian(60, miscoverage=0,2, gamma=0,005, normalised_hours=0..23)`. É o código servido, com a normalização que a solar já usa no nascer do sol estendida às 24 horas. O resíduo é dividido pela largura q0,9 − q0,1 do próprio modelo naquela linha (piso de 1 MW), e o deslocamento é multiplicado por ela na emissão. A banda passa a acompanhar a incerteza prevista em cada hora.
- **L (Mondrian por nível):** o mesmo `MondrianMedian(60, miscoverage=0,2, gamma=0,005)` de P, com a chave de grupo trocada de "hora-alvo" (24 grupos) por "bloco de 6 h × classe de nível" (12 grupos). Bloco = hora // 6. A classe é o q50/capacidade da linha em [0; 1/3), [1/3; 2/3) ou [2/3; ∞). Os limites são fixados a priori, em terços da capacidade, sem olhar dado. Cada grupo guarda os últimos 60 resíduos, com ACI por grupo. A classe usa só o q50 da emissão.
- **Placebos (entram no portão):**
  - **Np:** N com a largura q0,9 − q0,1 de outro dia de emissão, na mesma hora. Os dias são permutados por `multi_nwp.shuffle_days`, semente 0, que só troca dias completos.
  - **Lp:** L com a classe calculada do q50 de outro dia, pela mesma permutação.
  - O q50 da linha não muda em nenhum dos dois. Os placebos medem se o ganho vem da informação da linha e não só de "mais grupos" ou de "uma escala qualquer".

### Métricas

Linhas pontuadas: as de `eval_report.eligible(frame, "dev", spec)`, isto é, dias de emissão de 2025-01-01 a 2026-10-12 com y observado e grade finita, as mesmas em todos os braços.

- **Primária, ECC_nível:** o erro de cobertura condicional por nível, média sobre os 5 quintis de |cobertura do quintil − 0,80|.
  - Os quintis vêm do q50, como em `eval_report`: `qcut` do rank, que é o mesmo nos braços porque o q50 é o mesmo.
  - Redução = ECC_nível(P) − ECC_nível(candidato).
  - IC por bootstrap de blocos móveis de 7 dias de emissão (`aifs_d1.block_draws`, 1000 sorteios, semente 0). Em cada sorteio se recalculam os quintis-cobertura dos dois braços sobre as mesmas linhas reamostradas, com os limites dos quintis fixos.
  - **Família m = 4** (2 usinas × 2 candidatos), Bonferroni: IC de **98,75 %** (percentis 0,625 e 99,375).
- **Secundárias:**
  - ECC_hora: a média sobre as 24 horas de |cobertura − 0,80|;
  - cobertura marginal;
  - largura média;
  - CRPS completo (`crps_dense_per_obs`), com ganho = 1 − CRPS_c/CRPS_P e IC 95 % de blocos de 7 dias (`aifs_d1.gain_draws`, 1000, semente 0);
  - KS do PIT (sup |F(t) − t| do PIT aleatorizado de `pit_values`, semente 0) e P(y ≤ q0,2);
  - **instabilidade da faixa**, definida abaixo;
  - a redução de ECC_nível em 2025 e em 2026, separadas.
- **Instabilidade da faixa:** para cada hora-alvo h e cada par de dias de emissão consecutivos (d−1, d) pontuados, |w(d, h) − w(d−1, h)|, com w = conf_hi − conf_lo. A instabilidade é a média desses saltos dividida pela largura média do braço. A razão é instabilidade(c)/instabilidade(P).
- **Descritivas (sem portão):**
  - a cobertura e o PIT por estado de corte realizado (`standard_metrics.cut_state`, corte > 1 % da capacidade), por bloco de 6 h e por quintil;
  - o PIT de 10 classes;
  - as tabelas por hora e por quintil de todos os braços.
  O corte realizado não entra no portão: a emissão não o conhece.

### Portão G133 (por usina s e candidato c ∈ {N, L}, aplicado mecanicamente)

Vale para (s, c) se, ao mesmo tempo:

1. redução de ECC_nível de c contra P: limite inferior do IC de 98,75 % **> 0**;
2. contra o placebo: ECC_nível(c_p) − ECC_nível(c), limite inferior do IC de 98,75 % **> 0**;
3. ECC_hora(c) ≤ ECC_hora(P) + **0,005** (por hora não piora);
4. cobertura marginal de c em **0,80 ± 0,02**;
5. CRPS completo de c contra P: ganho pontual **≥ −0,5 %** e limite superior do IC 95 % **> 0** (não piora de forma distinguível);
6. KS do PIT de c **≤** KS de P (o PIT não piora);
7. **a faixa não fica mais instável:** razão de instabilidade c/P **≤ 1,05** (5 % fixados a priori para o ruído da estimativa);
8. redução pontual de ECC_nível **> 0** em 2025 e em 2026, separadamente;
9. **controle:** o item 5 de c vale também na outra usina (nunca piorar a Malhadinha para melhorar a Cacimbas, nem o contrário);
10. **integridade:**
    - P reproduz bit a bit (|Δ| = 0) `conf_lo`, `conf_hi` e a grade de `build_series_frame`;
    - N com `normalised_hours` vazio devolve P bit a bit;
    - L com a chave igual à hora-alvo devolve P bit a bit;
    - duas execuções do estudo dão `results.json` idêntico, salvo os carimbos de hora.

Rótulos por (s, c): vale → **candidata a sombra** (rótulo máximo; declarar é decisão do usuário). Não vale e o limite superior do IC do item 1 < 0 → **rejeitada**. O resto → **inconclusiva**.

### Fora do escopo

Condicionar ao corte (nem o realizado, que é vazamento, nem uma previsão de corte); mexer no q50 ou no modelo; outra janela, outro gamma, outros limites de classe ou outro bloco (cada escolha é outro registro); a solar e a eólica do NE; qualquer mudança em `src/`, `config/` ou no serving. Execução única: um erro de código corrigido e re-executado fica em "Desvios"; nada acima muda depois de ver um número.

## Resultado

sha256 da seção "Pré-registro", pela regra do repositório (`algo_gate.prereg_sha`: de `## Pré-registro` até a linha anterior ao cabeçalho `## Resultado`, sem as quebras de linha finais): `24f41d21cacd8dfee8005ff43c3a25b428c04b90f38ef3c82d99219a028c48d9`. O valor é o mesmo no commit do pré-registro `899885d` (2026-11-04 18:57 UTC) e neste.

**Desvios (correções depois da revisão Opus, 2026-11-04; nenhuma muda um número do portão nem um rótulo):**

1. **O sha declarado antes estava errado.** O commit `899885d`, a primeira versão desta seção e a linha do ledger traziam o sha `a9a6215c…15fd31`. Esse valor cobria só os primeiros 710 caracteres do pré-registro, porque a busca por `## Resultado` casou com a menção a ele na regra do sha, na linha 5, e não com o cabeçalho. O texto do pré-registro não mudou desde `899885d`: o sha pela regra dá `24f41d21…` lá e aqui.
2. **Borda de quintil.** A 1ª borda de quintil da Cacimbas é 18,1 MW (18,148), não 18,2.
3. **Checksum dos resultados.** sha256 de `results.json` sem `created_utc` e `code_sha` (`json.dumps(…, sort_keys=True)`): `039d42a040d7f0a80f7c8ff87c2aba827426781800ad6cbac495794f3381211a`. O arquivo fica em `data/processed`, fora do git. A igualdade da 2ª execução foi conferida campo a campo na hora, mas o arquivo dela foi sobrescrito pela cópia da 1ª. Esse subitem do item 10 é uma checagem da execução, não do código.
4. **Escopo de "P reproduz o placar" (item 10).** A comparação usa as linhas fora da fase prospectiva (aquecimento e desenvolvimento). As prospectivas o placar realinha à faixa servida (`serve_prospective`), então o replay não pode reproduzi-las por construção.
5. **Descritivas omitidas.** Ficaram de fora a cobertura e o PIT por estado de corte em cada bloco de 6 h e em cada quintil: só saiu o recorte por estado de corte. Para P, o recorte por bloco está em `cacimbas_cut_calibration.md`. O estado de corte foi reimplementado com a mesma regra de `standard_metrics.cut_state` (corte > 1 % da capacidade).
6. **IC do item 1 (ressalva de método).** O ECC é uma média de valores absolutos, e o IC percentil dele infla cada reamostra, mais no braço que está perto de 0,80. Isso puxa os sorteios da redução para baixo e deixa o IC conservador para o candidato melhor calibrado. Não muda rótulo.

Gerado por `scripts/experiments/plant_cond_coverage.py`, código do commit `3081242` (posterior ao pré-registro `899885d`), em 2026-11-04 19:04 UTC, `NEML_NWP_OFFLINE=1` e rede bloqueada. Saída: `data/processed/plant_cond_coverage/results.json`. Período de **desenvolvimento**, sem poder de veredito. Nas duas usinas, 647 dias de emissão (2025-01-01 a 2026-10-12) e 15 438 horas, as mesmas em todos os braços.

**Integridade (item 10):**
- P reproduz `build_series_frame` bit a bit, nas duas usinas;
- N sem horas normalizadas e L com a chave igual à hora-alvo devolvem P bit a bit;
- uma segunda execução (19:08 UTC) deu `results.json` idêntico, salvo `created_utc` e `code_sha`. Entre as duas, o HEAD passou a `2f02551`, que só muda `scripts/dev/mutants.py`;
- o P reproduz os números publicados da Malhadinha: KS 0,0809, P(y ≤ q0,2) 0,279 e os quintis 0,879 / 0,816 / 0,745 / 0,752 / 0,843.

### Braços

Nas tabelas, ECC é o erro de cobertura condicional: a média de |cobertura − 0,80| sobre os grupos, por nível (5 quintis do previsto) ou por hora (24). A instabilidade é o salto médio de largura de um dia para o seguinte, na mesma hora, dividido pela largura média.

**Cacimbas** (quintis do q50 em 18,1 / 25,1 / 34,3 / 49,4 MW)

| braço | cobertura | largura (MW) | CRPS (MW) | ECC nível | ECC hora | cobertura por quintil | KS do PIT | P(y ≤ q0,2) | instabilidade |
|---|---|---|---|---|---|---|---|---|---|
| P (servido) | 0,803 | 43,96 | 9,693 | 0,0401 | 0,0063 | 0,877 / 0,800 / 0,753 / 0,755 / 0,831 | 0,0340 | 0,232 | 0,043 |
| N | 0,807 | 44,00 | 9,641 | 0,0199 | 0,0082 | 0,840 / 0,804 / 0,779 / 0,790 / 0,824 | 0,0264 | 0,225 | 0,108 |
| L | 0,797 | 45,02 | 9,810 | 0,0309 | 0,0263 | 0,870 / 0,774 / 0,759 / 0,792 / 0,791 | 0,0324 | 0,232 | 0,110 |
| Np | 0,805 | 44,57 | 9,738 | 0,0346 | 0,0080 | 0,869 / 0,797 / 0,762 / 0,766 / 0,829 | 0,0370 | 0,236 | 0,162 |
| Lp | 0,798 | 44,28 | 9,837 | 0,0343 | 0,0286 | 0,877 / 0,797 / 0,767 / 0,747 / 0,804 | 0,0369 | 0,236 | 0,130 |

**Malhadinha** (quintis do q50 em 4,4 / 6,7 / 9,7 / 14,2 MW)

| braço | cobertura | largura (MW) | CRPS (MW) | ECC nível | ECC hora | cobertura por quintil | KS do PIT | P(y ≤ q0,2) | instabilidade |
|---|---|---|---|---|---|---|---|---|---|
| P (servido) | 0,807 | 11,71 | 2,663 | 0,0481 | 0,0104 | 0,879 / 0,816 / 0,745 / 0,752 / 0,843 | 0,0809 | 0,279 | 0,056 |
| N | 0,804 | 11,65 | 2,641 | 0,0299 | 0,0071 | 0,838 / 0,809 / 0,760 / 0,775 / 0,838 | 0,0726 | 0,271 | 0,122 |
| L | 0,800 | 12,15 | 2,677 | 0,0331 | 0,0233 | 0,876 / 0,773 / 0,755 / 0,789 / 0,807 | 0,0739 | 0,272 | 0,136 |
| Np | 0,803 | 11,97 | 2,694 | 0,0442 | 0,0077 | 0,868 / 0,810 / 0,745 / 0,753 / 0,841 | 0,0887 | 0,288 | 0,217 |
| Lp | 0,799 | 11,99 | 2,707 | 0,0528 | 0,0308 | 0,892 / 0,812 / 0,737 / 0,730 / 0,827 | 0,0869 | 0,283 | 0,159 |

### Comparações

Redução de ECC por nível com IC de 98,75 % (família m = 4); ganho de CRPS completo com IC 95 %; razão de instabilidade.

| usina | candidato | redução de ECC vs P | vs placebo | ganho de CRPS vs P | instabilidade c/P | redução em 2025 / 2026 |
|---|---|---|---|---|---|---|
| Cacimbas | N | +0,0202 [+0,0101; +0,0269] | +0,0147 [+0,0041; +0,0230] | +0,53 % [+0,28; +0,80] | 2,53 | +0,0175 / +0,0151 |
| Cacimbas | L | +0,0092 [−0,0042; +0,0225] | +0,0034 [−0,0049; +0,0145] | −1,20 % [−1,74; −0,63] | 2,57 | +0,0151 / +0,0048 |
| Malhadinha | N | +0,0182 [+0,0080; +0,0247] | +0,0143 [+0,0039; +0,0238] | +0,84 % [+0,54; +1,14] | 2,18 | +0,0134 / +0,0170 |
| Malhadinha | L | +0,0150 [−0,0067; +0,0315] | +0,0197 [+0,0035; +0,0305] | −0,53 % [−1,40; +0,37] | 2,43 | +0,0073 / +0,0156 |

### Portão G133

| item | Cacimbas N | Cacimbas L | Malhadinha N | Malhadinha L |
|---|---|---|---|---|
| 1 ECC nível, IC > 0 | vale | não vale | vale | não vale |
| 2 contra o placebo, IC > 0 | vale | não vale | vale | vale |
| 3 ECC hora ≤ P + 0,005 | vale | não vale | vale | não vale |
| 4 cobertura 0,80 ± 0,02 | vale | vale | vale | vale |
| 5 CRPS não piora | vale | não vale | vale | não vale |
| 6 KS ≤ P | vale | vale | vale | vale |
| 7 faixa não mais instável (≤ 1,05) | **não vale** (2,53) | não vale | **não vale** (2,18) | não vale |
| 8 redução em 2025 e 2026 | vale | vale | vale | vale |
| 9 controle na outra usina | vale | não vale | vale | não vale |
| 10 integridade | vale | vale | vale | vale |
| **rótulo** | **inconclusiva** | inconclusiva | **inconclusiva** | inconclusiva |

**G133 não vale em nenhuma célula.** Nenhuma é rejeitada, porque nenhum limite superior do item 1 fica abaixo de 0. Pelo texto, as quatro ficam **inconclusivas**, e nada vira sombra.

### Leitura (descritiva, não é veredito)

1. **N faz o que a hipótese pedia e esbarra só na estabilidade.**
   - Nas duas usinas, o erro de cobertura condicional por nível cai a menos da metade na Cacimbas (0,040 → 0,020) e em 38 % na Malhadinha (0,048 → 0,030). O IC exclui 0, N vence o seu placebo e reduz nos dois anos.
   - A cobertura por hora não piora, e a marginal continua em 0,80.
   - O CRPS completo **melhora**: +0,53 % [+0,28; +0,80] na Cacimbas e +0,84 % [+0,54; +1,14] na Malhadinha.
   - O KS do PIT da Malhadinha cai de 0,0809 para 0,0726.
   - Em troca, a largura da faixa salta 2,2 a 2,5 vezes mais de um dia para o seguinte: 11 a 12 % da largura média, contra 4 a 6 % no servido. É o risco que o juiz apontou, medido e confirmado pelo critério pré-registrado.
2. **O critério de estabilidade não separa variação informativa de ruído.** A faixa de N muda porque a largura q0,9 − q0,1 do modelo muda com a previsão do dia, e o placebo Np, com a largura de outro dia, oscila ainda mais (0,16 a 0,22). Se essa oscilação de N é aceitável para quem usa a faixa é decisão do usuário, não deste estudo. Um registro novo poderia medir a instabilidade **condicionada** à mudança da previsão, ou propor N com a largura suavizada entre dias. Seria outro nome e outro pré-registro; nada disso foi testado aqui.
3. **L (Mondrian por bloco × classe de nível) não ajuda.** Com 12 grupos de 60 resíduos, a janela fica curta e a cobertura por hora piora (ECC hora 0,006 → 0,026 na Cacimbas). O CRPS piora 1,20 % na Cacimbas.
4. **O PIT da Malhadinha continua dominado pelo corte, como previsto.** P(y ≤ q0,2) fica em 0,279 no servido e 0,271 em N. Nas horas com corte realizado, fica em 0,504 no P e 0,485 no N; sem corte, em 0,171 e 0,168. Nenhum candidato sabe do corte (fora do escopo).

### Não verificado

- O efeito de N na faixa servida ao vivo e no site: N só foi rodado no replay de desenvolvimento.
- O mesmo N na solar e na eólica do NE: fora do escopo.
- Robustez a outra janela ou a outro gamma: cada escolha seria outro registro.
