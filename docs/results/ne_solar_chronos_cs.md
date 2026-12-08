# Chronos-2 na solar do NE com a curva de céu claro e a escala de capacidade como covariáveis (H138, pré-registro, portão G138)

## Desenho

Este pré-registro foi escrito e commitado **antes de qualquer código e de qualquer número desta hipótese**. Nenhuma previsão do Chronos-2 com as covariáveis novas foi gerada, nem para teste de fumaça. Já são conhecidos os números da H131 (`ne_solar_chronos.md`: C27, C0, P e A nas mesmas linhas) e os da H53 (`ne_solar_points.md`). O período é o de desenvolvimento, já visto (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). Por isso esta hipótese não muda produção nem cria sombra. Se passar, o que ela autoriza é pedir ao autor uma sombra prospectiva.

### Pergunta

Na H131, o Chronos-2 zero-shot com os 27 índices regionais de GHI e nuvem (C27) perdeu da `sol_points` (A) em CRPS completo de dia, −12,53 % [−17,62; −7,73], e da receita servida (P), −9,21 % [−13,92; −5,33]. A "Leitura" da H131 deixou uma explicação **não testada**: o LightGBM vê a curva de céu claro da hora e o fator de escala da capacidade (`scale`, o máximo móvel de 365 dias da geração, com que ele normaliza o alvo), e o Chronos não vê nenhum dos dois. O Chronos teria, então, de aprender em contexto uma relação GHI → MW que muda com o crescimento da frota. A pergunta é se o mesmo modelo, sem nenhum ajuste, com essas duas séries somadas aos 27 índices (C29), ganha de A e de P.

**Expectativa declarada antes:** é improvável que passe. Para virar o −12,53 % contra A, as duas covariáveis teriam de render mais que o dobro do que os 27 índices renderam sobre o zero-shot puro (C27 contra C0: +5,56 %). O valor do estudo está, sobretudo, no descritivo C29 contra C27: ele mede se a explicação da H131 se sustenta.

### Modelo (o da H131 e da sombra H126, sem mudança)

**Chronos-2** `amazon/chronos-2`, revisão `29ec3766d36d6f73f0696f85560a422f50e8498c`, com os pesos conferidos pelo sha256 de `scripts/shadow_chronos.py` (`FILES`, `verified_weights`). Pacote `chronos-forecasting==2.3.2`, CPU, `torch.set_num_threads(2)`, uma série por chamada, sem `cross_learning` nem fine-tuning. A entrada é `shadow_chronos.context_input`, e a chamada é a mesma da H131 (`ne_solar_chronos.chronos_predictor`, `chronos_walk`).

### Entrada de cada dia de emissão D (13:00 BRT)

- **Alvo, horizonte, contexto e quadro:** os da H131, sem mudança. São as últimas 8192 horas da geração solar do NE até D-1 23:00 BRT e 48 passos de horizonte (a D+1 são os passos 25 a 48). O quadro é o da H53 (`build_frame`, `drop_nwp_gaps`, o corte em `NWP_TRAIN_START`), montado só de caches locais e conferido contra os caches de P e A.
- **Covariáveis novas**, duas colunas que já estão no quadro da H53 e nas features de produção:
  - `clearsky_ghi`: o GHI de céu claro (Haurwitz, a média dos sítios da produção) na hora alvo. É determinístico.
  - `scale`: o máximo móvel de 365 dias da geração no corte de medição da emissão da linha (`data.operational`, `OBS_FEATURES`). É o fator pelo qual a produção divide o alvo e as features de observação. A série c(t) é o valor da linha cuja `target_time` é t, por `shadow_chronos.cov_series`, como os 27 índices. Por isso a hora t de D usa o `scale` da emissão de D-1 (corte D-2 23:00), e a hora t de D+1 usa o da emissão de D (corte D-1 23:00). Onde o quadro não tem linha, o valor é NaN e o modelo o mascara: antes de 2024-03-01 e nos buracos de NWP, como nos 27 índices.
- **Ordem das covariáveis:** as 27 de `ne_solar_points.index_features()` na ordem dessa função, depois `clearsky_ghi` e depois `scale`.

### Braços (as mesmas linhas, o mesmo calibrador)

| braço | modelo | entrada | origem |
|---|---|---|---|
| P | LightGBM, a receita servida da solar | features de produção (60) | cache da H53 |
| A | LightGBM `sol_points` | produção + 27 índices (87) | cache da H53 |
| C27 | Chronos-2, zero-shot | histórico + os 27 índices | cache da H131 (`C27_c29a26f92d2d.parquet`) |
| C0 | Chronos-2, zero-shot | só o histórico | cache da H131 (`C0_936e465c7015.parquet`) |
| **C29** | Chronos-2, zero-shot | histórico + 27 índices + `clearsky_ghi` + `scale` | novo |
| C2 | Chronos-2, zero-shot (descritivo) | histórico + `clearsky_ghi` + `scale` | novo |

- P e A não são retreinados.
- C27 e C0 não são recalculados: o script recomputa a chave de cache da H131 (`ne_solar_chronos.cache_key`) sobre o quadro de agora, e ela tem de dar o nome dos arquivos acima.
- Todos os braços passam pela entrega da H53 (`ne_solar_points.finish`, `mondrian_median_aci_sunrise` sobre os resíduos do próprio braço, grade de 99 níveis), como na H131. A entrega não corta os quantis em [0, capacidade].

### Linhas pontuadas e métricas

As da H131: dias de emissão de 2025-01-01 a 2026-10-11, só as horas de dia (`clearsky_ghi > 0`), só onde todos os braços têm intervalo e grade finitos. As métricas por braço também são as da H131:

- CRPS completo de dia;
- RMSE do q50 de dia;
- CRPS de 3 pontos;
- cobertura entregue de 80 %, com IC de bloco de 7 dias;
- cobertura crua do q0,1–q0,9;
- largura;
- P(y ≤ q50), com IC;
- desvio máximo do PIT.

As comparações (positivo = o primeiro erra menos) usam ganho de CRPS completo e de RMSE do q50, com IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0, `ne_nwp_points.gain_vs`), no total e por ano.

### Portão G138

O mesmo nível de exigência do G131, com C29 no lugar de C27. Passa só se os cinco itens valerem:

1. **CRPS completo de dia, C29 contra A:** o ganho tem IC 95 % de bloco de 7 dias **> 0**.
2. **CRPS completo de dia, C29 contra P:** o ganho tem IC 95 % **> 0**.
3. **RMSE do q50 de dia, C29 contra A:** C29 não é significativamente pior. Um IC 95 % do ganho inteiro < 0 reprova.
4. **Cobertura** entregue de 80 % de C29, de dia, entre **0,77 e 0,83**.
5. **Por ano:** o ganho pontual de CRPS completo de C29 contra A é **> 0 em 2025 e em 2026**. O IC de cada ano é publicado.

Contas de portão: **2** (C29 contra A e C29 contra P, no CRPS completo de dia). Os itens 3 a 5 são condições do mesmo veredito, não comparações novas. A regra é de interseção, sem correção de Holm entre os itens 1 e 2.

**Leitura:** se passar, o modelo de fundação com a curva de céu claro e a escala **ganha da `sol_points` na solar**, e a próxima etapa é uma decisão do autor (uma sombra). Se não passar, nada muda. A leitura dá o item que falhou primeiro, na ordem de 1 a 5.

### Condições de validade (antes do portão)

O resultado só vale se as cinco conferências passarem. Com qualquer uma falhando, o portão não é lido e o estudo fica `BLOCKED`, com a causa escrita.

- **Caches de P e A:** chaves, `y` e features iguais às do quadro, com diferença zero, e `features_sha` igual ao gravado (a conferência da H131).
- **Reprodução da H53:** P e A dão, nas linhas da H53, o CRPS completo de dia (495,017 e 480,449 MW) e o RMSE do q50 de dia (937,616 e 932,194 MW) da tabela da H53, até a 3ª casa.
- **Reprodução da H131:** as chaves de cache de C27 e C0 conferem com os arquivos acima. Pela entrega, nas linhas da H131, os ganhos de CRPS completo de dia de C27 contra A (−12,53 %) e contra P (−9,21 %) saem iguais aos do `results.json` da H131 até a 2ª casa do percentual. Se as linhas pontuadas com os seis braços forem menos que as da H131, a diferença é publicada.
- **Sonda de vazamento, com o controle positivo da H123,** no C29, nos 5 dias da H131 (2025-03-10, 2025-07-15, 2025-11-20, 2026-04-05 e 2026-09-01). Ruído em tudo que só existe depois de D 13:00 muda a previsão de D em **no máximo 1e-6 MW**. Isso inclui y desde D 00:00 e as linhas das emissões > D, com `clearsky_ghi` e `scale` dessas linhas. Ruído nas linhas da própria emissão D (o controle positivo) muda a previsão em **pelo menos 1 MW** em cada um dos 5 dias.
- **Determinismo:** duas chamadas do C29 no mesmo dia (2025-07-15) dão diferença máxima de 0,0 MW, também contra a execução que gravou o cache.

### Descritivo (fora do portão, sem veredito)

- **C29 contra C27:** o que a curva de céu claro e a escala rendem sobre os 27 índices. Este é o teste da explicação da H131.
- C2 contra C0: o que as duas rendem sem NWP.
- C29 contra P e A por ano, e os ganhos de RMSE do q50 por ano.
- A cobertura crua e P(y ≤ q50) de C29 contra os de C27 (0,864 e 0,428 na H131): se a escala corrige a mediana baixa.

### O que esta hipótese não faz

- Não muda `config/serving.toml`, sombra, `eval_protocol.toml` nem workflow.
- Não baixa NWP nem pesos. Lê os caches locais da H53 e da H131 e os pesos do cache local do Hugging Face (`HF_HUB_OFFLINE=1`, `NEML_NWP_OFFLINE=1`). Faltando um dado ou um peso, o script falha.
- Não retreina P nem A e não recalcula C27 nem C0.
- **Não normaliza o alvo por `scale`** (y / scale, como faz o LightGBM). A escala entra só como covariável. A normalização é outra hipótese, e não é testada aqui.
- Não testa a capacidade da ANEEL no lugar do `scale`, os 3 sítios de produção como covariáveis, outra revisão, outro contexto, `cross_learning`, fine-tuning nem outro modelo de fundação.

### Limitações declaradas antes

- **Período já visto,** por H53, H131 e H123. A escolha das duas covariáveis vem da leitura do resultado da H131: é uma hipótese gerada pelos dados. Por isso, mesmo que passe, ela só autoriza pedir uma sombra prospectiva.
- **`y` atual do ONS,** não o publicado às 13:00 de D, como na H131.
- **`scale` é o substituto da capacidade usado pela produção,** não a capacidade instalada. Num mês de corte de geração (curtailment), ele não cai, porque é um máximo móvel.
- **Custo:** dois braços novos, cerca de 740 dias de emissão cada, a ~2,5 s por dia em 2 threads. Dá cerca de 1 h, com `nice -n 15`, fora das janelas de produção dos runners do Mac e fora de 20:15–22:00, com o horário combinado antes com a outra sessão.

## Como rodar

```
NEML_NWP_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_solar_chronos_cs.py [--recompute]
```

Os quantis crus de C29 e C2 ficam em cache em `data/processed/ne_solar_chronos/`, fora do git, com a chave da H131 (covariáveis, revisão do modelo e conteúdo do quadro). O script reescreve só a seção "## Resultado".

## Resultado

Gerado por `scripts/experiments/ne_solar_chronos_cs.py` no commit `410eae4a7d1b`. Desenvolvimento (dias de emissão 2025-01-01..2026-10-11), já visto. Horas de dia pontuadas: 7738 em 646 dias, as mesmas nos 6 braços. Carga (1, 5, 15 min) no início [3.25, 4.02, 8.73] e no fim [3.82, 4.02, 8.31].

### Condições de validade

- **Caches de P e A contra o quadro da H53:** P |Δ| máx. 0.0e+00, A |Δ| máx. 0.0e+00; `features_sha` iguais.
- **Reprodução da H53:** P (495.017, 937.616) contra (495.017, 937.616); A (480.449, 932.194) contra (480.449, 932.194).
- **Reprodução da H131:** chaves de cache C27 `C27_c29a26f92d2d.parquet`, C0 `C0_936e465c7015.parquet`; ganho de CRPS de C27 C27 contra A -12.53 % contra -12.53 %; C27 contra P -9.21 % contra -9.21 %; horas pontuadas 7738 contra 7738 da H131.
- **Sonda de vazamento, C29, 5 dias:** depois de D 13:00 no máximo 0.0e+00 MW; controle positivo entre 15082 e 74342 MW.
- **Determinismo do C29** em 2025-07-15: 0.0e+00 MW entre duas chamadas, 0.0e+00 MW contra o cache.
- Cache C29 `C29_9c7d41276b32.parquet`: gerado no commit `410eae4a7d1b` (árvore suja em scripts/src), chronos-forecasting 2.3.2, torch 2.14.1; carga ao gravar [3.9, 4.8, 12.1].
- Cache C2 `C2_438523361a91.parquet`: gerado no commit `410eae4a7d1b` (árvore suja em scripts/src), chronos-forecasting 2.3.2, torch 2.14.1; carga ao gravar [4.6, 4.4, 9.6].

**Todas as condições passaram.**

### Braços (horas de dia)

| braço | CRPS completo (MW) | RMSE q50 (MW) | CRPS 3 pontos (MW) | cobertura 80 % entregue [IC 95 %] | cobertura crua q0,1–q0,9 | largura (MW) | P(y ≤ q50) [IC 95 %] | PIT (desvio máx.) |
|---|---|---|---|---|---|---|---|---|
| P, LightGBM, receita servida da solar | 495.017 | 937.616 | 415.695 | 0.800 [0.785; 0.817] | 0.739 | 2244 | 0.487 [0.452; 0.518] | 0.0077 |
| A, LightGBM `sol_points` (P + 27 índices) | 480.449 | 932.194 | 404.372 | 0.798 [0.783; 0.814] | 0.728 | 2186 | 0.479 [0.444; 0.511] | 0.0108 |
| C29, Chronos-2 zero-shot + 27 índices + céu claro + escala | 542.440 | 1023.360 | 445.283 | 0.797 [0.779; 0.818] | 0.864 | 2477 | 0.430 [0.403; 0.459] | 0.0228 |
| C2, Chronos-2 zero-shot + céu claro + escala | 579.036 | 1079.266 | 469.762 | 0.798 [0.780; 0.819] | 0.857 | 2657 | 0.447 [0.419; 0.477] | 0.0185 |
| C27, Chronos-2 zero-shot + 27 índices | 540.630 | 1020.580 | 444.000 | 0.797 [0.779; 0.817] | 0.864 | 2465 | 0.428 [0.400; 0.457] | 0.0230 |
| C0, Chronos-2 zero-shot, só o histórico | 572.470 | 1066.112 | 464.179 | 0.797 [0.778; 0.817] | 0.825 | 2573 | 0.424 [0.392; 0.456] | 0.0228 |

### Comparações (positivo = o primeiro erra menos; IC 95 % de bloco móvel de 7 dias)

| comparação | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| C29 contra A | -12.90 % [-18.00; -8.01] | -9.78 % [-16.19; -3.64] | -13.90 % [-22.38; -7.21] | -11.69 % [-17.82; -5.65] |
| C29 contra P | -9.58 % [-14.28; -5.52] | -9.14 % [-14.38; -4.14] | -10.25 % [-17.50; -5.00] | -8.76 % [-14.64; -2.92] |
| C29 contra C27 | -0.33 % [-0.62; -0.11] | -0.27 % [-0.51; -0.06] | -0.46 % [-0.92; -0.14] | -0.18 % [-0.44; +0.07] |
| C2 contra C0 | -1.15 % [-2.22; -0.15] | -1.23 % [-2.55; -0.03] | -0.40 % [-1.77; +0.96] | -2.06 % [-3.85; -0.37] |
| C27 contra A | -12.53 % [-17.62; -7.73] | -9.48 % [-15.85; -3.37] | -13.37 % [-21.76; -6.70] | -11.50 % [-17.79; -5.51] |
| C27 contra P | -9.21 % [-13.92; -5.33] | -8.85 % [-14.06; -3.80] | -9.74 % [-16.98; -4.53] | -8.57 % [-14.46; -2.77] |
| A contra P | +2.94 % [+1.20; +4.38] | +0.58 % [-1.61; +2.42] | +3.20 % [+0.74; +5.33] | +2.63 % [+0.42; +4.56] |

### Portão G138

| item | passou |
|---|---|
| 1. CRPS completo de dia, C29 contra A, IC > 0 | não |
| 2. CRPS completo de dia, C29 contra P, IC > 0 | não |
| 3. RMSE do q50 de dia, C29 não significativamente pior que A | não |
| 4. cobertura 80 % de C29 em [0,77; 0,83] | sim |
| 5. ganho pontual de CRPS sobre A > 0 em 2025 e em 2026 | não |

**Veredito: não passou** (primeiro item que falhou: 1. CRPS completo de dia, C29 contra A, IC > 0).

## Leitura

Escrita à mão depois do resultado; os números são os das tabelas acima. Nada muda em produção, na sombra ou no protocolo.

**O portão G138 não passou, como a expectativa declarada antes previa.** Em CRPS completo de dia, o C29 perde da `sol_points` (A) por −12,90 % [−18,00; −8,01] e da receita servida (P) por −9,58 % [−14,28; −5,52]. O RMSE do q50 contra A é −9,78 % [−16,19; −3,64], e os dois anos perdem (−13,90 % em 2025, −11,69 % em 2026). Só o item 4 passa (cobertura 0,797), dado pelo calibrador compartilhado. Não se pede sombra.

**A explicação da H131 não se sustenta.** Somar a curva de céu claro e a escala aos 27 índices não ajuda: piora, por pouco. A comparação é descritiva, sem correção de multiplicidade, num período já visto, e o IC de 2026 cruza zero ([−0,44; +0,07]). C29 contra C27 dá −0,33 % [−0,62; −0,11] no CRPS e −0,27 % [−0,51; −0,06] no RMSE. Sem NWP, as duas séries também pioram o zero-shot puro: C2 contra C0 dá −1,15 % [−2,22; −0,15]. A mediana continua baixa (P(y ≤ q50) 0,430 no C29, contra 0,428 no C27), e o q0,1–q0,9 cru continua largo (0,864, igual). A escala, como covariável, não corrige o nível. A distância para o LightGBM, então, não vem de o Chronos não receber essas duas séries como covariáveis.

Uma leitura plausível, **não testada**: o ciclo do céu claro já está no próprio histórico de 8192 h, que o modelo lê no contexto. A escala muda uma vez por emissão e, como covariável, não reescala a saída. A normalização do alvo por `scale` (y / scale, como faz o LightGBM) continua fora do teste.

Uma revisão independente (Opus, só leitura) refez as contas do `results_h138.json` e das tabelas, conferiu o código contra o pré-registro e procurou vazamento. Não achou bloqueante; os ajustes de proveniência e de redação acima vêm dela.

**As conferências passaram todas, antes do portão:**

- os caches de P e A são iguais ao quadro da H53, com |Δ| = 0;
- a H53 foi reproduzida até a 3ª casa;
- a H131 foi reproduzida: as chaves de cache de C27 e C0 conferem, os ganhos de C27 dão −12,53 % e −9,21 % e as horas pontuadas são as mesmas 7.738;
- na sonda de vazamento, o ruído depois de D 13:00 move a previsão em 0,0 MW, e o controle positivo move entre 15.082 e 74.342 MW. Para as duas covariáveis novas, essa parte da sonda prova pouco: as linhas das emissões > D caem fora das 48 h do horizonte. A garantia vem da construção: `scale` é lido no corte D-1 23:00 e o quadro passa por `assert_point_in_time`. O revisor conferiu nos dados que, em 0 das 738 emissões, o `scale` passa do máximo observado até o corte;
- o determinismo dá 0,0 MW entre duas chamadas e 0,0 MW contra o cache.

**Proveniência (correção do que o script registrou na primeira execução).**

- A execução começou às 16:35 BRT de 2026-11-06 com HEAD `6833932` e `scripts/` e `src/` limpos. O cabeçalho da primeira execução, lido no início de `main`, registra isso. O Python carregou o código nesse momento. Em `scripts/` e `src/`, `6833932` só difere do commit do código (`20ea843`, seu ancestral) em `ne_m_season_bias.py`, que fica fora do fecho de imports deste cálculo.
- Durante as quase 2 h de execução, outras sessões fizeram commits na mesma árvore. Os `.json` dos caches C29 e C2 registram `410eae4` com "árvore suja" porque esse estado foi lido depois do walk, na hora de gravar (`ne_solar_chronos_cs.py`, `prov`). **Essa atribuição não é a proveniência do cálculo**, e as duas linhas "Cache C29/C2" do Resultado a repetem. Os `.json` não foram editados à mão; este parágrafo é o registro. A leitura do git antes do walk foi corrigida no código para as próximas execuções.
- De `20ea843` a `410eae4`, no fecho de imports do cálculo (88 arquivos, conferidos pelo revisor por AST), só mudou `ne_nwp_points.regional_index`, que é da eólica, ganhou um argumento com o padrão de antes e não é chamado aqui. A solar usa o `regional_index` de `ne_solar_points`.
- O relatório desta seção foi regerado a partir do cache numa árvore limpa em `410eae4`, com os dados ligados por symlink. As tabelas saíram idênticas às da primeira execução, e o determinismo contra o cache deu 0,0 MW, desta vez com o código dessa árvore limpa.
- A carga foi de 30 a 45 durante boa parte de C29, com o treino do GDSUN e as suítes de outras sessões rodando. Isso só mudou o tempo: o C29 levou ~10 s por dia com a carga alta e ~4 s quando ela caiu; o C2, com 2 covariáveis, ~0,4 s. Os números não dependem da carga.

### Linha sugerida para o ledger (H138)

**não passou**: C29 contra A CRPS −12,90 % [−18,00; −8,01], contra P −9,58 % [−14,28; −5,52], RMSE contra A −9,78 % [−16,19; −3,64], os dois anos negativos; só a cobertura passa (0,797). C29 contra C27 dá −0,33 % [−0,62; −0,11]: céu claro e escala pioram, e a explicação da H131 não se sustenta. C2 contra C0 dá −1,15 %. P(y ≤ q50) 0,430. Validade toda ok (sonda 0,0 MW, controle ≥ 15.082 MW, H53 e H131 reproduzidas). Proveniência corrigida: a execução começou com HEAD `6833932` limpo, com o código de `20ea843`, e o relatório foi regerado do cache em `410eae4` limpo, com tabelas idênticas.
