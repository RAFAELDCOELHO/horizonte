# Faixa das usinas com a escala condicionada à revisão da previsão, H143

## Pré-registro

Escrito em 2026-11-06 (BRT), **antes** de qualquer código deste estudo e de qualquer número do braço novo ou do sinal de revisão. Nenhuma revisão foi calculada, nem a sua distribuição. Antes do congelamento leu-se só código e documentos:
- `docs/results/plant_cond_coverage.md` (H133, **com o resultado**) e `scripts/experiments/plant_cond_coverage.py`;
- `src/models/d1.py` (`MondrianMedian`, `_spread`) e `src/evaluation/probabilistic.py` (`dense_walk_forward`);
- `scripts/experiments/multi_nwp.py` (`shuffle_days`) e `data/operational/nwp_variants.json`.

A única execução foi uma checagem de chaves, sem métrica: o cache de D+2 das usinas, `data/processed/operational_d1_preds_mnx_<usina>_week_d2_multi.parquet`, tem uma linha por hora-alvo (`target_time` único) e alvo = dia de emissão + 2, de 2024-10-01 a 2026-10-11. O período 2025-01-01..2026-10-12 já foi visto por dezenas de estudos (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`), então o resultado é evidência de **desenvolvimento**, sem poder de veredito. **[RISCO]** se um dia for ao servido: a faixa das usinas é o que o cliente lê, e só chegaria lá por sombra e com o OK do autor. Regra do sha256: `algo_gate.prereg_sha`.

### O que já foi visto (motivação)

Todos os números da H133. O que decide este registro:
- **O braço N** (o calibrador servido normalizado pela largura q0,9 − q0,1 do modelo nas 24 horas) passou em todos os itens do G133 menos o 7. Ele reduz o erro de cobertura condicional por nível (ECC_nível) de 0,0401 para 0,0199 na Cacimbas e de 0,0481 para 0,0299 na Malhadinha, e o CRPS completo melhora (+0,53 % e +0,84 %).
- **O item 7 caiu:** a largura da faixa de N salta 2,53 vezes (Cacimbas) e 2,18 vezes (Malhadinha) mais que a do servido de um dia para o outro, na mesma hora.
- **A Leitura 2 da H133** diz que o critério não separa variação informativa de ruído, e sugere um registro novo com a escala condicionada à mudança da previsão.

A forma da regra abaixo foi escolhida **sabendo** desse resultado. Ela não tem parâmetro ajustado nem limite tirado do dado.

### Hipótese

**H143:** um calibrador N cuja escala de normalização só acompanha a largura do modelo até o tamanho da revisão da previsão (NR) reduz o ECC_nível do intervalo de 80 % das usinas contra o servido (P) e passa em **todos os itens do G133, sem mudança**, inclusive o 7 (faixa não mais instável, razão ≤ 1,05). H0: não passa.

### O sinal de revisão (conhecido na emissão)

Para a emissão D+1 do dia d, hora h (alvo t = d+1, hora h):

r(d, h) = q50 crua da D+1 emitida em d para t − q50 crua da D+2 emitida em d−1 para o mesmo t.

- **D+1:** o q0.5 do quadro do placar, isto é, o seed `data/operational/plants/calib_seed_<id>.parquet` via `eval_report.build_series_frame`.
- **D+2:** o q0.5 cru do walk-forward `operational_d1_preds_mnx_<id>_week_d2_multi.parquet`, a variante da semana servida (`nwp_variants.json`: IFS + ICON em D+2), casado pelo `target_time` e conferido que `issue_date` = d − 1.
- **Disponibilidade:** a D+2 de d−1 sai às 13:00 de d−1, então está disponível às 13:00 de d.
- **Sem a D+2 de d−1** (fora do cache ou NaN), r(d, h) não existe e a linha cai na regra de reserva abaixo.

### Braços (mesmo q50 em todos; só a banda e a grade alinhada mudam)

Todos passam pelo mesmo `evaluation.probabilistic.dense_walk_forward`, com a mesma emissão dia a dia, o mesmo `obs_cutoff` e a mesma grade de 99 níveis.

- **P (servido):** `make_calibrator("mondrian_median_aci")`, como na H133.
- **N (descritivo, da H133):** o calibrador N da H133 sem mudança (`MondrianMedian(60, 0,2, 0,005, normalised_hours = 0..23)`). Recalculado aqui só para as comparações descritivas.
- **NR (candidato):** o mesmo calibrador de N, com a largura q0,9 − q0,1 da linha trocada pela escala s(d, h), em MW. Seja w(d, h) = q0,9 − q0,1 cru da D+1. Por hora h, ao longo dos dias de emissão em ordem, a regra é:
  - **primeiro dia** do quadro, ou **sem linha da hora h em d−1** no quadro: s(d, h) = w(d, h). Sem preenchimento;
  - **sem r(d, h):** s(d, h) = w(d, h). Sem preenchimento;
  - **senão:** s(d, h) = s(d−1, h) + clip(w(d, h) − s(d−1, h), −|r(d, h)|, +|r(d, h)|).

  Em palavras: a escala só anda em direção à largura do modelo até o tamanho da mudança da previsão para o mesmo alvo. Se a previsão não mudou, a escala fica onde estava; se mudou tanto quanto a distância até a largura do modelo, vira a largura do modelo. O piso de 1 MW do código servido continua valendo sobre s. **Implementação:** s entra no calibrador como q0,1′ = q0,5 − s/2 e q0,9′ = q0,5 + s/2 da linha, e o q0,5 não muda. É o mesmo caminho que o placebo Np da H133 usou: o calibrador lê das linhas só a diferença q0,9 − q0,1.
- **NRp (placebo, entra no portão):** NR com r trocado pelo r de outro dia de emissão, na mesma hora. A troca é a permutação de dias completos de `multi_nwp.shuffle_days`, semente 0, aplicada à coluna r. O w e o q50 da linha não mudam. Um r ausente depois da troca cai na mesma regra de reserva.

### Linhas e métricas

As do G133, sem mudança: as linhas de `eval_report.eligible(frame, "dev", spec)`, dias de emissão de 2025-01-01 a 2026-10-12, as mesmas em todos os braços, e as mesmas métricas e definições da H133:
- ECC_nível (5 quintis do q50, limites fixos) e ECC_hora;
- a cobertura marginal, a largura e o CRPS completo (IC 95 %, bloco de 7 dias, 1000 sorteios, semente 0);
- o KS do PIT e P(y ≤ q0,2);
- a instabilidade (salto médio de largura entre dias de emissão consecutivos, na mesma hora, dividido pela largura média) e a redução de ECC_nível em 2025 e em 2026.

**Família m = 2** (2 usinas × 1 candidato), Bonferroni: IC de **97,5 %** (percentis 1,25 e 98,75) para os itens 1 e 2.

### Portão G143 (por usina, aplicado mecanicamente)

Os itens do G133, com NR no lugar do candidato e NRp no do placebo:

1. redução de ECC_nível de NR contra P: limite inferior do IC de 97,5 % **> 0**;
2. contra NRp: ECC_nível(NRp) − ECC_nível(NR), limite inferior do IC de 97,5 % **> 0**;
3. ECC_hora(NR) ≤ ECC_hora(P) + 0,005;
4. cobertura marginal de NR em 0,80 ± 0,02;
5. CRPS completo de NR contra P: ganho pontual ≥ −0,5 % e limite superior do IC 95 % > 0;
6. KS do PIT de NR ≤ KS de P;
7. **razão de instabilidade NR/P ≤ 1,05**;
8. redução pontual de ECC_nível > 0 em 2025 e em 2026, separadamente;
9. controle: o item 5 vale também na outra usina;
10. **integridade:**
    - P reproduz bit a bit `conf_lo`, `conf_hi` e a grade de `build_series_frame` nas linhas fora da fase prospectiva;
    - NR com |r| = ∞ em toda linha devolve N bit a bit;
    - N reproduz o ECC_nível e a instabilidade publicados da H133 (Cacimbas 0,0199 e 0,108; Malhadinha 0,0299 e 0,122, nos dígitos publicados);
    - duas execuções dão `results.json` idêntico, salvo os carimbos.

Rótulos por usina, como na H133: vale → **candidata a sombra** (rótulo máximo; declarar é decisão do autor, e é **[RISCO]**). Não vale e o limite superior do IC do item 1 < 0 → **rejeitada**. O resto → **inconclusiva**.

### Descritivos (fora do portão)

- **A instabilidade condicionada à revisão (a leitura A):** para P, N e NR, o salto médio de largura |w(d, h) − w(d−1, h)| por quintil de |r(d, h)|. Os limites dos quintis vêm das linhas pontuadas com r.
- O mesmo dividido pela largura média de cada braço, e a razão contra P por quintil.
- O ECC por quintil de |r| (cobertura condicional à revisão) para P, N e NR.
- NR contra N: redução de ECC_nível, ganho de CRPS e razão de instabilidade.
- A parte das linhas pontuadas sem r (a regra de reserva) e a parte dos passos em que a escala foi limitada pela revisão.

### Fora do escopo

Outras formas da regra (um fator sobre |r|, outra janela, suavização exponencial, limiar), outra fonte da D+2 (a variante só GFS), condicionar ao corte, mexer no q50 ou no modelo, a solar e o NE, e qualquer mudança em `src/`, `config/`, sombra ou serving. Cada uma dessas seria outro registro. A execução é única: um erro de código corrigido e re-executado fica em "Desvios", e nada acima muda depois de ver um número.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/plant_rev_coverage.py
```

## Resultado

Gerado por `scripts/experiments/plant_rev_coverage.py`, código `f5d2570fac38`, em 2026-11-06T20:21:13+00:00, `NEML_NWP_OFFLINE=1`. Pré-registro sha `bb7da35a463f`. Período de desenvolvimento, sem poder de veredito. IC de 97,5 % (m = 2) nos itens 1 e 2; CRPS com IC 95 %.

### Cacimbas

647 dias de emissão (2025-01-01 a 2026-10-12), 15438 horas. Integridade: `{"P_is_the_scoreboard": true, "NR_inf_is_N": true, "N_is_H133": true, "two_runs_identical": true}`. Passos da escala: `{"reset": 63, "no_r": 645, "limited": 6530, "followed": 11008}`.

| braço | cobertura | largura (MW) | CRPS (MW) | ECC nível | ECC hora | cobertura por quintil | KS | P(y ≤ q0,2) | instabilidade |
|---|---|---|---|---|---|---|---|---|---|
| P | 0,803 | 43,96 | 9,693 | 0,0401 | 0,0063 | 0,877 / 0,800 / 0,753 / 0,755 / 0,831 | 0,0340 | 0,232 | 0,043 |
| N | 0,807 | 44,00 | 9,641 | 0,0199 | 0,0082 | 0,840 / 0,804 / 0,779 / 0,790 / 0,824 | 0,0264 | 0,225 | 0,108 |
| NR | 0,807 | 44,10 | 9,670 | 0,0235 | 0,0078 | 0,851 / 0,798 / 0,775 / 0,786 / 0,825 | 0,0291 | 0,228 | 0,085 |
| NRp | 0,807 | 44,14 | 9,670 | 0,0238 | 0,0086 | 0,849 / 0,802 / 0,774 / 0,786 / 0,827 | 0,0297 | 0,228 | 0,087 |

- NR contra P: redução de ECC 0,0166 [0,0099; 0,0214]; ganho de CRPS +0,24 % [+0,04 %; +0,47 %]; instabilidade NR/P 1,98; redução em 2025 / 2026 0,0143 / 0,0104.
- NR contra NRp: 0,0003 [-0,0032; 0,0034].
- NR contra N (descritivo): redução de ECC -0,0036; ganho de CRPS -0,29 %; instabilidade NR/N 0,78.

Descritivo, a instabilidade condicionada à revisão (salto médio / largura média, por quintil de |r|, limites 1,72 / 3,69 / 6,10 / 9,98 MW; 0,29 % das linhas sem r):

| braço | salto por quintil de |r| | razão contra P | cobertura por quintil de |r| | ECC por |r| |
|---|---|---|---|---|
| P | 0,041 / 0,038 / 0,040 / 0,043 / 0,051 | — | 0,818 / 0,806 / 0,812 / 0,796 / 0,787 | 0,0106 |
| N | 0,103 / 0,100 / 0,102 / 0,110 / 0,124 | 2,48 / 2,61 / 2,58 / 2,55 / 2,43 | 0,808 / 0,802 / 0,818 / 0,812 / 0,799 | 0,0084 |
| NR | 0,050 / 0,067 / 0,085 / 0,099 / 0,120 | 1,21 / 1,75 / 2,14 / 2,31 / 2,35 | 0,812 / 0,804 / 0,814 / 0,808 / 0,801 | 0,0078 |

### Malhadinha

647 dias de emissão (2025-01-01 a 2026-10-12), 15438 horas. Integridade: `{"P_is_the_scoreboard": true, "NR_inf_is_N": true, "N_is_H133": true, "two_runs_identical": true}`. Passos da escala: `{"reset": 63, "no_r": 645, "limited": 6095, "followed": 11443}`.

| braço | cobertura | largura (MW) | CRPS (MW) | ECC nível | ECC hora | cobertura por quintil | KS | P(y ≤ q0,2) | instabilidade |
|---|---|---|---|---|---|---|---|---|---|
| P | 0,807 | 11,71 | 2,663 | 0,0481 | 0,0104 | 0,879 / 0,816 / 0,745 / 0,752 / 0,843 | 0,0809 | 0,279 | 0,056 |
| N | 0,804 | 11,65 | 2,641 | 0,0299 | 0,0071 | 0,838 / 0,809 / 0,760 / 0,775 / 0,838 | 0,0726 | 0,271 | 0,122 |
| NR | 0,805 | 11,72 | 2,648 | 0,0327 | 0,0074 | 0,847 / 0,806 / 0,759 / 0,773 / 0,843 | 0,0790 | 0,276 | 0,101 |
| NRp | 0,804 | 11,67 | 2,647 | 0,0343 | 0,0073 | 0,847 / 0,806 / 0,756 / 0,769 / 0,844 | 0,0781 | 0,274 | 0,100 |

- NR contra P: redução de ECC 0,0154 [0,0056; 0,0216]; ganho de CRPS +0,55 % [+0,26 %; +0,83 %]; instabilidade NR/P 1,80; redução em 2025 / 2026 0,0126 / 0,0166.
- NR contra NRp: 0,0016 [-0,0014; 0,0050].
- NR contra N (descritivo): redução de ECC -0,0028; ganho de CRPS -0,30 %; instabilidade NR/N 0,82.

Descritivo, a instabilidade condicionada à revisão (salto médio / largura média, por quintil de |r|, limites 0,57 / 1,19 / 2,00 / 3,25 MW; 0,29 % das linhas sem r):

| braço | salto por quintil de |r| | razão contra P | cobertura por quintil de |r| | ECC por |r| |
|---|---|---|---|---|
| P | 0,047 / 0,049 / 0,051 / 0,056 / 0,076 | — | 0,812 / 0,813 / 0,806 / 0,801 / 0,802 | 0,0067 |
| N | 0,107 / 0,112 / 0,117 / 0,124 / 0,149 | 2,26 / 2,28 / 2,29 / 2,23 / 1,95 | 0,805 / 0,805 / 0,804 / 0,805 / 0,801 | 0,0040 |
| NR | 0,057 / 0,080 / 0,102 / 0,117 / 0,146 | 1,20 / 1,63 / 1,98 / 2,12 / 1,91 | 0,798 / 0,806 / 0,806 / 0,808 / 0,808 | 0,0062 |

### Portão G143

| item | cacimbas | malhadinha |
|---|---|---|
| 1_ecc_level_ci_gt_0 | vale | vale |
| 2_vs_placebo_ci_gt_0 | **não vale** | **não vale** |
| 3_ecc_hour_not_worse | vale | vale |
| 4_cover_in_band | vale | vale |
| 5_crps_not_worse | vale | vale |
| 6_ks_not_worse | vale | vale |
| 7_band_not_less_stable | **não vale** | **não vale** |
| 8_both_years | vale | vale |
| 9_control_other_plant | vale | vale |
| 10_integrity | vale | vale |
| **rótulo** | **inconclusiva** | **inconclusiva** |

## Leitura

Escrita à mão depois do resultado. É descritiva e não muda o rótulo. Os números vêm do `results.json` e da revisão independente (Opus, só leitura, 2026-11-06), que reproduziu por caminhos próprios r e s bit a bit, os contadores, a cobertura, a largura, a instabilidade e a tabela por quintil de |r|. Ela também conferiu que esta seção "Resultado" é exatamente a saída do código.

1. **G143 não vale nas duas usinas; as duas ficam inconclusivas.** Faltam o item 2 (o placebo) e o item 7 (a estabilidade). Nenhuma é rejeitada, porque o item 1 vale: NR reduz o ECC por nível contra o servido, de 0,0401 para 0,0235 na Cacimbas e de 0,0481 para 0,0327 na Malhadinha, com IC de 97,5 % acima de 0. O CRPS também melhora, +0,24 % e +0,55 %. Nada vira sombra.
2. **O ganho de NR é amortecimento, não informação da revisão.**
   - NR e o placebo NRp, com a revisão de outro dia, quase empatam: o IC de NR contra NRp inclui 0 nas duas usinas.
   - Fora do pré-registro, a revisão testou um braço exploratório com o limite fixo na mediana de |r|, sem nenhuma informação do dia, e ele deu o mesmo:
     - ECC nível NR / NRp / limite fixo: Cacimbas 0,0235 / 0,0238 / 0,0241; Malhadinha 0,0328 / 0,0343 / 0,0329.
     - Instabilidade ÷ P: Cacimbas 1,98 / 2,03 / 2,07; Malhadinha 1,80 / 1,79 / 1,86.
   - Esse braço não entra em portão nenhum.
   - A subida do salto de NR com o quintil de |r| (0,050 → 0,120 na Cacimbas) é mecânica: o passo de s é limitado por |r|. No NRp, com o mesmo |r|, o salto fica quase plano.
3. **O item 7 falha por desenho, não por falta de amortecimento.**
   - A faixa de NR salta 1,98 vez (Cacimbas) e 1,80 vez (Malhadinha) a do servido. É menos que N, com NR/N de 0,78 e 0,82, mas longe do limite de 1,05.
   - Mesmo no quintil de menor |r|, onde s quase não anda, o salto de NR ainda é 1,21 e 1,20 vez o de P.
   - O que sobra vem dos deslocamentos normalizados do calibrador (os resíduos divididos pela largura e multiplicados de volta), não da escala do dia. Nenhum limite sobre s com |r| dessa ordem leva o item 7 a 1,05.
   - Uma próxima hipótese sobre estabilidade deveria mirar esses deslocamentos, e seria outro registro.
4. **A leitura A (instabilidade condicionada à revisão), descritiva:**
   - O salto de N fica 1,95 a 2,61 vezes o de P em todos os quintis de |r|, sem cair onde a previsão mudou pouco. A instabilidade de N não acompanha a mudança da previsão.
   - Em P, o salto sobe um pouco no quintil mais alto de |r| (0,043 → 0,051 na Cacimbas, 0,056 → 0,076 na Malhadinha).
   - A cobertura por quintil de |r| é quase plana em todos os braços, com ECC por |r| entre 0,004 e 0,011. A revisão quase não separa horas mais ou menos cobertas.
5. **Os contadores.** Os passos da escala no "Resultado" contam o quadro inteiro (aquecimento, desenvolvimento e prospectivo). Só nas linhas pontuadas:
   - o passo foi limitado pela revisão em 38,1 % (Cacimbas) e 34,9 % (Malhadinha) das linhas;
   - 45 linhas (0,29 %) não têm r, por buracos do cache de D+2 em 2026-04;
   - 39 linhas recomeçam, porque não há linha em d−1 em 2026-04-12, 13, 21 e 22.
   - Dos 645 "sem r", 600 são linhas prospectivas: o cache de D+2 termina na emissão de 2026-10-11.

### Ressalvas

- **O placebo pegou dias prospectivos sem r.** A permutação troca todos os dias completos do quadro, inclusive os de depois de 2026-10-12, que não têm r. Por isso o NRp cai na reserva (s = w) em 3,6 % das linhas pontuadas, contra 0,29 % do NR, e fica um pouco mais perto de N. Isso está dentro do texto do pré-registro ("um r ausente depois da troca cai na mesma regra de reserva") e não muda a conclusão, porque o braço de limite fixo, sem esse problema, dá o mesmo. Num próximo registro, a permutação seria só entre dias com r.
- **"Duas execuções idênticas" (item 10) rodou duas vezes no mesmo processo**, e não contra uma execução anterior. A revisão reproduziu as métricas publicadas num processo separado, mas não comparou o JSON inteiro bit a bit.
- **Testes:** `descriptive()` não tem teste próprio. O teste do placebo só afirma que NRp é diferente de NR.

### Não verificado

- O corte de treino mensal e a rodada exata do NWP no walk-forward de D+2: é o pipeline da semana já servido, e não foi reauditado aqui.
- O CRPS, o KS, o ECC por hora e os IC bootstrap não foram recalculados de forma independente.
