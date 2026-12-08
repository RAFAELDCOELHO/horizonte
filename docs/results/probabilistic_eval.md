# Avaliação probabilística: distribuição completa, PIT, DM

Gerado em 2026-11-03 por `scripts/eval_report.py`. Protocolo congelado:
`config/eval_protocol.toml` (v3), **sha256 `9431a5420fa3352e12d03b2a8202bd4417281d2b85fc6d649fce6f5b75ef896c`**.

**O que mudou na medição.** O CRPS que os relatórios traziam sai dos quantis BRUTOS
q10/q50/q90 do modelo (cobertura 0,61 na eólica NE), integrado só em τ ∈ [0,1; 0,9] por
3 pontos e, na solar, dividido também pelas horas de noite. Aqui a distribuição
preditiva é a do que é ENTREGUE: os quantis empíricos dos resíduos da MESMA janela que o
conformal de produção usa (60 resíduos por hora-alvo, só alvos já observados na emissão,
normalização no nascer do sol da solar), em 99 níveis τ = i/100, **deformados por um
warp linear por partes** para que o nível 0,1 caia exatamente em `conf_lo`, o 0,5 na
mediana entregue e o 0,9 em `conf_hi` (a metade inferior e a superior são escalonadas
separadamente; corte em 0 MW; monotônica). Assim a cobertura 10–90 da grade é a do
intervalo entregue. O CRPS completo integra a perda pinball em τ ∈ (0, 1) (N(0,1):
0,5641 contra 1/√π = 0,5642). A coluna "3 pts antigo" reproduz o número dos relatórios
anteriores.

A grade BRUTA da janela (sem o warp) fica como diagnóstico secundário: seu 10–90 cobre
menos que o intervalo entregue, porque o conformal usa ranks de amostra finita e o ACI,
que alargam o intervalo. Limites: as caudas além de τ = 0,01/0,99 repetem o último
quantil; a forma entre e além das âncoras é a da janela; a climatologia usa a história
anterior ao início de cada holdout. Ancorar o nível 0,5 no q50 entregue expõe o
viés do q50 em relação à mediana dos resíduos recentes: veja a reliability em
τ = 0,5 (ideal 0,5).

Comparação: perda diária = média do CRPS das horas avaliadas do dia de emissão; o
teste usa essa série (uma observação por dia), não as 24 horas.

**Desvio de método (2026-10-25, antes de qualquer veredito prospectivo).** O holdout
prospectivo passa a ser pontuado na faixa de 80 % SERVIDA, o q10/q90 gravado no
arquivo travado, com a grade densa realinhada a ela pela forma da janela; antes, na
faixa refeita no dia do relatório. Motivo: um refit reescreve a semente do calibrador
e o ONS revisa o realizado, então o refeito se afasta do servido (H112,
`live_coverage_diag.md`). Vale para este relatório (commit a04a275) e, por decisão do
usuário, para o placar das sombras (`shadow_scoreboard.md`, produção e cada variante).
Nenhuma célula tinha veredito (n < 90 dias em todas); o refeito fica só na verificação
da reprodução. O protocolo (v3) não muda: a métrica primária já é o CRPS da
distribuição entregue.

## Famílias de comparações múltiplas (Holm)

Duas famílias, nunca misturadas: cada p-valor pertence a uma só e é ajustado com o m dela (célula sem dados conta como p = 1).

| família | comparação | m | promove? | onde |
|---|---|---|---|---|
| (i) **família de promoção** | candidato contra incumbente, por série, só no holdout prospectivo | declarado a cada rodada: séries pontuadas × candidatos da rodada | sim | `scripts/shadow.py scoreboard` (não calculada neste relatório) |
| (ii) **família descritiva** | modelo entregue contra as referências: repetir o dia anterior, climatologia hora×mês, NWP cru (isotônica expansiva) | m = 12 (4 séries × 3 referências) | nunca promove | este relatório (ambos os holdouts, p-valores exploratórios) |

## Holdout de desenvolvimento (2025-01-01 a 2026-10-12): JÁ VISTO

> **Já visto.** Esta janela foi reusada em 6-7 estudos de promoção. Serve para descrever, não para promover (`usable_for_promotion = false`). Os p-valores abaixo são exploratórios.

### Resumo: CRPS como fração da capacidade (menor é melhor)

| série | dias | **completo, grade alinhada** (avaliado) | completo, grade bruta da janela (diagnóstico) | completo alinhado (todas as horas) | 3 pts antigo (q brutos, todas as horas) | 3 pts do entregue (avaliado) | persistência (=MAE) | climatologia (=MAE) | NWP cru (=MAE) |
|---|---|---|---|---|---|---|---|---|---|
| NE solar | 646 | 0.0619 | 0.0619 | 0.0314 | 0.0263 | 0.0505 | 0.1483 | 0.1542 | 0.1651 |
| NE eólica | 646 | 0.0374 | 0.0364 | 0.0374 | 0.0321 | 0.0310 | 0.0840 | 0.1043 | 0.1063 |
| Cacimbas | 647 | 0.1126 | 0.1135 | 0.1126 | 0.0908 | 0.0914 | 0.2294 | 0.1968 | 0.2011 |
| Malhadinha | 647 | 0.1153 | 0.1150 | 0.1153 | 0.0927 | 0.0935 | 0.2240 | 0.2186 | 0.2495 |

Avaliado = só horas de dia (`clearsky_ghi > 0`) na solar, todas as horas na eólica. Persistência e climatologia são previsões pontuais: seu CRPS é o erro absoluto médio, nas mesmas horas do CRPS completo (avaliado). "3 pts antigo" reproduz o número dos relatórios anteriores.

### Resumo: cobertura e nitidez do intervalo de 80 % (alvo 0,80)

| série | dias | cobertura do entregue (conformal) | cobertura 10–90 da grade alinhada | cobertura 10–90 da grade bruta | largura do entregue /cap |
|---|---|---|---|---|---|
| NE solar | 646 | 0.800 | 0.800 | 0.760 | 0.281 |
| NE eólica | 646 | 0.803 | 0.803 | 0.767 | 0.168 |
| Cacimbas | 647 | 0.803 | 0.803 | 0.773 | 0.511 |
| Malhadinha | 647 | 0.807 | 0.807 | 0.773 | 0.507 |

### Interval score (Winkler), α = 0.2, como fração da capacidade (menor é melhor)

| série | dias | **intervalo entregue** | intervalo bruto q10–q90 |
|---|---|---|---|
| NE solar | 646 | 0.3908 | 0.4270 |
| NE eólica | 646 | 0.2340 | 0.2615 |
| Cacimbas | 647 | 0.6862 | 0.6706 |
| Malhadinha | 647 | 0.6999 | 0.6814 |

Interval score (Gneiting & Raftery 2007): largura + (2/α) × quanto o intervalo erra o alvo, pelas mesmas horas do CRPS completo. Com α = 0.2 o intervalo é o central de 80 %. Reúne nitidez e cobertura num só número, então o intervalo bruto (mais estreito, cobertura menor) e o entregue se comparam diretamente.

### CRPS completo por antecedência (blocos de 6 h)

| antecedência | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| 11–16 h | 0.0073 (123) | 0.0367 (3873) | 0.1268 (3879) | 0.1239 (3879) |
| 17–22 h | 0.0670 (3861) | 0.0388 (3861) | 0.1331 (3867) | 0.1302 (3867) |
| 23–28 h | 0.0584 (3754) | 0.0366 (3840) | 0.0751 (3846) | 0.0818 (3846) |
| 29–34 h | — | 0.0374 (3840) | 0.1151 (3846) | 0.1251 (3846) |

Antecedência = horas entre a emissão (às 13 h UTC-3 do dia de emissão) e a hora-alvo do dia seguinte: a hora 0 do alvo tem 11 h, a hora 23 tem 34 h. CRPS/capacidade, n horas entre parênteses; a solar só tem horas de dia.

### PIT da grade alinhada (10 bins; uniforme = 0.10)

| série | 0.0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| NE solar | 0.098 | 0.093 | 0.096 | 0.098 | 0.102 | 0.108 | 0.106 | 0.098 | 0.099 | 0.102 |
| NE eólica | 0.098 | 0.122 | 0.138 | 0.133 | 0.123 | 0.079 | 0.074 | 0.068 | 0.065 | 0.100 |
| Cacimbas | 0.103 | 0.129 | 0.098 | 0.098 | 0.095 | 0.097 | 0.097 | 0.095 | 0.090 | 0.097 |
| Malhadinha | 0.119 | 0.160 | 0.086 | 0.087 | 0.081 | 0.092 | 0.101 | 0.093 | 0.087 | 0.095 |

PIT da grade bruta da janela (diagnóstico):

| série | 0.0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| NE solar | 0.118 | 0.097 | 0.093 | 0.093 | 0.091 | 0.099 | 0.088 | 0.096 | 0.103 | 0.122 |
| NE eólica | 0.116 | 0.097 | 0.098 | 0.098 | 0.096 | 0.096 | 0.097 | 0.091 | 0.095 | 0.117 |
| Cacimbas | 0.117 | 0.095 | 0.096 | 0.097 | 0.099 | 0.096 | 0.095 | 0.096 | 0.098 | 0.112 |
| Malhadinha | 0.125 | 0.095 | 0.094 | 0.097 | 0.093 | 0.098 | 0.097 | 0.097 | 0.094 | 0.111 |

### Reliability da grade alinhada: P(y ≤ q_τ) por nível τ (ideal = τ)

| série | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| NE solar | 0.098 | 0.191 | 0.287 | 0.385 | 0.487 | 0.595 | 0.701 | 0.799 | 0.898 |
| NE eólica | 0.098 | 0.220 | 0.358 | 0.491 | 0.614 | 0.693 | 0.767 | 0.835 | 0.900 |
| Cacimbas | 0.103 | 0.232 | 0.330 | 0.428 | 0.523 | 0.620 | 0.718 | 0.813 | 0.903 |
| Malhadinha | 0.119 | 0.279 | 0.365 | 0.452 | 0.533 | 0.625 | 0.726 | 0.818 | 0.905 |

### Cobertura condicional do intervalo entregue (alvo 0,80)

Por quintil do nível de geração previsto (Q1 menor):

|  | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| Q1 | 0.807 | 0.821 | 0.877 | 0.879 |
| Q2 | 0.805 | 0.757 | 0.800 | 0.816 |
| Q3 | 0.776 | 0.777 | 0.753 | 0.745 |
| Q4 | 0.790 | 0.830 | 0.755 | 0.752 |
| Q5 | 0.820 | 0.828 | 0.831 | 0.843 |

Por rampa realizada (viesada: o decil superior de |Δy em 3 h| escolhe as horas em que o erro foi grande) contra as demais:

|  | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| rampa (decil superior) | 0.759 | 0.766 | 0.679 | 0.702 |
| demais horas | 0.803 | 0.806 | 0.817 | 0.818 |

Por rampa prevista (decil superior de |Δq50 em 3 h|, a definição da H59 e da H69; não depende do y):

|  | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| rampa prevista (decil superior) | 0.784 | 0.794 | 0.821 | 0.793 |
| sem rampa prevista | 0.800 | 0.803 | 0.801 | 0.808 |

Por mês do alvo (n horas entre parênteses):

|  | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| 2025-01 | 0.753 (365) | 0.783 (720) | 0.686 (720) | 0.642 (720) |
| 2025-02 | 0.720 (336) | 0.784 (672) | 0.756 (672) | 0.729 (672) |
| 2025-03 | 0.868 (372) | 0.808 (744) | 0.867 (744) | 0.845 (744) |
| 2025-04 | 0.836 (360) | 0.758 (720) | 0.858 (720) | 0.879 (720) |
| 2025-05 | 0.851 (350) | 0.864 (744) | 0.797 (744) | 0.831 (744) |
| 2025-06 | 0.805 (339) | 0.849 (720) | 0.810 (720) | 0.811 (720) |
| 2025-07 | 0.774 (372) | 0.851 (744) | 0.782 (744) | 0.790 (744) |
| 2025-08 | 0.833 (372) | 0.829 (744) | 0.792 (744) | 0.835 (744) |
| 2025-09 | 0.777 (364) | 0.803 (720) | 0.858 (720) | 0.907 (720) |
| 2025-10 | 0.784 (403) | 0.755 (744) | 0.797 (744) | 0.828 (744) |
| 2025-11 | 0.828 (390) | 0.642 (720) | 0.807 (720) | 0.731 (720) |
| 2025-12 | 0.777 (403) | 0.801 (744) | 0.784 (744) | 0.649 (744) |
| 2026-01 | 0.754 (378) | 0.866 (744) | 0.733 (744) | 0.788 (744) |
| 2026-02 | 0.821 (336) | 0.759 (672) | 0.787 (672) | 0.780 (672) |
| 2026-03 | 0.777 (372) | 0.858 (744) | 0.895 (744) | 0.901 (744) |
| 2026-04 | 0.875 (273) | 0.839 (558) | 0.776 (558) | 0.815 (558) |
| 2026-05 | 0.820 (350) | 0.825 (744) | 0.750 (744) | 0.812 (744) |
| 2026-06 | 0.826 (339) | 0.817 (720) | 0.778 (720) | 0.804 (720) |
| 2026-07 | 0.761 (372) | 0.770 (744) | 0.835 (744) | 0.837 (744) |
| 2026-08 | 0.782 (372) | 0.840 (744) | 0.859 (744) | 0.844 (744) |
| 2026-09 | 0.783 (364) | 0.782 (720) | 0.843 (720) | 0.854 (720) |
| 2026-10 | 0.833 (156) | 0.729 (288) | 0.830 (312) | 0.872 (312) |

Por hora do dia do alvo (cobertura do intervalo entregue, alvo 0,80, e interval score α = 0.2 /capacidade; solar só nas horas de dia):

| hora | NE solar cobertura | NE solar IS/cap | NE eólica cobertura | NE eólica IS/cap | Cacimbas cobertura | Cacimbas IS/cap | Malhadinha cobertura | Malhadinha IS/cap |
|---|---|---|---|---|---|---|---|---|
| 00 | — | — | 0.812 | 0.2252 | 0.803 | 0.7631 | 0.816 | 0.7687 |
| 01 | — | — | 0.809 | 0.2248 | 0.810 | 0.7785 | 0.816 | 0.7796 |
| 02 | — | — | 0.803 | 0.2326 | 0.800 | 0.7783 | 0.808 | 0.7993 |
| 03 | — | — | 0.800 | 0.2401 | 0.808 | 0.7720 | 0.808 | 0.7663 |
| 04 | — | — | 0.802 | 0.2548 | 0.807 | 0.7502 | 0.804 | 0.7801 |
| 05 | 0.862 | 0.0553 | 0.800 | 0.2544 | 0.804 | 0.8557 | 0.810 | 0.7909 |
| 06 | 0.802 | 0.2174 | 0.805 | 0.2411 | 0.794 | 0.8667 | 0.807 | 0.8366 |
| 07 | 0.797 | 0.4163 | 0.803 | 0.2415 | 0.793 | 0.8478 | 0.794 | 0.8459 |
| 08 | 0.797 | 0.4382 | 0.799 | 0.2323 | 0.788 | 0.8433 | 0.777 | 0.8145 |
| 09 | 0.797 | 0.4650 | 0.803 | 0.2458 | 0.793 | 0.7970 | 0.793 | 0.7557 |
| 10 | 0.800 | 0.5046 | 0.794 | 0.2331 | 0.798 | 0.7266 | 0.802 | 0.6937 |
| 11 | 0.803 | 0.5112 | 0.803 | 0.2222 | 0.802 | 0.6526 | 0.805 | 0.5869 |
| 12 | 0.792 | 0.5147 | 0.798 | 0.2113 | 0.800 | 0.5510 | 0.808 | 0.4851 |
| 13 | 0.791 | 0.4701 | 0.795 | 0.2127 | 0.800 | 0.4884 | 0.814 | 0.4715 |
| 14 | 0.797 | 0.4216 | 0.798 | 0.2179 | 0.813 | 0.4499 | 0.808 | 0.4681 |
| 15 | 0.809 | 0.3957 | 0.803 | 0.2026 | 0.814 | 0.4429 | 0.821 | 0.4900 |
| 16 | 0.808 | 0.2741 | 0.808 | 0.2159 | 0.808 | 0.4679 | 0.814 | 0.5858 |
| 17 | 0.792 | 0.0848 | 0.798 | 0.2467 | 0.807 | 0.4863 | 0.813 | 0.5876 |
| 18 | — | — | 0.812 | 0.2528 | 0.807 | 0.5915 | 0.811 | 0.6566 |
| 19 | — | — | 0.809 | 0.2521 | 0.810 | 0.6430 | 0.796 | 0.7253 |
| 20 | — | — | 0.808 | 0.2403 | 0.810 | 0.6489 | 0.811 | 0.7589 |
| 21 | — | — | 0.802 | 0.2415 | 0.803 | 0.7077 | 0.803 | 0.7859 |
| 22 | — | — | 0.800 | 0.2403 | 0.807 | 0.7663 | 0.810 | 0.7685 |
| 23 | — | — | 0.797 | 0.2338 | 0.805 | 0.7831 | 0.819 | 0.7894 |

Nenhuma hora com cobertura abaixo de 0,70 (células com n ≥ 30). Só diagnóstico: o calibrador não muda.

### Nitidez (largura média do intervalo de 80 %)

| série | largura do entregue = grade alinhada (MW) | largura da grade bruta (MW) | /capacidade |
|---|---|---|---|
| NE solar | 2244.2 | 2058.3 | 0.281 |
| NE eólica | 5032.3 | 4558.6 | 0.168 |
| Cacimbas | 44.0 | 41.2 | 0.511 |
| Malhadinha | 11.7 | 10.9 | 0.507 |

### Skill contra as referências (família descritiva)

| série | referência | skill CRPS | IC 95 % (bootstrap em blocos) | RMSE MW: q50 / ref. | obs. |
|---|---|---|---|---|---|
| NE solar | repetir o dia anterior | +58.3 % | [+55.9; +60.6] | 937.6 / 1655 |  |
| NE solar | climatologia hora×mês | +59.9 % | [+56.9; +62.6] | 937.6 / 1723 |  |
| NE solar | NWP cru (isotônica expansiva) | +62.6 % | [+60.9; +64.4] | 937.6 / 1624 |  |
| NE eólica | repetir o dia anterior | +55.6 % | [+52.4; +58.3] | 2107 / 3423 |  |
| NE eólica | climatologia hora×mês | +64.0 % | [+61.3; +66.1] | 2107 / 3948 |  |
| NE eólica | NWP cru (isotônica expansiva) | +64.8 % | [+61.9; +67.1] | 2107 / 4017 |  |
| Cacimbas | repetir o dia anterior | +51.0 % | [+49.0; +52.6] | 17.6 / 25.97 |  |
| Cacimbas | climatologia hora×mês | +42.8 % | [+40.9; +44.5] | 17.6 / 20.9 |  |
| Cacimbas | NWP cru (isotônica expansiva) | +44.0 % | [+42.2; +45.6] | 17.6 / 21.32 |  |
| Malhadinha | repetir o dia anterior | +48.6 % | [+45.8; +50.9] | 4.858 / 7 |  |
| Malhadinha | climatologia hora×mês | +47.3 % | [+45.1; +49.1] | 4.858 / 6.16 |  |
| Malhadinha | NWP cru (isotônica expansiva) | +53.7 % | [+50.8; +56.1] | 4.858 / 6.84 |  |

Skill = 1 − CRPS do modelo / CRPS da referência (pontual: |y − x|), nas mesmas horas; positivo = o modelo é melhor. IC: reamostragem de blocos de 7 dias sobre a perda média diária (1000 réplicas, semente fixa). A referência NWP cru é a isotônica mensal expansiva do GFS/IFS/ICON médio dos sítios, treinada só com alvos anteriores ao mês, sem ajuste; os arquivos travados do holdout prospectivo não gravam o NWP, então ali ela fica sem dados.

### Diebold-Mariano (HAC, HLN) do modelo contra as referências (família descritiva)

| série | referência | dias | Δ CRPS/cap (modelo − ref.) | DM-HLN | p | p Holm (descritiva, m=12) | significativo (α=0.05) |
|---|---|---|---|---|---|---|---|
| NE solar | repetir o dia anterior | 646 | -0.0865 | -22.20 | 0.0000 | 0.0000 | sim |
| NE solar | climatologia hora×mês | 646 | -0.0925 | -19.13 | 0.0000 | 0.0000 | sim |
| NE solar | NWP cru (isotônica expansiva) | 646 | -0.1036 | -34.58 | 0.0000 | 0.0000 | sim |
| NE eólica | repetir o dia anterior | 646 | -0.0468 | -17.90 | 0.0000 | 0.0000 | sim |
| NE eólica | climatologia hora×mês | 646 | -0.0667 | -23.61 | 0.0000 | 0.0000 | sim |
| NE eólica | NWP cru (isotônica expansiva) | 646 | -0.0689 | -23.77 | 0.0000 | 0.0000 | sim |
| Cacimbas | repetir o dia anterior | 647 | -0.1170 | -28.65 | 0.0000 | 0.0000 | sim |
| Cacimbas | climatologia hora×mês | 647 | -0.0842 | -26.20 | 0.0000 | 0.0000 | sim |
| Cacimbas | NWP cru (isotônica expansiva) | 647 | -0.0883 | -29.09 | 0.0000 | 0.0000 | sim |
| Malhadinha | repetir o dia anterior | 647 | -0.1089 | -20.70 | 0.0000 | 0.0000 | sim |
| Malhadinha | climatologia hora×mês | 647 | -0.1034 | -27.16 | 0.0000 | 0.0000 | sim |
| Malhadinha | NWP cru (isotônica expansiva) | 647 | -0.1339 | -23.09 | 0.0000 | 0.0000 | sim |

Perda = CRPS completo por hora (ref. pontual: |y − x|), média por dia de emissão; variância de Newey-West (Bartlett) com lag 6 dias, correção de Harvey-Leybourne-Newbold (h = 1), t de Student com n − 1 gl, bicaudal. Δ negativo = o modelo tem CRPS menor. Família descritiva: só informa, nunca promove.

## Holdout prospectivo (a partir de 2026-10-13): placar travado

> **Único válido para promoção**, e só com n ≥ 90 dias. Abaixo disso: ainda não significativo. Entram só emissões gravadas antes da primeira hora-alvo e com as 24 horas publicadas.
>
> **Separado por receita (decisão do usuário, 2026-11-03).** NE eólica = P em todos os dias: a partir de 2026-11-04 as linhas de P vêm de `data/forecasts/shadow/prod_legacy/` nos dias em que outra receita foi servida. NE eólica, ne_points servida = só os dias em que a coluna `recipe` do log travado diz `ne_points` (calibrada sobre o backtest do braço A da H50): descritiva, fora da família de Holm (m não muda).

### Resumo: CRPS como fração da capacidade (menor é melhor)

| série | dias | **completo, grade alinhada** (avaliado) | completo, grade bruta da janela (diagnóstico) | completo alinhado (todas as horas) | 3 pts antigo (q brutos, todas as horas) | 3 pts do entregue (avaliado) | persistência (=MAE) | climatologia (=MAE) | NWP cru (=MAE) |
|---|---|---|---|---|---|---|---|---|---|
| NE solar | 19 (ainda não significativo) | 0.0942 | 0.0980 | 0.0512 | 0.0423 | 0.0764 | 0.2261 | 0.1748 | — |
| NE eólica | 19 (ainda não significativo) | 0.0474 | 0.0480 | 0.0474 | 0.0407 | 0.0394 | 0.1712 | 0.1480 | — |
| Cacimbas | 20 (ainda não significativo) | 0.0941 | 0.0943 | 0.0941 | 0.0767 | 0.0765 | 0.2144 | 0.1554 | — |
| Malhadinha | 20 (ainda não significativo) | 0.0791 | 0.0779 | 0.0791 | 0.0660 | 0.0653 | 0.1749 | 0.1529 | — |

Avaliado = só horas de dia (`clearsky_ghi > 0`) na solar, todas as horas na eólica. Persistência e climatologia são previsões pontuais: seu CRPS é o erro absoluto médio, nas mesmas horas do CRPS completo (avaliado). "3 pts antigo" reproduz o número dos relatórios anteriores.

### Resumo: cobertura e nitidez do intervalo de 80 % (alvo 0,80)

| série | dias | cobertura do entregue (conformal) | cobertura 10–90 da grade alinhada | cobertura 10–90 da grade bruta | largura do entregue /cap |
|---|---|---|---|---|---|
| NE solar | 19 (ainda não significativo) | 0.700 | 0.700 | 0.652 | 0.339 |
| NE eólica | 19 (ainda não significativo) | 0.713 | 0.713 | 0.684 | 0.156 |
| Cacimbas | 20 (ainda não significativo) | 0.767 | 0.767 | 0.756 | 0.398 |
| Malhadinha | 20 (ainda não significativo) | 0.823 | 0.823 | 0.802 | 0.345 |

### Interval score (Winkler), α = 0.2, como fração da capacidade (menor é melhor)

| série | dias | **intervalo entregue** | intervalo bruto q10–q90 |
|---|---|---|---|
| NE solar | 19 | 0.5771 | 0.6119 |
| NE eólica | 19 | 0.2966 | 0.3274 |
| Cacimbas | 20 | 0.5928 | 0.5958 |
| Malhadinha | 20 | 0.5011 | 0.5165 |

Interval score (Gneiting & Raftery 2007): largura + (2/α) × quanto o intervalo erra o alvo, pelas mesmas horas do CRPS completo. Com α = 0.2 o intervalo é o central de 80 %. Reúne nitidez e cobertura num só número, então o intervalo bruto (mais estreito, cobertura menor) e o entregue se comparam diretamente.

### CRPS completo por antecedência (blocos de 6 h)

| antecedência | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| 11–16 h | 0.0081 (19) | 0.0561 (114) | 0.1022 (120) | 0.0690 (120) |
| 17–22 h | 0.1271 (114) | 0.0468 (114) | 0.1031 (120) | 0.1086 (120) |
| 23–28 h | 0.0756 (114) | 0.0348 (114) | 0.0631 (120) | 0.0600 (120) |
| 29–34 h | — | 0.0518 (114) | 0.1081 (120) | 0.0787 (120) |

Antecedência = horas entre a emissão (às 13 h UTC-3 do dia de emissão) e a hora-alvo do dia seguinte: a hora 0 do alvo tem 11 h, a hora 23 tem 34 h. CRPS/capacidade, n horas entre parênteses; a solar só tem horas de dia.

### PIT da grade alinhada (10 bins; uniforme = 0.10)

| série | 0.0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| NE solar | 0.186 | 0.097 | 0.097 | 0.081 | 0.085 | 0.093 | 0.105 | 0.065 | 0.077 | 0.113 |
| NE eólica | 0.112 | 0.110 | 0.162 | 0.099 | 0.099 | 0.044 | 0.070 | 0.081 | 0.048 | 0.175 |
| Cacimbas | 0.142 | 0.083 | 0.085 | 0.098 | 0.079 | 0.100 | 0.096 | 0.102 | 0.121 | 0.094 |
| Malhadinha | 0.087 | 0.062 | 0.075 | 0.071 | 0.071 | 0.117 | 0.140 | 0.154 | 0.133 | 0.090 |

PIT da grade bruta da janela (diagnóstico):

| série | 0.0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| NE solar | 0.206 | 0.105 | 0.081 | 0.069 | 0.089 | 0.061 | 0.081 | 0.081 | 0.085 | 0.142 |
| NE eólica | 0.121 | 0.101 | 0.099 | 0.090 | 0.068 | 0.081 | 0.072 | 0.103 | 0.070 | 0.195 |
| Cacimbas | 0.138 | 0.096 | 0.121 | 0.085 | 0.100 | 0.092 | 0.087 | 0.087 | 0.087 | 0.106 |
| Malhadinha | 0.092 | 0.065 | 0.085 | 0.056 | 0.123 | 0.135 | 0.110 | 0.104 | 0.123 | 0.106 |

### Reliability da grade alinhada: P(y ≤ q_τ) por nível τ (ideal = τ)

| série | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| NE solar | 0.186 | 0.283 | 0.381 | 0.462 | 0.547 | 0.640 | 0.745 | 0.810 | 0.887 |
| NE eólica | 0.112 | 0.221 | 0.384 | 0.482 | 0.581 | 0.625 | 0.695 | 0.776 | 0.825 |
| Cacimbas | 0.142 | 0.225 | 0.310 | 0.408 | 0.487 | 0.588 | 0.683 | 0.785 | 0.906 |
| Malhadinha | 0.087 | 0.150 | 0.225 | 0.296 | 0.367 | 0.483 | 0.623 | 0.777 | 0.910 |

### Cobertura condicional do intervalo entregue (alvo 0,80)

Por quintil do nível de geração previsto (Q1 menor):

|  | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| Q1 | 0.820 | 0.826 | 0.729 | 0.927 |
| Q2 | 0.612 | 0.780 | 0.677 | 0.781 |
| Q3 | 0.776 | 0.637 | 0.833 | 0.708 |
| Q4 | 0.612 | 0.604 | 0.833 | 0.760 |
| Q5 | 0.680 | 0.714 | 0.760 | 0.938 |

Por rampa realizada (viesada: o decil superior de |Δy em 3 h| escolhe as horas em que o erro foi grande) contra as demais:

|  | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| rampa (decil superior) | 0.737 | 0.725 | 0.524 | 0.714 |
| demais horas | 0.661 | 0.744 | 0.794 | 0.839 |

Por rampa prevista (decil superior de |Δq50 em 3 h|, a definição da H59 e da H69; não depende do y):

|  | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| rampa prevista (decil superior) | 0.789 | 0.725 | 0.833 | 0.952 |
| sem rampa prevista | 0.655 | 0.744 | 0.759 | 0.812 |

Por mês do alvo (n horas entre parênteses):

|  | NE solar | NE eólica | Cacimbas | Malhadinha |
|---|---|---|---|---|
| 2026-10 | 0.706 (221) | 0.721 (408) | 0.750 (432) | 0.829 (432) |
| 2026-11 | 0.654 (26) | 0.646 (48) | 0.917 (48) | 0.771 (48) |

Por hora do dia do alvo (cobertura do intervalo entregue, alvo 0,80, e interval score α = 0.2 /capacidade; solar só nas horas de dia):

| hora | NE solar cobertura | NE solar IS/cap | NE eólica cobertura | NE eólica IS/cap | Cacimbas cobertura | Cacimbas IS/cap | Malhadinha cobertura | Malhadinha IS/cap |
|---|---|---|---|---|---|---|---|---|
| 00 | — | — | 0.474 | 0.4052 | 0.700 | 0.6284 | 0.750 | 0.3335 |
| 01 | — | — | 0.526 | 0.4366 | 0.750 | 0.6192 | 0.850 | 0.2936 |
| 02 | — | — | 0.526 | 0.3933 | 0.850 | 0.4907 | 0.800 | 0.3058 |
| 03 | — | — | 0.579 | 0.3417 | 0.750 | 0.5334 | 0.800 | 0.4082 |
| 04 | — | — | 0.579 | 0.3292 | 0.750 | 0.6547 | 0.700 | 0.8712 |
| 05 | 0.842 | 0.0464 | 0.684 | 0.3023 | 0.750 | 0.8161 | 0.750 | 0.7179 |
| 06 | 0.737 | 0.3126 | 0.579 | 0.3635 | 0.850 | 0.7384 | 0.800 | 0.6868 |
| 07 | 0.842 | 0.5075 | 0.842 | 0.2615 | 0.850 | 0.7638 | 0.700 | 0.6791 |
| 08 | 0.474 | 0.7575 | 0.842 | 0.2997 | 0.850 | 0.7452 | 0.700 | 0.7968 |
| 09 | 0.526 | 1.0083 | 0.789 | 0.2955 | 0.900 | 0.6934 | 0.950 | 0.6240 |
| 10 | 0.474 | 1.0846 | 0.842 | 0.2496 | 0.850 | 0.6358 | 0.950 | 0.5430 |
| 11 | 0.526 | 0.9921 | 0.842 | 0.2143 | 0.800 | 0.5644 | 0.950 | 0.4306 |
| 12 | 0.632 | 0.8647 | 0.895 | 0.1659 | 0.700 | 0.5395 | 0.850 | 0.2923 |
| 13 | 0.684 | 0.7774 | 0.947 | 0.1830 | 0.700 | 0.3411 | 0.950 | 0.3168 |
| 14 | 0.895 | 0.5716 | 0.842 | 0.1948 | 0.700 | 0.3941 | 0.900 | 0.3447 |
| 15 | 0.842 | 0.3472 | 0.895 | 0.1438 | 0.750 | 0.2962 | 0.800 | 0.3409 |
| 16 | 0.789 | 0.1909 | 0.789 | 0.1791 | 0.550 | 0.3441 | 0.750 | 0.4033 |
| 17 | 0.842 | 0.0413 | 0.684 | 0.2843 | 0.750 | 0.6222 | 0.700 | 0.6004 |
| 18 | — | — | 0.632 | 0.3605 | 0.500 | 0.8434 | 0.700 | 0.7880 |
| 19 | — | — | 0.737 | 0.3493 | 0.750 | 0.6345 | 0.850 | 0.5834 |
| 20 | — | — | 0.789 | 0.3301 | 0.800 | 0.6335 | 0.900 | 0.4513 |
| 21 | — | — | 0.579 | 0.3444 | 0.800 | 0.6232 | 0.900 | 0.4086 |
| 22 | — | — | 0.684 | 0.3498 | 0.850 | 0.5537 | 0.850 | 0.4891 |
| 23 | — | — | 0.526 | 0.3407 | 0.900 | 0.5194 | 0.900 | 0.3180 |

Nenhuma hora com cobertura abaixo de 0,70 (células com n ≥ 30). Só diagnóstico: o calibrador não muda.

### Nitidez (largura média do intervalo de 80 %)

| série | largura do entregue = grade alinhada (MW) | largura da grade bruta (MW) | /capacidade |
|---|---|---|---|
| NE solar | 2708.2 | 2387.6 | 0.339 |
| NE eólica | 4672.8 | 4116.7 | 0.156 |
| Cacimbas | 34.3 | 33.1 | 0.398 |
| Malhadinha | 8.0 | 7.6 | 0.345 |

### Skill contra as referências (família descritiva)

| série | referência | skill CRPS | IC 95 % (bootstrap em blocos) | RMSE MW: q50 / ref. | obs. |
|---|---|---|---|---|---|
| NE solar | repetir o dia anterior | +58.3 % | [+52.1; +62.1] | 1552 / 2617 |  |
| NE solar | climatologia hora×mês | +46.1 % | [+32.9; +51.7] | 1552 / 1985 |  |
| NE solar | NWP cru (isotônica expansiva) | — | — | — | sem dados |
| NE eólica | repetir o dia anterior | +72.3 % | [+66.2; +77.2] | 3121 / 6485 |  |
| NE eólica | climatologia hora×mês | +68.0 % | [+54.4; +76.3] | 3121 / 5458 |  |
| NE eólica | NWP cru (isotônica expansiva) | — | — | — | sem dados |
| Cacimbas | repetir o dia anterior | +56.1 % | [+53.8; +60.7] | 14.87 / 24.28 |  |
| Cacimbas | climatologia hora×mês | +39.4 % | [+35.5; +42.3] | 14.87 / 16.95 |  |
| Cacimbas | NWP cru (isotônica expansiva) | — | — | — | sem dados |
| Malhadinha | repetir o dia anterior | +54.8 % | [+50.8; +61.0] | 3.555 / 5.606 |  |
| Malhadinha | climatologia hora×mês | +48.3 % | [+41.7; +54.3] | 3.555 / 4.425 |  |
| Malhadinha | NWP cru (isotônica expansiva) | — | — | — | sem dados |

Skill = 1 − CRPS do modelo / CRPS da referência (pontual: |y − x|), nas mesmas horas; positivo = o modelo é melhor. IC: reamostragem de blocos de 7 dias sobre a perda média diária (1000 réplicas, semente fixa). A referência NWP cru é a isotônica mensal expansiva do GFS/IFS/ICON médio dos sítios, treinada só com alvos anteriores ao mês, sem ajuste; os arquivos travados do holdout prospectivo não gravam o NWP, então ali ela fica sem dados.

### Diebold-Mariano (HAC, HLN) do modelo contra as referências (família descritiva)

| série | referência | dias | Δ CRPS/cap (modelo − ref.) | DM-HLN | p | p Holm (descritiva, m=12) | significativo (α=0.05) |
|---|---|---|---|---|---|---|---|
| NE solar | repetir o dia anterior | 19 | -0.1319 | -6.55 | 0.0000 | 0.0000 | sim (ainda não significativo: n < 90) |
| NE solar | climatologia hora×mês | 19 | -0.0806 | -4.51 | 0.0003 | 0.0013 | sim (ainda não significativo: n < 90) |
| NE solar | NWP cru (isotônica expansiva) | 19 | — | — | — | — | sem dados ou n insuficiente |
| NE eólica | repetir o dia anterior | 19 | -0.1239 | -6.39 | 0.0000 | 0.0000 | sim (ainda não significativo: n < 90) |
| NE eólica | climatologia hora×mês | 19 | -0.1006 | -6.68 | 0.0000 | 0.0000 | sim (ainda não significativo: n < 90) |
| NE eólica | NWP cru (isotônica expansiva) | 19 | — | — | — | — | sem dados ou n insuficiente |
| Cacimbas | repetir o dia anterior | 20 | -0.1203 | -6.31 | 0.0000 | 0.0000 | sim (ainda não significativo: n < 90) |
| Cacimbas | climatologia hora×mês | 20 | -0.0613 | -10.74 | 0.0000 | 0.0000 | sim (ainda não significativo: n < 90) |
| Cacimbas | NWP cru (isotônica expansiva) | 20 | — | — | — | — | sem dados ou n insuficiente |
| Malhadinha | repetir o dia anterior | 20 | -0.0958 | -7.23 | 0.0000 | 0.0000 | sim (ainda não significativo: n < 90) |
| Malhadinha | climatologia hora×mês | 20 | -0.0738 | -9.58 | 0.0000 | 0.0000 | sim (ainda não significativo: n < 90) |
| Malhadinha | NWP cru (isotônica expansiva) | 20 | — | — | — | — | sem dados ou n insuficiente |

Perda = CRPS completo por hora (ref. pontual: |y − x|), média por dia de emissão; variância de Newey-West (Bartlett) com lag 6 dias, correção de Harvey-Leybourne-Newbold (h = 1), t de Student com n − 1 gl, bicaudal. Δ negativo = o modelo tem CRPS menor. Família descritiva: só informa, nunca promove.

## Teste formal de uniformidade do PIT e reliability com IC

Diagnóstico descritivo (fora das duas famílias de Holm; nenhum p abaixo promove ou rebaixa nada). PIT aleatorizado da grade alinhada, as mesmas horas do CRPS completo. **KS** = sup_t |F(t) − t| e **χ²** de Pearson em 10 bins (9 gl). As horas de um dia de emissão dividem o tempo, então o **p iid** (scipy, horas como independentes) é otimista; o **p bloco** vem do bootstrap circular em blocos móveis de 7 dias de emissão inteiros (o mesmo bloco do IC do skill), centrado: a lei nula do desvio é a da curva reamostrada em volta da observada (1000 réplicas, semente 0; o KS do bootstrap usa uma grade de 999 pontos). **faixa ±** = meia largura da faixa simultânea de 95 % em volta da ECDF inteira. **Os dois são aproximados e tendem a otimistas** quando a persistência entre dias passa do bloco: num Monte Carlo sob H0 com AR(1) entre dias, a rejeição a 5 % ficou perto do nominal em 300 dias com φ = 0,7, mas uma revisão independente mediu 10 % (φ = 0,4) e 18 % (φ = 0,7) em 646 dias. Leia como rejeição firme só p bloco < 0,001 com o KS várias vezes a faixa; p bloco entre 0,001 e 0,05 é limítrofe. Com milhares de horas, um desvio pequeno já rejeita: leia o tamanho na reliability.

Séries: **ne_points (servida)** é a receita da NE eólica servida desde 2026-11-04 (`config/serving.toml`): no desenvolvimento, o backtest do braço A da H50 (`operational_d1_preds_points_A.parquet`, a semente do calibrador dela) com o calibrador de produção refeito; no prospectivo, os logs travados da sombra (`data/forecasts/shadow/ne_points/`). **P** é a produção (no prospectivo, o arquivo travado servido; a eólica dele passa a ser a ne_points a partir de 2026-11-04). Usinas: sempre a produção.

### Desenvolvimento (já visto)

| série | dias | horas | KS | p iid | p bloco | χ² | p iid | p bloco | faixa ± |
|---|---|---|---|---|---|---|---|---|---|
| NE eólica, ne_points (servida) | 646 | 15414 | 0.1229 | < 0.001 | < 0.001 | 1178.6 | < 0.001 | < 0.001 | 0.039 |
| NE eólica, P | 646 | 15414 | 0.1139 | < 0.001 | < 0.001 | 1063.5 | < 0.001 | < 0.001 | 0.036 |
| NE solar, P | 646 | 7738 | 0.0176 | 0.017 | 0.521 | 14.3 | 0.113 | 0.737 | 0.037 |
| Cacimbas | 647 | 15438 | 0.0340 | < 0.001 | 0.026 | 160.1 | < 0.001 | 0.005 | 0.030 |
| Malhadinha | 647 | 15438 | 0.0809 | < 0.001 | < 0.001 | 770.3 | < 0.001 | < 0.001 | 0.034 |

Reliability P(y ≤ q_τ) com IC 95 % pontual do bootstrap em bloco; * = o IC não contém τ:

| série | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| NE eólica, ne_points (servida) | 0.102 [0.084; 0.126] | 0.229 [0.202; 0.259]* | 0.370 [0.337; 0.403]* | 0.504 [0.468; 0.540]* | 0.623 [0.587; 0.657]* | 0.696 [0.664; 0.728]* | 0.765 [0.737; 0.793]* | 0.834 [0.810; 0.859]* | 0.901 [0.883; 0.920] |
| NE eólica, P | 0.098 [0.082; 0.115] | 0.220 [0.195; 0.246] | 0.358 [0.328; 0.388]* | 0.491 [0.460; 0.523]* | 0.614 [0.582; 0.644]* | 0.693 [0.662; 0.721]* | 0.767 [0.738; 0.794]* | 0.835 [0.810; 0.858]* | 0.900 [0.881; 0.917] |
| NE solar, P | 0.098 [0.084; 0.113] | 0.191 [0.169; 0.215] | 0.287 [0.261; 0.317] | 0.385 [0.354; 0.416] | 0.487 [0.455; 0.518] | 0.595 [0.563; 0.624] | 0.701 [0.675; 0.726] | 0.799 [0.779; 0.820] | 0.898 [0.882; 0.914] |
| Cacimbas | 0.103 [0.089; 0.117] | 0.232 [0.210; 0.254]* | 0.330 [0.306; 0.355]* | 0.428 [0.402; 0.454]* | 0.523 [0.499; 0.549] | 0.620 [0.598; 0.644] | 0.718 [0.698; 0.737] | 0.813 [0.796; 0.828] | 0.903 [0.891; 0.913] |
| Malhadinha | 0.119 [0.102; 0.138]* | 0.279 [0.251; 0.307]* | 0.365 [0.336; 0.395]* | 0.452 [0.420; 0.481]* | 0.533 [0.501; 0.560]* | 0.625 [0.596; 0.650] | 0.726 [0.699; 0.750] | 0.818 [0.795; 0.839] | 0.905 [0.889; 0.920] |

### Prospectivo (travado)

Nenhuma série com dias suficientes para o bootstrap em bloco (mínimo 4 blocos de dias).

## Verificações da reprodução

O calibrador de produção é refeito sobre a semente do backtest mais as emissões travadas e comparado com o intervalo gravado em cada arquivo. Diferença de poucos MW = reprodução (arredondamento e revisões do ONS); diferença de centenas de MW em uma emissão = o arquivo foi gerado por outro artefato que o de hoje. Causa provável das emissões de 2026-10-13 e 10-14: outra crítica mediu que o `model_sha256` delas difere do artefato atual (houve refit depois) e que o ONS foi revisado desde então; não investigado mais aqui.

- NE solar: maior diferença, por emissão, entre o intervalo conformal reproduzido e o gravado no arquivo travado: 10-13 707 MW; 10-14 332 MW; 10-15 17 MW; 10-16 37.2 MW; 10-17 38.6 MW; 10-18 70.8 MW; 10-19 70.8 MW; 10-20 35.1 MW; 10-21 37.7 MW; 10-22 82.1 MW; 10-23 82.1 MW; 10-25 1.76e+03 MW; 10-26 82.1 MW; 10-27 22.4 MW; 10-28 38.1 MW; 10-29 38.1 MW; 10-30 12.1 MW; 10-31 12.1 MW; 11-01 12.1 MW; 11-02 12.1 MW; 11-03 26.1 MW
- NE eólica: maior diferença, por emissão, entre o intervalo conformal reproduzido e o gravado no arquivo travado: 10-13 1.3e+03 MW; 10-14 1.04e+03 MW; 10-15 82.8 MW; 10-16 82.9 MW; 10-17 65 MW; 10-18 97 MW; 10-19 81.6 MW; 10-20 94.3 MW; 10-21 62 MW; 10-22 77.8 MW; 10-23 78 MW; 10-25 8.07e+03 MW; 10-26 77.8 MW; 10-27 100 MW; 10-28 364 MW; 10-29 148 MW; 10-30 131 MW; 10-31 364 MW; 11-01 366 MW; 11-02 366 MW; 11-03 163 MW
- Cacimbas: maior diferença, por emissão, entre o intervalo conformal reproduzido e o gravado no arquivo travado: 10-13 12.2 MW; 10-14 12.2 MW; 10-15 0.025 MW; 10-16 5.93 MW; 10-17 2.2 MW; 10-18 0.173 MW; 10-19 5.58 MW; 10-20 8.61 MW; 10-21 6 MW; 10-22 7.66 MW; 10-23 4.61 MW; 10-24 7.12 MW; 10-25 16.8 MW; 10-26 0.186 MW; 10-27 0.451 MW; 10-28 0.451 MW; 10-29 0.34 MW; 10-30 0 MW; 10-31 0 MW; 11-01 3.4 MW; 11-02 2.11 MW; 11-03 4.46 MW
- Malhadinha: maior diferença, por emissão, entre o intervalo conformal reproduzido e o gravado no arquivo travado: 10-13 2.86 MW; 10-14 2.86 MW; 10-15 0.496 MW; 10-16 0.392 MW; 10-17 0.471 MW; 10-18 0.389 MW; 10-19 1.26 MW; 10-20 0.71 MW; 10-21 1.21 MW; 10-22 1.21 MW; 10-23 0.993 MW; 10-24 1.64 MW; 10-25 12.8 MW; 10-26 1.31 MW; 10-27 1.31 MW; 10-28 0.634 MW; 10-29 0.379 MW; 10-30 0 MW; 10-31 0.701 MW; 11-01 1.74 MW; 11-02 1.27 MW; 11-03 0.21 MW


## Regra de promoção (do protocolo)

n ≥ 90 dias do holdout prospectivo; métrica primária
`crps_full`;
Diebold-Mariano-HLN com correção de Holm da **família de promoção**
(candidate_vs_incumbent por série, m declarado a cada rodada) e
α = 0.05; o candidato precisa de perda menor e diferença significativa.
Os testes contra as referências deste relatório pertencem à família descritiva e
não promovem nada.
