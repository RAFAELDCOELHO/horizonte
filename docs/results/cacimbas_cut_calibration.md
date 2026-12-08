# Calibração da Cacimbas por estado de corte e bloco de 6 h

Gerado por `scripts/pit_by_cut_state.py` em 2026-10-19. Protocolo `config/eval_protocol.toml` v3 (sha256 `9431a5420fa3352e12d03b2a8202bd4417281d2b85fc6d649fce6f5b75ef896c`).

**Descritivo, sem veredito e sem promoção.** Período de desenvolvimento 2025-01-01 a 2026-10-12 (emissões), já visto por dezenas de estudos; nada aqui entra em Holm. Mesmo quadro e mesma pontuação de `pit_by_series.md` (grade densa de 99 níveis alinhada ao entregue, PIT aleatorizado com semente 0, intervalo de 80 % entregue). O estado de corte é o da hora-alvo: «com corte» = corte do ONS acima de 1 % da capacidade (a definição de `ons_compare` e `cacimbas_vs_ons.md`); o bloco é a hora-alvo em UTC-3. O corte só é conhecido depois: o recorte descreve o que o alvo realizado carregou, não algo que a emissão sabia.

Como ler: `desvio máx. PIT` é o maior |parcela do bin − 0,100| em 10 bins (entre parênteses, o bin; 1 = y abaixo de tudo, 10 = y acima de tudo). `P(y ≤ q50)` calibrado = 0,500. `viés` = média de q50 − y (negativo: a mediana fica abaixo do realizado). Ruído iid de uma parcela de PIT: ±1,96·√(0,09/n); as horas são autocorrelacionadas, então a faixa real é maior.

## Cacimbas

647 dias de emissão; 34.3 % das horas com corte; 48 horas sem dado de corte ficaram fora.

| estado de corte | bloco-alvo (h) | n | cobertura 80 % | P(y ≤ q50) | desvio máx. PIT (bin) | viés q50 − y (MW) |
|---|---|---|---|---|---|---|
| sem corte | 0–5 | 3640 | 0.822 | 0.454 | 0.018 (1) | -1.14 |
| sem corte | 6–11 | 1350 | 0.781 | 0.362 | 0.079 (10) | -6.53 |
| sem corte | 12–17 | 1548 | 0.793 | 0.512 | 0.027 (10) | -2.11 |
| sem corte | 18–23 | 3577 | 0.818 | 0.508 | 0.019 (1) | -1.26 |
| sem corte | todas | 10115 | 0.810 | 0.470 | 0.024 (1) | -2.05 |
| com corte | 0–5 | 227 | 0.533 | 0.841 | 0.376 (1) | 22.62 |
| com corte | 6–11 | 2505 | 0.803 | 0.618 | 0.099 (2) | 6.53 |
| com corte | 12–17 | 2286 | 0.816 | 0.583 | 0.052 (2) | 1.74 |
| com corte | 18–23 | 257 | 0.642 | 0.864 | 0.250 (1) | 15.68 |
| com corte | todas | 5275 | 0.789 | 0.625 | 0.086 (2) | 5.59 |
| todas | 0–5 | 3867 | 0.805 | 0.477 | 0.015 (5) | 0.26 |
| todas | 6–11 | 3855 | 0.795 | 0.529 | 0.054 (2) | 1.96 |
| todas | 12–17 | 3834 | 0.807 | 0.554 | 0.031 (2) | 0.19 |
| todas | 18–23 | 3834 | 0.806 | 0.532 | 0.021 (2) | -0.12 |
| todas | todas | 15390 | 0.803 | 0.523 | 0.028 (2) | 0.57 |

## Malhadinha

647 dias de emissão; 32.2 % das horas com corte; 48 horas sem dado de corte ficaram fora.

| estado de corte | bloco-alvo (h) | n | cobertura 80 % | P(y ≤ q50) | desvio máx. PIT (bin) | viés q50 − y (MW) |
|---|---|---|---|---|---|---|
| sem corte | 0–5 | 3634 | 0.827 | 0.435 | 0.029 (7) | -0.24 |
| sem corte | 6–11 | 1495 | 0.782 | 0.310 | 0.073 (10) | -2.38 |
| sem corte | 12–17 | 1750 | 0.782 | 0.397 | 0.061 (10) | -1.30 |
| sem corte | 18–23 | 3562 | 0.818 | 0.476 | 0.015 (1) | -0.29 |
| sem corte | todas | 10441 | 0.810 | 0.425 | 0.022 (1) | -0.74 |
| com corte | 0–5 | 233 | 0.541 | 0.837 | 0.351 (1) | 6.60 |
| com corte | 6–11 | 2360 | 0.806 | 0.767 | 0.257 (2) | 2.54 |
| com corte | 12–17 | 2084 | 0.838 | 0.729 | 0.138 (2) | 1.21 |
| com corte | 18–23 | 272 | 0.676 | 0.849 | 0.293 (1) | 5.51 |
| com corte | todas | 4949 | 0.800 | 0.759 | 0.198 (2) | 2.33 |
| todas | 0–5 | 3867 | 0.810 | 0.459 | 0.024 (7) | 0.17 |
| todas | 6–11 | 3855 | 0.797 | 0.590 | 0.143 (2) | 0.63 |
| todas | 12–17 | 3834 | 0.812 | 0.577 | 0.071 (2) | 0.06 |
| todas | 18–23 | 3834 | 0.808 | 0.503 | 0.016 (2) | 0.12 |
| todas | todas | 15390 | 0.807 | 0.532 | 0.059 (2) | 0.25 |

## Células problemáticas (|desvio| ≥ 3 ruídos iid, n ≥ 100)

### Cacimbas

* com corte, 0–5 h (n = 227): PIT faixa 0.0–0.1 com 0.476 (uniforme 0,100), y abaixo do previsto
* com corte, 6–11 h (n = 2505): PIT faixa 0.1–0.2 com 0.199 (uniforme 0,100), y abaixo do previsto
* com corte, 18–23 h (n = 257): PIT faixa 0.0–0.1 com 0.350 (uniforme 0,100), y abaixo do previsto
* sem corte, 6–11 h (n = 1350): P(y ≤ q50) = 0.362 (mediana baixa demais; nominal 0,500)
* com corte, 12–17 h (n = 2286): PIT faixa 0.1–0.2 com 0.152 (uniforme 0,100), y abaixo do previsto
* sem corte, 0–5 h (n = 3640): P(y ≤ q50) = 0.454 (mediana baixa demais; nominal 0,500)
* sem corte, 18–23 h (n = 3577): PIT faixa 0.0–0.1 com 0.081 (uniforme 0,100), y abaixo do previsto
* sem corte, 12–17 h (n = 1548): PIT faixa 0.9–1.0 com 0.127 (uniforme 0,100), y acima do previsto

### Malhadinha

* com corte, 6–11 h (n = 2360): PIT faixa 0.1–0.2 com 0.357 (uniforme 0,100), y abaixo do previsto
* com corte, 12–17 h (n = 2084): P(y ≤ q50) = 0.729 (mediana alta demais; nominal 0,500)
* com corte, 0–5 h (n = 233): PIT faixa 0.0–0.1 com 0.451 (uniforme 0,100), y abaixo do previsto
* com corte, 18–23 h (n = 272): PIT faixa 0.0–0.1 com 0.393 (uniforme 0,100), y abaixo do previsto
* sem corte, 6–11 h (n = 1495): P(y ≤ q50) = 0.310 (mediana baixa demais; nominal 0,500)
* sem corte, 12–17 h (n = 1750): P(y ≤ q50) = 0.397 (mediana baixa demais; nominal 0,500)
* sem corte, 0–5 h (n = 3634): P(y ≤ q50) = 0.435 (mediana baixa demais; nominal 0,500)
* sem corte, 18–23 h (n = 3562): PIT faixa 0.0–0.1 com 0.085 (uniforme 0,100), y abaixo do previsto

Cada célula é nomeada pelo pior dos três indicadores (bin do PIT, P(y ≤ q50), cobertura); a ordem é por desvio em unidades de ruído iid, descritiva, não um teste.

## O que isto NÃO é

* Não é veredito: não há teste, p-valor nem critério de aceitação; o período já foi visto e nada aqui entra em Holm.
* Não muda a produção: nenhuma banda, calibrador ou modelo é alterado, e a Malhadinha entra só como comparação, nunca rebaixada.
* Não é causal: o corte é medido na hora-alvo, depois do fato; uma diferença entre «com corte» e «sem corte» mostra onde o alvo realizado se afasta da banda, não por quê.

## Se virar hipótese

Uma hipótese futura, pré-registrada antes de olhar o prospectivo, testaria se a calibração do intervalo de 80 % e do PIT nas horas com corte difere da das horas sem corte da mesma usina, no mesmo bloco de 6 h, em emissões ainda não vistas. Pediria a família de testes e o m declarados antes, um desfecho único (cobertura ou P(y ≤ q50)), intervalos por bootstrap em blocos de dias (o PIT horário é autocorrelacionado), a Malhadinha como controle e um corte conhecido na emissão (previsão de corte, não o realizado) se a ação possível for condicionar a banda a ele. Os números deste documento não escolhem o bloco, o limiar nem o desfecho.
