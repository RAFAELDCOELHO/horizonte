# Alerta de vento extremo e de rampa (D+1..D+6)

Gerado por `scripts/wind_events.py --stage evaluate`.

## Critério (declarado antes do teste)

Rampa real: variação da geração maior que rampa_pct da capacidade em até 3 h. Alerta: q50 prevista passa razao x rampa_pct (razão escolhida na validação 2024-10..12, nunca no teste >= 2025-01-01). Acionável por prazo só com >= 20 dias de evento real, IC95% do PSS > 0 e IC95% de (CSI - CSI da melhor referência ingênua) > 0; senão informativo.

Teste: emissões de 2025-01-01 em diante. Previsões: walk-forward fora da amostra por prazo (as mesmas do relatório da semana). Dia-alvo completo (24 h) apenas. Referências: **persistência** (o dia D-1, último conhecido na emissão, teve o evento), **climatologia** (mês com frequência de evento em 2024 >= média do ano), **sempre** (alertar todo dia).

## Calibração do alerta (validação, sem o teste)

Razão escolhida: **0.6** x rampa real. Grade (emissões 2024-10-01 a 2024-12-31, alvos antes de 2025-01-01):

| razão | acertos | perdas | falsos alarmes | sem alerta nem rampa | PSS |
|---|---|---|---|---|---|
| 0.2 | 527 | 1 | 1588 | 8 | 0.00 |
| 0.3 | 514 | 14 | 1513 | 83 | 0.03 |
| 0.4 | 450 | 78 | 1275 | 321 | 0.05 |
| 0.5 | 347 | 181 | 900 | 696 | 0.09 |
| 0.6 | 236 | 292 | 508 | 1088 | 0.13 |
| 0.7 | 145 | 383 | 269 | 1327 | 0.11 |
| 0.8 | 77 | 451 | 127 | 1469 | 0.07 |
| 0.9 | 39 | 489 | 50 | 1546 | 0.04 |
| 1.0 | 17 | 511 | 21 | 1575 | 0.02 |

## Complexo Bons Ventos da Serra - Cacimbas 2,3,4,5,7 (86.1 MW)

Rampa real: > 60 % da capacidade (51.7 MW) em até 3 h. Alerta sobre a q50: > 31.0 MW.

| tipo | prazo | dias | dias com rampa real | POD | FAR | CSI | CSI persist. | CSI clim. | CSI sempre | PSS (IC95 %) | horário ±3 h | veredito |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rampa_descida | D+1 | 649 | 137 | 44 % | 63 % | 0.25 | 0.12 | 0.22 | 0.21 | 0.23 (0.14; 0.33) | 88 % | **informativo** |
| rampa_descida | D+2 | 646 | 137 | 36 % | 66 % | 0.21 | 0.16 | 0.22 | 0.21 | 0.17 (0.09; 0.26) | 90 % | **informativo** |
| rampa_descida | D+3 | 646 | 137 | 36 % | 68 % | 0.20 | 0.15 | 0.22 | 0.21 | 0.15 (0.06; 0.24) | 90 % | **informativo** |
| rampa_descida | D+4 | 644 | 137 | 36 % | 63 % | 0.22 | 0.16 | 0.22 | 0.21 | 0.20 (0.10; 0.28) | 92 % | **informativo** |
| rampa_descida | D+5 | 644 | 137 | 36 % | 63 % | 0.22 | 0.13 | 0.22 | 0.21 | 0.19 (0.10; 0.27) | 86 % | **informativo** |
| rampa_descida | D+6 | 642 | 137 | 38 % | 66 % | 0.22 | 0.17 | 0.22 | 0.21 | 0.18 (0.09; 0.27) | 90 % | **informativo** |
| rampa_subida | D+1 | 649 | 118 | 19 % | 77 % | 0.11 | 0.10 | 0.21 | 0.18 | 0.05 (-0.02; 0.13) | 73 % | **informativo** |
| rampa_subida | D+2 | 646 | 117 | 16 % | 80 % | 0.10 | 0.12 | 0.21 | 0.18 | 0.02 (-0.06; 0.09) | 84 % | **informativo** |
| rampa_subida | D+3 | 646 | 116 | 14 % | 76 % | 0.10 | 0.11 | 0.21 | 0.18 | 0.04 (-0.02; 0.11) | 81 % | **informativo** |
| rampa_subida | D+4 | 644 | 116 | 9 % | 72 % | 0.07 | 0.15 | 0.21 | 0.18 | 0.04 (-0.01; 0.09) | 80 % | **informativo** |
| rampa_subida | D+5 | 644 | 116 | 8 % | 75 % | 0.06 | 0.15 | 0.21 | 0.18 | 0.03 (-0.02; 0.07) | 100 % | **informativo** |
| rampa_subida | D+6 | 642 | 115 | 6 % | 77 % | 0.05 | 0.13 | 0.21 | 0.18 | 0.02 (-0.03; 0.06) | 43 % | **informativo** |

### Vento extremo

- `vento_forte` (>= 20 m/s a 100 m): 0 h em 0 dias; máximo previsto no NWP 14.9 m/s (2024-10-02 a 2026-10-12). Veredito **informativo** (limiar nunca atingido no NWP 2024-26).
- `risco_desligamento` (>= 25 m/s a 100 m): 0 h em 0 dias; máximo previsto no NWP 14.9 m/s (2024-10-02 a 2026-10-12). Veredito **informativo** (limiar nunca atingido no NWP 2024-26).

Diagnóstico exploratório (níveis fixos; nada foi escolhido dele): fator de capacidade médio com vento previsto 10-12 m/s = 0.65; taxa-base de queda >= rampa real em 3 h = 2 %.

| vento previsto >= (m/s) | horas | fator de capacidade médio | P(queda real em 3 h) |
|---|---|---|---|
| 8 | 5021 | 0.58 | 4 % |
| 10 | 1633 | 0.65 | 6 % |
| 12 | 356 | 0.64 | 8 % |
| 13 | 104 | 0.59 | 7 % |
| 14 | 14 | 0.57 | 7 % |

## Complexo Bons Ventos da Serra - Malhadinha 1 (23.1 MW)

Rampa real: > 60 % da capacidade (13.9 MW) em até 3 h. Alerta sobre a q50: > 8.3 MW.

| tipo | prazo | dias | dias com rampa real | POD | FAR | CSI | CSI persist. | CSI clim. | CSI sempre | PSS (IC95 %) | horário ±3 h | veredito |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rampa_descida | D+1 | 649 | 214 | 55 % | 44 % | 0.39 | 0.45 | 0.38 | 0.33 | 0.34 (0.21; 0.46) | 92 % | **informativo** |
| rampa_descida | D+2 | 646 | 213 | 51 % | 41 % | 0.38 | 0.37 | 0.38 | 0.33 | 0.34 (0.21; 0.44) | 97 % | **informativo** |
| rampa_descida | D+3 | 646 | 213 | 54 % | 43 % | 0.38 | 0.40 | 0.38 | 0.33 | 0.34 (0.22; 0.44) | 92 % | **informativo** |
| rampa_descida | D+4 | 644 | 213 | 57 % | 45 % | 0.39 | 0.37 | 0.38 | 0.33 | 0.34 (0.21; 0.45) | 93 % | **informativo** |
| rampa_descida | D+5 | 644 | 213 | 53 % | 49 % | 0.35 | 0.39 | 0.38 | 0.33 | 0.28 (0.14; 0.41) | 97 % | **informativo** |
| rampa_descida | D+6 | 642 | 213 | 52 % | 44 % | 0.37 | 0.35 | 0.38 | 0.33 | 0.32 (0.18; 0.43) | 95 % | **informativo** |
| rampa_subida | D+1 | 649 | 119 | 37 % | 73 % | 0.18 | 0.16 | 0.20 | 0.18 | 0.14 (0.03; 0.24) | 82 % | **informativo** |
| rampa_subida | D+2 | 646 | 119 | 39 % | 70 % | 0.20 | 0.18 | 0.20 | 0.18 | 0.18 (0.06; 0.30) | 81 % | **informativo** |
| rampa_subida | D+3 | 646 | 118 | 43 % | 70 % | 0.22 | 0.15 | 0.20 | 0.18 | 0.21 (0.08; 0.33) | 90 % | **informativo** |
| rampa_subida | D+4 | 644 | 118 | 36 % | 71 % | 0.19 | 0.15 | 0.20 | 0.18 | 0.16 (0.06; 0.26) | 86 % | **informativo** |
| rampa_subida | D+5 | 644 | 118 | 41 % | 66 % | 0.23 | 0.18 | 0.20 | 0.18 | 0.23 (0.10; 0.33) | 90 % | **informativo** |
| rampa_subida | D+6 | 642 | 118 | 31 % | 69 % | 0.18 | 0.10 | 0.20 | 0.18 | 0.15 (0.06; 0.23) | 89 % | **informativo** |

### Vento extremo

- `vento_forte` (>= 20 m/s a 100 m): 0 h em 0 dias; máximo previsto no NWP 14.9 m/s (2024-10-02 a 2026-10-12). Veredito **informativo** (limiar nunca atingido no NWP 2024-26).
- `risco_desligamento` (>= 25 m/s a 100 m): 0 h em 0 dias; máximo previsto no NWP 14.9 m/s (2024-10-02 a 2026-10-12). Veredito **informativo** (limiar nunca atingido no NWP 2024-26).

Diagnóstico exploratório (níveis fixos; nada foi escolhido dele): fator de capacidade médio com vento previsto 10-12 m/s = 0.57; taxa-base de queda >= rampa real em 3 h = 3 %.

| vento previsto >= (m/s) | horas | fator de capacidade médio | P(queda real em 3 h) |
|---|---|---|---|
| 8 | 5021 | 0.54 | 6 % |
| 10 | 1633 | 0.55 | 11 % |
| 12 | 356 | 0.49 | 18 % |
| 13 | 104 | 0.38 | 17 % |
| 14 | 14 | 0.37 | 29 % |

## Leitura

- `rampa_descida`: supera o acaso (IC95 % do PSS > 0) em 12 de 12 combinações usina x prazo; supera a melhor referência ingênua em CSI em 0; **acionável em 0**.
- `rampa_subida`: supera o acaso (IC95 % do PSS > 0) em 6 de 12 combinações usina x prazo; supera a melhor referência ingênua em CSI em 0; **acionável em 0**.
- `vento_forte` e `risco_desligamento`: veredito por usina na seção acima. Sem rajada: o NWP só tem a média horária a 100 m.

Limites do teste:

- A rampa real inclui cortes do ONS (restrição de operação): a queda súbita por corte não vem do vento e o modelo não a antecipa.
- A q50 é suavizada; por isso o alerta dispara com uma fração da rampa real (razão da calibração) e acumula falsos alarmes.
- Referências usam só o que se sabia na emissão (dia D-1; 2024). A climatologia é forte porque a rampa é sazonal.
- Calibração: a primeira versão escolhia a razão pelo CSI numa grade 0,5-1,0 e caiu na borda; a versão final usa o PSS numa grade 0,2-1,0, ainda só na validação. Os números de teste da primeira versão foram vistos antes dessa troca.
- Duas usinas na mesma célula do GFS (mesmo vento previsto) e ~21 meses de teste: poucos eventos independentes de vento extremo (nenhum).
- Limiares de vento (20 e 25 m/s) são padrões, não o cut-out do fabricante. O diagnóstico exploratório acima não os altera.
