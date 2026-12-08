# Previsão semanal por usina (D+1..D+6) — walk-forward honesto

Emissão em D às 13:00 BRT, alvo D+k (k = 1..6), observações até D-1 23:00,
LightGBM quantil + NWP (Open-Meteo previous runs: GFS, mais ECMWF IFS e ICON
nos leads onde `docs/results/multi_nwp_extend.md` os promoveu; a coluna NWP
diz quais) no ponto da usina, uma
máquina por k; treino a partir de 2024-03, refit mensal, teste a partir de
2025-01-01 (dia de emissão). Energia diária = soma das 24 h de q0.5 (só dias
com 24 h de y e de q0.5).

Skill = 1 − RMSE/RMSE(referência) da energia diária; IC 95% por bootstrap
dos dias-alvo. `útil` = limite inferior do IC do skill vs climatologia > 0.
Banda = quantis 10/90 do resíduo diário (MWh) dos últimos 90 dias; cobertura
medida nos dias de teste, com a banda de cada mês usando só dias que
terminaram antes dele (nominal 80%).

## Skill e banda diários por usina × lead

| usina | lead | NWP | dias | energia média (MWh/dia) | RMSE (MWh) | skill vs clim. (IC 95%) | skill vs persist. | banda 10/90 (MWh) | cobertura | útil |
|---|---|---|---|---|---|---|---|---|---|---|
| cacimbas | D+1 | GFS+IFS+ICON | 688 | 822 | 238 | 0.23 (0.18, 0.27) | 0.33 | -156 / 300 | 73% | sim |
| cacimbas | D+2 | GFS+IFS+ICON | 693 | 818 | 252 | 0.18 (0.13, 0.23) | 0.34 | -187 / 290 | 75% | sim |
| cacimbas | D+3 | GFS+IFS+ICON | 692 | 817 | 257 | 0.16 (0.10, 0.22) | 0.34 | -143 / 328 | 77% | sim |
| cacimbas | D+4 | GFS+IFS | 696 | 813 | 275 | 0.11 (0.05, 0.16) | 0.31 | -174 / 339 | 76% | sim |
| cacimbas | D+5 | GFS | 695 | 812 | 295 | 0.04 (-0.03, 0.09) | 0.26 | -176 / 336 | 75% | não |
| cacimbas | D+6 | GFS | 692 | 813 | 301 | 0.02 (-0.05, 0.07) | 0.21 | -178 / 309 | 75% | não |
| malhadinha | D+1 | GFS+IFS+ICON | 688 | 219 | 73 | 0.23 (0.16, 0.28) | 0.26 | -37 / 67 | 75% | sim |
| malhadinha | D+2 | GFS+IFS+ICON | 693 | 218 | 81 | 0.15 (0.08, 0.20) | 0.25 | -47 / 66 | 76% | sim |
| malhadinha | D+3 | GFS+IFS+ICON | 692 | 218 | 83 | 0.13 (0.07, 0.19) | 0.24 | -41 / 74 | 75% | sim |
| malhadinha | D+4 | GFS+IFS | 696 | 217 | 86 | 0.09 (0.02, 0.15) | 0.23 | -37 / 85 | 75% | sim |
| malhadinha | D+5 | GFS | 695 | 217 | 96 | -0.02 (-0.11, 0.06) | 0.15 | -54 / 82 | 73% | não |
| malhadinha | D+6 | GFS | 692 | 217 | 99 | -0.04 (-0.14, 0.05) | 0.11 | -41 / 84 | 74% | não |

Horas descartadas por buracos do arquivo NWP (treino e teste): cacimbas 863, malhadinha 863 (somando os 6 leads).

## Manutenção: qual dos 6 dias tem menos energia na janela 07-17 h?

Em cada dia de emissão de teste com os 6 dias-alvo completos, o dia escolhido
é o de menor Σq50 na janela de trabalho. Referência aleatória: acerta o
melhor dia em 16,7% e cai entre os 2 menores em 33,3%. Economia = energia
média realizada na janela dos 6 dias − energia realizada no dia escolhido
(MWh por parada). 'Máximo' = escolher sempre o melhor dia (oráculo).

| usina | semanas | acerta o menor | entre os 2 menores | economia (MWh) | clim.: acerta / 2 menores | clim.: economia (MWh) | máximo possível (MWh) | % do máximo |
|---|---|---|---|---|---|---|---|---|
| cacimbas | 680 | 30% | 52% | 47.3 | 20% / 35% | 6.1 | 151.9 | 31% |
| malhadinha | 680 | 29% | 49% | 12.0 | 19% / 34% | 1.2 | 35.0 | 34% |

## Ressalvas

- **Sem ajuste no teste.** Hiperparâmetros, features e janela da banda são os do
  D+1, fixados a priori; o período de teste (alvos a partir de 2025-01-01) não
  escolheu nada. Um skill negativo ou `useful = false` fica como está.
- **IC otimista.** O bootstrap trata os dias-alvo como independentes; energia
  diária de vento é autocorrelacionada, então o IC real é mais largo. As
  "semanas" da manutenção são janelas diárias sobrepostas: o `n_weeks` não é
  amostra independente (a amostra efetiva é da ordem de `n_weeks / 6`).
- **Duas usinas do mesmo complexo** (Bons Ventos da Serra, Ibiapaba-CE): mesma
  meteorologia, não são evidência independente uma da outra.
- **Só eólica.** O cálculo vale para o regime de vento do Ibiapaba; nenhuma usina
  solar está no escopo.
- **Banda diária, não horária.** Para k >= 2 os q10/q90 horários são os quantis
  brutos do LightGBM (sem conformal); a incerteza do produto é a banda diária
  (resíduos dos últimos 90 dias), cuja cobertura está na tabela. O D+1 (k = 1)
  mantém no log os quantis horários calibrados oficiais.
- **Persistência em k grande.** A referência é a energia de D-1, que fica cada
  vez mais velha: o skill vs persistência cresce com k por defasagem da
  referência, não só por mérito do modelo.
- **Climatologia na manutenção.** Dentro de um mesmo mês a climatologia não tem
  informação dia a dia (valores idênticos): sua escolha cai no primeiro empate
  (D+1) e serve como referência ~ aleatória, não como concorrente forte.
- **Escolha livre.** A métrica de manutenção supõe que qualquer um dos 6 dias
  pode ser escolhido; restrições operacionais (feriados, equipe, licenças) não
  entram. O ganho é MWh de geração evitada que *não* se perde, em média, ao
  parar no dia previsto como o de menor energia na janela 07-17 h.
- **NWP de arquivo.** Treino e backtest usam o GFS "previous runs" do
  Open-Meteo (rodadas arquivadas, regra de disponibilidade init + 8 h); a emissão
  usa a Single Runs API com a mesma regra. Nos leads >= 4 as horas além de 120 h
  do GFS (3-horário, interpolado) diferem do arquivo em até 0,5 W/m2 e 0,2 km/h
  (medido; `tests/data/test_train_serve_skew.py` cobre os leads 2-6). O arquivo
  tem buracos (ex.: `cloud_cover_previous_day3` nulo em 2026-04-18 13-23 UTC):
  essas horas saem do treino e do teste; na emissão, um buraco recusa emitir.
