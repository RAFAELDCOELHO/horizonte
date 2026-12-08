# Perspectiva sazonal ENSO - fator de capacidade NE (emitida 2026-11)

## Resumo

- **Solar**: próximo trimestre (2026-12 a 2027-02), fator de capacidade esperado 22.0%, +0.0% vs. o normal; faixa 10-90%: -15.8% a +15.8% (método: climatology).
- **Eólica**: próximo trimestre (2026-12 a 2027-02), fator de capacidade esperado 32.8%, +0.0% vs. o normal; faixa 10-90%: -20.4% a +20.4% (método: climatology).

Veredito: **O ENSO não ajuda de forma estatisticamente demonstrável**: em nenhuma combinação tecnologia x horizonte o ganho de CRPS sobre a climatologia tem IC95% (entre anos) inteiramente abaixo de zero (melhor CRPSS = +4.8%). A perspectiva entregue é a climatologia do mês com faixa 10-90%.

## Perspectiva

ONI usado: +2.16 (trimestre centrado em 2026-08, publicado em 2026-10-15).

| Tecnologia | Período | Método | FC esperado | Faixa 10-90% | Normal | vs. normal | Faixa vs. normal | MW médios esperados | Anomalia se usasse ENSO |
|---|---|---|---|---|---|---|---|---|---|
| Solar | 2026-12 | climatology | 0.223 | 0.188 - 0.258 | 0.223 | +0.0% | -15.6% a +15.6% | 2,755 | -1.7% |
| Solar | 2027-01 | climatology | 0.220 | 0.185 - 0.255 | 0.220 | +0.0% | -15.8% a +15.8% | 2,719 | -2.8% |
| Solar | 2027-02 | climatology | 0.216 | 0.182 - 0.251 | 0.216 | +0.0% | -16.1% a +16.1% | 2,673 | -4.3% |
| Solar | Trimestre | climatology | 0.220 | 0.185 - 0.255 | 0.220 | +0.0% | -15.8% a +15.8% | 2,716 | -2.9% |
| Eólica | 2026-12 | climatology | 0.388 | 0.321 - 0.454 | 0.388 | +0.0% | -17.3% a +17.3% | 12,634 | -13.6% |
| Eólica | 2027-01 | climatology | 0.309 | 0.242 - 0.376 | 0.309 | +0.0% | -21.7% a +21.7% | 10,065 | -14.1% |
| Eólica | 2027-02 | climatology | 0.288 | 0.222 - 0.355 | 0.288 | +0.0% | -23.2% a +23.2% | 9,403 | -11.3% |
| Eólica | Trimestre | climatology | 0.328 | 0.261 - 0.395 | 0.328 | +0.0% | -20.4% a +20.4% | 10,701 | -13.1% |

## Habilidade fora da amostra (leave-one-year-out)

| Tecnologia | Horizonte | n | MAE clim | MAE ENSO | RMSE clim | RMSE ENSO | CRPS clim | CRPS ENSO | CRPSS | ΔCRPS médio por ano [IC95%] | Anos ENSO melhor | Cobertura 10-90 (clim / ENSO) | Inclinação (CF/°C) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Solar | 1 m | 94 | 0.0235 | 0.0240 | 0.0291 | 0.0296 | 0.0164 | 0.0168 | -2.0% | +0.0003 [-0.0002, +0.0008] | 2/8 | 79% / 81% | -0.0018 |
| Solar | 2 m | 94 | 0.0235 | 0.0240 | 0.0291 | 0.0296 | 0.0164 | 0.0167 | -1.8% | +0.0003 [-0.0001, +0.0007] | 3/8 | 79% / 79% | -0.0029 |
| Solar | 3 m | 94 | 0.0235 | 0.0240 | 0.0291 | 0.0295 | 0.0164 | 0.0167 | -1.7% | +0.0003 [-0.0005, +0.0011] | 4/8 | 79% / 79% | -0.0044 |
| Eólica | 1 m | 94 | 0.0465 | 0.0448 | 0.0558 | 0.0528 | 0.0323 | 0.0308 | +4.8% | -0.0016 [-0.0052, +0.0020] | 6/8 | 74% / 71% | -0.0250 |
| Eólica | 2 m | 94 | 0.0465 | 0.0462 | 0.0558 | 0.0544 | 0.0323 | 0.0317 | +2.0% | -0.0006 [-0.0038, +0.0026] | 5/8 | 74% / 72% | -0.0206 |
| Eólica | 3 m | 94 | 0.0465 | 0.0469 | 0.0558 | 0.0555 | 0.0323 | 0.0324 | -0.1% | +0.0001 [-0.0022, +0.0024] | 4/8 | 74% / 76% | -0.0154 |

CRPSS = 1 - CRPS(ENSO)/CRPS(clim): positivo = ENSO melhor. ΔCRPS = CRPS(ENSO) - CRPS(clim),
média das médias anuais; o IC95% (t, entre anos) mede a dispersão entre 8 anos
retidos. Regra pré-definida: o ENSO só entra na perspectiva se o IC95% inteiro for < 0.

## Método e ressalvas

- Alvo: fator de capacidade mensal = geração ONS NE / capacidade ANEEL SIGA datada (remove o crescimento do parque).
  Meses com <90% das horas observadas são descartados (2019-01 a 2026-10, 94 meses).
- Normal = média do FC do mês-calendário; ENSO = normal + regressão linear da anomalia no ONI.
  Distribuição gaussiana; sigma dos resíduos com correção de graus de liberdade.
- Ponto no tempo: usa só ONI publicado (dia 15 do mês m+2) até o primeiro dia do mês de emissão;
  defasagem ONI-alvo = horizonte + 3 meses (4 a 6 meses).
- Amostra curta (~7 anos por mês): ICs largos; LOYO treina também com anos posteriores ao testado
  (não é causal, mas é o único corte que mantém todos os meses-calendário).
- O FC observado é geração, afetada por curtailment do ONS e por plantas entrando em operação
  durante o mês; não é disponibilidade do recurso.
- Faixa do trimestre = média das faixas mensais (conservadora).
- Gerado por `scripts/seasonal_outlook.py`; modelo em `src/models/seasonal.py`.
