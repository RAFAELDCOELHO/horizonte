# Duas fontes de NWP só descartadas até aqui: Google WeatherNext 2 e um ECMWF determinístico de alta resolução (H117, descritivo)

Escrito em 2026-10-25. **Descritivo, sem pré-registro e sem número de previsão**: nenhum dado de geração foi lido e nenhum modelo foi ajustado. Mede a disponibilidade, a licença, o histórico e o custo de leitura das duas fontes no catálogo da dynamical.org (o Open-Meteo não foi usado). As sondagens leram só metadados e um ponto de grade de uma corrida.

## Resumo

| fonte | no catálogo? | licença | histórico | vento a 100 m | onda curta | veredito |
|---|---|---|---|---|---|---|
| Google WeatherNext 2 (64 membros, 0,25°) | sim, dois produtos | CC BY 4.0 (passado) e termos de uso experimentais (tempo real) | 2022-01-01..2024-12-31 (histórico) e 2025-01-01..hoje (operacional), sem corrida de 00 UTC faltando desde o lançamento | sim | **não** | testável na eólica, mas só depois de duas decisões (vazamento antes do lançamento e custo de leitura) |
| ECMWF IFS HRES ou IFS 9 km | **não** | — | — | — | — | indisponível; o determinístico do ECMWF no catálogo é o AIFS Single de 0,25° |

## (a) Google WeatherNext 2

### O que o catálogo tem

- `google-weathernext2-forecast-historical-virtual` (<https://dynamical.org/catalog/google-weathernext2-forecast-historical-virtual/>): "Forecasts initialized 2022-01-01 00:00:00 UTC to 2024-12-31 18:00:00", 64 membros, prazos de 6 a 360 h a cada 6 h, 0,25°, licença CC BY 4.0.
- `google-weathernext2-forecast-operational-virtual` (<https://dynamical.org/catalog/google-weathernext2-forecast-operational-virtual/>): "Forecasts initialized 2025-01-01 00:00:00 UTC to Present", atualizado 4 vezes por dia, licença "GDM Real-Time Weather Forecasting Experimental Data Terms of Use" para o tempo real e "CC BY 4.0 for Historical Data".
- Variáveis de superfície nos dois: pressão ao nível do mar, TSM, temperatura a 2 m, precipitação, **vento a 100 m** (`wind_u_100m`, `wind_v_100m`) e a 10 m. **Não há radiação de onda curta**: a fonte não serve à solar.

### Sondagem (2026-10-25, `dynamical_catalog` 1.0.1, icechunk 2.3.0)

Saída gravada em `docs/results/nwp_sources_check_probe.json` (metadados, um ponto de grade de uma corrida por produto, a medida de volume e o sha256 do PDF dos termos).

| produto | snapshot | inits | de 00 UTC | primeira..última | bloco de `wind_u_100m` | leitura de 1 ponto, 64 membros, prazos 24..54 h |
|---|---|---|---|---|---|---|
| histórico | `FFKBFYQ1WAHSE16B92X0` | 4384 | 1096 | 2022-01-01 00..2024-12-31 18 | 1 init × 4 membros × 1 prazo × 721 × 1440 | 61 s, 0 % NaN |
| operacional | `8SHVTMRKH1V3S030NJZ0` | 2650 | 663 | 2025-01-01 00..2026-10-25 06 | 1 init × 1 membro × 1 prazo × 721 × 1440 | 59 s, 0 % NaN |

- **Nenhuma corrida de 00 UTC falta** de 2025-11-17 (lançamento) a 2026-10-12.
- **Cada bloco é um campo global inteiro.** Ler um ponto custa o campo todo: ~2,5 MB por bloco, uma medida ruidosa (`netstat -ib` em 24 blocos, menos o tráfego ocioso de ~10 MB/s da máquina). Para a D+1 (corrida das 00 UTC de D, prazos 24..54 h, `u` e `v`): **~1,9 GB por corrida com os 64 membros**, ~240 MB com 8 membros. Os pontos extraídos ocupam poucos MB; o custo é a banda e o tempo.
- **Hora de publicação** (página do Earth Engine, <https://developers.google.com/earth-engine/datasets/catalog/projects_gcp-public-data-weathernext_assets_weathernext_2_0_0>): a inicialização das 00 UTC sai por volta das **07:30 UTC** (04:30 BRT) e a das 06 UTC às 13:30 UTC (10:30 BRT), "rough estimates (with typical ± 15 minutes variance)". As duas chegam antes da emissão das 13:00 BRT.

### Licença (lida no PDF, <https://storage.googleapis.com/weathernext-public/terms-of-use.pdf>, "Last modified: 3 September 2026", sha256 `5fe155ace6bb…40654`)

- "Any data that relates to a time 1 hour ago or more is licensed under the Creative Commons Attribution International License, Version 4.0 (CC BY 4.0)." Um estudo retrospectivo usa só esse caso.
- Tempo real, seção 2: "you may access, use and modify the Real-Time Experimental Data solely for the following purposes: (a) any internal purpose; (b) to create and share a Value Added Service in accordance with Section 3".
- Seção 3: um serviço derivado do qual o dado não pode ser recuperado sem esforço técnico significativo ("Non-Retrievable VAS") "may [be shared] with third parties, including by publication". Uma previsão de geração treinada sobre o vento é esse caso.
- Seção 4(b): ao divulgar resultados, citar "© 2024-6 Google LLC, whose machine learning models were used to create the experimental data made available under the following licence terms https://storage.googleapis.com/weathernext-public/terms-of-use.pdf. This data is intended for experimental modelling only and is not intended, validated, or approved for real world use."
- O Brasil não é país restrito (seção 1(c)).
- **Riscos para o produto** (seção 7): a licença é revogável; a Google "may change or discontinue the Real-Time Experimental Data at our sole discretion" e reserva o direito de cobrar "on providing you with at least one month's prior written notice". Uma sombra ou uma produção que dependam dela precisam de um modo de falha.

### O ponto que decide: o histórico antes do lançamento não é emissão em tempo real

- O WeatherNext 2 foi **anunciado em 17/11/2025** (cobertura da imprensa, por exemplo <https://cybernews.com/ai-news/google-weathernext2-weather-forecast-model/>). Tudo antes disso (2022-01..2025-11-16, inclusive o começo do produto "operacional") foi **gerado depois**, por um modelo cujo período de treino a Google não publica: a página de modelos (<https://developers.google.com/weathernext/guides/models-wn2>) diz só "ERA5 / HRES-fc0" e "2022 – present", e o Earth Engine não traz nenhuma frase sobre hindcast nem sobre data de corte do treino.
- O artigo do FGN (Alet et al., arXiv 2506.10772, seção 3.1) treinou a versão publicada "on data up to and including 2022" (ERA5 1979-01-01..2018-01-15 e HRES-fc0 de 2016 em diante) e testou em 2023. Para o GenCast, a mesma família documenta que "each year of data has been generated with a model finetuned on HRES-fc0 from 2016 up to the start of that year"; para o WeatherNext 2 **isso não está escrito**.
- **Consequência:** nas emissões de 2025-01-01..2025-11-16, não se pode excluir que os pesos do modelo tenham visto a atmosfera da própria janela de teste (vazamento pelo treino do NWP, não pelo nosso). Só as emissões **a partir de 2025-11-17** são, com certeza, previsões feitas antes do fato. Na janela de desenvolvimento isso dá **~330 dias** (2025-11-17..2026-10-12).

### Desenho possível (não registrado; decisões em aberto abaixo)

Treinar o walk-forward com o histórico (2024-03..2025-11, com o vazamento possível só no treino, o que tende a fazer o modelo **confiar demais** na coluna, um viés conservador) e pontuar só as emissões de **2025-12-01..2026-10-12** (~316 dias, o primeiro mês inteiro depois do lançamento), na eólica do NE sobre ACV (H111) ou A (H50), com o placebo de dia doador estritamente passado (H108). Custo: com 8 membros (média e desvio dos membros nos 3 sítios da H76), ~950 corridas × ~240 MB ≈ **230 GB lidos**, várias horas; com os 64 membros, ~1,8 TB, inviável nesta máquina.

### Decisões em aberto para o autor

1. **Vale a leitura?** Cerca de 230 GB (8 membros) da dynamical.org, em várias horas, na mesma rede dos runners de produção (não é o Open-Meteo, mas compete pela banda).
2. **8 membros ou outro número?** A média de 8 dos 64 membros é mais ruidosa que a de 64; é uma escolha de custo a fixar no pré-registro.
3. **Que janela de teste?** Só depois do lançamento (~316 dias, recomendado) ou a janela inteira, com o vazamento declarado.
4. **Sobre que base?** ACV (a melhor, que depende do plano e do corte, ainda não declarados) ou A (a sombra `ne_points` declarada).

## (b) ECMWF determinístico de alta resolução para a solar

- **Catálogo** (<https://dynamical.org/catalog/>, 37 conjuntos lidos em 2026-10-25): do ECMWF há `ecmwf-aifs-single-forecast` (e a versão `-virtual`), `ecmwf-aifs-ens-forecast`, `ecmwf-ifs-ens-forecast-15-day-0-25-degree` e os dois de 46 dias a 1,5°. **Nenhum IFS HRES nem IFS de 9 km.**
- **AIFS Single** (<https://dynamical.org/catalog/ecmwf-aifs-single-forecast/>): "Forecasts initialized 2024-04-01 00:00:00 UTC to Present", 0,25°, passos de 6 h, com `downward_short_wave_radiation_flux_surface`. É determinístico, mas não tem resolução maior que o IFS de 0,25° da produção; o AIFS já foi testado como 4º NWP (H38) e está na sombra `ne_aifs`.
- **IFS ENS de 0,25°** (<https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/>): "51 ensemble members, including a control member (0)", com onda curta, passos de 3 h até 144 h. O membro de controle é a corrida sem perturbação, na mesma resolução de 0,25°: não é a HRES. O conjunto já é usado na H76 e na H90.
- **Veredito:** um ECMWF determinístico de resolução maior que 0,25° **não está disponível** no catálogo. A HRES de 9 km só existe nos produtos pagos do ECMWF (fora do custo zero) ou no Open-Meteo (excluído desta frente). Nada a testar.

## O que este documento não faz

Não lê geração, não ajusta modelo, não declara sombra, não baixa histórico e não muda nada do serviço. Os números de custo são de uma sondagem, não de um benchmark.
