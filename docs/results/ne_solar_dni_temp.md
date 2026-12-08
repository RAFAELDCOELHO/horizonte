# DNI e temperatura de célula nos 12 pontos UFV na solar do NE (D+1), H127

## Pré-registro

Escrito em 2026-11-03 **antes** de baixar qualquer dado das variáveis novas, antes de escrever o código de avaliação e antes de rodar qualquer braço. Vale como evidência de **desenvolvimento**: o período 2025-01-01..2026-10-12 já foi visto por vários estudos (`config/eval_protocol.toml` v3, `usable_for_promotion = false`), inclusive a H53 nos mesmos 12 pontos. Não há poder de veredito; nada vai para serving nem para sombra sem o usuário.

### Motivação

Na definição padrão, horas sem corte, a solar do NE está atrás do ONS em todos os braços (`ne_per_nwp.md`, tabela "NE solar": P − `prev` +0,50 pp [+0,22; +0,73] de NMAE). A H53 (`ne_solar_points.md`) já testou os índices regionais de **GHI e nuvem** desses 12 pontos: inconclusiva no RMSE (+0,58 % [−1,61; +2,42]), +2,94 % [+1,20; +4,38] no CRPS completo (descritivo, visto depois), e virou a sombra `sol_points` (H55, primeira leitura em 2027-01-18). Esta hipótese testa só o que a H53 **não** tinha: a componente direta (DNI), que separa céu limpo de céu difuso no mesmo GHI, e a temperatura de célula, que reduz a potência do módulo de silício (coeficiente da ordem de −0,3 a −0,4 % por °C acima de 25 °C). Repetir GHI e nuvem no mesmo período seria testar de novo o que a H53 já viu, por isso eles ficam fora do braço primário.

### Hipótese

H127: somar à receita de produção da solar do NE **índices regionais de DNI e de temperatura de célula, ponderados pela capacidade dos 12 pontos UFV da H53**, dos mesmos 3 NWPs (GFS, IFS 0,25°, ICON), reduz o **CRPS completo de dia** da D+1. H0: não reduz.

### Pontos, pesos e regiões

Os da H53, sem nenhuma mudança: `POINTS` de `scripts/experiments/ne_solar_points.py` (12 pontos, 4 661,4 MW de potência fiscalizada SIGA de 2026-10-01 com entrada até 2024-03-01, células de 0,5°), regiões `n` (lat > −7,0), `c` (−9,5 ≤ lat ≤ −7,0) e `s` (lat < −9,5).

### Dados

Previous-runs do Open-Meteo, `direct_normal_irradiance`, `temperature_2m` e `wind_speed_10m`, versões `_previous_day1` e `_previous_day2` (6 colunas por requisição), dos 12 pontos, para `gfs_global`, `ecmwf_ifs025` e `icon_global`, de 2024-03-01 até o dia do disparo + 2 dias, uma requisição por ano e por par modelo × ponto. O GHI de cada ponto (`shortwave_radiation`) vem do cache bruto da H53 (`data/raw/open_meteo_points/<modelo>/spNN/`), sem nova requisição.

- **Onde:** só no runner hospedado do GitHub (`ubuntu-24.04`, nunca `vars.RUNS_ON` nem o Mac), **sem chave de API** (camada gratuita), num `workflow_dispatch` de uso único aprovado pelo usuário ("Sim, uma vez no runner", repassado pela sessão coordenadora em 2026-11-03).
- **Custo:** fórmula publicada (estimativa, não contador do servidor), `estimated_calls` da H53 com 3 variáveis: 70,0 chamadas ponderadas por par em 2026-11-03 (70,07 em 11-04, 70,14 em 11-05); 36 pares = **≈ 2 520 a 2 525 chamadas ponderadas, 108 requisições**, mais uma sonda de 3 requisições (peso 1 cada). Teto do disparo: 3 000; um 429 é tentado 4 vezes com 70 s de espera e depois o job para.
- **Sonda antes do download:** 3 dias no ponto `sp01`, uma requisição por modelo; se alguma das 6 colunas vier toda nula num modelo, o job para antes do download (sem gastar a cota).
- **Saída versionada:** um parquet por modelo em `data/operational/solar_points_h127/<modelo>.parquet` (os 12 pontos, todas as horas) e `manifest.json` com o sha256 de cada arquivo, as linhas, a fração de nulos por coluna, o custo e o run id. O Mac só lê esses arquivos (`NEML_NWP_OFFLINE=1`).

### Features

Para cada ponto i, modelo m, versão v ∈ {1, 2} e hora:

- `dni` = `direct_normal_irradiance` da hora-alvo e `dni_next` = a do rótulo seguinte (a mesma convenção do `shortwave_radiation_next` da produção);
- `tcell` = temperatura de célula de **Faiman** (os padrões do pvlib, `u0` = 25,0 W/(m²·K), `u1` = 6,84 W·s/(m³·K)): `tcell = temperature_2m + GHI / (u0 + u1 · ws)`, com GHI = `shortwave_radiation` do ponto, mesmo modelo, versão e hora, e ws = `wind_speed_10m` / 3,6 (m/s). O GHI horizontal faz o papel da irradiância no plano do módulo (sem transposição nem rastreador): é uma limitação declarada, não um ajuste.

O índice da região r é Σ_i w_i · x_i / Σ_i w_i com os pesos da H53, calculado **antes** da escolha da versão, em cada versão separadamente; a versão disponível na emissão sai do mesmo `select_version` por NWP da produção (emissão D 13:00 BRT, atraso de 8 h, `NwpSpec`, `assert_point_in_time`). São **27 colunas** (3 regiões × 3 NWPs × 3). Buraco de um ponto numa hora e versão deixa o índice NaN (nada é preenchido nem renormalizado); vale o `drop_nwp_gaps` de produção e o `MAX_DROPPED_SHARE` (3 %): se for violado, o estudo fica `BLOCKED` por buraco de dados. `wind_speed_10m` e `temperature_2m` só entram pela `tcell`, nunca como colunas próprias.

### Braços (mesmas linhas, modelo, hiperparâmetros e calibração)

O harness da H53 (`ne_solar_points.py`: `operational_d1.walk_forward`, refit mensal, treino desde 2024-03-01, aquecimento do calibrador desde 2024-10-01, `CALIBRATOR["sol"]` = `mondrian_median_aci_sunrise` em `dense_walk_forward`, grade de 99 níveis).

- **P (produção):** a receita de produção da solar, como o P da H53.
- **D (primário):** P mais as 27 colunas.
- **Dp (placebo, entra no portão):** D com os **pontos rodados entre regiões**: a coluna da região `n` recebe o índice de `s`, a de `c` recebe o de `n` e a de `s` recebe o de `c` (mesma rotação em todos os NWPs e variáveis). Mede se o ganho vem do lugar certo e não de "qualquer DNI do NE".
- **Descritivos, sem portão:** A = P mais as 27 colunas de GHI e nuvem da H53 (o braço da sombra `sol_points`) e DA = A mais as 27 colunas novas (o ganho marginal sobre a sombra que já roda).

As linhas dos braços são as mesmas: as completas nas features de DA; P, D, Dp e A são re-treinados nessas linhas.

### Métricas

Horas de dia (`clearsky_ghi > 0`, `metric.solar_mask` do protocolo v3), dias de emissão de **2025-01-01 a 2026-10-12** (os dados de ONS em cache).

- **Primária:** CRPS completo de dia (grade de 99 níveis, `crps_dense_per_obs`), ganho = 1 − CRPS(D)/CRPS(P), IC 95 % de **bloco móvel de 7 dias** (1 000 sorteios, semente 0, `block_bootstrap_skill`).
- **Secundárias:** RMSE do q50 de dia; ganho de 2025 e de 2026 em separado; cobertura e largura do intervalo calibrado de 80 % de dia; CRPS de D contra Dp.
- **Definição padrão (descritiva):** NMAE e NRMSE em % da capacidade SIGA (`standard_metrics.py`, a mesma de `ne_per_nwp.md`), todas as horas, com corte e sem corte, contra o ONS `prev` e `prog`, com IC de bloco de 7 dias.
- **Custo:** tempo de parede por refit mensal, como na `ne_per_nwp.md`.

### Portão G127 (m = 1, aplicado mecanicamente)

Vale se, ao mesmo tempo:

1. D contra P, CRPS completo de dia: limite inferior do IC 95 % **> 0**;
2. D contra Dp, CRPS completo de dia: limite inferior do IC 95 % **> 0**;
3. D contra P, RMSE do q50 de dia: ganho pontual **≥ 0**;
4. cobertura do intervalo de 80 % de D, de dia, em **0,80 ± 0,02** (0,78 a 0,82);
5. **integridade:** P rodado nas linhas da H53 reproduz o cache `data/processed/operational_d1_preds_solpts_h53_P.parquet` bit a bit (|Δ| = 0), e duas execuções seguidas de D dão quantis crus idênticos;
6. D contra P, CRPS completo de dia **só em 2026**: ganho pontual **≥ 0**.

Rótulos: vale → **candidata a sombra** (rótulo máximo; declarar é decisão do usuário). Não vale e o limite superior do IC do item 1 < 0 → **rejeitada**. O resto → **inconclusiva**. Em nenhum caso há sombra, mudança no serving ou no `config/` por este estudo.

### Fora do escopo

Outras variáveis (GHI e nuvem de novo, umidade, aerossol, albedo); outro modelo térmico ou outro `u0`/`u1`; transposição para o plano do módulo; pesos, pontos, células ou regiões diferentes dos da H53; soma por estado (H93 na solar: o cache por usina não fecha com o agregado, `data/raw/ons_detail_sol` cobre 0,88 a 1,00 dele); qualquer mudança em `src/`, `config/serving.toml`, `config/shadow.toml` ou `config/eval_protocol.toml`. Execução única: um erro de código corrigido e re-executado fica em "Desvios"; nada acima muda depois de ver um resultado.

## Resultado

sha256 da seção "Pré-registro" (de `## Pré-registro` até antes de `## Resultado`): `37a4df2c66701c4c2ec61c5da13ce5968269718612aca3ad5242f7347a85ed4a`, 2026-11-03 22:54 UTC.

Pela regra do repositório (`algo_gate.prereg_sha`, sem as quebras de linha finais), o sha256 é `05588b202f730f43647d4b616e1e5e7e50b860755e5872639b8e06aaa01611a6`, o mesmo no commit `7659f2f` e neste. O sha `37a4df2c…` acima é o da mesma seção com as duas quebras de linha finais. A diferença é só de convenção, verificada em 2026-11-04.

**Desvios (antes do disparo, sem nenhum dado):** a frase do pré-registro sobre o 429 descreve só o laço externo. O código real tem dois laços:

- `ne_solar_points.fetch` faz até 4 tentativas por par, com 70 s entre elas;
- dentro de cada uma, `open_meteo._get_json` faz até 3 tentativas por requisição.

Uma nova tentativa de um par pede de novo os anos que ele já tinha baixado, e esse gasto não entra em `cost.calls`. Por isso o custo do manifesto conta só os pares completos (`cost_note`) e é um limite inferior. Janela do disparo: 09:30 a 11:59 BRT (`fetch-solar-points.yml`). Nenhuma escolha do estudo mudou.

**Desvio (2026-11-04, antes de ler qualquer dado novo e antes de rodar qualquer braço):** a linha "Definição padrão" cita "a mesma de `ne_per_nwp.md`", que pontua só as horas de dia, e também "todas as horas". As duas leituras são calculadas e reportadas (`standard` nas horas de dia, `standard_all_hours` nas 24 h dos dias pontuados). Nenhuma das duas entra no portão.

**Desvio (2026-11-04, nenhum dado chegou):** o disparo do Actions (run 41829973497, 09:31 BRT, código `e854f7c`) passou na sonda (as 6 colunas vieram em todos os 3 modelos) e completou 20 dos 36 pares (os 12 do GFS e 8 do IFS) antes do limite de 40 min do job. O servidor levou em média 31 s por requisição, entre 0,1 e 77 s, e houve um JSON vazio e um timeout de handshake no `sp03` do IFS, que a nova tentativa resolveu. Não houve nenhum 429. Como os dados ficam numa pasta temporária até o fim, nada foi gravado nem commitado. Cota gasta, pela fórmula publicada: cerca de 1 400 a 1 500 chamadas ponderadas, no IP do runner. A correção, só de execução, sobe o limite para 120 min e estreita a janela de disparo para 09:30–10:29 BRT. Variáveis, pontos, período e o resto do estudo não mudam. Um novo disparo depende do OK do usuário.

Pendente (depois do disparo, da conferência do manifesto e da avaliação offline).
