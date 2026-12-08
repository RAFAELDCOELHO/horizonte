# Torneio B: pós-processamento estatístico, calibração adaptativa e modelos hierárquicos contra o D+1 de produção das eólicas

Data: 2026-10-14. Usinas: Cacimbas (86,1 MW) e Malhadinha (23,1 MW), CE.
Script: `scripts/experiments/sota_b.py` (testes: `tests/experiments/test_sota_b.py`). Log de todas as variantes: `docs/results/sota_tournament_b_log.md` (bruto em `data/processed/sota_b/log.jsonl`). Teste final: `docs/results/sota_tournament_b_final.json` e correção do bloco de ACI em `docs/results/sota_tournament_b_final_post.json`.

## Resumo

Referência: produção atual (LightGBM regularizado de 4 folhas com parada antecipada, correção de viés por hora de 14 dias x 0,5, calibrador conformal ACI), reproduzida dentro do script com **diferença máxima de q50 igual a 0** contra o log (validação e teste final, as duas usinas, os três quantis).

| candidato | resultado | veredito |
|---|---|---|
| 1. EMOS/NGR (normal censurada ou truncada, curva de potência isotônica por NWP) | Sozinho perde na validação (melhor forma: −0,58 % [−3,47; +1,67]); sem harmônicas da hora perde 5 a 6 %. **Misturado 50/50 (por quantil) ao LightGBM de produção vence**: validação +1,28 % [+0,14; +2,36], teste final ganho de RMSE do q50 de **+0,204 MW em Cacimbas (+1,1 %, IC 95 % +0,128 a +0,284)** e **+0,063 MW em Malhadinha (+1,3 %, +0,036 a +0,091)**, pinball não pior, cobertura 0,804 / 0,806 | **VENCE a regra declarada** (a mistura, não o EMOS isolado); ganho pequeno, ver ressalvas |
| 2. Híbrido curva de potência + LightGBM no resíduo | Melhor variante +0,20 % [−1,31; +1,55] na validação; as físicas pioram 0,2 a 5 %. No decil superior de vento previsto fica pior que a produção (24,92 contra 24,40 MW em Cacimbas), então a hipótese de robustez em vento extremo não se sustenta | **PERDE** (não foi ao teste) |
| 3. Calibração adaptativa (ACI γ, AgACI, conformal PID) | A produção já é ACI γ=0,005. Na validação 4 de 14 variantes passam a regra; no teste final os dois finalistas (`aci_g0.02`, `pid_p0.05`) reduzem o desvio da cobertura móvel em 0,25 a 0,9 pp, mas o IC desse ganho inclui o zero, o interval score piora 0,6 a 0,8 % com significância em Cacimbas (e em Malhadinha para o PID) e o PID cai para cobertura 0,794 / 0,789 | **PERDE** (empate prático com a produção) |
| 4. Modelo agrupado das duas usinas | Validação: −0,16 % [−1,11; +0,87], empate; features da usina (capacidade, id, posição) não mudam nada. **Usina nova**: com 3 meses próprios + o histórico da outra, Malhadinha vai de 5,160 para 4,932 MW (+4,4 % [+2,1; +7,3]), igual ao modelo com histórico completo (4,946); Cacimbas de 19,040 para 18,612 (+2,2 % [+0,4; +4,0]) | **PERDE como substituto da produção; útil para onboarding de usina com pouco dado** |

Ressalvas que importam (detalhe nas seções 5 e 7): o ganho da mistura em Cacimbas está todo em 2025 (+0,350 MW; 2026: −0,010 MW), padrão igual ao da promoção anterior; o teste 2025-26 já foi consultado uma vez; o ganho de 1 % é do tamanho do ruído de seleção da validação de 2024 (mas se manteve no teste e sobrevive a Bonferroni m=2 e ao IC 99 %).

## 1. Protocolo

Herdado de `scripts/experiments/advanced_d1.py` e declarado no log (`declare`) antes de rodar qualquer candidato.

- **Seleção** só nos alvos de validação 2024-03-06..2024-12-31, walk-forward idêntico ao de produção (refit mensal; treino só com alvos até D-1 23:00 do primeiro dia do mês; janela expansiva desde 2024-03-01). Avaliados os dias de emissão 2024-06-01..2024-12-29 (abril e maio aquecem o calibrador). Nenhum dado de 2025 em diante é lido antes do estágio `final`.
- **Cadeia comum**: todo candidato que substitui o modelo-base passa pela MESMA correção de viés (`recent_bias_correct`, hora, k=14, beta=0,5) e pelo MESMO calibrador conformal (`mondrian_median_aci`). A comparação é cadeia contra cadeia. Sem o viés (modelo cru contra modelo cru) os resultados também estão no log.
- **Elegível** (regra de `advanced_d1`): ganho de RMSE > 0 nas duas usinas, IC 99 % do ganho agregado (blocos de 7 dias, 1000 sorteios) inteiro > 0 e pinball agregado não pior.
- **Finalistas**: no máximo 2 candidatos de modelo elegíveis (ACI à parte, critério próprio), Bonferroni 1−0,05/m no IC final. **Vitória por usina**: IC do ganho de RMSE do q50 > 0, pinball bruto não pior (limite superior do IC ≥ 0), cobertura calibrada em (0,75; 0,85).
- **Critério do ACI**: média de |cobertura móvel de 30 dias − 0,80| menor nas duas usinas e interval score (Winkler, 80 %) sem piora significativa (IC 95 % em blocos de 7 dias da variação relativa).
- **Teste final**: 2025-01-01..2026-10-12 (647 dias, 15.438 horas por usina), refit mensal desde 2024-10, calibrador de produção, bootstrap pareado em blocos de dias (2000 sorteios, semente 0).

Desvios e esclarecimentos (todos também no log):

1. **O EMOS é ajustado no espaço da potência, não do vento.** Não existe vento observado no sítio (o ONS publica só geração), então "calibrar o vento antes de converter" não é identificável. Cada NWP é convertido por uma curva de potência isotônica (validação cruzada em 5 blocos de tempo no treino, para a segunda etapa não ver uma curva ajustada em amostra) e o NGR (média linear dos três valores convertidos; variância = exp(a + harmônicas) + exp(d)·spread²) é ajustado por CRPS mínimo em forma fechada, verificada contra integração numérica nos testes. Formas: a (média dos 3), b (um peso por NWP), c (b + harmônicas da hora na média e na variância), d (c + média x harmônicas).
2. **Um finalista por família** (regra embutida em `stage_select` depois de ver que as quatro misturas eram elegíveis e antes de rodar o teste; só foi registrada como nota no log depois dele): com uma única família elegível não teve efeito, e só uma mistura foi ao teste.
3. **Bug no bloco de ACI do teste final, corrigido sem reselecionar.** A primeira execução do estágio `final` avaliou os dois finalistas de calibração sobre um período que ainda incluía o aquecimento (2024-10..12; o `start` era argumento padrão avaliado na definição). Percebi pelos intervalos ilimitados no aquecimento da própria produção (interval score infinito). Os finalistas já estavam gravados em `selected.json`; só a avaliação foi refeita (`--stage final_post`) com o período certo, e o bloco de modelo (que usa `start` explícito) não foi afetado. O bloco `aci` de `sota_tournament_b_final.json` é inválido; vale `sota_tournament_b_final_post.json`.
4. Os NWP são lidos só dos parquets em cache (`cache_only_nwp`), sem rede: o carregador padrão rebaixa o ano corrente e a API limita o ritmo.

## 2. Validação de 2024: todos os candidatos de modelo

Cadeia de produção = LightGBM regularizado + viés (hora, 14 d, 0,5): RMSE 19,113 / 4,712 MW (Cacimbas / Malhadinha). Ganhos relativos agregados, IC 99 % por blocos de 7 dias; `topo 10 %` = RMSE do q50 nas horas com vento previsto médio no decil superior (candidato v produção, Cacimbas / Malhadinha). Linhas completas, também sem o viés: `docs/results/sota_tournament_b_log.md`.

| id | descrição | RMSE caci / malh | ganho RMSE [IC 99 %] | ganho pinball | por usina | topo 10 % | elegível |
|---|---|---|---|---|---|---|---|
| emos_cn_a_iso | EMOS/NGR censored normal, form a, isotonic power curve per NWP | 19,731 / 5,027 | -4,97 % [-8,32; -2,26] | -8,55 % | -3,2 / -6,7 | 25,02 v 24,40 / 6,03 v 5,90 | não |
| emos_cn_b_iso | EMOS/NGR censored normal, form b, isotonic power curve per NWP | 19,651 / 5,113 | -5,67 % [-9,04; -2,59] | -7,77 % | -2,8 / -8,5 | 24,53 v 24,40 / 6,14 v 5,90 | não |
| emos_cn_c_iso | EMOS/NGR censored normal, form c, isotonic power curve per NWP | 19,087 / 4,813 | -1,01 % [-3,69; +1,30] | -1,57 % | +0,1 / -2,1 | 24,17 v 24,40 / 5,75 v 5,90 | não |
| emos_tn_a_iso | EMOS/NGR truncated normal, form a, isotonic power curve per NWP | 19,920 / 5,076 | -5,98 % [-10,19; -2,83] | -8,11 % | -4,2 / -7,7 | 25,85 v 24,40 / 6,21 v 5,90 | não |
| emos_tn_b_iso | EMOS/NGR truncated normal, form b, isotonic power curve per NWP | 19,854 / 5,127 | -6,34 % [-10,12; -2,92] | -7,57 % | -3,9 / -8,8 | 25,17 v 24,40 / 6,16 v 5,90 | não |
| emos_tn_c_iso | EMOS/NGR truncated normal, form c, isotonic power curve per NWP | 19,212 / 4,781 | -0,99 % [-4,05; +1,49] | -1,13 % | -0,5 / -1,5 | 25,05 v 24,40 / 5,75 v 5,90 | não |
| emos_cn_b_phys | EMOS/NGR censored normal, form b, generic cubic turbine curve per NWP | 20,430 / 5,351 | -10,24 % [-14,59; -5,66] | -14,35 % | -6,9 / -13,6 | 26,74 v 24,40 / 6,84 v 5,90 | não |
| hyb_iso_off_feat | isotonic power curve of the mean wind; LightGBM on the residual + curv | 19,258 / 4,657 | +0,20 % [-1,31; +1,55] | -0,77 % | -0,8 / +1,2 | 24,92 v 24,40 / 5,95 v 5,90 | não |
| hyb_iso_off | isotonic power curve of the mean wind; LightGBM on the residual | 19,207 / 4,698 | -0,11 % [-1,72; +1,30] | -0,93 % | -0,5 / +0,3 | 24,80 v 24,40 / 6,03 v 5,90 | não |
| hyb_iso_feat | isotonic power curve of the mean wind; LightGBM on the target + curve  | 19,233 / 4,735 | -0,56 % [-1,12; +0,00] | -0,46 % | -0,6 / -0,5 | 24,57 v 24,40 / 5,97 v 5,90 | não |
| hyb_phys_off_feat | cubic physical power curve of the mean wind; LightGBM on the residual  | 19,700 / 4,901 | -3,54 % [-6,96; -1,11] | -2,62 % | -3,1 / -4,0 | 25,00 v 24,40 / 6,02 v 5,90 | não |
| hyb_phys_off | cubic physical power curve of the mean wind; LightGBM on the residual | 20,110 / 4,969 | -5,34 % [-8,78; -2,76] | -5,40 % | -5,2 / -5,5 | 25,16 v 24,40 / 5,99 v 5,90 | não |
| hyb_phys_feat | cubic physical power curve of the mean wind; LightGBM on the target +  | 19,156 / 4,715 | -0,15 % [-0,58; +0,21] | -0,20 % | -0,2 / -0,1 | 24,54 v 24,40 / 5,86 v 5,90 | não |
| emos_cn_d_iso | EMOS/NGR censored normal, form d, isotonic power curve per NWP | 18,994 / 4,796 | -0,58 % [-3,47; +1,67] | -0,64 % | +0,6 / -1,8 | 24,35 v 24,40 / 5,72 v 5,90 | não |
| blend_cn_c_iso_w0.25 | quantile average: 0,75 production LightGBM + 0,25 emos_cn_c_iso | 18,955 / 4,662 | +0,94 % [+0,45; +1,44] | +1,70 % | +0,8 / +1,1 | 24,17 v 24,40 / 5,76 v 5,90 | **sim** |
| blend_cn_c_iso_w0.5 | quantile average: 0,5 production LightGBM + 0,5 emos_cn_c_iso | 18,898 / 4,661 | +1,09 % [+0,03; +2,14] | +1,80 % | +1,1 / +1,1 | 24,05 v 24,40 / 5,68 v 5,90 | **sim** |
| blend_cn_d_iso_w0.25 | quantile average: 0,75 production LightGBM + 0,25 emos_cn_d_iso | 18,935 / 4,659 | +1,02 % [+0,48; +1,56] | +1,83 % | +0,9 / +1,1 | 24,20 v 24,40 / 5,75 v 5,90 | **sim** |
| blend_cn_d_iso_w0.5 | quantile average: 0,5 production LightGBM + 0,5 emos_cn_d_iso | 18,855 / 4,655 | +1,28 % [+0,14; +2,36] | +2,21 % | +1,3 / +1,2 | 24,13 v 24,40 / 5,67 v 5,90 | **sim** |
| pool_pf | one LightGBM for both plants, production recipe, with plant features ( | 19,009 / 4,752 | -0,16 % [-1,11; +0,87] | -0,44 % | +0,5 / -0,9 | 24,28 v 24,40 / 5,98 v 5,90 | não |
| pool_nopf | one LightGBM for both plants, production recipe, no plant features | 19,027 / 4,755 | -0,23 % [-1,24; +0,82] | -0,83 % | +0,4 / -0,9 | 24,26 v 24,40 / 6,00 v 5,90 | não |

### Candidato 3: calibradores online (validação)

Sobre os mesmos quantis da produção (o q50 não muda). MAD = média de |cobertura móvel de 30 dias − 0,80|, em pontos percentuais; IS = interval score (Winkler) do intervalo de 80 %, variação relativa sobre a produção (ACI γ=0,005, 60 escores por hora). `inf`: o calibrador emitiu intervalos ilimitados.

| calibrador | MAD caci (prod 2,08) | MAD malh (prod 3,54) | cobertura caci / malh | IS caci / malh | vitória (regra) |
|---|---|---|---|---|---|
| static | 2,04 | 3,80 | 0,810 / 0,828 | -0,19 % / -0,16 % | não |
| aci_g0.01 | 1,97 | 2,97 | 0,814 / 0,815 | +0,01 % / -0,02 % | sim |
| aci_g0.002 | 2,31 | 4,01 | 0,817 / 0,831 | -0,09 % / -0,03 % | não |
| aci_g0.02 | 1,62 | 2,55 | 0,811 / 0,810 | +0,28 % / +0,26 % | sim |
| aci_g0.05 | 1,29 | 2,39 | 0,807 / 0,809 | inf / inf | não |
| aci_w30 | 1,99 | 2,37 | 0,817 / 0,823 | +1,32 % / +1,18 % | não |
| aci_w120 | 2,90 | 3,81 | 0,816 / 0,829 | +2,42 % / -0,29 % | não |
| agaci | 2,58 | 3,80 | 0,824 / 0,830 | -0,09 % / -0,03 % | não |
| pid_p0.02 | 1,78 | 3,54 | 0,808 / 0,811 | -0,08 % / -0,02 % | sim |
| pid_p0.05 | 1,55 | 3,25 | 0,807 / 0,803 | +0,22 % / +0,48 % | sim |
| pid_p0.1 | 1,46 | 3,11 | 0,806 / 0,800 | +0,64 % / +1,01 % | não |
| pid_p0.2 | 1,91 | 2,66 | 0,803 / 0,799 | +1,51 % / +1,78 % | não |
| pid_pi0.5 | 1,47 | 2,27 | 0,804 / 0,804 | +1,87 % / +1,51 % | não |
| pid_pi1.0 | 1,53 | 2,08 | 0,799 / 0,800 | +6,10 % / +5,00 % | não |

## 3. Teste final do finalista de modelo

Finalista: `blend_cn_d_iso_w0.5` (a mistura 50 % LightGBM de produção + 50 % EMOS/NGR normal censurada, forma d, curva de potência isotônica por NWP). Teste 2025-01-01..2026-10-12, 647 dias, 15.438 horas por usina. Um finalista, então Bonferroni com m=1 (IC 95 %); a tabela de robustez abaixo dá 97,5 % (m=2) e 99 %. A referência reproduz a produção: q50 idêntico (diferença máxima 0) e RMSE 18,007 / 5,014.

| | Cacimbas produção | Cacimbas mistura | Malhadinha produção | Malhadinha mistura |
|---|---|---|---|---|
| RMSE q50 (MW) | 18,007 | 17,802 | 5,014 | 4,951 |
| skill vs persistência | 0,307 | 0,314 | 0,284 | 0,293 |
| pinball bruto médio | 4,327 | 4,260 | 1,192 | 1,188 |
| CRPS (MW) | 8,019 | 7,908 | 2,211 | 2,205 |
| cobertura 80 % calibrada | 0,804 | 0,804 | 0,804 | 0,806 |
| cobertura 80 % bruta | 0,775 | 0,812 | 0,770 | 0,821 |
| largura do intervalo (MW) | 44,67 | 44,78 | 12,08 | 11,99 |
| interval score (MW) | 60,19 | 59,74 | 16,62 | 16,40 |
| ganho de RMSE, IC 95 % (MW) | | +0,204 (+0,128; +0,284), +1,1 % | | +0,063 (+0,036; +0,091), +1,3 % |
| ganho de pinball, IC 95 % | | +0,067 (+0,046; +0,090) | | +0,004 (-0,003; +0,012) |
| ganho de RMSE 2025 / 2026 (MW) | | +0,350 / -0,010 | | +0,068 / +0,055 |
| decil superior de vento previsto: RMSE (MW), n | 21,267 | 20,730 (n=1483) | 4,976 | 4,908 (n=1215) |
| decil superior: ganho de RMSE, IC 95 % (MW) | | +0,537 (+0,222; +0,862) | | +0,067 (-0,037; +0,172) |

Critério por usina: cacimbas: RMSE IC>0 sim, pinball não pior sim, cobertura em (0,75; 0,85) sim; malhadinha: RMSE IC>0 sim, pinball não pior sim, cobertura em (0,75; 0,85) sim. **Veredito: VENCE nas duas usinas.**

Robustez do IC do ganho de RMSE (MW): cacimbas 95 %: (+0,128; +0,284), 97,5 %: (+0,117; +0,299), 99 %: (+0,104; +0,314); malhadinha 95 %: (+0,036; +0,091), 97,5 %: (+0,031; +0,095), 99 %: (+0,029; +0,105).

### Candidato 3 no teste final (critério próprio)

Finalistas de calibração (escolhidos na validação, `selected.json`): `aci_g0.02`, `pid_p0.05`. IC a 97,5 % (m=2). MAD sobre as janelas móveis de 30 dias de 2025-01-30 a 2026-10-12 (618 janelas por usina).

| calibrador | usina | MAD cand / prod (pp) | ganho MAD [IC] (pp) | cobertura cand / prod | largura cand / prod (MW) | variação do IS [IC] | vitória |
|---|---|---|---|---|---|---|---|
| aci_g0.02 | cacimbas | 3,38 / 3,73 | +0,35 [-0,14; +0,72] | 0,801 / 0,804 | 44,76 / 44,67 | +0,60 % [+0,23; +0,98] | não |
| aci_g0.02 | malhadinha | 4,05 / 4,95 | +0,91 [-0,00; +1,59] | 0,802 / 0,804 | 12,11 / 12,08 | +0,03 % [-0,68; +0,72] | sim |
| pid_p0.05 | cacimbas | 3,48 / 3,73 | +0,25 [-0,21; +0,56] | 0,794 / 0,804 | 44,17 / 44,67 | +0,74 % [+0,35; +1,18] | não |
| pid_p0.05 | malhadinha | 4,42 / 4,95 | +0,53 [-0,26; +1,30] | 0,789 / 0,804 | 11,84 / 12,08 | +0,82 % [+0,34; +1,32] | não |

## 4. Usina nova: pouco histórico próprio + o histórico completo da outra

Desenho: a usina-alvo mantém só os últimos N meses de histórico próprio (N=3 e 6; alvos até D-1 23:00 do refit mensal) e a outra usina entra com todo o histórico até o mesmo corte; mesma receita de produção (4 folhas, parada antecipada, viés 14 d). Variantes: `tonly` (só os N meses da usina-alvo), `pool_pf` (agrupado com capacidade, lat, lon e id), `pool_nopf` (agrupado sem features da usina), `pool_pf_w3` (linhas da alvo triplicadas) e `zeroshot` (só a outra usina, sem dado próprio). `full_history` = a produção com todo o histórico da alvo (referência do que se tem depois de 2,5 anos). Janela avaliada: a partir do primeiro mês com N meses completos (2024-07 para N=3, 2024-10 para N=6) até 2026-10-12, e o recorte só de 2024. **Estudo descritivo, nada foi ajustado nele, mas o período avaliado inclui 2025-26.** RMSE da cadeia com viés (MW); ganho sobre `tonly` com IC 95 % em blocos de 7 dias.

| usina | N | variante | RMSE todo o período | ganho vs tonly [IC 95 %] | RMSE só 2024 | ganho 2024 [IC 95 %] | skill |
|---|---|---|---|---|---|---|---|
| cacimbas | 3 | tonly | 19,040 | — | 19,625 | — | 0,281 |
| cacimbas | 3 | pool_pf | 18,612 | +2,2 % [+0,4; +4,0] | 19,112 | +2,6 % [+1,0; +4,1] | 0,297 |
| cacimbas | 3 | pool_nopf | 18,607 | +2,3 % [+0,4; +4,1] | 19,087 | +2,7 % [+0,9; +4,6] | 0,297 |
| cacimbas | 3 | pool_pf_w3 | 18,575 | +2,4 % [+0,8; +4,0] | 19,288 | +1,7 % [-0,5; +4,0] | 0,298 |
| cacimbas | 3 | zeroshot | 18,822 | +1,1 % [-0,8; +3,0] | 19,209 | +2,1 % [+0,4; +3,9] | 0,289 |
| cacimbas | 3 | full_history | 18,241 | +4,2 % [+2,5; +5,9] | 19,039 | +3,0 % [+1,4; +4,8] | 0,311 |
| cacimbas | 6 | tonly | 18,354 | — | 16,935 | — | 0,292 |
| cacimbas | 6 | pool_pf | 18,256 | +0,5 % [-1,2; +2,3] | 16,480 | +2,7 % [-0,6; +5,8] | 0,296 |
| cacimbas | 6 | pool_nopf | 18,254 | +0,5 % [-1,2; +2,3] | 16,471 | +2,7 % [-0,7; +6,1] | 0,296 |
| cacimbas | 6 | pool_pf_w3 | 18,179 | +1,0 % [-0,5; +2,4] | 16,526 | +2,4 % [+0,1; +4,6] | 0,299 |
| cacimbas | 6 | zeroshot | 18,487 | -0,7 % [-2,8; +1,2] | 16,848 | +0,5 % [-2,9; +4,0] | 0,287 |
| cacimbas | 6 | full_history | 17,838 | +2,8 % [+1,2; +4,4] | 16,608 | +1,9 % [-0,7; +4,6] | 0,312 |
| malhadinha | 3 | tonly | 5,160 | — | 4,754 | — | 0,262 |
| malhadinha | 3 | pool_pf | 4,932 | +4,4 % [+2,1; +7,3] | 4,738 | +0,4 % [-1,4; +2,3] | 0,295 |
| malhadinha | 3 | pool_nopf | 4,933 | +4,4 % [+1,9; +7,4] | 4,748 | +0,1 % [-1,9; +2,2] | 0,295 |
| malhadinha | 3 | pool_pf_w3 | 4,969 | +3,7 % [+1,4; +6,3] | 4,738 | +0,3 % [-1,6; +2,2] | 0,290 |
| malhadinha | 3 | zeroshot | 5,040 | +2,3 % [-0,7; +5,6] | 4,994 | -5,0 % [-7,7; -2,3] | 0,280 |
| malhadinha | 3 | full_history | 4,946 | +4,1 % [+1,6; +7,0] | 4,703 | +1,1 % [-0,3; +2,7] | 0,293 |
| malhadinha | 6 | tonly | 5,159 | — | 4,701 | — | 0,260 |
| malhadinha | 6 | pool_pf | 4,940 | +4,2 % [+2,0; +7,1] | 4,636 | +1,4 % [-1,1; +4,2] | 0,292 |
| malhadinha | 6 | pool_nopf | 4,938 | +4,3 % [+2,0; +7,1] | 4,632 | +1,5 % [-0,9; +4,2] | 0,292 |
| malhadinha | 6 | pool_pf_w3 | 5,009 | +2,9 % [+0,7; +5,7] | 4,648 | +1,1 % [-0,8; +3,3] | 0,282 |
| malhadinha | 6 | zeroshot | 5,040 | +2,3 % [-0,5; +5,5] | 4,946 | -5,2 % [-10,6; -0,4] | 0,277 |
| malhadinha | 6 | full_history | 4,967 | +3,7 % [+1,1; +6,7] | 4,629 | +1,5 % [-0,7; +4,1] | 0,288 |

## 5. Vereditos por candidato

**1. EMOS/NGR.** Sozinho não bate a produção: um modelo de 14 parâmetros com harmônicas da hora (forma d, normal censurada) fica a −0,58 % [−3,47; +1,67] do LightGBM com 30 features, e sem as harmônicas fica 5 a 6 % pior (o vento previsto isolado não carrega o ciclo diurno do erro). A normal censurada em [0, 1] é melhor que a truncada em 0 nas formas a e b e empata na c; a curva cúbica genérica piora a forma b de −5,7 % para −10,2 % em relação à isotônica. O valor do EMOS está em ser um modelo de outra família: a média por quantil com o LightGBM (pesos 0,25 e 0,5, formas c e d) dá +0,94 % a +1,28 % na validação (4 de 4 misturas elegíveis) e se confirma no teste. O que a mistura traz: o decil superior de vento melhora mais que o resto em Cacimbas (+0,537 MW [+0,222; +0,862] contra +0,204 geral) e fica neutro em Malhadinha (+0,067 [−0,037; +0,172]). **Veredito: vence pela regra, com ganho de 1 a 1,3 %.** Ressalvas: (a) em 2026 o ganho de Cacimbas é −0,010 MW (o de Malhadinha se mantém: +0,055); (b) o pinball de Malhadinha melhora só +0,004 [−0,003; +0,012], ou seja, empata; (c) o ganho de RMSE sobrevive a Bonferroni m=2 e a IC 99 % (tabela da seção 3), mas o período de teste é o mesmo que a promoção anterior já consultou.

**2. Híbrido físico + ML.** Perde. A curva de potência como feature (`hyb_iso_feat`, `hyb_phys_feat`) é neutra (−0,56 %, −0,15 %), como offset do resíduo com a curva também como feature (`hyb_iso_off_feat`) dá +0,20 % [−1,31; +1,55] (não elegível) e as curvas físicas como offset pioram 3,5 a 5,3 %. A hipótese de robustez em vento fora da distribuição não se sustenta: no decil superior de vento previsto todas as variantes ficam piores que a produção em Cacimbas (24,54 a 25,16 contra 24,40 MW; a melhor é `hyb_phys_feat`) e 5 de 6 em Malhadinha (5,95 a 6,03 contra 5,90 MW; `hyb_phys_feat` dá 5,86, dentro do ruído). O LightGBM já aprende a curva de potência; um offset isotônico só adiciona a variância de ajustá-la.

**3. ACI e variantes.** Perde (empate prático). A produção já é ACI com γ=0,005; na validação o desvio absoluto médio da cobertura móvel de 30 dias é 2,08 pp (Cacimbas) e 3,54 pp (Malhadinha) e γ=0,02 o reduz para 1,62 e 2,55 (também `aci_g0.01`, `pid_p0.02`, `pid_p0.05` passam a regra). γ=0,05 reduz mais (1,29 / 2,39) mas emite intervalos ilimitados (alfa de ACI ≤ 0 no calibrador de produção), então é inutilizável sem uma trava. O AgACI (EWA no lugar do BOA) não melhora: converge para especialistas largos (cobertura 0,824 / 0,830, MAD 2,58 / 3,80). No teste final, `aci_g0.02`: MAD de 3,73 para 3,38 pp (Cacimbas) e de 4,95 para 4,05 (Malhadinha), mas o IC do ganho inclui o zero em Cacimbas (−0,14 a +0,72) e raspa o zero em Malhadinha (−0,00 a +1,59, IC 97,5 %), e o interval score piora +0,60 % [+0,23; +0,98] em Cacimbas. O PID piora o interval score nas duas usinas (+0,74 % e +0,82 %, significativos) e tira a cobertura de 0,804 para 0,794 / 0,789. A cobertura móvel da produção em 2025-26 oscila mais que na validação (MAD 3,7 e 5,0 pp), mas nenhuma das variantes testadas resolve isso de forma que o IC separe do zero.

**4. Modelo agrupado.** Perde como substituto: −0,16 % [−1,11; +0,87] na validação (+0,5 em Cacimbas, −0,9 em Malhadinha), e as features da usina (capacidade, lat, lon, id) não mudam nada (−0,23 sem elas). Para usina nova a conclusão é outra (seção 4): com 3 meses próprios o agrupado ganha +2,2 % (Cacimbas) e +4,4 % (Malhadinha) sobre o modelo só da usina, e em Malhadinha iguala o modelo com todo o histórico; com 6 meses o ganho em Cacimbas some (+0,5 % [−1,2; +2,3]) e em Malhadinha fica (+4,2 %). Sem nenhum dado próprio (`zeroshot`) o resultado é igual ao de ter 3 a 6 meses em Cacimbas (−0,7 a +1,1 %) e pior em Malhadinha em 2024 (−5 %). Triplicar as linhas da alvo não ajuda. Limites: são duas usinas irmãs a ~10 km, no mesmo complexo e regime de vento; a transferência entre sítios de climas diferentes não foi testada; e a "escala" (máximo móvel de 365 dias) de uma usina realmente nova teria de vir da capacidade instalada.

## 6. Plano de promoção do vencedor (mistura 50/50 LightGBM de produção + EMOS/NGR forma d)

Nada abaixo foi implementado (fora do escopo; `src/`, `scripts/` fora de `experiments/`, `.github/` e `data/operational/` intactos). Decisão de promover é do Tier 1: o ganho é +0,2 MW sobre 18,0 MW em Cacimbas e +0,06 MW sobre 5,0 MW em Malhadinha.

- **Arquivos**:
  - `src/models/emos.py` (novo): `EmosQuantileModel` com `fit(frame)`, `predict(frame)`, `save`/`load` no mesmo padrão gzip-JSON de `D1QuantileModel`. Portar de `sota_b.py` as peças `Emos`, `emos_design`, `oof_curve`, `crps_censored_normal`; a curva isotônica vira os nós (`X_thresholds_`, `y_thresholds_`).
  - `src/models/d1.py`: `blend_quantiles(a, b, w)` (média por quantil, ordenada, cortada em [0, capacidade]).
  - `scripts/plants_d1.py`: `recipe(plant)` ganha `{"blend": {"model": "emos_cn_d_iso", "w": 0,5}}` para `tech == "eol"`; `fit_plant_model` ajusta os dois; `plant_walk_forward` devolve os quantis crus **já misturados** (a correção de viés e o calibrador vêm depois, como no teste); `refit` grava o artefato extra e `meta["blend"]`.
  - `scripts/forecast_plants.py`: carrega o artefato do EMOS, mistura os quantis crus do LightGBM e do EMOS e só então chama `apply_bias`.
  - `data/operational/plants/raw_q50_<id>.parquet` (histórico de mediana não corrigida que alimenta o viés): **tem de ser regerado com a mediana misturada** a partir do walk-forward novo, senão a correção de viés compara o realizado com um q50 de outro modelo. O mesmo vale para `calib_seed_<id>.parquet` e `backtest.json`.
  - Testes: `tests/models/test_emos.py` (novo) e extensão de `tests/scripts/test_plants_d1_wind.py`.
- **Artefato**: `data/operational/models/plants/<id>_emos.json.gz` (+ cópia por sha em `archive/`), medido em ~10 KB por usina (88 + 122 + 78 nós de curva em Cacimbas e 75 + 115 + 72 em Malhadinha, mais o vetor de parâmetros). Meta: `trained_through`, forma, distribuição, sha256, nomes das colunas usadas (`nwp_wind_speed_100m`, `nwp_ifs_...`, `nwp_icon_...` do sítio e a hora).
- **Fallback**: se o artefato do EMOS não existir ou qualquer um dos três ventos vier ausente/NaN no dia, a emissão usa só o LightGBM (que é exatamente a produção atual), com WARNING e uma marca `model = lgb_only` no log; o gêmeo só-GFS (`<id>_gfs.json.gz`) continua só LightGBM. Remover o artefato `_emos` desfaz a promoção. Ponto fraco: no dia de fallback o `raw_q50` gravado é o do LightGBM, enquanto o histórico passa a ser da mistura (inconsistência de um dia na janela de viés de 14 dias, de efeito pequeno).
- **CPU no Actions** (medido aqui, um núcleo, treino de 22.343 linhas = refit de 2026-10): ajuste EMOS + predição 9,4 s em Cacimbas e 24,3 s em Malhadinha (LightGBM com parada antecipada: 3,0 e 3,4 s). Refit mensal: +34 s no total; emissão diária: +0,3 ms (3 interpolações e um quantil normal), irrelevante frente ao orçamento de ~5 min. **Risco real**: o walk-forward de 25 meses do backtest custa até ~14 min só do EMOS (25 x 33,7 s no tamanho de treino de hoje; os meses antigos são mais baratos) e hoje é recalculado como um todo; para caber no orçamento diário o cache do walk-forward tem de ser incremental por mês (só o mês novo é ajustado) ou o backtest passa a rodar mensalmente. O gradiente numérico do L-BFGS é o gargalo; gradiente analítico daria um fator 3 a 5, não feito. O estágio `final` deste torneio (2 usinas em paralelo, 25 refits cada, mais avaliações) levou 5 min 12 s de relógio.
- **Teste de skew**: não há fonte nova (o EMOS lê os mesmos três ventos de 100 m e a hora que já estão no quadro vivo), então o teste de rede `tests/data/test_train_serve_skew.py` não precisa ser estendido. Precisam existir, offline: (1) ida e volta `save`/`load` com quantis idênticos e sha; (2) entradas do EMOS no quadro vivo == quadro do backtest para um dia de emissão passado; (3) a mistura da emissão == a do walk-forward no replay de um dia; (4) alterar o realizado depois do corte não muda a emissão; (5) fallback com um vento NaN devolve exatamente a saída só-LightGBM e registra o WARNING.
- **Aceite**: `plants_d1.py --stage evaluate` deve reproduzir RMSE 17,802 / 4,951, skill 0,314 / 0,293, CRPS 7,908 / 2,205 e cobertura 0,804 / 0,806; manter por ~30 dias o `raw_q50` do LightGBM sozinho no log para comparar ao vivo (`score_realized`).

**Usina nova (não é promoção, é receita)**: para onboarding de uma usina com <6 meses, `plants_d1.py --plant <id>` poderia treinar o modelo agrupado (`pool_nopf`: mesma receita, linhas das duas usinas, sem features da usina) e trocar para o modelo só da usina quando houver ~6 meses próprios. Só vale entre usinas vizinhas; não validado entre climas diferentes.

## 7. Não verificado e limites

- A validação (7 meses do semestre ventoso) tem poder baixo: ±1 % é ruído (lição de `advanced_d1`). Foram comparados 20 modelos e 14 calibradores na validação; o IC 99 % e o teste final únicos para o finalista limitam o risco, mas o período 2025-26 foi consultado antes (promoção anterior) e aqui Bonferroni usa m=1 conforme o protocolo.
- Não se otimizou o EMOS (janela móvel, número de dobras da curva, distribuição gama, vento observado do ERA5 como pseudo-observação). Não se testou mistura com pesos além de 0,25 e 0,5 nem com outros modelos.
- AgACI usa EWA e não BOA; o PID é simplificado (tracker + integrador saturado por tanh, sem scorecaster aprendido).
- O estudo de usina nova cobre o período 2024-07..2026-10 (inclui o período de teste); é descritivo, nada foi ajustado nele.
- A reprodução com diferença 0 vale para o código e os caches de hoje; `scripts/operational_d1.py` está modificado por outra frente e é importado (`make_calibrator`, constantes); se mudar, rodar `--stage repro` antes de confiar.

## 8. Adendo (2026-11-03): por que a H29 não virou sombra

Registro de decisão, sem número novo: nada foi recalculado para este adendo; os números citados já estão nesta página e em `plants_boa.md`.

1. **O comparador da H29 deixou de ser a produção no mesmo dia.** A mistura venceu o LightGBM sozinho de 4 folhas (seção 3). Em 2026-10-14 a H25 (`sota_tournament_a.md`) promoveu a mistura fixa 0,2 LightGBM + 0,8 média(AE, N-HiTS, TFT) (commit `a79bd18`, o mesmo que trouxe esta página). Desde então, a "produção" da regra declarada não existe mais, e a mistura 50/50 com o EMOS **nunca foi medida contra a produção atual**.
2. **O ganho não se sustenta no ano corrente onde mais importa.** Contra o comparador antigo, o ganho de RMSE da Cacimbas veio todo de 2025 (+0,350 MW). Em 2026 foi −0,010 MW (seção 3). A Cacimbas é a usina prioritária.
3. **A única medição do EMOS contra a produção atual é negativa.** Na H77 (`plants_boa.md`, recorte 2026-01-01..2026-10-12), o `emos_cn_d_iso` portado, com |Δq| 0 contra o cache desta página, entrou como quinto especialista. A BOA (V) perde da produção: CRPS −0,74 % [−1,38; −0,32] na Cacimbas e −0,28 % [−1,30; +0,76] na Malhadinha. Os pesos fixos 1/5 (Vu, o EMOS com 20 %) também perdem: −0,56 % [−0,90; −0,21] e −0,89 % [−1,37; −0,41]. Nada disso testa 0,5 P + 0,5 EMOS, mas nenhuma combinação do EMOS com os membros atuais ganhou.
4. **A política não permite promovê-la a partir do que existe.** Pela "Política do período de desenvolvimento" (`hypothesis_ledger.md`, itens 1 e 6), só o placar prospectivo promove. Uma sombra nova só entra na família de Holm se vencer a incumbente equivalente, com IC > 0 em CRPS completo e RMSE do q50, num recorte fora da seleção. Não há esse número para a H29 contra a produção atual. O recorte de 2026 já foi visto na H77.

**Decisão: a H29 não vira sombra.** O veredito de 2026-10-14 continua como está (venceu o comparador da época).

**O que reabriria a questão:** uma hipótese nova, com outro nome e o próprio pré-registro: 0,5 × produção atual (0,2/0,8) + 0,5 × `emos_cn_d_iso`, por quantil, antes da correção de viés e do calibrador. Ela teria portão contra a produção atual e a Malhadinha como controle. Se medida no período de desenvolvimento, ficaria só descritiva (item 1 da política). Pelo resultado da H77, a expectativa é baixa. Não foi pré-registrada.
