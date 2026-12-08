# Viés da mediana (q50) da eólica do NE: causa-raiz e uma correção candidata

Estudo descritivo (2026-11-03), sem pré-registro, sem veredito, fora da família de promoção; nada em produção mudou.

Reproduzir (cerca de 30 s, só caches locais, sockets recusados):
`NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/ne_median_bias.py`
(teste: `tests/experiments/test_ne_median_bias.py`). Todo número abaixo sai da seção "Saída do script", que é a saída literal desse comando.

Dados:
* a D+1 de produção do `eval_report` (q50 servido = q0.5 cru recortado; P(y ≤ q50) 0,614 no dev, como `median_reliability.md`);
* o corte horário do ONS (`RESTRICAO_COFF_EOLICA`, conhecido até 2026-10-12 23:00);
* a capacidade ANEEL SIGA em degrau;
* o `prog`/`prev` do ONS (H61);
* a semente walk-forward de escala constante da H66 (`ne_scale_const`).

Dev = emissões de 2025-01-01 a 2026-10-11 (15 414 h, 646 dias); prospectivo = 18 dias com `y` (432 h, emissões de 13/10 a 02/11). IC 95 % por bootstrap de blocos móveis de 7 dias.

## Veredito

1. **O nível do viés é a normalização por `scale`; isso se confirma (H63/H66).**
   * A escala móvel (máximo de 365 dias da geração) soma à mediana, por definição P − S (produção menos a semente de escala constante):
     * 2025: **+641 MW [507; 792]**, para um viés total de +502 MW [264; 742];
     * 2026: **+511 MW [352; 659]**, para um viés total de +679 MW [450; 880].
   * P − S é positivo em 19 de 22 meses.
   * Sem ela (S), o viés médio é −140 MW em 2025 e +168 MW em 2026.
2. **A forma diurna é o corte, que o modelo espalha pelo dia.**
   * Com escala constante, o erro S − y é positivo de dia e negativo à noite:
     * 06–11 h: +569/+457 MW; 12–17 h: +240/+634 MW (2025/2026);
     * 00–05 h: −693/−390 MW; 18–23 h: −675/−23 MW.
   * Isso espelha o corte: 3,8 a 5,4 GW de dia contra 1,1 a 1,5 GW à noite.
   * A noite da produção parece calibrada (P(y ≤ q50) 0,48 a 0,62) só porque a escala (+538 a +747 MW à noite) compensa a subprevisão noturna de S. São dois erros que se anulam, não uma mediana boa.
3. **O crescimento de 2025 para 2026: inconclusivo quanto à causa, e não é o corte nem a escala.** Mesmos meses de alvo (jan–set), 2026 − 2025:
   * O viés da produção sobe **+175 MW [−220; +525]**, sem significância. P(y ≤ q50) sobe +0,074 [+0,002; +0,141], no limite.
   * Por baixo há dois movimentos opostos, ambos com IC fora de 0:
     * a contribuição da escala **cai** −353 MW [−558; −140], porque o máximo de 365 dias alcança a capacidade;
     * o viés do modelo de escala constante **sobe** +527 MW [+147; +858].
   * Essa subida não se atribui com os dados locais:
     * o corte médio sobe +297 MW [−319; +1114], sem significância;
     * o erro contra o potencial sobe +230 MW (S − T) [−737; +927], também sem significância;
     * ela aparece nos dois estados de corte ex ante: horas com corte em D−2, S − y 3 → 189 MW; sem corte em D−2, −414 → +111 MW;
     * a correção que usa o corte recente não vence o próprio placebo (item 5).
   * O `prog` do ONS se move no mesmo sentido (+245 MW [−39; +502]), mas sem significância.
   * Deriva do NWP contra o potencial: sem evidência (q50 − T −122 MW [−981; +497]).
4. **O "crescente" do prospectivo era ruído de 4 dias.** Com 18 dias, P(y ≤ q50) = 0,581 [0,491; 0,641] (era 0,771 em 4 dias), mas o viés continua: +760 MW [349; 1366], +6,5 % de y.
5. **A correção candidata C não passa a regra fixada antes de medir.** C é o corte recente separado do nível, `cut_split_correct`.
   * No holdout de 2026 contra a produção ela melhora o NMAE (+4,93 % [+1,96; +8,17]) e o RMSE (+4,34 % [+1,42; +7,28]), mas não o CRPS (+1,80 % [−0,45; +3,75]).
   * Contra o placebo Cp, CRPS +0,26 % [−2,63; +2,72]: o corte dos últimos 7 dias não acrescenta nada ao nível do mês.
   * Ela **perde** para as duas incumbentes: CRPS −0,87 % [−3,63; +1,51] contra `ne_bias`, −1,97 % [−4,41; −0,03] contra `ne_bias_hl`.
   * O β escolhido caiu na borda da grade (0,25): somar os dois termos separados acrescenta ruído.
   * **Não recomendo pré-registrar C.**
6. **O que já corrige, e por quê.**
   * `ne_bias` e `ne_bias_hl` tratam o sintoma: removem uma fração β (0,5; 0,75) do resíduo médio recente. Holdout 2026:
     * P(y ≤ q50) 0,579 e 0,540;
     * CRPS +2,65 % [+0,45; +4,56] e +3,69 % [+1,94; +5,50] contra a produção.
   * Não chegam a 0,50 porque encolhem (β < 1) e porque a escala inflada continua no modelo.
   * A sombra descritiva `ne_scale_hl` (H67, desde 2026-10-20) é a única que ataca a causa: escala constante mais a correção por célula. Ela tem P(y ≤ q50) 0,484 em 2026 (`ne_scale_hl.md`), mas fica dentro do ruído da `ne_bias_hl`.
   * **Recomendação:** nenhuma sombra nova; ler a `ne_scale_hl` contra a `ne_bias_hl` nos 90 dias prospectivos já previstos.

## Desenho da correção candidata (congelado antes de medir)

Texto fixado depois da decomposição (seção D) e **antes de calcular qualquer métrica da candidata**. A ideia nasceu da própria decomposição do período de desenvolvimento, então tem viés de seleção. O sha256 e a hora UTC estão logo abaixo da seção; não houve commit (a tarefa não podia commitar).

* **Identidade.** `q50 − y = (q50 − T) + corte`, com `T = y + corte`, o potencial do ONS (`RESTRICAO_COFF_EOLICA`, `ons_curtailment.load_hourly`). O primeiro termo é o erro contra o potencial; o segundo é o corte da hora-alvo.
* **Braço C (`cut_split_correct`).** O braço desloca q10, q50 e q90 por `−β · (a + ĉ)`, antes do conformal de produção (`shadow._frame`, `CALIBRATOR["eol"]`), que recalibra com os resíduos corrigidos. Os quantis são recortados em [0, 30 000 MW] e ordenados.
  * `a`: média de `q0.5 − y − corte` nos 60 dias de emissão D−62..D−3 (alvos D−61..D−2), agrupada no bloco de 6 h-alvo da linha. É o nível estável.
  * `ĉ`: média do corte na hora-alvo da linha nos 7 dias de emissão D−9..D−3 (alvos D−8..D−2). É o regime recente do corte.
  * A defasagem de 2 dias no alvo vale para os dois termos, porque não está medido se o arquivo mensal do ONS tem D−1 às 13:00. Termo sem dado vale 0.
  * Com janelas iguais, bloco de 1 h e defasagem 1, C é exatamente a `ne_bias` com k igual à janela (teste `tests/experiments/test_ne_median_bias.py`).
* **β.** É a única escolha com dados: na grade {0,25; 0,5; 0,75; 1,0}, o de menor RMSE do q50 nos dias de emissão de 2025 (empate vai para o menor), a regra da H60. Janelas (60 e 7 dias), bloco (6 h) e defasagem (2) foram fixados aqui, sem varredura.
* **Placebo Cp.** Mesmo β e mesmo `a`; o `ĉ` vem da janela 28 dias mais velha (dias de emissão D−37..D−31). Ele separa a informação do corte recente da do nível do mês.
* **Descritivo C1.** C com defasagem 1 (o corte de D−1). Não é o primário porque a pontualidade de D−1 não está medida.
* **Comparações.** C contra P (produção), contra B (`ne_bias`), contra H (`ne_bias_hl`) e contra Cp; C1 contra C.
  * Recortes: 2025, in-sample do β; holdout temporal 2026-01-01..2026-10-11, fora da seleção; dev total.
  * Métricas: NMAE em % da capacidade SIGA no alvo, RMSE do q50, CRPS completo (grade de 99 níveis alinhada ao entregue), P(y ≤ q50) e cobertura do intervalo de 80 % entregue.
  * IC 95 % por bootstrap de blocos móveis de 7 dias (1000 sorteios, semente 0).
* **Regra de leitura (descritiva, fixada aqui).**
  * "C promissora" só se, no holdout 2026: o limite inferior do ganho de CRPS e de NMAE contra P for > 0; o de CRPS contra Cp for > 0; a cobertura ficar em 0,80 ± 0,03; e \|P(y ≤ q50) − 0,5\| ≤ 0,05.
  * "C supera as incumbentes" só se, além disso, o limite inferior do ganho de CRPS e de RMSE contra B e contra H for > 0 (item 6 da política). Sem isso, "não supera as incumbentes", e o rascunho de pré-registro diz isso.

## Ordem dos fatos (UTC, 2026-11-03)

| passo | o quê |
|---|---|
| leitura | `median_reliability.md` (H62), `wind_bias_drift.md` (H63), `ne_bias_hl.md` (H60), `ne_scale_const.md` (H66), `ne_scale_hl.md` (H67), ledger (H81, H84, H96, H100, H107, H108, H111) |
| exploração | a decomposição da seção D, sem nenhuma correção calculada |
| código | `cut_split_correct` e os testes (oráculos: `recent_bias_correct` de produção com janelas iguais, um caso à mão e ponto-no-tempo; 2 mutantes vermelhos, a janela deslocada em 1 dia e o termo do corte removido) |
| congelamento | seção "Desenho da correção candidata", **16:59:29 UTC**, sha256 `d44a0ca23f5b0232622f591e8065be335848ae9544a5e1e4898e571f7907683e` (de "## Desenho da correção candidata" até antes do "## " seguinte, sem os brancos finais), antes de qualquer métrica de C, Cp ou C1. **Sem commit** (a tarefa não podia commitar): prova o conteúdo, não a ordem |
| avaliação | uma passada; depois dela só mudaram o tratamento de NaN do `prog` e do prospectivo na decomposição, a checagem da máquina (o braço P bate com o `eval_report` no dev, \|Δ\| 0; diverge só nas 196 linhas prospectivas, em que o `eval_report` lê o log servido) e duas colunas descritivas. A seção de avaliação saiu idêntica nas três execuções |

Reproduzir o sha256: `awk '/^## Desenho da correção candidata/{f=1;print;next} f&&/^## /{f=0} f' docs/results/ne_median_bias.md | perl -0pe 's/\s+\z//' | shasum -a 256`.

## D. Decomposição do viés (produção, servida)

Leitura das colunas:
* `viés` = média de q50 − y; positivo = previsão acima do realizado.
* `q50 − T` é o erro contra o potencial do ONS. A identidade `q50 − y = (q50 − T) + corte` vale linha a linha.
* `P − S` é o que a escala móvel soma à mediana: a produção menos a semente de escala constante da H66, mesmo walk-forward, mesmo dado, só a `scale` muda.

Tabelas completas (por ano, mês, hora, nível e estado de corte) na saída do script, seções D1 a D9.

### D2. Mesmos meses de alvo (jan–set), onde o crescimento se decompõe

| quantidade | jan–set 2025 | jan–set 2026 | 2026 − 2025, IC 95 % |
|---|---|---|---|
| P(y ≤ q50) | 0,583 | 0,657 | +0,074 [+0,002; +0,141] |
| viés q50 − y (MW) | 518 | 692 | +175 [−220; +525] |
|   = q50 − T, erro contra o potencial | −2063 | −2186 | −122 [−981; +497] |
|   + corte | 2581 | 2878 | +297 [−319; +1114] |
| P − S, o que a escala móvel soma | 845 | 492 | **−353 [−558; −140]** |
| S − y, escala constante | −327 | 200 | **+527 [+147; +858]** |
| viés do `prog` do ONS | −95 | 150 | +245 [−39; +502] |
| viés do `prev` do ONS | 973 | 1017 | +44 [−458; +541] |
| y realizado | 12 248 | 11 416 | −831 [−2001; +545] |
| capacidade SIGA | 31 345 | 32 496 | +1151 [+1046; +1257] |
| `scale` de produção | 22 192 | 22 907 | +716 [+681; +760] |

A capacidade cresce 3,7 % e a escala 3,2 %, enquanto o realizado cai 831 MW. O único termo com IC fora de 0 em cada lado é a escala, que **cai**: ela explica o nível, não o crescimento.

### Por recorte (dev; detalhes em D3 a D7)

* **Por mês (D3).**
  * Viés de −389 MW (abr/2025, P 0,444) a +1327 MW (jan/2025, P 0,706).
  * Os meses mais altos de 2026 são de maio a agosto: +852 a +1300 MW, P 0,657 a 0,761.
  * P − S > 0 em 19 de 22 meses; ele é negativo só em nov/2025, jan/2026 e mar/2026, quando a escala já tinha alcançado a capacidade.
* **Por hora (D4).**
  * 06–11 h: P 0,734/0,696, viés +1177/+940 MW (2025/2026).
  * 12–17 h: P 0,648/0,726, viés +715/+1081 MW.
  * 00–05 h: P 0,476/0,558; 18–23 h: P 0,490/0,617.
  * O que mais cresce é 18–23 h (+71 → +515 MW) e 12–17 h; 06–11 h até cai.
* **Por nível previsto, ex ante (D5).**
  * Q1 (fraco): P 0,654/0,677, viés +671/+589 MW, quase todo do modelo (S − y +500/+504; P − S +170/+85).
  * Q5 (forte): P 0,494/0,645, viés +49/+514 MW, quase todo da escala (P − S +823/+1170; S − y −774/−655).
  * No vento fraco o erro é do modelo; no vento forte é da escala.
* **Por corte realizado (D6; condiciona no resultado, só descreve).**
  * O viés é o mesmo com e sem corte na hora-alvo:
    * com corte: +488/+617 MW, P 0,585/0,640;
    * sem corte: +532/+806 MW, P 0,592/0,668.
  * Nas horas sem corte, q50 − T = +496/+778 MW: o modelo superprevê o potencial onde nada foi cortado, porque aplica um corte médio aprendido.
  * Nas horas com corte, q50 − T = −3784/−3746 MW: ele prevê o realizado, não o potencial.
* **Por corte ex ante (D7; mesma hora, alvo de D−2, corte > 1 % da capacidade).**
  * Com corte em D−2: P 0,620/0,682, viés +665/+844 MW.
  * Sem corte: P 0,523/0,580, viés +184/+345 MW.
  * Os dois crescem (665 → 844 e 184 → 345 MW); S − y cresce mais nas horas sem corte (−414 → +111) que nas com corte (3 → 189).
* **Regressão mensal (D8; r, n = 22 meses).** Viés contra corte médio 0,31; contra viés do `prog` 0,41; contra P − S 0,43; contra q50 − T −0,00. Nenhuma explica sozinha a variação entre meses.
* **Contra o ONS (D9; dev, 15 366 h com `prog`).** É a distância citada pelo avaliador.
  * NMAE 5,08 % contra 3,61 % do `prog`: +1,47 pp [+1,22; +1,75], viés +582 MW [425; 748] contra +16 MW.
  * Com corte: +1,59 pp [+1,29; +1,91]; sem corte: +1,24 pp [+0,89; +1,65].
  * Na produção (P) a distância existe também sem corte. Os estudos com os pontos (H93, H97, H100) a fecham sem corte, não com corte.

## As suspeitas, uma a uma

| suspeita | evidência aqui | leitura |
|---|---|---|
| normalização por `scale` (capacidade SIGA crescendo contra a normalização) | P − S +641 / +511 MW, 19 de 22 meses > 0; a escala cresce 3,2 % e a capacidade 3,7 % (jan–set); no vento forte (Q5) quase todo o viés é escala | **causa do nível**, confirma H63/H66; **não** do crescimento (P − S cai −353 [−558; −140]) |
| corte crescente que o alvo já inclui | forma diurna de S = forma do corte; corte de jan–set +297 [−319; +1114]; viés igual com e sem corte (realizado e ex ante); C não vence o placebo Cp | **causa da forma diurna** (o modelo espalha um corte médio pelas horas); para o crescimento, **não sustentado** |
| deriva do NWP | q50 − T −122 [−981; +497] (jan–set); q50 − T não se correlaciona com o viés mensal (r −0,00) | sem evidência; só o vento medido por usina (H75, `val_ventoverificado`) testaria direto |
| janela de treino | não refeito (H63: janelas de 90/180 dias zeram o viés a +3 % a +8 % de RMSE, e a de 365 dias é a expansiva) | fora daqui; H84 (pesos de recência) não passou o placebo |
| crescimento de 2025 para 2026 em S (+527 [+147; +858]) | aparece nas horas com e sem corte ex ante, mais à noite (18–23 h) e de tarde; o `prog` do ONS cresce no mesmo sentido (+245, sem significância) e o `prev` não (+44) | **inconclusivo**. Uma hipótese testável, não afirmada: disponibilidade ou restrição usina a usina que o ONS vê (previsão por usina) e o modelo agregado não, ou corte fora do arquivo COFF |

## C. A correção candidata, medida

Braços: P = produção; B = `ne_bias`; H = `ne_bias_hl`; C = `cut_split_correct`, β = 0,25; Cp = placebo; C1 = C com defasagem 1, descritivo. Os mesmos 15 414 h elegíveis em todos os braços. O β foi escolhido em 2025 (RMSE do q50: 0,25 → 2054,1; 0,5 → 2138,3; 0,75 → 2376,9; 1,0 → 2716,6 MW). Ele ficou na borda da grade fixada.

### Holdout temporal, emissões de 2026-01-01 a 2026-10-11 (6654 h, 281 dias, fora da seleção)

| braço | NMAE % cap | RMSE q50 | CRPS | P(y ≤ q50) | viés q50 − y (MW) | cobertura 80 % |
|---|---|---|---|---|---|---|
| P | 4,857 | 2051,4 | 1078,0 | 0,649 [0,604; 0,695] | 678 [457; 884] | 0,813 [0,789; 0,836] |
| B | 4,516 | 1918,4 | 1049,5 | 0,579 [0,538; 0,621] | 329 [126; 524] | 0,814 [0,788; 0,838] |
| H | 4,465 | 1889,5 | 1038,2 | 0,540 [0,497; 0,585] | 177 [−19; 362] | 0,821 [0,796; 0,843] |
| C | 4,618 | 1962,4 | 1058,6 | 0,599 [0,559; 0,636] | 482 [274; 665] | 0,813 [0,787; 0,837] |
| Cp | 4,676 | 1971,6 | 1061,4 | 0,618 [0,573; 0,663] | 535 [319; 734] | 0,820 [0,795; 0,844] |
| C1 | 4,602 | 1955,2 | 1054,5 | 0,600 [0,562; 0,638] | 481 [279; 660] | 0,813 [0,787; 0,837] |

| ganho (positivo = o primeiro melhor) | NMAE | RMSE q50 | CRPS completo |
|---|---|---|---|
| C contra P | +4,93 % [+1,96; +8,17] | +4,34 % [+1,42; +7,28] | +1,80 % [−0,45; +3,75] |
| C contra B | −2,25 % [−4,93; +0,42] | −2,29 % [−5,11; +0,39] | −0,87 % [−3,63; +1,51] |
| C contra H | −3,43 % [−6,34; −0,69] | −3,86 % [−6,35; −1,56] | −1,97 % [−4,41; −0,03] |
| C contra Cp (placebo) | +1,24 % [−2,08; +4,60] | +0,47 % [−2,66; +3,56] | +0,26 % [−2,63; +2,72] |
| C1 contra C | +0,34 % [−0,21; +0,98] | +0,37 % [−0,22; +1,01] | +0,39 % [−0,13; +0,96] |

**Leitura pela regra congelada: "C não é promissora", e "não supera as incumbentes".**
* Falham o limite inferior do CRPS contra P (−0,45) e contra Cp (−2,63), e P(y ≤ q50) = 0,599 fica fora de 0,50 ± 0,05.
* A cobertura passa (0,813).
* Contra B e H, C perde nos pontos nas três métricas; contra H, com IC inteiro abaixo de 0.
* No dev total C vence o placebo: CRPS +2,13 % [+0,20; +4,06]. Mas isso vem de 2025 (+3,42 % [+1,02; +6,10]), o ano em que o β foi escolhido.
* Por mês do holdout, C melhora a produção de maio a outubro (CRPS −0,1 % a −9,0 % ao mês) e piora de janeiro a abril (+0,5 % a +4,0 %). É o mesmo defeito de meses com viés pequeno que `ne_bias_hl.md` registra para B e H.

Por que não funciona (descritivo): `a` (60 dias) e `ĉ` (7 dias) são estimados separadamente, e a soma tem mais ruído que a média direta do resíduo. O RMSE cresce monotonamente com β, de 2054 a 2717 MW. B lê o resíduo de D−1 em 14 dias por hora e acompanha melhor o mesmo sinal. O corte recente, sozinho, não carrega informação além do nível do mês.

## Rascunho de pré-registro (para o autor decidir; não declarado, sem commit)

**Recomendação: não declarar.** A regra congelada acima não passou, e pela política (item 6) uma sombra nova só entra na família se vencer `ne_bias_hl` e `ne_bias` com IC > 0, o que C não faz. O rascunho fica registrado para o caso de o autor querer o teste prospectivo mesmo assim, como descritivo.

* **Identificador.** H120 (provisório: confirmar o próximo número livre no ledger no commit).
* **Hipótese.** Na eólica do NE, deslocar q10/q50/q90 por `−β(a + ĉ)` antes do conformal de produção reduz o CRPS completo da D+1 contra a produção e contra `ne_bias_hl`, e o ganho vem do corte recente (contra Cp). A receita é exatamente a do "Desenho" acima: `a` = nível de `q50 − T` em 60 dias por bloco de 6 h, `ĉ` = corte em 7 dias por hora, defasagem 2, β = 0,25 congelado deste estudo.
* **Braços.** P, H (incumbente), C (primário), Cp (placebo, `ĉ` 28 dias mais velho).
* **Janela.** Emissões prospectivas a partir do commit do pré-registro, n ≥ 90 dias com `y` e corte publicados.
* **Portão.**
  * C contra H: CRPS completo DM-HLN com Holm da família de promoção e ganho > 0, mais RMSE do q50 com IC de bloco de 7 dias > 0.
  * C contra Cp: CRPS com IC > 0.
  * Cobertura 0,80 ± 0,03 e P(y ≤ q50) 0,50 ± 0,05.
* **Abandono.** Leitura semanal; parar se, depois de 30 dias, C perder para H em CRPS com IC inteiro abaixo de 0.
* **Fora do escopo.**
  * Reescolher β, as janelas, o bloco ou a defasagem: seria outro nome e outro registro.
  * Defasagem 1 (C1), enquanto a pontualidade do arquivo de corte de D−1 às 13:00 não estiver medida.
  * Combinar com a escala constante (seria a `ne_scale_hl` mais o corte, outro registro).
  * Qualquer mudança em `src/`, `config/` ou na produção.
  * Malhadinha e Cacimbas.
* **O que não conta como evidência.** Este estudo inteiro (dev, desenho visto) e qualquer janela prospectiva com menos de 90 dias.

## Decisões em aberto para o autor

1. **Pré-registrar C ou não.** Minha recomendação é não; ver acima.
2. **Abrir um registro para a causa do crescimento de S.** Ela é inconclusiva. A hipótese mais barata de testar é a de disponibilidade e restrição por usina com os dados locais `ons_detail` (`val_geracaoestimada` contra `val_geracaoverificada`), sem rede. Isso seria um diagnóstico novo, fora do escopo daqui.
3. **Recalibrar a leitura da `ne_scale_hl`.** Ela é a única variante que remove a causa do nível. Hoje ela é descritiva (`family = false`). Mudar isso exige vencer as incumbentes com IC > 0 (item 6), o que no dev não ocorreu.
4. **β na borda da grade** (0,25, o menor). Ampliar a grade seria escolha depois de ver o resultado, e não foi feito.

## Limitações

* **O que o potencial `T` cobre.** `T = y + corte` só cobre o corte do arquivo COFF do ONS. Ali o total difere do `ne_eol` em até 1355 MW por hora (`median_reliability.md`); corte fora do arquivo entra como "erro contra o potencial".
* **Prospectivo.**
  * Não há corte local depois de 2026-10-12 23:00, então C, Cp e C1 não têm prospectivo.
  * B e H não foram replicados no prospectivo: os logs das sombras não foram lidos.
  * O `prog` do ONS só existe até 2026-10-18.
* **Comparações entre anos.** Os IC são de duas reamostragens independentes; 2026 vai só até outubro, por isso a comparação justa é a de mesmos meses (D2).
* **Estado de corte realizado (D6)** condiciona no resultado. A conclusão sobre o crescimento usa o estado ex ante (D7).
* **Semente S.** É o walk-forward da H66 (só a mediana dele é usada aqui). Ela cobre o dev, não o prospectivo.

## Linha sugerida para o ledger (não aplicada; o ledger está fora do escopo desta tarefa)

`| H120 | 2026-11-03 | ne_median_bias.md | Diagnóstico descritivo do viés da mediana da eólica do NE mais uma correção candidata (cut_split_correct: nível de q50 − T em 60 dias × corte recente em 7 dias, defasagem 2, β do treino de 2025) | eol | 0 | 4 (β, treino de 2025) | n (desenho congelado por sha256 d44a0ca2…7683e às 16:59:29 UTC, sem commit) | nível = escala móvel (P − S +641/+511 MW); forma diurna = corte; crescimento 2025→2026 inconclusivo (produção +175 MW [−220; +525], S +527 [+147; +858]); C contra P CRPS +1,80 % [−0,45; +3,75], contra Cp +0,26 %, contra ne_bias_hl −1,97 % [−4,41; −0,03] | nada; C não declarada |`

## Saída do script

### Estágio decompose

linhas: dev 15414 h (646 dias de emissão, 2025-01-01..2026-10-11), prospectivo 480 h (20 dias); corte conhecido até 2026-10-12 23:00:00-03:00; semente S em 15414 linhas

### D1. Por ano do alvo (dev) e prospectivo

|                  |    n |   dias | P(y<=q50)            | viés q50-y (MW)   |   viés % de y | q50-T (MW)           | corte médio (MW)   | P-S, escala (MW)   | S-y, escala constante (MW)   | viés prog ONS (MW)       |
|:-----------------|-----:|-------:|:---------------------|:------------------|--------------:|:---------------------|:-------------------|:-------------------|:-----------------------------|:-------------------------|
| ('2025',)        | 8736 |    364 | 0.587 [0.544; 0.630] | 502 [264; 742]    |           4.1 | -2433 [-2999; -1949] | 2934               | 641 [507; 792]     | -140 [-394; 102]             | -98 [-260; 76]           |
| ('2026',)        | 6678 |    282 | 0.649 [0.603; 0.695] | 679 [450; 880]    |           5.9 | -2262 [-2801; -1714] | 2940               | 511 [352; 659]     | 168 [-45; 365]               | 164 [-61; 366]           |
| ('prospectivo',) |  432 |     18 | 0.581 [0.491; 0.641] | 760 [349; 1366]   |           6.5 | n/d                  | n/d                | n/d                | n/d                          | 1609 (sem IC, < 14 dias) |

### D2. Mesmos meses (alvos de jan a set), 2026 − 2025: a identidade q50 − y = (q50 − T) + corte

Cada linha nas horas em que a quantidade existe (o `prog`/`prev` do ONS falta em algumas).

| quantidade | jan–set 2025 (6528 h) | jan–set 2026 (6390 h) | 2026 − 2025, IC 95 % |
|---|---|---|---|
| P(y ≤ q50) | 0.583 | 0.657 | +0.074 [+0.002; +0.141] |
| viés q50 − y (MW) | 518 | 692 | +175 [-220; +525] |
|   = q50 − T (MW): erro contra o potencial | -2063 | -2186 | -122 [-981; +497] |
|   + corte (MW) | 2581 | 2878 | +297 [-319; +1114] |
| q50 da escala constante S − y (MW) | -327 | 200 | +527 [+147; +858] |
|   = S − T (MW) | -2908 | -2678 | +230 [-737; +927] |
| P − S: o que a escala móvel soma (MW) | 845 | 492 | -353 [-558; -140] |
| viés do `prog` do ONS (MW) | -95 | 150 | +245 [-39; +502] |
| viés do `prev` do ONS (MW) | 973 | 1017 | +44 [-458; +541] |
| y realizado (MW) | 12248 | 11416 | -831 [-2001; +545] |
| potencial T (MW) | 14829 | 14294 | -535 [-2192; +1517] |
| capacidade SIGA (MW) | 31345 | 32496 | +1151 [+1046; +1257] |
| `scale` de produção (MW) | 22192 | 22907 | +716 [+681; +760] |

### D3. Por mês do alvo

|              |   n |   dias | P(y<=q50)                 | viés q50-y (MW)         |   viés % de y | q50-T (MW)                | corte médio (MW)   | P-S, escala (MW)        | S-y, escala constante (MW)   | viés prog ONS (MW)   |
|:-------------|----:|-------:|:--------------------------|:------------------------|--------------:|:--------------------------|:-------------------|:------------------------|:-----------------------------|:---------------------|
| ('2025-01',) | 720 |     30 | 0.706 [0.656; 0.817]      | 1327 [910; 2292]        |          19.1 | 677 [316; 1621]           | 650                | 522 [221; 771]          | 805 [542; 1634]              | -200 [-263; 225]     |
| ('2025-02',) | 672 |     28 | 0.624 [0.426; 0.845]      | 926 [-359; 2391]        |           8.9 | -2776 [-3316; -2255]      | 3702               | 1094 [980; 1237]        | -167 [-1545; 1348]           | -659 [-858; -463]    |
| ('2025-03',) | 744 |     31 | 0.483 [0.332; 0.710]      | -134 [-724; 798]        |          -1.3 | -1334 [-2804; 572]        | 1199               | 734 [549; 856]          | -868 [-1497; 150]            | 290 [-120; 972]      |
| ('2025-04',) | 720 |     30 | 0.444 [0.321; 0.586]      | -389 [-1043; 344]       |          -4   | -1236 [-2462; -66]        | 846                | 72 [17; 154]            | -462 [-1117; 292]            | -420 [-915; -15]     |
| ('2025-05',) | 744 |     31 | 0.681 [0.570; 0.782]      | 875 [445; 1256]         |           6.5 | -1414 [-2162; -926]       | 2289               | 1440 [1231; 1724]       | -565 [-996; -329]            | -241 [-425; -20]     |
| ('2025-06',) | 720 |     30 | 0.554 [0.468; 0.589]      | 457 [53; 617]           |           3.3 | -1809 [-2681; -1299]      | 2265               | 1305 [1123; 1427]       | -848 [-1297; -691]           | -205 [-628; 4]       |
| ('2025-07',) | 744 |     31 | 0.651 [0.587; 0.700]      | 809 [594; 1026]         |           5.7 | -2341 [-3228; -1830]      | 3149               | 1065 [933; 1143]        | -256 [-474; 4]               | 219 [16; 411]        |
| ('2025-08',) | 744 |     31 | 0.641 [0.590; 0.703]      | 768 [455; 957]          |           5.3 | -3372 [-4146; -2302]      | 4140               | 586 [528; 659]          | 182 [-161; 387]              | 268 [12; 468]        |
| ('2025-09',) | 720 |     30 | 0.458 [0.394; 0.503]      | 42 [-219; 188]          |           0.3 | -5007 [-5521; -4145]      | 5049               | 789 [693; 880]          | -747 [-1007; -616]           | 21 [-430; 252]       |
| ('2025-10',) | 744 |     31 | 0.710 [0.688; 0.766]      | 1016 [662; 1573]        |           6.9 | -5363 [-6449; -4171]      | 6379               | 204 [98; 364]           | 812 [499; 1255]              | 576 [286; 884]       |
| ('2025-11',) | 720 |     30 | 0.529 [0.440; 0.626]      | -3 [-696; 790]          |          -0   | -3429 [-5220; -1788]      | 3426               | -109 [-202; -19]        | 106 [-572; 867]              | -148 [-882; 733]     |
| ('2025-12',) | 744 |     31 | 0.558 [0.448; 0.668]      | 335 [-267; 913]         |           3.1 | -1778 [-2503; -1472]      | 2112               | 19 [-44; 93]            | 316 [-236; 867]              | -753 [-1215; -327]   |
| ('2026-01',) | 744 |     31 | 0.582 [0.429; 0.702]      | 189 [-482; 511]         |           1.8 | -3074 [-5038; -2316]      | 3263               | -70 [-162; -27]         | 259 [-341; 538]              | -682 [-1074; -328]   |
| ('2026-02',) | 672 |     28 | 0.624 [0.393; 0.814]      | 393 [-926; 1335]        |           5.4 | -336 [-2014; 899]         | 729                | 69 [-80; 181]           | 324 [-929; 1209]             | -382 [-1158; 227]    |
| ('2026-03',) | 744 |     31 | 0.546 [0.427; 0.599]      | 156 [-496; 403]         |           2.1 | -960 [-1802; -567]        | 1116               | -134 [-286; -10]        | 290 [-278; 460]              | -588 [-1027; -200]   |
| ('2026-04',) | 558 |     27 | 0.640 [0.573; 0.723]      | 408 [24; 900]           |           4   | -1657 [-1976; -1005]      | 2066               | 315 [205; 410]          | 94 [-226; 581]               | 166 [-255; 531]      |
| ('2026-05',) | 744 |     31 | 0.761 [0.669; 0.823]      | 1112 [745; 1278]        |           9.4 | -1630 [-2336; -830]       | 2742               | 352 [214; 435]          | 760 [439; 889]               | 792 [457; 1026]      |
| ('2026-06',) | 720 |     30 | 0.657 [0.596; 0.676]      | 852 [642; 999]          |           6.8 | -1557 [-2264; -515]       | 2408               | 566 [490; 673]          | 285 [16; 434]                | 689 [333; 832]       |
| ('2026-07',) | 744 |     31 | 0.751 [0.669; 0.841]      | 1300 [975; 1636]        |           9.9 | -2684 [-3869; -1372]      | 3985               | 963 [882; 990]          | 337 [30; 704]                | 312 [53; 705]        |
| ('2026-08',) | 744 |     31 | 0.741 [0.653; 0.786]      | 1036 [651; 1243]        |           7.1 | -3866 [-4914; -2991]      | 4903               | 1145 [1081; 1204]       | -109 [-450; 63]              | 454 [230; 671]       |
| ('2026-09',) | 720 |     30 | 0.600 [0.487; 0.695]      | 691 [295; 1028]         |           4.8 | -3620 [-5366; -2779]      | 4311               | 1164 [1093; 1326]       | -473 [-1007; -118]           | 575 [165; 850]       |
| ('2026-10',) | 696 |     29 | 0.542 [0.494; 0.649]      | 594 [367; 969]          |           4.6 | -3947 (sem IC, < 14 dias) | 4325               | 927 (sem IC, < 14 dias) | -549 (sem IC, < 14 dias)     | 799 [377; 920]       |
| ('2026-11',) |  24 |      1 | 0.500 (sem IC, < 14 dias) | 986 (sem IC, < 14 dias) |           8.3 | n/d                       | n/d                | n/d                     | n/d                          | n/d                  |

### D4. Por bloco de hora-alvo × ano (dev)

|                   |    n |   dias | P(y<=q50)            | viés q50-y (MW)   |   viés % de y | q50-T (MW)           |   corte médio (MW) | P-S, escala (MW)   | S-y, escala constante (MW)   | viés prog ONS (MW)   |
|:------------------|-----:|-------:|:---------------------|:------------------|--------------:|:---------------------|-------------------:|:-------------------|:-----------------------------|:---------------------|
| ('00-05', '2025') | 2184 |    364 | 0.476 [0.413; 0.533] | 43 [-276; 331]    |           0.3 | -1058 [-1459; -733]  |               1102 | 736 [569; 915]     | -693 [-1033; -411]           | -102 [-322; 127]     |
| ('00-05', '2026') | 1689 |    282 | 0.558 [0.496; 0.628] | 186 [-96; 457]    |           1.2 | -990 [-1363; -648]   |               1176 | 575 [366; 793]     | -390 [-666; -100]            | 245 [-90; 571]       |
| ('06-11', '2025') | 2184 |    364 | 0.734 [0.683; 0.788] | 1177 [908; 1488]  |          12.1 | -4227 [-5186; -3379] |               5405 | 608 [458; 785]     | 569 [301; 855]               | -312 [-482; -157]    |
| ('06-11', '2026') | 1677 |    282 | 0.696 [0.650; 0.744] | 940 [673; 1176]   |          10   | -4303 [-5080; -3494] |               5243 | 483 [351; 615]     | 457 [249; 659]               | 217 [-35; 465]       |
| ('12-17', '2025') | 2184 |    364 | 0.648 [0.600; 0.691] | 715 [493; 933]    |           8.5 | -3067 [-3734; -2469] |               3782 | 475 [375; 588]     | 240 [12; 465]                | 88 [-88; 249]        |
| ('12-17', '2026') | 1656 |    276 | 0.726 [0.671; 0.774] | 1081 [810; 1332]  |          14.4 | -2785 [-3485; -2047] |               3867 | 448 [338; 562]     | 634 [388; 848]               | 30 [-119; 155]       |
| ('18-23', '2025') | 2184 |    364 | 0.490 [0.428; 0.551] | 71 [-265; 395]    |           0.5 | -1378 [-1831; -997]  |               1449 | 747 [605; 895]     | -675 [-1017; -340]           | -66 [-284; 202]      |
| ('18-23', '2026') | 1656 |    277 | 0.617 [0.560; 0.673] | 515 [260; 761]    |           3.6 | -967 [-1481; -444]   |               1482 | 538 [342; 717]     | -23 [-305; 274]              | 160 [-103; 406]      |

### D5. Por quintil do q50 previsto (ex ante; cortes nos quintis do dev) × ano

|                      |    n |   dias | P(y<=q50)            | viés q50-y (MW)   |   viés % de y | q50-T (MW)           |   corte médio (MW) | P-S, escala (MW)   | S-y, escala constante (MW)   | viés prog ONS (MW)   |
|:---------------------|-----:|-------:|:---------------------|:------------------|--------------:|:---------------------|-------------------:|:-------------------|:-----------------------------|:---------------------|
| ('Q1 fraco', '2025') | 1510 |    225 | 0.654 [0.584; 0.721] | 671 [351; 977]    |          12.7 | -2275 [-3448; -1187] |               2946 | 170 [105; 262]     | 500 [192; 797]               | -45 [-237; 112]      |
| ('Q1 fraco', '2026') | 1573 |    196 | 0.677 [0.589; 0.751] | 589 [180; 940]    |          11.4 | -2159 [-3262; -1275] |               2749 | 85 [-7; 193]       | 504 [112; 809]               | -15 [-271; 231]      |
| ('Q2', '2025')       | 1763 |    324 | 0.642 [0.575; 0.708] | 814 [459; 1183]   |           9.4 | -2849 [-3776; -2056] |               3663 | 412 [284; 558]     | 401 [73; 742]                | -25 [-255; 197]      |
| ('Q2', '2026')       | 1320 |    254 | 0.648 [0.570; 0.715] | 847 [356; 1236]   |          10   | -2786 [-3751; -2100] |               3633 | 341 [241; 459]     | 506 [27; 872]                | -107 [-424; 168]     |
| ('Q3', '2025')       | 1991 |    347 | 0.595 [0.524; 0.674] | 573 [158; 1064]   |           4.8 | -2838 [-3662; -2198] |               3411 | 676 [508; 842]     | -104 [-500; 342]             | -313 [-548; -1]      |
| ('Q3', '2026')       | 1091 |    243 | 0.661 [0.586; 0.726] | 990 [591; 1327]   |           8.6 | -3212 [-4127; -2385] |               4202 | 477 [303; 635]     | 513 [227; 739]               | -22 [-356; 280]      |
| ('Q4', '2025')       | 1671 |    285 | 0.559 [0.495; 0.622] | 424 [31; 786]     |           2.8 | -2193 [-2826; -1773] |               2617 | 1072 [861; 1279]   | -648 [-1033; -266]           | -235 [-446; -28]     |
| ('Q4', '2026')       | 1412 |    213 | 0.613 [0.561; 0.674] | 531 [349; 735]    |           3.5 | -1469 [-2023; -949]  |               1999 | 573 [426; 743]     | -43 [-295; 206]              | 373 [63; 665]        |
| ('Q5 forte', '2025') | 1801 |    191 | 0.494 [0.425; 0.564] | 49 [-172; 256]    |           0.3 | -1931 [-2344; -1575] |               1980 | 823 [645; 1026]    | -774 [-1005; -576]           | 150 [-40; 352]       |
| ('Q5 forte', '2026') | 1282 |    155 | 0.645 [0.568; 0.747] | 514 [259; 811]    |           2.8 | -1911 [-2311; -1382] |               2425 | 1170 [1021; 1330]  | -655 [-963; -288]            | 589 [400; 834]       |

### D6. Por estado de corte realizado na hora-alvo (condiciona no resultado: só descreve) × ano

|                       |    n |   dias | P(y<=q50)            | viés q50-y (MW)   |   viés % de y | q50-T (MW)           |   corte médio (MW) | P-S, escala (MW)   | S-y, escala constante (MW)   | viés prog ONS (MW)   |
|:----------------------|-----:|-------:|:---------------------|:------------------|--------------:|:---------------------|-------------------:|:-------------------|:-----------------------------|:---------------------|
| ('com corte', '2025') | 5977 |    337 | 0.585 [0.536; 0.629] | 488 [211; 768]    |           3.8 | -3784 [-4207; -3351] |               4272 | 687 [546; 849]     | -199 [-489; 53]              | -190 [-363; -26]     |
| ('com corte', '2026') | 4487 |    266 | 0.640 [0.592; 0.685] | 617 [397; 805]    |           5   | -3746 [-4149; -3349] |               4362 | 643 [476; 791]     | -27 [-229; 156]              | 189 [-16; 372]       |
| ('sem corte', '2025') | 2759 |    258 | 0.592 [0.537; 0.653] | 532 [228; 853]    |           4.9 | 496 [191; 823]       |                 36 | 543 [382; 729]     | -11 [-363; 335]              | 102 [-125; 398]      |
| ('sem corte', '2026') | 2191 |    204 | 0.668 [0.591; 0.750] | 806 [393; 1203]   |           8.1 | 778 [368; 1175]      |                 29 | 241 [107; 389]     | 566 [189; 890]               | 112 [-266; 474]      |

### D7. Por estado de corte ex ante (mesma hora, alvo de D−2, > 1 % da capacidade) × ano

|                              |    n |   dias | P(y<=q50)                 | viés q50-y (MW)          |   viés % de y | q50-T (MW)                |   corte médio (MW) | P-S, escala (MW)        | S-y, escala constante (MW)   | viés prog ONS (MW)        |
|:-----------------------------|-----:|-------:|:--------------------------|:-------------------------|--------------:|:--------------------------|-------------------:|:------------------------|:-----------------------------|:--------------------------|
| ('corte em D-2', '2025')     | 5938 |    334 | 0.620 [0.574; 0.663]      | 665 [419; 910]           |           5.4 | -3180 [-3688; -2744]      |               3845 | 662 [518; 829]          | 3 [-305; 235]                | -82 [-245; 83]            |
| ('corte em D-2', '2026')     | 4396 |    263 | 0.682 [0.637; 0.725]      | 844 [653; 1025]          |           7.2 | -3071 [-3592; -2559]      |               3915 | 655 [491; 797]          | 189 [-28; 389]               | 278 [68; 478]             |
| ('desconhecido', '2025')     |   72 |      3 | 0.278 (sem IC, < 14 dias) | -960 (sem IC, < 14 dias) |          -7.9 | -1928 (sem IC, < 14 dias) |                968 | 564 (sem IC, < 14 dias) | -1524 (sem IC, < 14 dias)    | -1103 (sem IC, < 14 dias) |
| ('desconhecido', '2026')     |  117 |      8 | 0.701 (sem IC, < 14 dias) | 666 (sem IC, < 14 dias)  |           6.5 | -1570 (sem IC, < 14 dias) |               2237 | 240 (sem IC, < 14 dias) | 427 (sem IC, < 14 dias)      | 422 (sem IC, < 14 dias)   |
| ('sem corte em D-2', '2025') | 2726 |    255 | 0.523 [0.452; 0.591]      | 184 [-232; 628]          |           1.5 | -818 [-1409; -265]        |               1003 | 599 [453; 778]          | -414 [-856; -4]              | -106 [-358; 160]          |
| ('sem corte em D-2', '2026') | 2165 |    202 | 0.580 [0.501; 0.655]      | 345 [-76; 722]           |           3.1 | -655 [-1277; -138]        |                999 | 234 [77; 402]           | 111 [-278; 462]              | -83 [-435; 242]           |

### D8. Regressão mensal do viés (dev): inclinação e r

* viés do mês = 294 +0.09 × corte médio do mês; r = 0.31 (n = 22 meses)
* viés do mês = 560 +0.41 × viés do `prog` do ONS; r = 0.41 (n = 22 meses)
* viés do mês = 327 +0.41 × P − S (escala); r = 0.43 (n = 22 meses)
* viés do mês = 569 -0.00 × q50 − T; r = -0.00 (n = 22 meses)
* P − S > 0 (a escala móvel sobe a mediana) em 19 de 22 meses

### D9. NMAE (% da capacidade SIGA) contra o `prog` do ONS por estado de corte realizado (dev)

|           |     n |   NMAE nossa % |   NMAE prog % | nossa − prog (pp)    | viés nosso (MW)   | viés prog (MW)   |
|:----------|------:|---------------:|--------------:|:---------------------|:------------------|:-----------------|
| todas     | 15366 |           5.08 |          3.61 | +1.47 [+1.22; +1.75] | 582 [425; 748]    | 16 [-128; 145]   |
| com corte | 10440 |           4.82 |          3.24 | +1.59 [+1.29; +1.91] | 547 [366; 715]    | -27 [-170; 98]   |
| sem corte |  4926 |           5.64 |          4.4  | +1.24 [+0.89; +1.65] | 657 [426; 915]    | 106 [-109; 349]  |

### Estágio evaluate

beta escolhido em 2025-01-01..2025-12-31 (RMSE do q50, MW): 0.25: 2054.1, 0.5: 2138.3, 0.75: 2376.9, 1.0: 2716.6 -> beta* = 0.25
braço P = intervalo conformal do eval_report: máx. |Δ| no dev = 0.0000 MW; linhas elegíveis: 15414

### 2025 (in-sample do beta): 8760 h, 365 dias

|    |   NMAE % cap |   RMSE q50 |   CRPS | P(y≤q50)             | viés q50−y      | cobertura 80 %       |
|:---|-------------:|-----------:|-------:|:---------------------|:----------------|:---------------------|
| P  |        5.255 |     2148.1 | 1154.9 | 0.587 [0.541; 0.630] | 503 [241; 751]  | 0.795 [0.766; 0.819] |
| B  |        4.899 |     2005.2 | 1107.7 | 0.543 [0.501; 0.585] | 265 [36; 476]   | 0.797 [0.768; 0.822] |
| H  |        5.05  |     2074.6 | 1149.9 | 0.517 [0.467; 0.563] | 141 [-131; 391] | 0.790 [0.763; 0.815] |
| C  |        5.042 |     2054.1 | 1131.7 | 0.555 [0.509; 0.600] | 352 [117; 582]  | 0.797 [0.769; 0.820] |
| Cp |        5.2   |     2124.2 | 1171.7 | 0.561 [0.510; 0.606] | 379 [92; 639]   | 0.791 [0.758; 0.817] |
| C1 |        5.009 |     2042   | 1123.7 | 0.555 [0.509; 0.599] | 352 [121; 580]  | 0.797 [0.770; 0.821] |

ganho (positivo = o primeiro melhor), IC 95 % de bloco de 7 dias, 2025 (in-sample do beta):

|             | NMAE (ganho %)         | RMSE q50 (ganho %)     | CRPS completo (ganho %)   |
|:------------|:-----------------------|:-----------------------|:--------------------------|
| C contra P  | +4.05 % [+1.43; +6.71] | +4.37 % [+1.84; +7.10] | +2.01 % [-0.11; +4.24]    |
| C contra B  | -2.92 % [-5.34; -0.63] | -2.44 % [-5.05; +0.04] | -2.17 % [-4.52; +0.02]    |
| C contra H  | +0.17 % [-2.58; +2.97] | +0.98 % [-1.52; +3.74] | +1.58 % [-0.52; +3.81]    |
| C contra Cp | +3.03 % [+0.20; +6.01] | +3.30 % [+0.67; +6.29] | +3.42 % [+1.02; +6.10]    |
| C1 contra C | +0.64 % [+0.19; +1.15] | +0.59 % [+0.18; +1.06] | +0.71 % [+0.32; +1.15]    |
| B contra P  | +6.77 % [+3.90; +9.53] | +6.65 % [+3.92; +9.34] | +4.09 % [+1.80; +6.43]    |
| H contra P  | +3.89 % [+0.80; +6.77] | +3.42 % [+0.77; +6.07] | +0.43 % [-1.62; +2.44]    |

### 2026 holdout (fora da seleção): 6654 h, 281 dias

|    |   NMAE % cap |   RMSE q50 |   CRPS | P(y≤q50)             | viés q50−y     | cobertura 80 %       |
|:---|-------------:|-----------:|-------:|:---------------------|:---------------|:---------------------|
| P  |        4.857 |     2051.4 | 1078   | 0.649 [0.604; 0.695] | 678 [457; 884] | 0.813 [0.789; 0.836] |
| B  |        4.516 |     1918.4 | 1049.5 | 0.579 [0.538; 0.621] | 329 [126; 524] | 0.814 [0.788; 0.838] |
| H  |        4.465 |     1889.5 | 1038.2 | 0.540 [0.497; 0.585] | 177 [-19; 362] | 0.821 [0.796; 0.843] |
| C  |        4.618 |     1962.4 | 1058.6 | 0.599 [0.559; 0.636] | 482 [274; 665] | 0.813 [0.787; 0.837] |
| Cp |        4.676 |     1971.6 | 1061.4 | 0.618 [0.573; 0.663] | 535 [319; 734] | 0.820 [0.795; 0.844] |
| C1 |        4.602 |     1955.2 | 1054.5 | 0.600 [0.562; 0.638] | 481 [279; 660] | 0.813 [0.787; 0.837] |

ganho (positivo = o primeiro melhor), IC 95 % de bloco de 7 dias, 2026 holdout (fora da seleção):

|             | NMAE (ganho %)          | RMSE q50 (ganho %)      | CRPS completo (ganho %)   |
|:------------|:------------------------|:------------------------|:--------------------------|
| C contra P  | +4.93 % [+1.96; +8.17]  | +4.34 % [+1.42; +7.28]  | +1.80 % [-0.45; +3.75]    |
| C contra B  | -2.25 % [-4.93; +0.42]  | -2.29 % [-5.11; +0.39]  | -0.87 % [-3.63; +1.51]    |
| C contra H  | -3.43 % [-6.34; -0.69]  | -3.86 % [-6.35; -1.56]  | -1.97 % [-4.41; -0.03]    |
| C contra Cp | +1.24 % [-2.08; +4.60]  | +0.47 % [-2.66; +3.56]  | +0.26 % [-2.63; +2.72]    |
| C1 contra C | +0.34 % [-0.21; +0.98]  | +0.37 % [-0.22; +1.01]  | +0.39 % [-0.13; +0.96]    |
| B contra P  | +7.03 % [+4.16; +9.63]  | +6.48 % [+3.60; +9.17]  | +2.65 % [+0.45; +4.56]    |
| H contra P  | +8.09 % [+5.23; +10.96] | +7.89 % [+5.41; +10.49] | +3.69 % [+1.94; +5.50]    |

### dev total: 15414 h, 646 dias

|    |   NMAE % cap |   RMSE q50 |   CRPS | P(y≤q50)             | viés q50−y     | cobertura 80 %       |
|:---|-------------:|-----------:|-------:|:---------------------|:---------------|:---------------------|
| P  |        5.083 |     2106.9 | 1121.7 | 0.614 [0.584; 0.646] | 578 [421; 751] | 0.803 [0.783; 0.821] |
| B  |        4.734 |     1968.2 | 1082.6 | 0.559 [0.528; 0.590] | 292 [143; 443] | 0.804 [0.785; 0.822] |
| H  |        4.798 |     1996.8 | 1101.7 | 0.527 [0.496; 0.562] | 156 [0; 327]   | 0.803 [0.784; 0.821] |
| C  |        4.859 |     2015.1 | 1100.1 | 0.574 [0.544; 0.607] | 408 [255; 572] | 0.804 [0.785; 0.823] |
| Cp |        4.973 |     2059.7 | 1124.1 | 0.586 [0.553; 0.619] | 446 [269; 619] | 0.803 [0.782; 0.823] |
| C1 |        4.834 |     2005   | 1093.8 | 0.574 [0.545; 0.607] | 408 [259; 569] | 0.804 [0.785; 0.822] |

ganho (positivo = o primeiro melhor), IC 95 % de bloco de 7 dias, dev total:

|             | NMAE (ganho %)         | RMSE q50 (ganho %)     | CRPS completo (ganho %)   |
|:------------|:-----------------------|:-----------------------|:--------------------------|
| C contra P  | +4.41 % [+2.27; +6.61] | +4.36 % [+2.37; +6.45] | +1.92 % [+0.27; +3.63]    |
| C contra B  | -2.65 % [-4.52; -1.03] | -2.38 % [-4.35; -0.60] | -1.62 % [-3.37; -0.02]    |
| C contra H  | -1.28 % [-3.30; +0.63] | -0.91 % [-2.84; +0.94] | +0.14 % [-1.50; +1.67]    |
| C contra Cp | +2.30 % [+0.14; +4.46] | +2.17 % [+0.09; +4.39] | +2.13 % [+0.20; +4.06]    |
| C1 contra C | +0.52 % [+0.12; +0.91] | +0.50 % [+0.12; +0.88] | +0.58 % [+0.23; +0.91]    |
| B contra P  | +6.88 % [+5.04; +8.96] | +6.58 % [+4.69; +8.61] | +3.49 % [+2.06; +5.15]    |
| H contra P  | +5.62 % [+3.50; +7.67] | +5.23 % [+3.24; +7.17] | +1.78 % [+0.27; +3.14]    |

### holdout 2026 por mês (negativo = C melhor)

|         |   n |   P(y≤q50) P |   P(y≤q50) C |   RMSE C/P −1 % |   RMSE C/B −1 % |   CRPS C/P −1 % |   CRPS C/B −1 % |
|:--------|----:|-------------:|-------------:|----------------:|----------------:|----------------:|----------------:|
| 2026-01 | 720 |        0.578 |        0.508 |             3.5 |             2.8 |             2.8 |             2.4 |
| 2026-02 | 672 |        0.624 |        0.659 |             3.4 |             2.6 |             4   |             3.2 |
| 2026-03 | 744 |        0.546 |        0.571 |             0.7 |             2.1 |             1   |             2.3 |
| 2026-04 | 558 |        0.64  |        0.556 |            -1.6 |            -3.3 |             0.5 |            -2.6 |
| 2026-05 | 744 |        0.761 |        0.692 |            -4.3 |             6.3 |            -3.7 |             3.2 |
| 2026-06 | 720 |        0.657 |        0.64  |            -1.8 |             7.2 |            -0.1 |             2.3 |
| 2026-07 | 744 |        0.751 |        0.656 |           -13.7 |             3   |            -9   |             0.7 |
| 2026-08 | 744 |        0.741 |        0.583 |           -14.4 |             0.1 |            -6.4 |            -1.4 |
| 2026-09 | 720 |        0.6   |        0.54  |            -9.5 |             0.2 |            -3.7 |            -2.3 |
| 2026-10 | 288 |        0.479 |        0.528 |            -8.4 |            -0.3 |            -6.9 |            -3.3 |

