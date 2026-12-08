# Controle de alargamento para a combinação M (H129) na eólica do NE, H137

## Pré-registro

Escrito em 2026-11-06, **antes** de qualquer código deste estudo e de qualquer número de um braço alargado. Os números de A, C9 e M já são conhecidos e citados em "O que já foi visto". O período é o de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`), então o resultado não tem poder de veredito. Nada muda em serving, sombra ou `config/`. O sha256 é o de `algo_gate.prereg_sha` sobre este documento: da linha de título "Pré-registro" até a linha anterior ao título da seção de resultado.

### O que já foi visto

- H129 (`ne_c9_a_blend.md`): a combinação M = 0,5 · C9 + 0,5 · A dos quantis crus, entregue pelo `ne_ifs_ens.deliver`, nos dias de emissão de 2026-01-01 a 2026-10-11:
  - CRPS completo: M 843,2 MW contra A 942,8 MW, ganho +10,57 % [+7,82; +13,32];
  - KS do PIT: 0,049 em M, contra 0,140 em A;
  - P(y ≤ q50): 0,548 em M, contra 0,639 em A;
  - cobertura de 80 %: 0,805 em M, contra 0,804 em A.
- O placebo da H129 (C9 de D−7) piora muito, mas a própria leitura da H129 diz que ele "não exclui que parte do ganho venha de suavizar os quantis de A". O juiz pede desde a r5 um controle que meça só esse efeito: A combinado com uma versão alargada de si mesmo.

### Por que o alargamento é feito na distribuição entregue

No `deliver`, a faixa e a grade de 99 níveis saem só do q50 cru e dos resíduos y − q50 (`mondrian_median_aci`, com a forma da janela de resíduos). Os quantis crus 0,1 e 0,9 não entram. Alargar os quantis crus de A, portanto, não mudaria nada do que é pontuado. O controle alarga a **distribuição entregue** de A em volta da própria mediana.

A média meio a meio, nível a nível, dos quantis de A e de uma cópia alargada por s é a própria A alargada por (1 + s)/2. A família abaixo cobre "A combinado com uma versão alargada de si mesmo" na mesma média de quantis que M usa.

### Braços (as linhas, os caches e a entrega da H129, nada recalculado além disso)

- **A** e **M** (w = 0,5, o peso da H129, não reescolhido): exatamente como na H129, do cache de A da H50 e do cache C9 da H123, pelo `ne_ifs_ens.deliver`, nas horas de `ne_wind_union.align` comuns a A, C9 e M.
- **S_s** (controle de dispersão): para cada linha de A, a grade entregue q_τ (τ = 0,01 … 0,99) vira q′_τ = m + s · (q_τ − m), com m = o nível 0,50 da grade de A. O resultado é recortado em [0, capacidade SIGA do dia], como no `deliver`. A faixa de 80 % de S_s são os níveis 0,10 e 0,90 de q′. A mediana não muda: S_s isola a dispersão.
- **A grade de s** (fixada aqui): {0,80; 0,90; 1,00; 1,10; 1,20; 1,30; 1,40; 1,50; 1,75; 2,00}. Ela inclui s = 1 (S = A) e valores abaixo de 1, então o controle é o **melhor reescalonamento de dispersão de A**, não só um alargamento.

### O parâmetro (escolhido só com 2025)

s* é o s da grade com o menor CRPS completo de S_s nos dias de emissão de 2025 (2025-01-01 a 2025-12-31). Em empate na 4ª casa de MW, vence o s mais perto de 1. Os CRPS de 2025 de todos os s são publicados. Nenhum número de 2026 de um S_s é calculado antes de s* estar fixado: o código calcula s* primeiro e só depois pontua 2026.

### Portão G137 (dias de emissão de 2026-01-01 a 2026-10-11, com s* de 2025; m = 1)

O ganho de M sobre A é **mais que alargamento** se valerem ao mesmo tempo:

1. **CRPS completo**, M contra S_s*: ganho com IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0) com limite inferior **> 0**;
2. **PIT:** o KS do PIT de M é **menor** que o de S_s* (estimativa pontual, `pit_uniformity` sobre `pit_values` das mesmas linhas);
3. **integridade:** A e M reproduzem os CRPS de 2026 publicados na H129 (942,8 e 843,2 MW, |Δ| < 0,05 MW), e S_1 reproduz A bit a bit na grade e na faixa.

Rótulos:
- vale → **"o ganho de M não é só alargamento"**;
- falha no item 1 com o limite superior do IC < 0 → **"alargamento explica o ganho de M"**;
- o resto → **"não separado"**.

### Descritivo (fora do portão)

- S_s* contra A: o ganho de CRPS só com alargamento, com IC, e a fração ganho(S_s* × A) / ganho(M × A).
- Cobertura de 80 %, largura média, KS e P(y ≤ q50) de A, S_s* e M em 2026.
- O CRPS de 2026 de todos os s da grade, publicado depois do portão (mostra se outro s mudaria a conclusão; não decide nada).
- Os mesmos números em 2025 (o ano da escolha).

### Fora do escopo

Outra família de alargamento (mistura de CDFs, caudas mais pesadas, alargamento só de um lado), outro peso de M, recalcular A, C9 ou o calibrador, rede, `src/` e `config/`. Execução única: um erro de código corrigido e re-executado fica registrado em "Desvios"; nada acima muda depois de ver um número.

## Resultado

sha256 do pré-registro (`algo_gate.prereg_sha`): `9c91098634729277ff8c16d7d51c266a55ff9237035012f2a415f9732024a67c`, 2026-11-06 18:52 UTC.

Gerado por `scripts/experiments/ne_c9_a_blend_widen.py` em 2026-11-06 às 16:34 BRT, com `NEML_NWP_OFFLINE=1`, `nice -n 15` e uma thread, em 13 s de parede. A carga (1, 5, 15 min) era 3,98 / 11,2 / 17,25 no início e 4,14 / 11,0 / 17,1 no fim. HEAD `6833932`: o script e os módulos da H129 que ele usa (`ne_c9_a_blend`, `ne_ifs_ens`, `ne_wind_union`) estão iguais aos do commit do código, `31d0687`. Saída: `data/processed/ne_c9_a_blend_widen.json`, fora do git. O sha256 do bloco `results` (`json.dumps(…, sort_keys=True)`) é `77bb3e1670738d3d9c1e3fa4a3c3650d830fc3d58e38951e5399cd2bcb7e71d5`. Uma segunda execução deu `results` idêntico.

São 15 294 horas: 365 dias de 2025, os da escolha de s, e 278 dias no portão. São as linhas da H129.

### O parâmetro (2025)

| s | 0,80 | 0,90 | **1,00** | 1,10 | 1,20 | 1,30 | 1,40 | 1,50 | 1,75 | 2,00 |
|---|---|---|---|---|---|---|---|---|---|---|
| CRPS de S_s em 2025 (MW) | 1045,17 | 1036,03 | **1032,92** | 1034,60 | 1040,49 | 1049,90 | 1062,22 | 1077,03 | 1122,61 | 1177,29 |

**s\* = 1,00.** Nenhum reescalonamento de dispersão melhora A em 2025, nem alargando nem estreitando: o controle S_s\* é a própria A.

### Portão G137 (2026-01-01..2026-10-11)

| item | número | vale? |
|---|---|---|
| 1. CRPS completo, M contra S_s\*, IC > 0 | +10,57 % [+7,82; +13,32] (843,2 contra 942,8 MW) | vale |
| 2. KS do PIT de M menor que o de S_s\* | 0,049 contra 0,140 | vale |
| 3. integridade | A 942,82 e M 843,18 MW, os 942,8 e 843,2 da H129; S_1 = A bit a bit | vale |

**G137 vale: "o ganho de M não é só alargamento".**

### Descritivo (fora do portão)

| | A = S_s\* | M |
|---|---|---|
| CRPS 2026 (MW) | 942,8 | 843,2 |
| cobertura de 80 % em 2026 (níveis 0,1 e 0,9 da grade) | 0,804 | 0,805 |
| largura média de 80 % em 2026 (MW) | 4154 | 3919 |
| P(y ≤ q50) em 2026 | 0,639 | 0,548 |
| CRPS 2025 (MW) | 1032,9 | 906,4 |
| cobertura / largura em 2025 | 0,796 / 4546 MW | 0,793 / 4039 MW |
| KS do PIT em 2025 | 0,109 | 0,052 |

- O ganho de S_s\* sobre A é 0 (s\* = 1), então a parte do ganho de M que o alargamento explica é **0 %**.
- **M é mais estreita que A, não mais larga:** 3919 contra 4154 MW em 2026, −5,7 %, e 4039 contra 4546 MW em 2025, −11,2 %, com a mesma cobertura. A suavização que se temia alargaria a distribuição. O que M faz é o contrário: fica mais estreita e mais bem centrada.
- CRPS de 2026 de toda a grade (depois do portão, não decide nada): 955,88 / 946,48 / **942,82** / 943,82 / 948,81 / 957,26 / 968,52 / 982,17 / 1024,73 / 1076,20 MW para s = 0,80 … 2,00. O mínimo de 2026 também fica em s = 1,00, então outro s não mudaria a conclusão.

### Leitura (descritiva, não é veredito)

O controle que o juiz pedia desde a r5 não explica nada do ganho da H129. A dispersão entregue de A já é a melhor possível entre os reescalonamentos em volta da mediana, nos dois anos, como se espera de um calibrador conformal que acerta a cobertura. A média dos quantis de A com uma cópia alargada de si mesma é um desses reescalonamentos, então também não ajudaria. M ganha 10,57 % de CRPS e baixa o KS de 0,140 para 0,049 sendo **mais estreita**. Isso fica para a informação do C9: a mediana passa de 0,639 para 0,548, com um erro menor que o de A. Não vem de suavizar a distribuição.

**Quanto este controle informa.** O controle era quase degenerado por construção. A revisão Opus, abaixo, confirmou que o `deliver` ignora os quantis crus 0,1 e 0,9: com a distância deles até a mediana multiplicada por 3, a grade entregue sai igual bit a bit. Além disso, a grade conformal de A já cobre cerca de 0,80, então s\* ≈ 1 era o esperado; numa grade fina, o ótimo fica em s = 1,01, a −0,004 % de CRPS. O item 1 do portão, portanto, repete M contra A, os mesmos números da H129. O valor do estudo é **excluir** a explicação "M só suaviza a distribuição" com uma medida, não trazer um ganho novo. O mecanismo que resta é a mediana.

O que este controle não cobre: as famílias que o pré-registro deixou de fora (mistura de CDFs, caudas mais pesadas, alargamento de um lado só) e uma mudança de mediana sem o C9 (a H124 e a H136 tratam disso).

### Revisão independente (Opus, 2026-11-06, depois do resultado)

- **Números refeitos por um caminho próprio.** Do repositório, a revisão usou só a carga dos dados, o `deliver` e o `align`. CRPS, a grade de s nos dois anos, s\*, KS do PIT, cobertura, largura, P(y ≤ q50), as reduções de largura e o sha256 do bloco `results` saíram de código dela, e **todos batem** com o JSON e com este doc.
- **O IC.** Com um bootstrap próprio (circular, 2000 sorteios, outra semente), o IC de M contra S_s\* dá [+7,76; +13,18], dentro do ruído de Monte Carlo do [+7,82; +13,32].
- **O que mais a revisão conferiu.**
  - s\* sai só de linhas de 2025, e uma escolha independente com a mesma regra também dá 1,00;
  - as linhas são as da H129: 15 294 horas, 365 dias de 2025 e 278 no portão;
  - o código não mudou entre 31d0687 e HEAD;
  - o centro do reescalonamento, o nível 0,50 da grade, é igual ao q50 entregue (|Δ| = 0);
  - o recorte em [0, capacidade] não atinge nada em s = 1.
- **Desvio.** A regra de desempate entre dois s à mesma distância de 1 ("o menor s") está no código, mas não no pré-registro. Ela não se aplicou: não houve empate.
- **Cosmético, sem efeito.** A checagem `S1_is_A` compara com A recortada, e não com A. Como A já está dentro de [0, capacidade], as duas comparações são a mesma.

