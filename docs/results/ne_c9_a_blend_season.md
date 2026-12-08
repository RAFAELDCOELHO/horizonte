# Combinação C9 + `ne_points` com peso por época do ano na eólica do NE (H135, pré-registro)

## Desenho

Pré-registro escrito e commitado **antes de qualquer número desta hipótese**. Parte da H129 (`ne_c9_a_blend.md`, G129 vale): a média meio a meio (M) dos quantis crus da Chronos-2 com NWP (C9) e da `ne_points` (A) erra menos que cada uma sozinha. No descritivo acrescentado depois daquele resultado (resíduo 2 da r5), sobrou um viés sazonal: em 2026, P(y ≤ q50) de M fica entre 0,59 e 0,64 de abril a agosto e perto de 0,5 nos outros meses. O PIT de M ainda rejeita a uniformidade a 5 % (KS 0,049, p de bloco 0,032). Período de desenvolvimento, já visto (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`): nada muda em produção nem nas sombras.

**Declarado antes:** eu já vi a mediana mês a mês de 2026, que é o recorte do portão. Por isso a regra que separa os meses usa **só 2025**, e o portão é contra M, que já tem os mesmos dados. Um eventual ganho em 2026 nos meses em que eu vi o viés pesa menos que um ganho num ano não visto. A leitura final diz isso.

### Pergunta

Um peso de C9 que muda com a época do ano, escolhido em 2025, deixa a mediana mais perto de 0,5 e erra menos que o peso fixo de 0,5 em 2026?

### Braços (as linhas, o quadro e a entrega da H129)

- **A, C9:** os caches da H129 (`operational_d1_preds_points_A.parquet`, `ne_tsfm_chronos2/C9_8920ba36bed4.parquet`), nada recalculado.
- **M:** a H129, `0,5 · C9 + 0,5 · A`.
- **S:** `w_g · C9 + (1 − w_g) · A` por quantil cru, com `g` o grupo do mês da data-alvo, reordenado se os quantis cruzarem.
- Todos pela mesma entrega de produção da H129 (`ne_ifs_ens.deliver`), nas mesmas linhas pontuadas (`ne_wind_union.align`).

### Os grupos de meses (só 2025)

- Para cada mês do calendário, P(y ≤ q50) de M entregue nas linhas de 2025 desse mês.
- **G_alto** = os meses com esse valor **> 0,55**; **G_resto** = os outros.
- Se G_alto ficar vazio ou com os 12 meses, a hipótese não tem estrutura sazonal em 2025: é publicada assim, e o portão não roda.

### Os pesos (só 2025)

- Para cada grupo, `w_g` na grade {0,25; 0,5; 0,75; 1,0}, pelo menor CRPS completo de S nas linhas de 2025 do grupo.
- Empate na 4ª casa: vence o peso mais perto de 0,5 (o de M) e, depois, o menor.
- O 1,0 (C9 sozinho) entra porque o C9 erra a mediana para baixo, e é isso que puxaria a mediana alta de volta.

### Portão G135 (dias de emissão de 2026-01-01 a 2026-10-11, com os grupos e pesos de 2025)

Passa só se valerem os cinco itens:

1. **CRPS completo**, S contra M: ganho com IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0) **> 0**.
2. **Mediana:** |P(y ≤ q50)_S − 0,5| < |P(y ≤ q50)_M − 0,5|, nas linhas de 2026 (estimativa pontual).
3. **Mediana no grupo alto:** a mesma desigualdade só nas linhas de 2026 dos meses de G_alto.
4. **Cobertura** do intervalo entregue de 80 % de S entre 0,78 e 0,82.
5. **Nenhum mês pior:** em nenhum mês de 2026, S contra M tem ganho de CRPS com IC 95 % de bloco de 7 dias inteiro < 0.

Contas: 8 na grade de 2025 (2 grupos × 4 pesos, sem poder de veredito) e 1 veredito, S contra M em 2026. A regra dos grupos não tem conta, porque não escolhe entre alternativas pontuadas.

### Descritivo (fora do portão)

- S contra A e contra C9 em 2026, em CRPS e RMSE do q50.
- KS e χ² do PIT de S, M e A em 2026 (`pit_uniformity`).
- P(y ≤ q50) mês a mês de S, M e A em 2026.

### O que esta hipótese não faz

- Não muda `config/serving.toml`, as sombras nem `eval_protocol.toml`.
- Se passar, a próxima etapa é uma decisão do autor: uma sombra com o peso por grupo ao lado da `ne_c9_a_blend` (H134), que é outro registro.

## Desvio (2026-11-05, antes de qualquer código e de qualquer número)

**Como o peso de cada grupo é escolhido.** O texto diz "pelo menor CRPS completo de S nas linhas de 2025 do grupo". Mas o calibrador de produção (`mondrian_median_aci`, por hora, janela de 60 resíduos) mistura nos seus resíduos dias de meses vizinhos dos dois grupos. Então o CRPS de um grupo depende também do peso do outro, e o texto não diz qual peso usar no outro grupo. Leitura fixada aqui:

- `w_g` é escolhido nos braços de peso único `M_w` (o mesmo `w` em todos os meses, para `w` na grade), pelo CRPS das linhas de 2025 do grupo `g`. São 4 entregas.
- A busca nas 16 combinações (`w_alto`, `w_resto`) não é feita.
- O S final usa os dois pesos escolhidos e passa por uma entrega própria.
- As contas da seleção continuam 8 (2 grupos × 4 pesos), e o resto do desenho não muda.

## Como rodar

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_c9_a_blend_season.py
```

## Resultado

Gerado por `scripts/experiments/ne_c9_a_blend_season.py` no commit `9af713c90f63` (árvore suja: False). Carga (1, 5, 15 min) no início [9.95, 8.24, 6.8] e no fim [8.39, 7.98, 6.73].

### Grupos e pesos (2025)

| mês | P(y ≤ q50) de M em 2025 |
|---|---|
| 1 | 0.497 |
| 2 | 0.583 |
| 3 | 0.544 |
| 4 | 0.529 |
| 5 | 0.559 |
| 6 | 0.457 |
| 7 | 0.616 |
| 8 | 0.628 |
| 9 | 0.493 |
| 10 | 0.698 |
| 11 | 0.526 |
| 12 | 0.464 |

G_alto = [2, 5, 7, 8, 10].

| grupo | CRPS de M_w em 2025 por w | w escolhido |
|---|---|---|
| alto | 0.25: 977.9; 0.5: 904.7; 0.75: 882.8; 1.0: 915.0 | 0.75 |
| resto | 0.25: 929.0; 0.5: 907.6; 0.75: 924.9; 1.0: 980.3 | 0.5 |

### Portão G135 (2026-01-01..2026-10-11, 281 dias)

| item | número | vale? |
|---|---|---|
| 1. CRPS completo, S contra M, IC > 0 | -0.19 % [-1.96; +1.24] | não vale |
| 2. mediana mais perto de 0,5 que M | S 0.515; M 0.549 | vale |
| 3. idem nos meses de G_alto | S 0.492; M 0.562 | vale |
| 4. cobertura de 80 % de S em [0,78; 0,82] | 0.805 | vale |
| 5. nenhum mês com S contra M inteiro < 0 | 2026-01: +0.24 % [+0.16; +0.75]; 2026-02: +1.02 % [-5.10; +6.27]; 2026-03: +0.35 % [-0.05; +0.89]; 2026-04: +1.37 % [-0.22; +1.52]; 2026-05: -0.92 % [-4.56; +3.13]; 2026-06: -1.01 % [-1.86; -0.72]; 2026-07: -4.59 % [-13.96; +1.07]; 2026-08: +1.84 % [-4.53; +6.96]; 2026-09: -0.51 % [-2.77; +1.38]; 2026-10: +2.73 % [-1.05; +6.16] | não vale |

**G135 não vale.**

### Descritivo (fora do portão)

| contra | CRPS completo | RMSE do q50 |
|---|---|---|
| A | +10.28 % [+6.10; +14.09] | +15.31 % [+10.47; +19.65] |
| C9 | +7.71 % [+5.78; +9.82] | +6.58 % [+4.14; +9.04] |

| braço | CRPS 2026 (MW) | P(y ≤ q50) 2026 | KS do PIT | p (bloco) |
|---|---|---|---|---|
| A | 943.6 | 0.641 | 0.142 | 0.001 |
| M | 844.9 | 0.549 | 0.050 | 0.028 |
| S | 846.6 | 0.515 | 0.021 | 0.496 |

| mês | P(y ≤ q50) A | M | S |
|---|---|---|---|
| 2026-01 | 0.469 | 0.417 | 0.418 |
| 2026-02 | 0.408 | 0.438 | 0.461 |
| 2026-03 | 0.578 | 0.508 | 0.508 |
| 2026-04 | 0.728 | 0.602 | 0.602 |
| 2026-05 | 0.766 | 0.587 | 0.468 |
| 2026-06 | 0.776 | 0.639 | 0.633 |
| 2026-07 | 0.773 | 0.593 | 0.472 |
| 2026-08 | 0.766 | 0.644 | 0.554 |
| 2026-09 | 0.556 | 0.536 | 0.539 |
| 2026-10 | 0.500 | 0.504 | 0.527 |

## Leitura

Escrita à mão depois do resultado. Os números são os das tabelas acima e os do `ne_c9_a_blend_season.json`. Uma revisão independente (Opus) reproduziu todos os números por um caminho próprio e não achou bug nem vazamento. Nada muda em produção ou nas sombras.

**O G135 não vale.** O peso por grupo de meses não ganha de M em CRPS: −0,19 % [−1,96; +1,24] em 2026. Nem em 2025, dentro da própria amostra de seleção, o ganho foi significativo: +1,47 % [−0,50; +3,97], conta da revisão, fora do pré-registro. O item 5 também falha, porque junho de 2026 fica pior: −1,01 % [−1,86; −0,72].

**Junho caiu por herança do calibrador, não pelo peso de junho.** Em junho, o peso cru de S é 0,5, igual ao de M, salvo na emissão de 30/06, cujo alvo é 1º de julho, do grupo alto. A diferença vem da janela do calibrador (60 resíduos por hora), que em junho ainda carrega os resíduos de maio com peso 0,75. O intervalo de S fica em média 53,5 MW mais largo. A falha vale pelo texto, porque o desvio fixou uma entrega única de S. Uma entrega por grupo seria outro registro.

**Calibração: só no agregado.** O PIT agregado de S passa (KS 0,021, p de bloco 0,496), contra o de M, que rejeita (0,050, p 0,028). A mediana agregada se aproxima de 0,5: 0,515 contra 0,549, com IC sobrepostos ([0,479; 0,551] contra [0,508; 0,590]). Mas a mediana mês a mês não se corrige onde estava enviesada:

- abril e junho de 2026 seguem em 0,60 a 0,63, porque a regra de 2025 os deixou no grupo resto (junho de 2025: 0,457);
- maio, julho e agosto, que caíram no grupo alto, vão a 0,47–0,55;
- parte do PIT agregado passa por compensação entre meses (janeiro 0,418, fevereiro 0,461).

Conclusão: o viés da mediana tem uma parte sazonal que não se repete de um ano para o outro nos mesmos meses. Uma regra de grupos aprendida em um ano só (2025) não a prevê.

**Ressalvas da contagem por mês** (não mudam o veredito):

- **Bordas do mês.** O IC por mês do `block_skill_ci` (bloco móvel sem volta) amostra pouco o primeiro e o último dia do mês, cerca de 6× menos que os dias do meio. Nesta hipótese, a borda é justamente o dia em que S e M diferem no cru (a emissão do último dia tem alvo no mês seguinte).
  - Por isso janeiro, [+0,16; +0,75], só exclui o zero com o bloco sem volta. Com bloco circular, dá [−0,18; +0,65].
  - Abril encosta no topo do seu IC: 96 % do ganho vem da emissão de 30/04.
  - Junho resiste em todas as variantes: com bloco circular [−1,74; −0,14], e pelo mês da data-alvo [−1,84; −1,09].
- **Dois meses diferentes no código.** O item 5 e a tabela mês a mês usam o mês de emissão, como na H129. Os grupos, o item 3 e o peso de cada linha usam o mês da data-alvo. São 504 de 15.414 linhas com meses diferentes.
- **Para o próximo registro desse tipo:** declarar o item mensal pelo mês da data-alvo e com bloco circular.

### Decisões em aberto para o autor

Nenhuma nova. A `ne_c9_a_blend` (H134) segue sendo a sombra da combinação, com peso fixo de 0,5. Um peso por estação só valeria com mais de um ano de seleção, ou com uma regra física da estação fixada antes. As duas coisas seriam outro registro.
