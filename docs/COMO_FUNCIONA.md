# Como funciona a previsão (explicação sem jargão)

Este texto explica, em linguagem simples, o que o Horizonte faz, de onde vêm os números e por que dá para confiar neles. Instalação e comandos estão no [`README.md`](../README.md).

## Em uma frase

Todo dia, por volta das 13h, o sistema diz quanto as eólicas e as solares do Nordeste vão gerar **amanhã**, hora a hora. Ele faz isso para o Nordeste inteiro e para Cacimbas e Malhadinha. Cada hora vem com um valor provável e uma faixa onde a geração deve cair 8 vezes em 10.

## 1. O dia a dia

| Quando (Brasília) | O que acontece |
|---|---|
| 06:30 | **Atualização da manhã** das usinas: o resto de hoje e amanhã, com a previsão do tempo mais nova. Só é usada se o teste mostrou que ela ajuda. |
| **13:00** | **A previsão principal.** O sistema junta tudo o que se sabe até as 23h de ontem e a previsão do tempo da manhã, e calcula amanhã de 00h a 23h. O arquivo é gravado e não muda mais. |
| logo depois | O placar compara as previsões passadas com o que o ONS mediu. |
| 16:45 | No serviço original, um **vigia** conferia se a previsão do dia saiu e se nenhum arquivo já gravado foi alterado. Aqui a conferência é `shasum -a 256 -c MANIFEST.sha256`, em `data/forecasts/`. |
| ~20:45 | Arquivamento da previsão que o ONS publica por volta das 19h. De **20/10 a 22/11/2026** saiu também a **atualização da noite**: a nossa previsão das 13h combinada com a do ONS. Ela parou em **23/11/2026** (ver a seção 7). |
| dia 2 de cada mês | **Re-treino** dos modelos com o mês que passou. |

## 2. De onde vêm os dados

Tudo é público e gratuito:

- **ONS**: quanto cada usina e o Nordeste geraram de fato, hora a hora, e quanto foi cortado.
- **Previsão do tempo** de três centros, lida pela Open-Meteo: **GFS** (EUA), **ECMWF IFS** (Europa) e **ICON** (Alemanha). Entram vento a 100 m de altura (eólica), radiação do sol e nuvens (solar), entre outras variáveis.
- **ANEEL**: a capacidade instalada, para saber o tamanho de cada parque.
- **CCEE**: o preço (PLD), usado para dar um valor em R$ ao corte.
- **NOAA**: o índice do El Niño e da La Niña, que mexe com o clima do Nordeste meses depois.
- **Calendário de feriados**: em feriado o consumo cai e o ONS corta mais.

## 3. Como o modelo chega no número

O modelo principal é o **LightGBM**, um algoritmo que aprende com exemplos. Ele estudou anos de histórico. Para cada hora do passado, comparou o que a previsão do tempo dizia na véspera com o que a usina gerou de verdade. Assim aprendeu, por exemplo, que "vento previsto de 9 m/s às 15h em outubro" costuma virar uma certa geração, e o quanto cada um dos três centros de previsão costuma errar.

Para prever amanhã, ele recebe:

1. **A previsão do tempo de amanhã** dos três centros, hora a hora.
2. **O que aconteceu ontem e na semana**: a última hora medida, a média das últimas 24 h, a mesma hora de ontem e de 7 dias atrás. Na solar, entra também quanto o céu de ontem ficou perto do céu limpo.
3. **O que já se sabe de antemão**: o tamanho do parque, a hora, a época do ano, se é feriado e quanto sol chegaria com céu limpo.

Nas duas eólicas, o resultado do LightGBM é **misturado com outros três métodos**: um que procura dias parecidos no passado (*Analog Ensemble*) e duas redes neurais (N-HiTS e TFT). A mistura erra menos que cada método sozinho. Depois vem uma **correção de viés**: se a usina vem gerando sistematicamente acima ou abaixo do previsto nas últimas semanas, o número é ajustado.

Se um dos três centros de previsão do tempo falhar no dia, entra um modelo reserva que usa só o GFS. Ele é um pouco pior, mas a previsão sai.

## 4. A faixa de 80 %

Previsão de vento e de sol nunca é exata. Por isso cada hora vem com três números:

- **q50**: o valor do meio (a mediana). Metade das vezes a geração fica acima dele, metade abaixo. Não é o valor mais provável: numa distribuição torta, como a do vento, os dois podem ser diferentes.
- **q10 e q90**: as bordas da faixa. A geração deve cair entre elas em **80 % das horas**.

Uma faixa estreita demais engana, e uma larga demais não serve para nada. Então, todo dia, um **calibrador** olha os erros recentes e alarga ou estreita a faixa para manter os 80 %. Nos testes, a cobertura medida ficou entre 0,80 e 0,81 em todas as séries.

## 5. As regras que tornam o placar honesto

- **Nada do futuro entra.** A previsão de amanhã só pode usar medições até as 23h de ontem e a previsão do tempo disponível às 13h. Há testes automáticos que travam o sistema se alguma variável usar um dado que ainda não existia na hora da emissão. Sem essa regra, qualquer modelo parece ótimo no teste e decepciona na vida real.
- **Gravou, não muda.** Cada previsão é salva uma única vez, com uma "impressão digital" (sha256) registrada num arquivo-índice. A conferência (`shasum -a 256 -c MANIFEST.sha256`) diz se algum arquivo foi alterado. Ninguém consegue "consertar" depois uma previsão que errou.
- **Dá para refazer.** Junto com a previsão ficam guardados os dados exatos que ela usou e o modelo, também identificado pelo hash. Qualquer pessoa consegue recalcular o mesmo número.

## 6. Como medimos se é bom

A régua é simples: **o sistema bate "repetir o que aconteceu ontem na mesma hora"?** O número que resume isso se chama *skill*. Skill 0 é igual a repetir ontem, e skill 0,40 quer dizer 40 % menos erro.

| Série | Skill | Faixa de 80 % acertou |
|---|---|---|
| NE solar | 0,43 | 80 % das horas de sol |
| NE eólica | 0,38 | 80 % das horas |
| Cacimbas | 0,32 | 80 % |
| Malhadinha | 0,31 | 81 % |

São 646 dias de teste, de jan/2025 a out/2026, sempre prevendo como se fosse aquele dia, sem olhar o futuro. Os números completos e as ressalvas estão em [`results/operational_d1.md`](results/operational_d1.md) e no README da raiz.

**O maior erro que sobra é o corte do ONS.** Quando o ONS manda uma usina gerar menos do que o vento permitiria, o modelo ainda não sabe disso com antecedência. Em 12/10/2026, o corte explicou 99 % do erro solar do dia.

## 7. Como uma melhoria entra (sem se enganar)

Ideias novas não vão direto para a previsão oficial. O caminho é este:

1. **Escrever a regra antes.** A ideia, o critério de sucesso e quantos dias vão ser medidos ficam registrados num commit **antes** de qualquer código. Assim ninguém escolhe o critério depois de ver o resultado. O registro de todas as hipóteses testadas, com o destino de cada uma, está em [`results/hypothesis_ledger.md`](results/hypothesis_ledger.md).
2. **Rodar como "sombra".** A versão nova roda todo dia ao lado da oficial e é gravada do mesmo jeito, mas não aparece como previsão principal. Hoje há várias sombras rodando (`config/shadow.toml`).
3. **Esperar o tempo.** Pela regra, só depois de pelo menos 90 dias de previsões reais, com um teste estatístico que desconta a sorte de testar várias ideias ao mesmo tempo, a sombra pode virar oficial. **Há uma exceção, registrada como desvio da regra:** desde 04/11/2026 a NE eólica serve a receita `ne_points`, por decisão do autor em 03/11, sem esperar os 90 dias. A prova foi só retroativa (os portões no período de desenvolvimento, emissões de 2025-01-01 a 2026-10-12), e a sombra rodava havia pouco mais de duas semanas, desde 18/10/2026 (`config/shadow.toml`). É uma decisão, não um veredito: a receita anterior continua calculada todo dia, para reverter se for preciso, e o placar segue medindo a `ne_points` (em 23/11/2026, 31 dias pontuados, ainda sem veredito). A decisão e a prova estão em [`results/hypothesis_ledger.md`](results/hypothesis_ledger.md), seção "Desvio da política".

A **atualização da noite** (H68) mostra o outro lado: a regra de parar também é escrita antes. Às 19h o ONS publica a previsão dele para amanhã, que tem informação que a nossa das 13h não tem: o tempo mais recente e o corte esperado. A atualização juntava as duas com pesos fixados com os dados de 2025 (`config/night_blend.toml`) e foi gravada de 20/10 a 22/11/2026. Ela parou em 23/11/2026 pela regra 1 de abandono, escrita antes de começar: mais de 15 % dos últimos 30 dias sem uma reemissão válida. As 7 faltas foram de infraestrutura nossa, não do ONS, e com 23 dias pontuados (longe dos 90) não houve veredito. A sombra dela (H128) parou junto. Os arquivos já gravados ficam ([`results/ons_night_blend.md`](results/ons_night_blend.md), seção "Parada").

## 8. O que o sistema não faz

- **Não é garantia.** É previsão de pesquisa, e os números acima são do teste no passado.
- **Ainda não prevê o corte do ONS** com antecedência. É o próximo grande passo.
- **Não tem medição própria das usinas** (SCADA, anemômetro). Com ela, o ganho por usina seria o maior possível.
- A Open-Meteo gratuita é só para uso não comercial. Um produto comercial precisa do plano pago, e o código já aceita a chave.

## Para ir mais fundo

| Quero saber… | Leia |
|---|---|
| instalar e rodar no computador | [`../README.md`](../README.md) |
| o formato de cada arquivo | [`data-contracts.md`](data-contracts.md) |
| cada ideia testada, com o resultado | [`results/hypothesis_ledger.md`](results/hypothesis_ledger.md) |
| a qualidade detalhada do NE | [`results/operational_d1.md`](results/operational_d1.md) |
