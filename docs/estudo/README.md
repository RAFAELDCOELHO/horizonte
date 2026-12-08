# Entenda o Horizonte em 10 sessões

Uma trilha de estudo para entender, de verdade, o que o Horizonte faz e por quê. É escrita para quem sabe Python mas ainda não viu a teoria: estatística de previsão, aprendizado de máquina e o jeito de testar sem se enganar.

Este material é para estudar, não para copiar: não há aqui redação, resumo ou texto para entregar como seu. As respostas às perguntas de entrevista são modelos curtos para você conferir o próprio raciocínio, e a seção "O que você decidiu aqui" de cada sessão só tem perguntas. As respostas são suas.

## Como usar

- Uma sessão por vez, na ordem. Cada uma leva cerca de 15 minutos de leitura e 30 de exercício.
- Faça o exemplo resolvido **no papel** antes de rodar o código. O bloco de Python de cada sessão é o oráculo: ele chama a função de verdade do projeto e confere a sua conta.
- Para rodar um bloco, salve-o num arquivo (por exemplo `/tmp/s3.py`) e rode-o da raiz do repositório:

  ```text
  PYTHONPATH=src:scripts .venv/bin/python /tmp/s3.py
  ```

  Ele termina imprimindo `ok`. Se der erro, a sua conta e a do código discordam, e vale descobrir por quê.
- Antes da primeira sessão, leia o panorama em [`COMO_FUNCIONA.md`](../COMO_FUNCIONA.md).
- As referências de código (`arquivo:linha`) são da `main` no commit `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome que vem entre parênteses.

## As sessões

| # | Sessão | A pergunta que ela responde |
|---|---|---|
| 1 | [O problema](01_o_problema.md) | O que se prevê, para quem, e por que a geração medida não é tudo o que o vento podia dar? |
| 2 | [Features sem olhar o futuro](02_features_sem_olhar_o_futuro.md) | O que o modelo pode saber na hora de prever, e como o código impede que ele "cole"? |
| 3 | [Regressão quantílica e a perda pinball](03_regressao_quantilica.md) | Como se ensina um modelo a acertar o q10 e o q90, e não só a média? |
| 4 | [LightGBM quantílico](04_lightgbm_quantilico.md) | Como as árvores de decisão viram uma previsão hora a hora, com uma faixa? |
| 5 | [CRPS e a cobertura da faixa de 80 %](05_crps_e_cobertura.md) | Como dar nota a uma previsão que é uma distribuição, e não um número? |
| 6 | [Calibração conformal](06_calibracao_conformal.md) | Como os erros do passado ajustam a faixa para que ela cubra o que promete? |
| 7 | [Backtests que respeitam o tempo](07_backtest_no_tempo.md) | Como testar no passado sem usar o futuro, e quanto confiar no intervalo de confiança? |
| 8 | [Pré-registro, Holm e por que a maioria das hipóteses falha](08_preregistro_e_holm.md) | Como não se enganar quando se testam muitas ideias? |
| 9 | [Sombras e o placar prospectivo](09_sombras_e_placar.md) | Como um modelo novo prova que é melhor antes de ser servido? |
| 10 | [Paridade, proveniência e determinismo](10_paridade_proveniencia_determinismo.md) | Como se prova que um número publicado é exatamente o que o sistema calculou? |
