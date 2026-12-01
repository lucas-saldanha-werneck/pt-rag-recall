# pt-rag-recall

Mede se a busca de um sistema RAG em português acha o documento certo. Compara quatro formas de buscar, sem internet e sem chave de API.

Demo independente, sem vínculo com a South System. Os documentos e as perguntas são inventados, só para exemplo.

## O problema

Quando você monta um RAG, é fácil trocar a busca e achar que melhorou. Sem um conjunto de perguntas com resposta conhecida (um "golden set"), isso é só impressão. Em português há um agravante: acento e plural. "férias" e "ferias" viram palavras diferentes para uma busca ingênua.

Esta ferramenta roda um golden set pequeno contra quatro buscas e mostra Recall@k e MRR, além das perguntas que falharam.

## O que ela compara

| Busca | Como funciona |
|---|---|
| `bm25-raw` | BM25 com palavras do jeito que estão (com acento, sem tirar plural) |
| `bm25-norm` | BM25 sem acento, sem palavras vazias ("de", "para"), com corte simples de plural |
| `char-ngram` | Cosseno sobre trechos de 3 letras. É um substituto barato de busca densa, não é um modelo de embedding |
| `hybrid-rrf` | `bm25-norm` + `char-ngram` combinados por Reciprocal Rank Fusion |
| `hybrid-rrf-keep-zeros` | O mesmo, mas deixando na lista os documentos com nota zero (o erro comum) |

Recall@k é a fração das respostas esperadas que aparece nos k primeiros resultados. MRR é a média de 1 / posição da primeira resposta certa.

## Como rodar

Precisa de Python 3.12 ou mais novo. Não tem dependência para rodar. O `pytest` só é preciso para os testes.

```sh
git clone https://github.com/lucas-saldanha-werneck/pt-rag-recall.git
cd pt-rag-recall
python -m rag_eval_lite.cli                      # tabela + perguntas que falharam
python -m rag_eval_lite.cli --json out.json      # resultado completo
python -m rag_eval_lite.cli --corpus meus.jsonl --golden minhas_perguntas.jsonl
```

Formato dos arquivos (um JSON por linha):

```json
{"id": "d01", "text": "Para redefinir a senha da VPN..."}
{"q": "como eu recupero minha senha de acesso remoto?", "expected": ["d01"]}
```

## Resultado nos dados de exemplo

24 documentos, 24 perguntas:

| busca | recall@1 | recall@3 | recall@5 | mrr |
|---|---|---|---|---|
| bm25-raw | 0.50 | 0.62 | 0.79 | 0.60 |
| bm25-norm | 0.71 | 0.79 | 0.79 | 0.75 |
| char-ngram | 0.79 | 0.88 | 0.92 | 0.84 |
| hybrid-rrf | 0.79 | 0.88 | 0.92 | 0.84 |
| hybrid-rrf-keep-zeros | 0.79 | 0.79 | 0.88 | 0.82 |

Duas coisas apareceram:

- Tirar acento e plural subiu o Recall@3 do BM25 de 0,62 para 0,79.
- Deixar documentos com nota zero na fusão derrubou o Recall@3 de 0,88 para 0,79. Eles entram na lista em ordem de id e viram sinal falso de posição. A ferramenta descarta nota zero por padrão.

Neste conjunto, o híbrido só empata com o `char-ngram` sozinho. Não mostra que o híbrido é melhor.

## What was tested

- 16 testes automatizados, offline (`python -m pytest -q`), rodando no GitHub Actions: normalização de acento e plural, BM25, n-gramas, RRF, Recall@k, MRR, desempate por id, erros de arquivo (JSON inválido com número da linha, id esperado que não existe) e a CLI.
- Os números da tabela acima são travados por um teste. Se alguém mudar o código e os números mudarem, o teste falha.

## What was not tested

- Não usa embeddings de verdade. O `char-ngram` é só uma aproximação offline.
- 24 perguntas são pouco: uma pergunta a mais ou a menos muda o Recall em 0,04. Não tire conclusão estatística disso.
- Os dados são inventados, curtos e escritos por mim. As perguntas foram escritas sabendo o que os documentos dizem, o que favorece busca por palavras parecidas.
- Não mede qualidade da resposta final do LLM, só a busca.
- Não testei com corpus grande nem medi velocidade.
- O corte de plural é simples e erra em palavras irregulares.
