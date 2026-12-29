# 서브워드 분석

다국어 BERT 토크나이저가 독일어와 프랑스어 명사를 몇 조각으로 나누는지, 문법적 성에 따라 차이가 있는지 살펴봅니다.

## 결과

2024년 노트북에서 측정한 명사당 평균 조각 수입니다.

| 데이터 | 여성 | 남성 | 중성 | 전체 |
|---|---:|---:|---:|---:|
| 독일어 (UD German GSD) | 2.14 | 2.05 | 1.94 | 2.06 |
| 프랑스어 (UD French Sequoia) | 1.63 | 1.45 | – | 1.53 |

두 언어 모두 여성 명사가 조금 더 잘게 나뉘었습니다. 성 자체의 영향이라고 단정할 수는 없습니다. 독일어의 `-ung`, 프랑스어의 `-tion`처럼 여성 명사를 만드는 접미사 때문에 단어가 길어진 영향일 수 있습니다.

## 실행

[Universal Dependencies](https://universaldependencies.org/)에서 `.conllu` 파일을 받은 뒤 실행합니다.

```bash
python -m tokenization.subtokens_by_gender UD_French-Sequoia/*.conllu
```

## 한계

같은 명사가 여러 번 나오면 그만큼 여러 번 셉니다. 단어 길이와 빈도를 맞춘 비교는 하지 않았습니다.
