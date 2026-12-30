# nlp-foundations

NLP의 기본 모델을 PyTorch로 구현하고, 결과를 어떤 지표로 봐야 하는지 확인한 기록입니다.
2024년 석사 과정 실습에서 출발해, 실행 가능한 모듈로 다시 정리하고 테스트를 붙였습니다.

| 주제 | 질문 | 결과 |
|---|---|---|
| [의미 검색](semantic_search) | 단어가 달라도 같은 뜻의 질문을 찾을 수 있을까? | 문서 10만 개에서 MAP@5가 BM25 80.6%, 문장 임베딩 89.9% |
| [개체명 인식](ner) | 토큰 정확도가 높으면 개체명도 잘 찾을까? | 정확도 90.2%인 모델의 개체 F1은 54.3%. 어텐션과 품사 정보를 더하면 71.0% |
| [다국어 언어 모델](multilingual_lm) | 단어 형태가 다양한 언어일수록 서브워드가 유리할까? | 41개 언어에서 순위 상관 0.90. 한국어의 효과가 19.4%로 가장 큼 |
| [동의어와 반의어](antonyms) | 임베딩은 반대말을 구분할까? | 구분하지 못함. AUC 0.49로 동전 던지기 수준 |
| [감성 분석](sentiment) | 단어 벡터의 평균만으로 리뷰의 감성을 알 수 있을까? | 테스트 정확도 86.9%. 단순한 TF-IDF 기준 모델(88.8%)보다 낮음 |
| [이름으로 언어 맞히기](name_language) | 철자만 보고 성씨의 언어를 알 수 있을까? | 문자 CNN의 정확도는 78.2%, 언어별 F1 평균은 42.5%. 문자 n-gram 로지스틱 회귀(84.4%, 53.8%)보다 낮음 |
| [서브워드 분석](tokenization) | 다국어 BERT는 문법적 성에 따라 명사를 다르게 쪼갤까? | 여성 명사가 더 잘게 나뉘는 것은 단어가 길기 때문. 길이와 빈도를 맞추면 오히려 덜 나뉨 |

## 실행

```bash
pip install -r requirements.txt
python -m pytest                                   # 전체 테스트
python -m ner.train --variant all --seeds 0 1 2    # 데이터는 자동으로 내려받습니다
python -m semantic_search.evaluate
python -m sentiment.train
python -m antonyms.evaluate
python -m name_language.train --seeds 0 1 2
python -m tokenization.subtokens_by_gender
python -m multilingual_lm.evaluate                 # KenLM 필요, 폴더의 README 참고
```

## 결과의 출처

모든 수치는 이 레포의 코드로 다시 측정했습니다. 원본 수치는 각 폴더의 `results.json`에 있습니다. 2024년 노트북과 결과나 해석이 달라진 부분은 각 폴더의 README에 적었습니다.
