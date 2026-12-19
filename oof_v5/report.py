"""Make the Korean summary and offline chart from verified aggregates."""
import json
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name):return json.loads((base/'exports'/f'{name}.json').read_text())
cfg=load('choice')
tags=cfg['models']
names={'old':'기존 Cross-Encoder','new':'직전 추가 학습','seen':'학습 질의 재검색','oof':'OOF 검색','lam':'OOF + LambdaRank','spread':'순위 구간별 무작위 추출','mixed':'상위 3개 층과 혼합 손실','review':'리뷰별 보정 헤드 추가'}
v,t=load('valid'),load('test')
a=load('audit')
w=cfg['winner']
def count(report,k,kind='fusion',n='10'):return report[k][kind]['hits'][n]
def pct(report,k,kind='fusion'):return f'{count(report,k,kind)/20:.2f}%'
def val(x):
    return f'{x:+.2f}' if x else '0.00'
steps=[('oof','seen','검색기가 해당 질의를 본 적이 있는지'),('lam','oof','오답 추출 전에 LambdaRank 적용'),
       ('spread','lam','오답의 난이도 구간과 추출 방식 변경'),('mixed','spread','손실·학습률·미세조정 범위 변경'),
       ('review','mixed','리뷰별 보정 헤드 추가'),('review','old','모든 변경 적용과 기존 CE 비교')]
s=['# OOF 오답과 Cross-Encoder 비교','',
   '[결과 비교 화면](results.html) · [학습 방법과 실행 순서](METHOD.md) · [전체 수치](exports/results.csv) · [조건별 차이](exports/paired.csv)','',
   f"검증 기준 선택은 **{names[w]}**이다. 검증 Recall@10은 {pct(v,w)}, 내부 평가는 {pct(t,w)}로 2,000건 중 {count(t,w):,}건을 맞혔다.",
   '', '기존 체크포인트에서 새로 6개 조건을 각각 1에포크씩 학습했다. 기존 모델과 직전 실험은 저장된 동일 후보의 점수를 다시 사용했다. 50,000개 상품을 검색하고, 질의별로 같은 50개 후보를 같은 결합 비율로 재정렬했다. 최종 점수에는 검색, LambdaRank, Cross-Encoder가 모두 들어간다. 단독 점수는 50개 후보를 Cross-Encoder만으로 정렬한 결과다.',
   '', '## 성능','', '| 모델 | 검증 단독 | 검증 최종 | 내부 단독 | 내부 최종 | 내부 최종 적중 |',
   '|---|---:|---:|---:|---:|---:|']
for k in tags:
    name=names[k] if k!=w else '**'+names[k]+'**'
    s.append(f"| {name} | {pct(v,k,'ce')} | {pct(v,k)} | {pct(t,k,'ce')} | {pct(t,k)} | {count(t,k):,} |")
s+=['','검증 최종 점수가 같으면 검증 단독 점수를 사용했다. 내부 평가 데이터는 앞선 실험에도 사용한 공개 학습 파일의 일부다. Kaggle 공식 점수와 직접 비교할 수 없다.',
    '', '## 한 단계씩 바꾼 효과','',
    '내부 평가의 변화를 %p 단위로 표시했다. 새 적중과 새 누락은 같은 질의의 최종 순위를 비교한 건수다. 구간은 질의별 차이를 10,000회 재표집한 95% 구간이다.',
    '', '| 변경 | 단독 | 최종 | 새 적중 | 새 누락 | 최종 차이 구간 |','|---|---:|---:|---:|---:|---:|']
for k,r,label in steps:
    b=t[k]['fusion']['vs'][r];c=t[k]['ce']['vs'][r];lo,hi=b['ci95']
    s.append(f"| {label} | {val(c['pp'])} | {val(b['pp'])} | {b['won']} | {b['lost']} | [{val(lo)}, {val(hi)}] |")
b=t[w]['fusion']['vs'].get('old')
if b:
    lo,hi=b['ci95']
    s+=['',f"검증에서 고른 {names[w]} 모델은 기존 CE와 비교해 내부 평가에서 {b['won']}건을 새로 맞히고 {b['lost']}건을 놓쳤다. 최종 차이는 {val(b['pp'])}%p이며 95% 구간은 [{val(lo)}, {val(hi)}]%p다.",'이 구간은 0을 포함하므로 개선 여부가 불확실하다.' if lo<=0<=hi else '이 구간은 0을 포함하지 않는다.']
s+=['', '## 오답 추출 검산','',
    '같은 네 종류의 검색기로 학습 중 본 질의를 다시 검색했을 때 상위 10개에 든 정답은 12,039건이었고 OOF 검색에서는 9,801건이었다. OOF 검색기는 각자 12,000건을 학습하고 나머지 4,000건을 검색했다. 이 차이에는 검색기의 학습량 차이도 포함된다. 오답 수집에 사용한 것은 초기에 학습한 192토큰 검색기의 4폴드 예측이다. 실제 평가 후보는 직전 실험에서 고정한 개선된 검색기를 사용한다.',
    '', '| 학습 후보 생성 방식 | 오답 쌍 | 상품 수 | 기존 CE의 두 에포크에서 보지 못한 쌍 |','|---|---:|---:|---:|']
for k in ['seen','oof','lam','spread']:
    m=load(k+'_mining')
    s.append(f"| {names[k]} | {m['negative_pairs']:,} | {m['unique_items']:,} | {m['negative_pairs']-m['prior_ce_pairs']:,} |")
s+=['','마지막 세 모델은 동일한 48,000개 오답을 썼다. 최고 순위의 오답을 고정한 조건은 오답 1위, 2~10위, 11~30위에서 추출했다. 무작위 추출 조건은 1~5위, 6~18위, 19~49위에서 하나씩 골랐다. 학습용 LambdaRank는 폴드별 어휘 특성 86개를 사용한다. 평가용 LambdaRank의 특성은 126개다.',
    '', '## 오류가 발생한 단계','',
    '| 내부 평가 | 검색 200개 밖 | 50개로 줄일 때 누락 | 최종 10개에서 누락 | 적중 |','|---|---:|---:|---:|---:|']
for k in dict.fromkeys(['old',w,'review']):
    z=a['errors']['test_'+k]; assert sum(z)==2000
    s.append('| '+names[k]+' | '+' | '.join(f'{n:,}' for n in z)+' |')
s+=['',f"체크포인트 {a['checked_checkpoints']}개, 최종 순위 {a['ranking_rows']:,}행과 오답 추출 구간을 재검산했다. 학습 시드는 조건별 1개다. 같은 내부 평가셋에서 반복한 실험이므로 작은 점수 차이는 새 데이터에서 다시 확인해야 한다.",
    '', '처리는 연구실 서버에서 수행했다. 원문이나 재작성한 리뷰를 외부 LLM에 전송하지 않았다. 공식 테스트 예측과 기존 제출 파일은 변경하지 않았다.']
res=[load(k+'_rescore') for k in tags[2:]]
diag=[q[j] for q in res for j in ['valid','test']]
s+=['',f"추가 학습한 모델을 CPU에서 FP32로 불러와 총 {sum(v['n'] for v in diag)}개 표본 점수를 다시 계산했다. 각 모델과 분할에서 GPU 혼합 정밀도 결과와의 상관계수는 최소 {min(v['pearson'] for v in diag):.6f}였다. 고정한 층의 가중치가 초기값과 일치하고 리뷰별 보정층은 0으로 초기화된 뒤 실제로 변했는지도 확인했다."]
(base/'README.md').write_text('\n'.join(s)+'\n')
data={'valid':v,'test':t,'labels':names,'winner':w,'keys':tags}
html=(base/'results_template.html').read_text().replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')))
(base/'results.html').write_text(html)
