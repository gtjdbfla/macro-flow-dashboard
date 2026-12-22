"""빅테크 다음 해 CAPEX 가이던스(조기경보 EW10 입력). 회사가 실적 발표에서 밝힌 다음 회계연도 CAPEX 전망을 손으로 적는다. 일일 루틴이 갱신한다.
각 행: (회사, 발표일, 대상 연도, 금액 억 달러 또는 None, 전년 대비 증가율 % , 출처 URL, 비고). 금액만 밝혔으면 증가율은 전년 CAPEX(ai_history)와 비교해 계산해 적는다.
회사가 구체적 수치 없이 '의미 있게 늘 것' 같은 말만 했으면 행을 추가하지 말고 비고 없이 비워 둔다(미입력으로 남는다). 판정 규칙은 early_warning.py(20% 미만이면 빨강)."""

# 2026-12-15 점검: 4사 모두 10월 말 실적 발표에서 2027년 CAPEX 수치를 밝히지 않았다(Alphabet '크게 증가, 4분기 발표 때 상세', Amazon '의미 있게 증가',
# Meta '공격적 투자 지속', Microsoft는 2026년 약 1,700억만 제시). 규칙대로 미입력. 1월 말~2월 초 4분기 발표 후 채운다.
GUIDES = ()

# 증권가 2027년 CAPEX 추정(참고, 판정에 쓰지 않음). 범위·기준이 서로 달라 직접 비교하지 않는다. (기관, 집계 시점, 범위, 전년 대비, 출처, 비고)
STREET = (
    ("컨센서스(4사)", "2026-08 초", "MSFT·GOOGL·AMZN·META", 28, "https://finance.yahoo.com/markets/stocks/articles/hyperscalers-going-spend-1-2-203644790.html",
     "합계 약 9,345억 달러. 2026 가이던스 합 약 7,300억 대비 증가율은 대시보드 계산. 3분기 실적(MSFT 2026 하향) 전 값"),
    ("JPMorgan", "2026-11", "상위 5사", 44, "https://finance.yahoo.com/markets/stocks/articles/hyperscalers-going-spend-1-2-203644790.html", "범위가 4사와 다름"),
)
