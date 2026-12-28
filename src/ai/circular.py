"""순환 구조(공급자·클라우드가 AI 기업에 돈을 대고 그 돈이 다시 돌아오는 연결고리) — 회사가 공시한 값만 모은다. 금액 단위 억 달러.
판정 없이 표시만 한다(docs/AI_PROFITABILITY.md 2026-11-25). 분기마다 새 10-Q가 나오면 손으로 갱신한다(일일 루틴 점검 대상)."""
import pandas as pd

MSFT_10Q = "https://www.sec.gov/Archives/edgar/data/789019/000119312526436133/msft-20260930.htm"
AMZN_10Q = "https://www.sec.gov/Archives/edgar/data/1018724/000101872426000040/amzn-20260930.htm"
GOOG_10Q = "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000084/goog-20260930.htm"
ORCL_10Q = "https://www.sec.gov/Archives/edgar/data/1341439/000119312526389274/orcl-20260831.htm"
ORCL_NEWS = "https://siliconangle.com/2026/06/10/oracles-ai-investments-spook-investors-despite-another-impressive-earnings-revenue-beat/"
ORCL_Q2 = "https://investor.oracle.com/investor-news/news-details/2026/Oracle-announces-Strong-Q2-Results-beating-revenue-guidance-by-nearly-1-billion/default.aspx"
ORCL_Q2_NEWS = "https://www.stocktitan.net/articles/oracle-q2-fiscal-2027-earnings-cloud-growth-capex-cash-flow"
MSFT_10Q_MAR = "https://www.sec.gov/Archives/edgar/data/0000789019/000119312526191507/msft-20260331.htm"
AMZN_10Q_2025 = "https://www.sec.gov/Archives/edgar/data/1018724/000101872425000123/amzn-20250930.htm"
NVDA_10Q = "https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000101/nvda-20261025.htm"

# (회사, 기준, 항목, 값 설명, 출처). 값은 원문 숫자를 옮긴 것이다.
FACTS = (
    ("Microsoft ↔ OpenAI", "2026-09-30", "지분", "지분법 투자, 완전 전환 기준 약 24%", MSFT_10Q),
    ("Microsoft ↔ OpenAI", "2026-09-30", "투자 약정", "약정 130억 중 120억 집행", MSFT_10Q),
    ("Microsoft ↔ OpenAI", "2026-07~09", "OpenAI에서 받은 매출", "100억(수익 배분 포함). 같은 분기 Microsoft 매출 922.8억의 약 11%", MSFT_10Q),
    ("Microsoft ↔ OpenAI", "2026-09-30", "OpenAI 미수금", "72억(2026-06-30 60억)", MSFT_10Q),
    ("Microsoft ↔ OpenAI", "2026-07~09", "지분법 손익", "순이익 +2.07억(전년 같은 분기 −31억)", MSFT_10Q),
    ("Amazon → Anthropic", "2023~2025", "전환사채 투자", "80억 달러(2023년 3분기~2025년 4분기)", AMZN_10Q),
    ("Amazon → Anthropic", "2026-04~06", "우선주 투자", "Series G 50억 + Series H 50억", AMZN_10Q),
    ("Amazon → Anthropic", "2026-09-30", "자금 지원 한도", "최대 200억 중 150억 남음. 기업공개 후 30개월까지. AWS가 컴퓨팅 용량 납품 이정표를 달성할 때마다 Anthropic이 쓸 수 있게 열림", AMZN_10Q),
    ("Amazon → Anthropic", "2026-09-30", "장부가(공정가치)", "전환사채 1,462억(2025-12 458억), 우선주 925억(148억)", AMZN_10Q),
    ("Amazon → Anthropic", "2026-01~09", "평가이익(영업외수익)", "우선주 628억 상향 조정. 같은 기간 세전이익 1,475.6억의 약 43%, 순이익 1,135.9억(전년 564.8억)", AMZN_10Q),
    ("Alphabet", "2026-01~09", "비시장성 지분 평가이익", "순 1,163억, 지분증권 전체 손익 1,272.8억(순이익 2,012.4억). 10-Q는 Anthropic을 이름으로 밝히지 않음", GOOG_10Q),
    ("Alphabet", "2026-07~09", "지분증권 손익", "−86.6억(비시장성 +30.3억, 시장성 −124.4억)", GOOG_10Q),
    ("Alphabet", "2026-09-30", "구매 약정·미개시 리스", "구매 약정 9,244억(12개월 안 2,134억). 그중 다년 계약분 8,021억(2026-06-30 7,070억, 2026-03-31 2,327억). 미개시 리스 1,305억(2026-06-30 852억)", GOOG_10Q),
    ("Alphabet", "2026-09-30", "데이터센터 보증", "제3자 데이터센터 임차료·전력비 지급 보증과 조건부 추가 출자 약정을 파생상품(3단계)으로 기록", GOOG_10Q),
    ("Oracle", "2026-08-31", "남은 이행 의무(RPO)", "6,640억(1년 전 4,550억). 10-Q는 고객 이름을 밝히지 않음", ORCL_10Q),
    ("Oracle", "2026-05-31", "OpenAI 비중(보도)", "BofA 분석가: RPO의 50% 넘게 OpenAI Group(2차 출처, 공시 아님·미확인)", ORCL_NEWS),
    ("Oracle", "2026-11-30", "남은 이행 의무(RPO)", "6,380억(8월 말 6,640억에서 감소, 1년 전보다 +1,150억). 보도자료는 감소 이유를 밝히지 않음", ORCL_Q2),
    ("Oracle", "2026-11-30", "선지출 이연", "약 1,100억: 고객 선결제 400억 + 고객 제공 장비 450억 + 공급사 금융 250억(계약 완료)", ORCL_Q2),
    ("Oracle", "2026-09~11", "잉여현금흐름·조달", "분기 FCF −244억. 주식 100억(주당 116달러) + 회사채 100억 조달. 차입금 약 1,349억(대차대조표 합산)", ORCL_Q2),
    ("Oracle", "2026-08-31", "미개시 리스 약정(보도)", "약 2,880억(2차 출처 인용, 10-Q 원문 미확인)", ORCL_Q2_NEWS),
    ("Microsoft", "2026-09-30", "미개시 리스 약정", "3,646억(주로 데이터센터, 2027~2034 회계연도 개시, 기간 1~20년). 2026-03-31 1,966억. 일부는 계약 조건 충족이 전제. 검색 발췌로 확인", MSFT_10Q),
    ("Microsoft", "2026-03-31", "미개시 리스 약정", "1,966억(2025-12-31 1,551억)", MSFT_10Q_MAR),
    ("Amazon", "2026-09-30", "미개시 리스 약정", "1,649억(1년 전 750억). 1,148억은 2031년 이후 지급", AMZN_10Q),
    ("Amazon", "2026-09-30", "구매 약정", "2,544억: 유형자산 1,596억(2027년분 639억) + 전력·콘텐츠·소프트웨어 등 948억. 1년 전에는 합쳐서 729억", AMZN_10Q),
    ("Amazon", "2025-09-30", "비교 기준(1년 전)", "미개시 리스 750억, 무조건 구매 의무 729억(유형자산 포함)", AMZN_10Q_2025),
    ("NVIDIA → 네오클라우드", "2026-10-25", "클라우드 용량 구매 약정", "320억(FY28 60억 … FY32 이후 80억). 네오클라우드가 장비 구매 자금을 확보해야 효력이 생기며 '대부분 아직 효력 없음'", NVDA_10Q),
    ("NVIDIA → 데이터센터", "2026-10-25", "보증 최대 노출", "1,180억: SB Energy(OpenAI 계열 임차, 약 4.25GW) 1,050억 + 전력·시스템 95억 + 네오클라우드 토지·전력·건물 35억. 에스크로 7.1억, 지급 실적 없음", NVDA_10Q),
    ("NVIDIA → AI 기업", "2026-10-25", "투자·약정", "비시장성 지분 약 617억, 전환사채 약 35억, 확정 투자 약정 200억(분기 뒤 12/7까지 110억 신규)", NVDA_10Q),
    ("NVIDIA", "2026-10-25", "공급 약정", "3,900억(선급 80억). 총 약정 5,180억", NVDA_10Q),
)


def facts() -> pd.DataFrame:
    return pd.DataFrame(FACTS, columns=["고리", "기준", "항목", "내용", "출처"])


def amazon_markup_share(markup=628.0, pretax=1475.6) -> float:
    """Amazon 2026-01~09 Anthropic 평가이익이 세전이익에서 차지하는 비중."""
    return markup / pretax
