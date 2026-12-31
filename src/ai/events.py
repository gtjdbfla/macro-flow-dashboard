"""직접 관리하는 일정. 결과를 확인하면 손으로 지우거나 다음 일정으로 바꾼다(scripts/audit_freshness.py가 지난 일정을 알린다)."""
import pandas as pd

# (정렬용 날짜, 화면에 쓸 시점, 사건, 볼 것, 구분). 구분: macro / ai / holding
EVENTS = (
    ("2027-01-31", "2027-01-31", "Fermi Keystone 대출 조건", "승인된 고객 계약이 없으면 의무 조기상환(12-31에서 한 달 연장됨). 이번 하이퍼스케일러 전대차가 인정되는지", "holding"),
    ("2027-01-27", "2027-01-26~27", "FOMC", "세 번째 인상이면 긴축 지속, 동결이면 마지막 인상 후보가 12월로 굳어짐", "macro"),
    ("2027-02-05", "2027-01 말~02 초", "빅테크 4사 4분기 실적", "2027년 CAPEX 가이던스와 영업현금흐름. 잉여현금흐름 적자가 이어지면 회수 악화, 흑자로 돌아서면 완화", "ai"),
    ("2027-02-10", "2027-02-10", "Fermi 터빈 대출 조건", "1단계 확정 금융이 없으면 채무불이행 사유(9월 말 잔액 4.45억 달러)", "holding"),
    ("2027-02-28", "2027-02 말", "NVIDIA 4분기 실적", "매출 증가율, 매출채권 회수 기간, 고객 지원성 약정 비율. 수요의 크기와 질을 함께 확인", "ai"),
    ("2027-03-17", "2027-03-16~17", "FOMC·새 점도표", "2027·2028년 말 금리 예상이 더 오르는지, 첫 인하 예상이 2028년에서 앞당겨지는지", "macro"),
    ("2027-03-31", "2027-03-31", "Fermi 임차인 추가 조건 합의", "합의하지 못하면 임차인이 계약을 끝낼 수 있고, 그러면 Texas Tech도 토지 임대를 해지할 수 있음", "holding"),
    ("2027-03-31", "2027-03 하순", "Micron 회계 2분기 실적", "가이던스(매출 680억±15억·마진 87%) 달성, DRAM 계약가 방향 vs 현물가 하락", "ai"),
    ("2027-03-31", "2027-1분기", "Nscale Monarch 금융 마감(회사 기대 시점)", "NVIDIA 보증 여부, Anthropic 계약 유지. 지연되면 네오클라우드 자금 경색 신호", "ai"),
    # 연준 공식 일정(federalreserve.gov/monetarypolicy/fomccalendars.htm, 2026-12-28 확인, 바뀔 수 있음). 2027년 네 번째 점도표는 12월이 아니라 11월이다.
    ("2027-04-28", "2027-04-27~28", "FOMC", "금리 변경 여부와 방향", "macro"),
    ("2027-06-09", "2027-06-08~09", "FOMC·새 점도표", "금리 변경 여부, 첫 인하 예상 연도가 바뀌는지", "macro"),
    ("2027-07-28", "2027-07-27~28", "FOMC", "금리 변경 여부와 방향", "macro"),
    ("2027-09-15", "2027-09-14~15", "FOMC·새 점도표", "금리 변경 여부, 첫 인하 예상 연도가 바뀌는지", "macro"),
    ("2027-10-27", "2027-10-26~27", "FOMC", "금리 변경 여부와 방향", "macro"),
    ("2027-11-17", "2027-11-16~17", "FOMC·새 점도표", "금리 변경 여부, 첫 인하 예상 연도가 바뀌는지", "macro"),
    # 실적 시기는 과거 발표 시기로 적은 예상이다.
    ("2027-05-05", "2027-04 말~05 초(예상)", "빅테크 4사 1분기 실적", "CAPEX 증가율과 영업현금흐름 증가율의 차이, 잉여현금흐름이 흑자로 돌아서는지", "ai"),
    ("2027-05-31", "2027-05 하순(예상)", "NVIDIA 1분기 실적", "매출 증가율과 매출채권 회수 기간", "ai"),
    ("2027-08-05", "2027-07 말~08 초(예상)", "빅테크 4사 2분기 실적", "CAPEX 증가율과 영업현금흐름 증가율의 차이, 잉여현금흐름이 흑자로 돌아서는지", "ai"),
    ("2027-08-31", "2027-08 하순(예상)", "NVIDIA 2분기 실적", "매출 증가율과 매출채권 회수 기간", "ai"),
    ("2027-11-05", "2027-10 말~11 초(예상)", "빅테크 4사 3분기 실적", "CAPEX 증가율과 영업현금흐름 증가율의 차이, 2028년 투자 계획", "ai"),
)


def upcoming(kinds, today=None, n=None) -> pd.DataFrame:
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    r = sorted((e for e in EVENTS if e[4] in kinds and pd.Timestamp(e[0]) >= today), key=lambda e: e[0])
    return pd.DataFrame([e[1:4] for e in r[:n]], columns=["시점", "사건", "볼 것"])


def manual_due(latest_q=None, today=None) -> pd.DataFrame:
    """손으로 넣는 자료 중 밀린 것. 자동 갱신은 이 항목을 채우지 못한다."""
    from src.ai import capex_guide, end_demand
    from src.ai import numbers as N
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    out = [(e[2], e[1], "지난 일정. 결과를 확인하고 다음 일정으로 바꾸기") for e in EVENTS if e[4] == "holding" and pd.Timestamp(e[0]) < today]  # 매크로·실적 일정은 지나면 화면에서 저절로 빠진다
    left = [e for e in EVENTS if e[4] == "macro" and pd.Timestamp(e[0]) >= today]
    if len(left) < 2:
        out.append(("FOMC 일정", f"{len(left)}개 남음", "연준이 공개한 다음 해 일정 추가"))
    crwv = max(pd.Timestamp(r[0]) for r in end_demand.CRWV_STRESS)
    if (today - crwv).days > 30:
        out.append(("CoreWeave 채권·CDS", f"{crwv:%Y-%m-%d}", "숫자가 확인되는 새 보도가 있으면 추가"))
    target = today.year if (today.month, today.day) >= (2, 10) else today.year - 1
    if target >= 2027 and not any(g[2] == target for g in capex_guide.GUIDES):
        out.append((f"빅테크 {target}년 투자 계획", "미입력", "4분기 실적 발표문의 CAPEX 전망 입력"))
    if latest_q is not None:
        for nm, d in (("Microsoft 미개시 리스", N.MSFT_LEASES), ("Alphabet 구매 약정", N.GOOGL_PURCHASE), ("Amazon 약정", N.AMZN_COMMIT)):
            last = max(pd.Period(k, freq="Q") for k in d)
            if last < pd.Period(latest_q, freq="Q"):
                out.append((nm, f"{last.year}년 {last.quarter}분기", "새 10-Q·10-K 본문의 약정 금액 추가"))
    return pd.DataFrame(out, columns=["항목", "마지막 입력", "할 일"])
