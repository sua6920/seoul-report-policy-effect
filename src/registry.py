"""정책 레지스트리, 집계 레짐, 알려진 이벤트, 분야 대응(추정) — S1 확정본.

모든 날짜는 시행일 기준. 근거는 docs/policy_registry.md 참고.
"""
from datetime import date

# 분석에서 제외하는 분야 (기타: 집계 위치 변경, 경제/산업·소방안전: 거의 0건)
EXCLUDED_SECTORS = ["기타 불편사항", "경제/산업", "소방안전"]

SECTORS = ["교통", "도로", "청소", "주택건축", "치수방재", "가로정비", "보건", "공원녹지", "환경"]

# 정책 레지스트리 (확정)
POLICIES = [
    dict(id="P1",  name="교통법규 시민신고제 신고항목 확대 + 앱 전면 개선", sector="교통",
         start=date(2018, 12, 1),  scope="서울시", source="news.seoul.go.kr/traffic/archives/36717"),
    dict(id="P2",  name="4대 불법 주정차 주민신고제 전국 시행 (행정안전부)", sector="교통",
         start=date(2019, 4, 17),  scope="전국", source="서울신문 2019-05-21, 보안뉴스 2019-12-31"),
    dict(id="P3a", name="소화전·소방차 통행로 시민신고 24시간 확대", sector="교통",
         start=date(2019, 5, 30),  scope="서울시", source="news.seoul.go.kr/traffic/archives/502328"),
    dict(id="P3b", name="보도·횡단보도·교차로·버스정류소 시민신고 24시간 확대", sector="교통",
         start=date(2019, 9, 19),  scope="서울시", source="news.seoul.go.kr/traffic/archives/502328"),
    dict(id="P4",  name="불법 주정차 앱 신고 절차 간소화", sector="교통",
         start=date(2020, 11, 17), scope="서울시", source="news.seoul.go.kr/gov/?p=516555"),
    dict(id="P5",  name="정당 현수막 허가·신고 없이 게시 허용 (옥외광고물법 1차 개정 시행)", sector="가로정비",
         start=date(2022, 12, 11), scope="전국", source="대법원 판결문(scourt.go.kr), 시행령 부칙"),
    dict(id="P5b", name="정당 현수막 읍면동별 2개 이내 제한 (옥외광고물법 재개정 시행)", sector="가로정비",
         start=date(2024, 1, 12),  scope="전국", source="110.go.kr 상담사례"),
    dict(id="P6",  name="앱 개인형 이동장치(PM) 주정차 위반 신고 메뉴 신설", sector="교통",
         start=date(2025, 7, 21),  scope="서울시", source="쿠키뉴스 2025-07-22, mediahub.seoul.go.kr/archives/2015136"),
]

# 집계 레짐 (월 단위, 포함 구간)
REGIMES = [
    dict(id="R1", start=(2012, 8),  end=(2022, 9),  note="기타 정상 집계, 총계-12분야 격차 연평균 3.7~5.5%"),
    dict(id="R2", start=(2022, 10), end=(2024, 12), note="기타가 격차로 이동(25개월), 격차 연평균 최대 10.3%"),
    dict(id="R3", start=(2025, 1),  end=(2026, 7),  note="격차 ~0, 2025-08 주택건축/가로정비 재배분"),
]

# 알려진 이벤트 (교란 요인 플래그용). sectors=None이면 전 분야.
EVENTS = [
    dict(id="COVID", start=(2020, 2), end=(2022, 4), sectors=None,
         note="코로나19 유행·사회적 거리두기 기간 (외부 사건, 날짜 근사)"),
    dict(id="SEOUL_BANNER_ORD", start=(2023, 12), end=(2023, 12), sectors=["가로정비"],
         note="서울시 정당현수막 조례 공포 (2023-09 상임위 통과 후 약 3개월, 월 근사)"),
    dict(id="SURGE_2410", start=(2024, 10), end=(2024, 10), sectors=["가로정비"], note="가로정비 급증 3.0배"),
    dict(id="SURGE_2504", start=(2025, 4),  end=(2025, 4),  sectors=["가로정비"], note="가로정비 급증 4.6배"),
    dict(id="REALLOC_2508", start=(2025, 8), end=(2025, 8), sectors=["주택건축", "가로정비"],
         note="주택건축 217→7,859, 가로정비 4,648→600 (분류 재배분 추정)"),
    dict(id="SURGE_2511", start=(2025, 11), end=(2025, 11), sectors=["가로정비"], note="가로정비 급증 3.2배"),
]

# 선거일 (가로정비/현수막 관련 사건형 더미 후보)
ELECTIONS = [date(2016, 4, 13), date(2017, 5, 9), date(2018, 6, 13), date(2020, 4, 15),
             date(2022, 3, 9), date(2022, 6, 1), date(2024, 4, 10), date(2025, 6, 3), date(2026, 6, 3)]

# 12개 분야 ↔ 앱 신고유형 대응 (추정, 미확인; 사용자 승인 2026-12-09)
SECTOR_MAPPING = {
    "교통":     dict(types="불법주정차 단속, 장애인 주차구역 위반, 교통 시설물 점검", confidence="높음"),
    "도로":     dict(types="도로시설물 점검, 도로 불편, 보도 불편, 보안등·가로등 고장", confidence="중간"),
    "치수방재": dict(types="맨홀·빗물받이 점검, 하천시설물 점검, 하천·계곡 불법 시설", confidence="중간"),
    "청소":     dict(types="쓰레기 미수거, 쓰레기 무단투기, 청소", confidence="중간"),
    "가로정비": dict(types="불법 광고물, 노상 단속(노점 등)", confidence="낮음~중간"),
    "공원녹지": dict(types="가로수·녹지대 관리, 공원시설물 점검", confidence="중간"),
    "환경":     dict(types="생활 소음, 흡연 규제", confidence="낮음"),
    "보건":     dict(types="방역", confidence="낮음"),
    "주택건축": dict(types="불명확 (안전 신고 일부 추정)", confidence="낮음"),
}

# 분할 규칙 파라미터
TRAIN_START = (2016, 1)       # Δ12 계산용 입력 이력은 2015-01부터
VAL_MONTHS = 12               # 사전 검증 길이
CLUSTER_GAP_MONTHS = 12       # 같은 분야 정책 간격이 이보다 짧으면 하나의 묶음(cluster)
MIN_PRIOR_EXPOSURE_TRAIN = 6  # 이전 정책(묶음)이 학습 구간에서 최소 이 개월 이상 노출돼야 더미 추정 가능
MIN_TEST_MONTHS = 3
DATA_END = (2026, 7)
